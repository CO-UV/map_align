#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
드론(D435i, 하향) <-> AMR(D435i, 정면) RTAB-Map 포인트클라우드 정합

    RTAB-Map DB -> 컬러 PLY/PCD -> 3D 특징(FPFH) 매칭 -> RANSAC(4/6자유도) -> 단계별 ICP -> 품질 검증 -> 발행

- 기준(target) = 드론 맵, 움직이는 쪽(source) = AMR 맵
- 결과 T 는 AMR 좌표의 점을 드론 좌표로 옮긴다:  p_drone = T_target_source @ p_amr
- 품질 검증을 통과한 실행만 T_target_source.txt 와 병합 PLY 를 발행한다.
  실패하거나 정렬을 뒷받침할 근거가 부족하면 result.json 에 사유를 남기고 종료 코드 3 으로 끝난다.

종료 코드: 0 성공 / 1 입력·설정 오류 또는 예기치 못한 예외 / 2 명령행 인자 오류(argparse) / 3 정합 실패 또는 검증 불가

예)
    python3 register.py --source amr_cloud.ply --target drone_crop.ply --target-full drone_cloud.ply
    python3 register.py --source amr.ply --target drone.ply --gt T_gt.txt       # 정답 변환과 비교
    python3 register.py --source amr.ply --target drone.ply --init T_init.txt   # 초기값을 주고 ICP만

설명은 README.md 참고.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import open3d as o3d
from scipy.linalg import eigh as generalized_eigh
from scipy.spatial import cKDTree

try:
    import yaml
except ImportError:  # config.yaml 없이도 기본값으로 동작
    yaml = None

REG = o3d.pipelines.registration

EXIT_OK, EXIT_ERROR, EXIT_REG_FAILED = 0, 1, 3
PUBLISHED_FILES = ("T_target_source.txt", "source_aligned.ply", "merged_rgb.ply", "merged_label.ply")
STATUS_RANK = {"ok": 2, "unverified": 1, "failed": 0}
STATUS_KO = {"ok": "성공", "unverified": "검증 불가", "failed": "실패", "error": "오류", "running": "실행 중"}

# config.yaml 이 없거나 일부 항목이 빠졌을 때 쓰는 기본값 (config.yaml 과 동일하게 유지)
DEFAULTS = {
    "preprocess": {
        "clean_voxel": 0.01,         # 정리용 다운샘플 크기 (m). ICP 마지막 단계에 사용
        "outlier_nb": 20,            # statistical outlier removal 이웃 수 (0 = 끔)
        "outlier_std": 2.0,          # statistical outlier removal 표준편차 배수
        "voxel": 0.03,               # FPFH/RANSAC 용 다운샘플 크기 (m)
        "normal_radius_factor": 2.0,  # normal 반경 = voxel x factor
        "crop_source_bbox": None,    # [xmin, ymin, zmin, xmax, ymax, zmax] (m). 추정/평가에만 쓰고, 최종 병합은 원본 전체
        "crop_target_bbox": None,
    },
    "gravity": {
        "check": True,               # 바닥 평면을 중력 방향 단서로 사용
        "max_floor_tilt_deg": 10.0,  # 각 맵의 바닥 법선이 z축과 이 각도 이내면 '중력 정렬 단서 있음' -> auto 에서 4자유도 먼저 시도
        "level_with_floor": True,    # 4자유도 추정 전에 두 맵을 각자의 바닥 법선 기준으로 수평 보정
        "max_result_tilt_deg": 5.0,  # 결과 T 로 옮긴 AMR 바닥 법선과 드론 바닥 법선 사이 각도 상한 (단서가 있을 때만 검사)
    },
    "keypoints": {
        "method": "all",             # all (다운샘플된 모든 점) | iss (논문)
        "salient_radius": 0.0,       # 0 = Open3D 자동
        "non_max_radius": 0.0,       # 0 = Open3D 자동
        "gamma_21": 0.975,
        "gamma_32": 0.975,
        "min_neighbors": 5,
        "min_count": 50,             # ISS keypoint 가 이보다 적으면 'all' 로 대체
    },
    "features": {
        "fpfh_radius": 0.6,          # FPFH 계산 반경 (m). 논문은 2.0 m (80 m 실외 기준)
        "fpfh_max_nn": 1000,         # 반경 안 이웃 수 상한. 너무 작으면 반경을 키워도 실제 반경이 늘지 않음
    },
    "matching": {
        "mutual": True,              # 양방향 최근접이 서로 일치하는 쌍만 사용
        "ratio": 0.0,                # Lowe ratio test (0 = 끔)
        "min_correspondences": 20,   # mutual 결과가 이보다 적으면 mutual 없이 다시 매칭
    },
    "global": {
        "method": "auto",            # auto (바닥 단서가 있으면 4dof -> 실패 시 6dof) | 4dof | 6dof
        "samples_4dof": 200000,      # 4자유도 RANSAC 에서 뽑을 대응점 쌍 수
        "distance_factor": 1.5,      # RANSAC inlier 거리 = voxel x factor (품질 검증의 대응점 inlier 거리도 동일)
        "ransac_n": 3,
        "edge_length_check": 0.9,
        "max_iteration": 1000000,
        "confidence": 0.999,
        "trials": 5,                 # 후보 수 (6dof: RANSAC 반복 횟수, 4dof: 상위 가설 수)
        "score_without_floor": True,  # (6dof) RANSAC 가설 채점에서 바닥 점 제외
        "verify_with_icp": True,     # 후보마다 ICP 첫 단계 + 품질 평가로 최종 후보 선택
    },
    "refine": {
        "voxels": [0.05, 0.025, 0.01],
        "max_iters": [50, 30, 20],
        "methods": ["point2plane", "colored", "colored"],  # colored | point2plane
        "distance_factor": 2.0,      # ICP 대응 거리 = 각 단계 voxel x factor
        "lambda_geometric": 0.968,   # Colored ICP 의 기하 항 가중치
    },
    "quality": {
        "eval_voxel": 0.02,                # 품질 평가용 다운샘플 크기
        "eval_distance": 0.05,             # 이 거리 이내에 상대 점이 있으면 '일치'
        "footprint_cell": 0.10,            # 겹침 구역 판정 격자 (드론 점군을 위에서 본 칸, 1칸 팽창)
        "structure_min_height": 0.05,      # 바닥면에서 이 높이보다 위 = 구조물
        "common_radius": 0.30,             # AMR 구조물 점에서 이 거리 안에 드론 구조물이 있으면 '공통 구조물'
        "yaw_lever_m": 1.0,                # yaw 구속도 계산에 쓰는 기준 팔 길이
        "freespace_cell": 0.05,            # 드론 height map 격자 (빈 공간 침범 검사)
        "freespace_tolerance": 0.10,       # 드론이 본 최고 높이보다 이만큼 넘게 위에 있으면 '침범'
        "min_overlap_points": 500,         # 겹침 구역 AMR 점 수 하한 (미만: 검증 불가)
        "min_overlap_fitness": 0.30,       # 겹침 구역 AMR 점의 일치율 하한 (미만: 실패)
        "min_structure_points": 200,       # 공통 구조물 점 수 하한 (미만: 검증 불가)
        "min_structure_agreement": 0.50,   # 공통 구조물 일치율 하한 (미만: 실패)
        "min_constraint_points": 100,      # 일치한 구조물이 가장 약한 방향(x/y/yaw)을 고정하는 유효 점 수 하한 (미만: 검증 불가)
        "min_directional_agreement": 0.50,  # 방향별 구조물 일치율 최솟값 하한 (미만: 실패)
        "max_freespace_violation": 0.10,   # 빈 공간 침범률 상한 (초과: 실패)
        "min_inlier_correspondences": 20,  # 결과 T 를 지지하는 FPFH 대응점 수 하한 (미만: 실패)
        "corr_cell": 0.25,                 # 대응점 분포를 셀 격자 크기
        "min_corr_cells": 4,               # 지지 대응점이 퍼진 칸 수 하한 (미만: 검증 불가)
        "min_corr_spread_m": 0.10,         # 지지 대응점 분포의 짧은 축 표준편차 하한 (미만: 검증 불가)
    },
    "output": {
        "save_clouds": True,         # 성공 시 source_aligned.ply, merged_rgb.ply, merged_label.ply 발행
        "merge_voxel": 0.0,          # 최종 병합 점군 다운샘플 크기 (0 = 입력 해상도 그대로)
    },
}

DRONE_COLOR = np.array([0.90, 0.15, 0.15])  # 확인용 라벨 색: 드론 = 빨강
AMR_COLOR = np.array([0.15, 0.80, 0.25])    #                  AMR  = 초록


class InputError(Exception):
    """입력 파일 / 설정 문제 (종료 코드 1)."""


# ----------------------------------------------------------------------------- 공통 유틸
def log(msg: str = "") -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(f"  [경고] {msg}", flush=True)


@contextmanager
def timed(timings: dict, name: str):
    t0 = time.perf_counter()
    yield
    timings[name] = timings.get(name, 0.0) + (time.perf_counter() - t0)


def _deep_update(base: dict, new: dict) -> None:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


def load_config(path: Path | None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is None:
        return cfg
    if yaml is None:
        raise InputError("config 파일을 읽으려면 pyyaml 이 필요합니다: pip install pyyaml")
    if not Path(path).exists():
        raise InputError(f"config 파일이 없습니다: {path}")
    with open(path, encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    _deep_update(cfg, user)
    if cfg["global"]["method"] not in ("auto", "4dof", "6dof"):
        raise InputError(f"global.method 는 auto / 4dof / 6dof 중 하나여야 합니다: {cfg['global']['method']}")
    return cfg


def load_matrix(path: Path) -> np.ndarray:
    try:
        T = np.loadtxt(path, dtype=float)
    except OSError as e:
        raise InputError(f"행렬 파일을 읽지 못했습니다: {path} ({e})")
    if T.shape != (4, 4):
        raise InputError(f"4x4 행렬이 아닙니다: {path} (shape={T.shape})")
    return T


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"JSON 으로 저장할 수 없는 값: {type(o)}")


def _partial(path: Path) -> Path:
    """발행 전 임시 파일 이름 (확장자 유지: merged_rgb.ply -> merged_rgb.partial.ply)."""
    return path.with_name(path.stem + ".partial" + path.suffix)


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = _partial(path)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_jsonable)
    os.replace(tmp, path)


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return f"{float(v):.3f}"


def tilt_deg(T: np.ndarray) -> float:
    """회전 후 z축이 원래 z축과 이루는 각 (= roll/pitch 성분의 크기)."""
    return math.degrees(math.acos(float(np.clip(T[2, 2], -1.0, 1.0))))


def rpy_deg(T: np.ndarray) -> tuple:
    """ZYX 오일러 (roll, pitch, yaw) [deg]."""
    R = T[:3, :3]
    yaw = math.atan2(R[1, 0], R[0, 0])
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = math.atan2(R[2, 1], R[2, 2])
    return tuple(math.degrees(a) for a in (roll, pitch, yaw))


def pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> tuple:
    """논문 식 (2), (3): e_t = ||dt||, e_r = arccos((tr(dR) - 1) / 2).
    (논문 본문의 trace(dR - I)/2 는 표기 오류로 보이며, 표준식 (tr(dR) - 1)/2 를 사용)"""
    dT = np.linalg.inv(T_gt) @ T_est
    e_t = float(np.linalg.norm(dT[:3, 3]))
    c = (np.trace(dT[:3, :3]) - 1.0) / 2.0
    e_r = math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))
    return e_t, e_r


def angle_deg(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def level_rotation(up) -> np.ndarray:
    """up 벡터(바닥 법선)를 +z 로 보내는 최소 회전 (3x3)."""
    n = np.asarray(up, float)
    n = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s, c = float(np.linalg.norm(v)), float(n @ z)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / s ** 2)


def to4(R: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    return T


# ----------------------------------------------------------------------------- 전처리
def load_cloud(path: Path) -> o3d.geometry.PointCloud:
    if not Path(path).exists():
        raise InputError(f"점군 파일이 없습니다: {path}")
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise InputError(f"점군을 읽지 못했거나 비어 있습니다: {path}")
    return pcd


def crop(pcd: o3d.geometry.PointCloud, bbox) -> o3d.geometry.PointCloud:
    if not bbox:
        return pcd
    lo, hi = np.asarray(bbox[:3], float), np.asarray(bbox[3:], float)
    return pcd.crop(o3d.geometry.AxisAlignedBoundingBox(lo, hi))


def clean_cloud(pcd: o3d.geometry.PointCloud, pre: dict, bbox) -> o3d.geometry.PointCloud:
    """bbox 자르기 -> 정리용 다운샘플 -> 이상치 제거. (추정/평가에 쓰는 점군)"""
    out = crop(pcd, bbox)
    if pre["clean_voxel"] > 0:
        out = out.voxel_down_sample(pre["clean_voxel"])
    if pre["outlier_nb"] > 0 and len(out.points) > pre["outlier_nb"]:
        out, _ = out.remove_statistical_outlier(int(pre["outlier_nb"]), float(pre["outlier_std"]))
    return out


def orient_normals_without_prior(pcd: o3d.geometry.PointCloud) -> None:
    """입력에 normal 이 없을 때: 표면을 따라 방향을 일관되게 맞춘 뒤, 수평면 대부분이 위(+z)를 보도록 전체 부호를 결정."""
    try:
        pcd.orient_normals_consistent_tangent_plane(15)
    except RuntimeError:
        pcd.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 1.0]))
        return
    n = np.asarray(pcd.normals)
    horiz = np.abs(n[:, 2]) > 0.9
    if horiz.any() and n[horiz, 2].mean() < 0:
        pcd.normals = o3d.utility.Vector3dVector(-n)


def make_coarse(fine: o3d.geometry.PointCloud, pre: dict, had_normals: bool) -> o3d.geometry.PointCloud:
    """FPFH/RANSAC 용 다운샘플 + normal.
    FPFH 는 normal 부호에 영향을 받으므로, RTAB-Map 이 내보낸 normal(카메라 쪽을 향함)이 있으면 그 방향을 유지한다."""
    voxel = pre["voxel"]
    down = fine.voxel_down_sample(voxel)
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * pre["normal_radius_factor"], max_nn=30))
    if not had_normals and len(down.points) >= 20:
        orient_normals_without_prior(down)
    return down


def find_floor(pcd: o3d.geometry.PointCloud, dist: float, max_planes: int = 3):
    """큰 평면을 최대 max_planes 개 찾아, 수평에 가까운(<45도) 것 중 가장 큰 것을 바닥으로 본다.
    반환 plane = [a, b, c, d] (|abc| = 1, 법선은 위쪽(c > 0)을 향함)."""
    n_total = len(pcd.points)
    rest = pcd
    best = None
    for _ in range(max_planes):
        if len(rest.points) < 100:
            break
        model, inliers = rest.segment_plane(distance_threshold=dist, ransac_n=3, num_iterations=1000)
        plane = np.asarray(model, float)
        plane /= np.linalg.norm(plane[:3])
        if plane[2] < 0:
            plane = -plane
        tilt = math.degrees(math.acos(min(1.0, abs(plane[2]))))
        ratio = len(inliers) / n_total
        if tilt < 45.0 and (best is None or ratio > best["ratio"]):
            best = {"tilt_deg": tilt, "ratio": ratio, "plane": plane.tolist()}
        rest = rest.select_by_index(inliers, invert=True)
    return best


def floor_normal(floor):
    return None if floor is None else np.asarray(floor["plane"][:3], float)


def floor_angle(T: np.ndarray, n_s, n_t):
    """T 로 옮긴 AMR 바닥 법선과 드론 바닥 법선 사이 각 [deg]."""
    if n_s is None or n_t is None:
        return None
    return angle_deg(T[:3, :3] @ n_s, n_t)


def above_floor(pcd: o3d.geometry.PointCloud, floor, margin: float) -> np.ndarray:
    """바닥면에서 margin 보다 위에 있는 점(= 구조물) 마스크. 바닥을 못 찾았으면 전부 True."""
    pts = np.asarray(pcd.points)
    if floor is None:
        return np.ones(len(pts), dtype=bool)
    plane = np.asarray(floor["plane"])
    return pts @ plane[:3] + plane[3] > margin


def check_same_frame(crop_fine: o3d.geometry.PointCloud, full: o3d.geometry.PointCloud, pre: dict) -> dict:
    """--target 점들이 --target-full 안에 그대로 있는지 (같은 좌표계인지) 표본으로 확인."""
    full_ds = full.voxel_down_sample(pre["clean_voxel"]) if pre["clean_voxel"] > 0 else full
    pts = np.asarray(crop_fine.points)
    idx = np.random.default_rng(0).choice(len(pts), size=min(2000, len(pts)), replace=False)
    d, _ = cKDTree(np.asarray(full_ds.points)).query(pts[idx], k=1)
    return {"samples": int(len(idx)), "within_5cm_ratio": float(np.mean(d < 0.05)), "median_m": float(np.median(d))}


# ----------------------------------------------------------------------------- 품질 검증
class QualityContext:
    """정합 결과 T 의 품질을 '겹침 구역' 기준으로 평가한다.

    - 겹침 구역: 드론 점군을 위에서 본 격자 칸(1칸 팽창) 안에 들어오는 AMR 점만 평가한다.
      드론 맵이 AMR 맵보다 넓거나, AMR 이 드론 맵 밖까지 봤어도 올바른 정합이 불이익을 받지 않는다.
    - 바닥은 x, y, yaw 가 틀려도 겹쳐 보이므로, 판정의 근거는 '공통 구조물'(바닥 위 점)과 FPFH 대응점이다.
    - 근거가 부족하면(구조물 없음, 벽 하나뿐, 대응점이 한곳에 몰림) 성공이 아니라 '검증 불가'로 판정한다.
    """

    def __init__(self, src_fine, tgt_fine, floors: dict, q: dict, grav: dict, floor_cue: bool):
        self.q, self.grav, self.floor_cue = q, grav, floor_cue
        v = float(q["eval_voxel"])
        src = src_fine.voxel_down_sample(v)
        src.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.5 * v, max_nn=30))
        tgt = tgt_fine.voxel_down_sample(v)
        self.src_pts = np.asarray(src.points).copy()
        self.src_nrm = np.asarray(src.normals).copy()
        tgt_pts = np.asarray(tgt.points).copy()
        self.tgt_tree = cKDTree(tgt_pts)
        self.n_s, self.n_t = floor_normal(floors["source"]), floor_normal(floors["target"])
        self.L_t = level_rotation(self.n_t) if self.n_t is not None else np.eye(3)
        h = float(q["structure_min_height"])
        self.src_struct = above_floor(src, floors["source"], h)
        tmask = above_floor(tgt, floors["target"], h)
        self.n_tgt_struct = int(tmask.sum())
        self.tgt_struct_tree = cKDTree(tgt_pts[tmask]) if self.n_tgt_struct > 0 else None
        self.cell = float(q["footprint_cell"])
        tgt_lev = tgt_pts @ self.L_t.T
        ij = np.unique(np.floor(tgt_lev[:, :2] / self.cell).astype(np.int64), axis=0)
        self.nb = np.array([[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)], dtype=np.int64)
        self.occ = np.unique(self._key((ij[:, None, :] + self.nb[None]).reshape(-1, 2)))
        # 드론 height map: 위에서 내려다본 칸별 최고 높이 (수평 보정 좌표)
        self.hcell = float(q["freespace_cell"])
        hkey = self._key(np.floor(tgt_lev[:, :2] / self.hcell).astype(np.int64))
        order = np.argsort(hkey)
        self.h_keys, start = np.unique(hkey[order], return_index=True)
        self.h_max = np.maximum.reduceat(tgt_lev[order, 2], start)

    def drone_top(self, xy: np.ndarray) -> np.ndarray:
        """각 위치 주변 3x3 칸에서 드론이 본 최고 높이. 드론 관측이 없는 곳은 -inf."""
        ij = np.floor(xy / self.hcell).astype(np.int64)
        h = np.full(len(xy), -np.inf)
        for off in self.nb:
            k = self._key(ij + off)
            idx = np.clip(np.searchsorted(self.h_keys, k), 0, len(self.h_keys) - 1)
            hit = self.h_keys[idx] == k
            h = np.where(hit, np.maximum(h, self.h_max[idx]), h)
        return h

    @staticmethod
    def _key(ij: np.ndarray) -> np.ndarray:
        return (ij[:, 0] + (1 << 30)) * (1 << 31) + (ij[:, 1] + (1 << 30))

    def evaluate(self, T: np.ndarray, corr=None) -> dict:
        q, checks, m = self.q, [], {}

        def add(name, label, value, thr, cmp, result, msg):
            checks.append({"name": name, "label": label, "value": value, "threshold": thr, "cmp": cmp,
                           "result": result, "message": msg if result in ("fail", "unverified") else None})

        R, t = T[:3, :3], T[:3, 3]
        P = self.src_pts @ R.T + t
        Pl, Nl = P @ self.L_t.T, (self.src_nrm @ R.T) @ self.L_t.T
        in_fp = np.isin(self._key(np.floor(Pl[:, :2] / self.cell).astype(np.int64)), self.occ)
        n_ov = int(in_fp.sum())
        m["overlap_points"] = n_ov
        m["overlap_ratio"] = n_ov / max(1, len(P))
        ev_d = float(q["eval_distance"])
        for key in ("overlap_fitness", "structure_points_in_overlap", "common_structure_points", "structure_agreement",
                    "constraint_points", "directional_agreement", "support", "freespace_violation"):
            m[key] = None

        # (1) 겹침 구역 크기
        ok_ov = n_ov >= q["min_overlap_points"]
        add("overlap_points", "겹침 구역 AMR 점 수", n_ov, q["min_overlap_points"], ">=",
            "pass" if ok_ov else "unverified",
            f"드론 점군이 덮는 구역 안의 AMR 점이 {n_ov}개뿐이라 정렬을 판단할 근거가 부족함")
        if ok_ov:
            # (2) 겹침 구역 일치율 (바닥 포함)
            d, _ = self.tgt_tree.query(P[in_fp], k=1, distance_upper_bound=ev_d)
            fit = float(np.isfinite(d).mean())
            m["overlap_fitness"] = fit
            add("overlap_fitness", "겹침 구역 일치율", fit, q["min_overlap_fitness"], ">=",
                "pass" if fit >= q["min_overlap_fitness"] else "fail",
                f"겹침 구역 AMR 점 중 {ev_d} m 안에 드론 점이 있는 비율이 {fit:.3f} 로 낮음")

            # (3) 공통 구조물: 바닥 위 AMR 점 중, 근처(common_radius)에 드론 구조물이 있는 점
            cand = in_fp & self.src_struct
            m["structure_points_in_overlap"] = int(cand.sum())
            if self.tgt_struct_tree is not None and cand.any():
                ds, _ = self.tgt_struct_tree.query(P[cand], k=1, distance_upper_bound=float(q["common_radius"]))
                common = np.isfinite(ds)
                matched = ds < ev_d
            else:
                common = np.zeros(int(cand.sum()), dtype=bool)
                matched = common
            n_common = int(common.sum())
            m["common_structure_points"] = n_common
            ok_c = n_common >= q["min_structure_points"]
            add("common_structure_points", "공통 구조물 점 수", n_common, q["min_structure_points"], ">=",
                "pass" if ok_c else "unverified",
                f"두 맵이 함께 본 구조물(바닥 위) 점이 {n_common}개뿐이라 x, y, yaw 를 확인할 근거가 부족함 (바닥만 겹치는 경우 등)")
            if ok_c:
                mc = matched[common]
                agree = float(mc.mean())
                m["structure_agreement"] = agree
                add("structure_agreement", "공통 구조물 일치율", agree, q["min_structure_agreement"], ">=",
                    "pass" if agree >= q["min_structure_agreement"] else "fail",
                    f"공통 구조물 중 {ev_d} m 안에서 일치하는 비율이 {agree:.3f} 로 낮음")

                # (4) 방향별 구속도: 일치한 구조물이 x, y, yaw 를 각각 고정하는가
                Pc, Nc = Pl[cand][common], Nl[cand][common]
                r = Pc[:, :2] - Pc[:, :2].mean(0)
                nh = Nc[:, :2]
                J = np.column_stack([(r[:, 0] * nh[:, 1] - r[:, 1] * nh[:, 0]) / float(q["yaw_lever_m"]), nh[:, 0], nh[:, 1]])
                S_all, S_m = J.T @ J, J[mc].T @ J[mc]
                w, V = np.linalg.eigh(S_m)
                weak = float(max(w[0], 0.0))
                m["constraint_points"] = weak
                m["weakest_direction_yaw_x_y"] = V[:, 0].tolist()
                add("constraint_points", "가장 약한 방향(x/y/yaw)의 구속 점 수", weak, q["min_constraint_points"], ">=",
                    "pass" if weak >= q["min_constraint_points"] else "unverified",
                    f"일치한 구조물이 x, y, yaw 중 한 방향을 거의 고정하지 못함 (유효 점 {weak:.0f}개). 벽 하나나 바닥처럼 미끄러질 수 있는 형상")

                # (5) 방향별 일치율: 각 방향을 고정하는 구조물 중 일치한 비율의 최솟값
                if float(np.linalg.eigvalsh(S_all)[0]) >= q["min_constraint_points"]:
                    dirag = float(max(generalized_eigh(S_m, S_all, eigvals_only=True)[0], 0.0))
                    m["directional_agreement"] = dirag
                    add("directional_agreement", "방향별 구조물 일치율(최솟값)", dirag, q["min_directional_agreement"], ">=",
                        "pass" if dirag >= q["min_directional_agreement"] else "fail",
                        f"어느 한 방향을 고정하는 구조물의 일치율이 {dirag:.3f} 로 낮음 (그 방향으로 밀린 정합 의심)")
                else:
                    add("directional_agreement", "방향별 구조물 일치율(최솟값)", None, q["min_directional_agreement"], ">=",
                        "n/a", None)
                vals = [v for v in (m["structure_agreement"], m["directional_agreement"]) if v is not None]
                m["support"] = min(vals) if vals else None

            # (6) 빈 공간 침범: 드론은 위에서 내려다보므로, 드론이 본 최고 높이보다 위에 AMR 구조물이 놓이면 모순.
            #     공통 구조물이 아니라 겹침 구역의 구조물 전체로 본다 (빈 바닥 위로 밀려난 상자 면도 잡기 위해).
            top = self.drone_top(Pl[cand][:, :2])
            seen = np.isfinite(top)
            n_seen = int(seen.sum())
            if n_seen >= q["min_structure_points"]:
                viol = float(np.mean(Pl[cand][seen, 2] > top[seen] + float(q["freespace_tolerance"])))
                m["freespace_violation"] = viol
                add("freespace_violation", "빈 공간 침범률", viol, q["max_freespace_violation"], "<=",
                    "pass" if viol <= q["max_freespace_violation"] else "fail",
                    f"AMR 구조물 점의 {viol * 100:.0f}% 가 드론이 위에서 본 높이보다 {q['freespace_tolerance']} m 넘게 위에 있음 "
                    "(드론이 바닥만 본 자리에 구조물이 놓인 정합)")
            else:
                add("freespace_violation", "빈 공간 침범률", None, q["max_freespace_violation"], "<=", "n/a", None)

        # (7) 바닥 법선 일관성 (중력 단서가 있을 때)
        fa = floor_angle(T, self.n_s, self.n_t)
        m["floor_normal_angle_deg"] = fa
        if self.floor_cue and fa is not None:
            thr = float(self.grav["max_result_tilt_deg"])
            add("floor_normal_angle_deg", "두 맵 바닥 법선 각도(도)", fa, thr, "<=", "pass" if fa <= thr else "fail",
                f"결과 T 로 옮긴 AMR 바닥이 드론 바닥과 {fa:.1f}도 어긋남")
        else:
            add("floor_normal_angle_deg", "두 맵 바닥 법선 각도(도)", fa, self.grav["max_result_tilt_deg"], "<=", "n/a", None)

        # (8) FPFH 대응점 근거 (--init 실행에는 없음)
        if corr is None:
            for name, label, key in (("inlier_correspondences", "지지 대응점 수", "min_inlier_correspondences"),
                                     ("correspondence_cells", "지지 대응점 분포 칸 수", "min_corr_cells"),
                                     ("correspondence_spread_m", "지지 대응점 짧은 축 분포(m)", "min_corr_spread_m")):
                add(name, label, None, q[key], ">=", "n/a", None)
        else:
            ps, pt, thr_c = corr
            d = np.linalg.norm(ps @ R.T + t - pt, axis=1) if len(ps) else np.zeros(0)
            inl = d < thr_c
            n_inl = int(inl.sum())
            m["inlier_correspondences"] = n_inl
            add("inlier_correspondences", "지지 대응점 수", n_inl, q["min_inlier_correspondences"], ">=",
                "pass" if n_inl >= q["min_inlier_correspondences"] else "fail",
                f"결과 T 에서 {thr_c:.3f} m 안으로 맞는 FPFH 대응점이 {n_inl}개뿐임")
            if n_inl >= 3:
                xy = ((ps[inl] @ R.T + t) @ self.L_t.T)[:, :2]
                cells = int(len(np.unique(np.floor(xy / float(q["corr_cell"])).astype(np.int64), axis=0)))
                minor = float(math.sqrt(max(float(np.linalg.eigvalsh(np.cov(xy.T))[0]), 0.0)))
                m["correspondence_cells"], m["correspondence_spread_m"] = cells, minor
                add("correspondence_cells", "지지 대응점 분포 칸 수", cells, q["min_corr_cells"], ">=",
                    "pass" if cells >= q["min_corr_cells"] else "unverified",
                    f"지지 대응점이 {q['corr_cell']} m 칸 {cells}개에만 몰려 있음")
                add("correspondence_spread_m", "지지 대응점 짧은 축 분포(m)", minor, q["min_corr_spread_m"], ">=",
                    "pass" if minor >= q["min_corr_spread_m"] else "unverified",
                    f"지지 대응점이 거의 일직선으로 분포함 (짧은 축 표준편차 {minor:.3f} m)")
            else:
                add("correspondence_cells", "지지 대응점 분포 칸 수", None, q["min_corr_cells"], ">=", "n/a", None)
                add("correspondence_spread_m", "지지 대응점 짧은 축 분포(m)", None, q["min_corr_spread_m"], ">=", "n/a", None)

        results = [c["result"] for c in checks]
        status = "failed" if "fail" in results else ("unverified" if "unverified" in results else "ok")
        reasons = [c["message"] for c in checks if c["result"] in ("fail", "unverified")]
        return {"status": status, "reasons": reasons, "checks": checks, "metrics": m}


def log_quality(qv: dict) -> None:
    mark = {"pass": "통과", "fail": "실패", "unverified": "근거부족", "n/a": "해당없음"}
    for c in qv["checks"]:
        log(f"    [{mark[c['result']]}] {c['label']}: {_fmt(c['value'])} (기준 {c['cmp']} {c['threshold']})")
    log(f"  -> 품질 판정: {STATUS_KO[qv['status']]} ({qv['status']})")


# ----------------------------------------------------------------------------- 전역 정합 (논문: Gawel et al. 2017)
def select_keypoints(pcd: o3d.geometry.PointCloud, kp_cfg: dict) -> tuple:
    n = len(pcd.points)
    if kp_cfg["method"] == "all":
        return np.arange(n), "all"
    kp = o3d.geometry.keypoint.compute_iss_keypoints(
        pcd,
        salient_radius=float(kp_cfg["salient_radius"]),
        non_max_radius=float(kp_cfg["non_max_radius"]),
        gamma_21=float(kp_cfg["gamma_21"]),
        gamma_32=float(kp_cfg["gamma_32"]),
        min_neighbors=int(kp_cfg["min_neighbors"]),
    )
    kp_pts = np.asarray(kp.points)
    if len(kp_pts) < kp_cfg["min_count"]:
        warn(f"ISS keypoint 가 {len(kp_pts)}개뿐이라 다운샘플된 모든 점({n}개)을 사용합니다.")
        return np.arange(n), "all (ISS 부족)"
    _, idx = cKDTree(np.asarray(pcd.points)).query(kp_pts)
    return np.unique(idx), "iss"


def compute_fpfh(pcd: o3d.geometry.PointCloud, f_cfg: dict) -> np.ndarray:
    """FPFH 는 keypoint 주변 이웃이 모두 필요하므로 다운샘플된 전체 점군에서 계산한 뒤 keypoint 행만 골라 쓴다."""
    feat = REG.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=float(f_cfg["fpfh_radius"]), max_nn=int(f_cfg["fpfh_max_nn"]))
    )
    return np.asarray(feat.data).T.copy()  # (N, 33)


def valid_descriptor_rows(F: np.ndarray) -> np.ndarray:
    """반경 안에 이웃이 없어 0 벡터가 된 FPFH 는 어떤 점과도 '같아' 보이므로 매칭에서 뺀다."""
    if len(F) == 0:
        return np.zeros(0, dtype=bool)
    return np.isfinite(F).all(axis=1) & (np.abs(F).sum(axis=1) > 1e-9)


def match_features(fs: np.ndarray, ft: np.ndarray, mutual: bool, ratio: float) -> np.ndarray:
    """descriptor 공간 최근접 탐색 (논문: FLANN nearest neighbor). 반환: (M, 2) [source 행, target 행]."""
    if len(fs) == 0 or len(ft) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    tree_t = cKDTree(ft)
    if ratio > 0 and len(ft) >= 2:
        d, j = tree_t.query(fs, k=2)
        keep = d[:, 0] < ratio * d[:, 1]
        nn = j[:, 0]
    else:
        _, nn = tree_t.query(fs, k=1)
        keep = np.ones(len(fs), dtype=bool)
    src_rows = np.arange(len(fs))
    if mutual:
        _, back = cKDTree(fs).query(ft, k=1)
        keep &= back[nn] == src_rows
    return np.stack([src_rows[keep], nn[keep]], axis=1)


def compute_correspondences(src_c, tgt_c, cfg: dict, timings: dict) -> tuple:
    """keypoint -> FPFH -> 매칭. 반환: (corres (M, 2) 다운샘플 점군 인덱스, 정보 dict)."""
    with timed(timings, "keypoints"):
        kp_s, how_s = select_keypoints(src_c, cfg["keypoints"])
        kp_t, how_t = select_keypoints(tgt_c, cfg["keypoints"])
    with timed(timings, "description"):
        fs = compute_fpfh(src_c, cfg["features"])[kp_s]
        ft = compute_fpfh(tgt_c, cfg["features"])[kp_t]
    vs, vt = valid_descriptor_rows(fs), valid_descriptor_rows(ft)
    info = {"keypoints": {"source": int(len(kp_s)), "target": int(len(kp_t)), "method": [how_s, how_t]},
            "valid_descriptors": {"source": int(vs.sum()), "target": int(vt.sum())}}
    log(f"  keypoint: source {len(kp_s):,} ({how_s}) / target {len(kp_t):,} ({how_t}), "
        f"유효 FPFH: source {int(vs.sum()):,} / target {int(vt.sum()):,}")
    kp_s, fs, kp_t, ft = kp_s[vs], fs[vs], kp_t[vt], ft[vt]

    m_cfg = cfg["matching"]
    with timed(timings, "matching"):
        pairs = match_features(fs, ft, m_cfg["mutual"], m_cfg["ratio"])
        info["mutual_fallback"] = False
        if m_cfg["mutual"] and len(pairs) < m_cfg["min_correspondences"] and len(fs) and len(ft):
            warn(f"양방향 일치 대응이 {len(pairs)}개뿐이라 단방향 매칭으로 다시 합니다.")
            pairs = match_features(fs, ft, False, m_cfg["ratio"])
            info["mutual_fallback"] = True
    corres = np.stack([kp_s[pairs[:, 0]], kp_t[pairs[:, 1]]], axis=1) if len(pairs) else np.zeros((0, 2), np.int64)
    info["count"] = int(len(corres))
    log(f"  대응점: {len(corres):,}쌍")
    return corres, info


def select_mask(pcd, mask: np.ndarray):
    """mask 된 점만 남긴 점군과, 원래 인덱스 -> 새 인덱스 변환표(-1 = 제거됨)."""
    keep = np.nonzero(mask)[0]
    remap = -np.ones(len(mask), dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    return pcd.select_by_index(keep), remap


def ransac(src, tgt, corres: np.ndarray, g_cfg: dict, voxel: float) -> list:
    """대응점 기반 6자유도 RANSAC(Open3D)을 trials 번 수행해 후보 변환들을 돌려준다.
    src/tgt 는 가설 채점(fitness)에 쓰이는 점군 -> 바닥을 뺀 구조물 점군을 넘기면 바닥에 휘둘리지 않는다."""
    dist = voxel * g_cfg["distance_factor"]
    cv = o3d.utility.Vector2iVector(corres.astype(np.int32))
    checkers = [
        REG.CorrespondenceCheckerBasedOnEdgeLength(float(g_cfg["edge_length_check"])),
        REG.CorrespondenceCheckerBasedOnDistance(dist),
    ]
    criteria = REG.RANSACConvergenceCriteria(int(g_cfg["max_iteration"]), float(g_cfg["confidence"]))
    cands = []
    for trial in range(int(g_cfg["trials"])):
        try:
            o3d.utility.random.seed(trial)
        except AttributeError:  # 구버전 Open3D
            pass
        r = REG.registration_ransac_based_on_correspondence(
            source=src,
            target=tgt,
            corres=cv,
            max_correspondence_distance=dist,
            estimation_method=REG.TransformationEstimationPointToPoint(False),
            ransac_n=int(g_cfg["ransac_n"]),
            checkers=checkers,
            criteria=criteria,
        )
        if len(r.correspondence_set) < 3:  # 가설을 하나도 못 세운 경우 (단위행렬이 돌아옴)
            continue
        T = np.asarray(r.transformation).copy()
        cands.append({"T": T, "fitness": r.fitness, "rmse": r.inlier_rmse, "inliers": len(r.correspondence_set)})
    return cands


def _yaw_T(yaw: float, t) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = t
    return T


def _fit_4dof(ps: np.ndarray, pt: np.ndarray) -> np.ndarray:
    """대응점 집합에 대한 최소제곱 (x, y, z, yaw) 변환."""
    cs, ct = ps.mean(0), pt.mean(0)
    a, b = ps[:, :2] - cs[:2], pt[:, :2] - ct[:2]
    yaw = math.atan2(float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), float(np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])))
    T = _yaw_T(yaw, [0, 0, 0])
    T[:3, 3] = ct - T[:3, :3] @ cs
    return T


def ransac_4dof(ps: np.ndarray, pt: np.ndarray, thr: float, n_samples: int, n_cands: int, seed: int = 0) -> list:
    """중력 정렬된 두 맵용 RANSAC: 회전은 yaw 만 있으므로 대응점 2개로 가설 하나를 만든다.
    (6자유도 RANSAC 은 3개가 모두 맞아야 해서, 대응점 정답률이 5% 수준이면 성공 확률이 크게 떨어진다)
    가설 점수 = 대응점 중 thr 이내로 맞는 개수 (점군 fitness 가 아니라서 바닥에 휘둘리지 않음).
    두 맵 사이에 roll/pitch 가 남아 있으면 높이 차 검사에서 대부분 걸러져 후보가 0개가 될 수 있다
    -> 호출 전에 바닥 법선으로 수평 보정하고, auto 모드에서는 실패 시 6자유도로 재시도한다."""
    M = len(ps)
    if M < 2:
        return []
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, M, n_samples), rng.integers(0, M, n_samples)
    ds, dt = ps[j] - ps[i], pt[j] - pt[i]
    hs, ht = np.hypot(ds[:, 0], ds[:, 1]), np.hypot(dt[:, 0], dt[:, 1])
    ok = (i != j) & (hs > 5 * thr) & (np.abs(hs - ht) < thr) & (np.abs(ds[:, 2] - dt[:, 2]) < thr)
    i, j, ds, dt = i[ok], j[ok], ds[ok], dt[ok]
    if len(i) == 0:
        return []
    yaw = np.arctan2(dt[:, 1], dt[:, 0]) - np.arctan2(ds[:, 1], ds[:, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    ms, mt = (ps[i] + ps[j]) / 2, (pt[i] + pt[j]) / 2
    tx = mt[:, 0] - (c * ms[:, 0] - s * ms[:, 1])
    ty = mt[:, 1] - (s * ms[:, 0] + c * ms[:, 1])
    tz = mt[:, 2] - ms[:, 2]

    counts = np.zeros(len(yaw), dtype=np.int64)
    chunk = max(1, int(2e6 // M))
    thr2 = thr * thr
    for a in range(0, len(yaw), chunk):
        b = min(len(yaw), a + chunk)
        X = c[a:b, None] * ps[None, :, 0] - s[a:b, None] * ps[None, :, 1] + tx[a:b, None] - pt[None, :, 0]
        Y = s[a:b, None] * ps[None, :, 0] + c[a:b, None] * ps[None, :, 1] + ty[a:b, None] - pt[None, :, 1]
        Z = ps[None, :, 2] + tz[a:b, None] - pt[None, :, 2]
        counts[a:b] = ((X * X + Y * Y + Z * Z) < thr2).sum(1)

    cands = []
    for h in np.argsort(-counts):
        if len(cands) >= n_cands or counts[h] < 3:  # 가설을 만든 2개 외에 최소 1개는 더 지지해야 함
            break
        T = _yaw_T(float(yaw[h]), [tx[h], ty[h], tz[h]])
        for _ in range(3):  # inlier 로 다시 맞추기
            d = np.linalg.norm(ps @ T[:3, :3].T + T[:3, 3] - pt, axis=1)
            inl = d < thr
            if inl.sum() < 3:
                break
            T = _fit_4dof(ps[inl], pt[inl])
        d = np.linalg.norm(ps @ T[:3, :3].T + T[:3, 3] - pt, axis=1)
        inl = d < thr
        dup = any(np.linalg.norm(T[:3, 3] - c_["T"][:3, 3]) < 0.2 and pose_error(T, c_["T"])[1] < 5.0 for c_ in cands)
        if dup:
            continue
        cands.append({"T": T, "fitness": float(inl.mean()), "rmse": float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else 0.0,
                      "inliers": int(inl.sum())})
    return cands


def estimate_candidates(method: str, ctx) -> tuple:
    """method = 4dof | 6dof 로 후보 변환들을 만든다. 반환: (후보 목록, 정보 dict)."""
    g = ctx.cfg["global"]
    voxel = ctx.cfg["preprocess"]["voxel"]
    n_s, n_t = floor_normal(ctx.floors["source"]), floor_normal(ctx.floors["target"])
    info = {}
    if method == "4dof":
        ps, pt, thr = ctx.corr
        Ls = Lt = np.eye(3)
        leveled = bool(ctx.use_gravity and ctx.cfg["gravity"]["level_with_floor"] and n_s is not None and n_t is not None)
        if leveled:
            Ls, Lt = level_rotation(n_s), level_rotation(n_t)
        info["leveled_with_floor"] = leveled
        cands = []
        for c in ransac_4dof(ps @ Ls.T, pt @ Lt.T, thr, int(g["samples_4dof"]), int(g["trials"])):
            c["T"] = to4(Lt.T) @ c["T"] @ to4(Ls)  # 수평 보정 좌표 -> 원래 좌표
            cands.append(c)
    else:
        score_s, score_t, score_corres = ctx.src_c, ctx.tgt_c, ctx.corres
        info["scored_without_floor"] = False
        if g["score_without_floor"] and ctx.floors["source"] and ctx.floors["target"]:
            ms = above_floor(ctx.src_c, ctx.floors["source"], 1.5 * ctx.floor_dist)
            mt = above_floor(ctx.tgt_c, ctx.floors["target"], 1.5 * ctx.floor_dist)
            if ms.sum() >= 100 and mt.sum() >= 100:
                sub_s, remap_s = select_mask(ctx.src_c, ms)
                sub_t, remap_t = select_mask(ctx.tgt_c, mt)
                c2 = np.stack([remap_s[ctx.corres[:, 0]], remap_t[ctx.corres[:, 1]]], axis=1)
                c2 = c2[(c2 >= 0).all(axis=1)]
                if len(c2) >= 3:
                    score_s, score_t, score_corres = sub_s, sub_t, c2
                    info["scored_without_floor"] = True
        cands = ransac(score_s, score_t, score_corres, g, voxel) if len(score_corres) >= 3 else []
    for c in cands:
        c["floor_angle_deg"] = floor_angle(c["T"], n_s, n_t)
        c["tilt_deg"] = tilt_deg(c["T"])
    return cands, info


def verify_candidates(cands: list, ctx) -> None:
    """각 후보에 ICP 첫 단계를 돌린 뒤 품질 평가를 해 둔다 (후보 선택에 사용)."""
    r = ctx.cfg["refine"]
    first = {"voxels": r["voxels"][:1], "max_iters": r["max_iters"][:1],
             "methods": (r["methods"] if isinstance(r["methods"], str) else r["methods"][:1]),
             "distance_factor": r["distance_factor"], "lambda_geometric": r["lambda_geometric"]}
    for c in cands:
        st = refine(ctx.src_fine, ctx.tgt_fine, c["T"], first, quiet=True)[-1]
        qv = ctx.qctx.evaluate(st["T"], ctx.corr)
        c["icp1_fitness"] = st["fitness"]
        c["icp1_status"] = qv["status"]
        c["icp1_support"] = qv["metrics"]["support"]


def choose_candidate(cands: list, ctx) -> dict:
    max_tilt = float(ctx.cfg["gravity"]["max_result_tilt_deg"])

    def score(c):
        fa = c.get("floor_angle_deg")
        floor_ok = (not ctx.floor_cue) or fa is None or fa <= max_tilt
        sup = c.get("icp1_support")
        return (STATUS_RANK.get(c.get("icp1_status"), -1), floor_ok, sup if sup is not None else -1.0,
                c.get("icp1_fitness", 0.0), c["inliers"], -c["rmse"])

    return max(cands, key=score)


# ----------------------------------------------------------------------------- 정밀화 (Colored ICP)
def refine(src_fine, tgt_fine, T_init: np.ndarray, r_cfg: dict, quiet: bool = False) -> list:
    """단계별 ICP. 첫 단계는 기하(point2plane)로 구조물을 맞추고, 이후 단계에서 색(colored)으로 미세 조정한다.
    (큰 스케일에서 색을 쓰면 반복되는 바닥 타일 무늬에 한 칸 밀려 맞는 경우가 있음)"""
    methods = r_cfg["methods"]
    if isinstance(methods, str):
        methods = [methods] * len(r_cfg["voxels"])
    if not (len(r_cfg["voxels"]) == len(r_cfg["max_iters"]) == len(methods)):
        raise InputError("refine.voxels, refine.max_iters, refine.methods 의 길이가 같아야 합니다.")
    has_color = src_fine.has_colors() and tgt_fine.has_colors()
    if "colored" in methods and not has_color:
        if not quiet:
            warn("색 정보가 없는 점군이 있어 Colored ICP 대신 point-to-plane ICP 를 사용합니다.")
        methods = ["point2plane"] * len(methods)

    T = T_init.copy()
    stages = []
    for voxel, iters, method in zip(r_cfg["voxels"], r_cfg["max_iters"], methods):
        s = src_fine.voxel_down_sample(voxel)
        t = tgt_fine.voxel_down_sample(voxel)
        for p in (s, t):
            p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2.0, max_nn=30))
        dist = voxel * r_cfg["distance_factor"]
        crit = REG.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=int(iters))
        try:
            if method == "colored":
                est = REG.TransformationEstimationForColoredICP(lambda_geometric=float(r_cfg["lambda_geometric"]))
                r = REG.registration_colored_icp(s, t, dist, T, est, crit)
            else:
                r = REG.registration_icp(s, t, dist, T, REG.TransformationEstimationPointToPlane(), crit)
        except RuntimeError as e:
            if not quiet:
                warn(f"ICP (voxel {voxel} m) 실패: {e}. 이전 단계 결과를 유지합니다.")
            stages.append({"method": method, "voxel": voxel, "distance": dist, "fitness": 0.0, "rmse": None,
                           "failed": True, "T": T.copy()})
            continue
        T = np.asarray(r.transformation).copy()
        stages.append({"method": method, "voxel": voxel, "distance": dist, "fitness": r.fitness,
                       "rmse": r.inlier_rmse, "T": T.copy()})
    return stages


# ----------------------------------------------------------------------------- 한 번의 추정 시도
METHOD_LABEL = {"4dof": "4자유도 RANSAC (x, y, z, yaw)", "6dof": "6자유도 RANSAC (Open3D)", "init": "--init 초기값"}


def run_attempt(method: str, ctx) -> dict:
    """한 가지 방식(4dof / 6dof / init)으로 후보 생성 -> 후보 검증 -> 단계별 ICP -> 품질 평가."""
    att = {"method": method, "status": None, "reasons": []}
    log(f"\n[3] 변환 추정: {METHOD_LABEL[method]}")
    if method == "init":
        T_global = ctx.T_init
    else:
        with timed(ctx.timings, "estimation"):
            cands, info = estimate_candidates(method, ctx)
        att.update(info)
        att["n_candidates"] = len(cands)
        extra = ""
        if method == "4dof":
            extra = " (바닥 법선으로 수평 보정)" if info.get("leveled_with_floor") else " (수평 보정 없음)"
        elif info.get("scored_without_floor"):
            extra = " (가설 채점에서 바닥 제외)"
        log(f"  후보 {len(cands)}개{extra}")
        if not cands:
            att["status"] = "failed"
            att["reasons"] = [f"{METHOD_LABEL[method]} 이 후보 변환을 만들지 못함 (후보 0개)"]
            log(f"  -> {att['reasons'][0]}")
            return att
        if ctx.cfg["global"]["verify_with_icp"]:
            with timed(ctx.timings, "verification"):
                verify_candidates(cands, ctx)
        best = choose_candidate(cands, ctx)
        for i, c in enumerate(cands):
            fa = c.get("floor_angle_deg")
            extra = f", 바닥 각도 {fa:.1f}도" if fa is not None else ""
            if "icp1_status" in c:
                extra += f", ICP1 후 {c['icp1_status']} (근거 {_fmt(c.get('icp1_support'))})"
            log(f"  후보 #{i}: inlier {c['inliers']}, fitness {c['fitness']:.3f}, rmse {c['rmse']:.4f} m{extra}"
                + (" <- 선택" if c is best else ""))
        att["candidates"] = [{k: v for k, v in c.items()} for c in cands]
        T_global = best["T"]

    with timed(ctx.timings, "refinement"):
        stages = refine(ctx.src_fine, ctx.tgt_fine, T_global, ctx.cfg["refine"])
    for s in stages:
        rmse = f"{s['rmse']:.4f} m" if s.get("rmse") is not None else "-"
        log(f"  ICP {s['method']:<11} voxel {s['voxel']:.3f} m (대응거리 {s['distance']:.3f} m): "
            f"fitness {s['fitness']:.3f}, rmse {rmse}")
    T_final = stages[-1]["T"] if stages else T_global

    log("  품질 검증 (겹침 구역 기준)")
    with timed(ctx.timings, "quality"):
        qv = ctx.qctx.evaluate(T_final, ctx.corr)
    log_quality(qv)
    att.update({"T_global": T_global, "T_final": T_final, "stages": stages, "quality": qv,
                "status": qv["status"], "reasons": qv["reasons"]})
    if ctx.T_gt is not None:
        e_t, e_r = pose_error(T_final, ctx.T_gt)
        att["gt_error"] = {"e_t_m": e_t, "e_r_deg": e_r}
        if method != "init":
            g_t, g_r = pose_error(T_global, ctx.T_gt)
            att["gt_error"]["global_only"] = {"e_t_m": g_t, "e_r_deg": g_r}
        log(f"  정답 대비 오차: e_t {e_t:.4f} m, e_r {e_r:.3f}도")
    return att


def pick_final(attempts: list) -> dict:
    for a in attempts:
        if a["status"] == "ok":
            return a

    def score(a):
        sup = (a.get("quality") or {}).get("metrics", {}).get("support")
        return (STATUS_RANK.get(a["status"], -1), a.get("T_final") is not None, sup if sup is not None else -1.0)

    return max(attempts, key=score)


# ----------------------------------------------------------------------------- 출력
def clear_previous_outputs(out: Path) -> list:
    """같은 출력 폴더를 다시 쓸 때, 이전 실행의 결과를 이번 실행 결과로 오인하지 않도록 먼저 지운다."""
    removed = []
    for name in PUBLISHED_FILES + ("result.json",):
        p = out / name
        if p.exists():
            p.unlink()
            removed.append(name)
    for p in out.glob("*.partial.*"):
        p.unlink()
        removed.append(p.name)
    return removed


def _write_cloud(path: Path, pcd: o3d.geometry.PointCloud) -> None:
    if not o3d.io.write_point_cloud(str(path), pcd):
        raise IOError(f"점군 저장 실패: {path}")


def load_final_clouds(args, pre: dict, out_cfg: dict) -> tuple:
    """최종 병합용 점군: 드론은 전체 지도(--target-full, 없으면 crop 전 --target 원본), AMR 은 crop 전 --source 원본."""
    drone_path = args.target_full or args.target
    if args.target_full:
        role = "target_full (--target-full 로 받은 전체 드론 지도)"
    elif pre["crop_target_bbox"]:
        role = "target 원본 (crop_target_bbox 는 추정/평가에만 사용)"
    else:
        role = "target 입력 그대로 (--target-full 없음, crop 없음)"
    drone, amr = load_cloud(drone_path), load_cloud(args.source)
    v = float(out_cfg.get("merge_voxel") or 0.0)
    if v > 0:
        drone, amr = drone.voxel_down_sample(v), amr.voxel_down_sample(v)
    info = {"drone_cloud": str(drone_path), "drone_cloud_role": role, "drone_points": len(drone.points),
            "amr_cloud": str(args.source), "amr_points": len(amr.points), "merge_voxel": v}
    return drone, amr, info


def publish_outputs(out: Path, T: np.ndarray, drone, amr, out_cfg: dict) -> list:
    """성공한 실행만 호출. 임시 이름(*.partial.*)으로 모두 쓴 뒤 한꺼번에 최종 이름으로 바꾼다."""
    staged = []

    def stage(name, writer):
        final = out / name
        tmp = _partial(final)
        writer(tmp)
        staged.append((tmp, final))

    stage("T_target_source.txt", lambda p: np.savetxt(p, T, fmt="%.9f"))
    if out_cfg["save_clouds"]:
        amr_aligned = copy.deepcopy(amr).transform(T)
        stage("source_aligned.ply", lambda p: _write_cloud(p, amr_aligned))
        stage("merged_rgb.ply", lambda p: _write_cloud(p, drone + amr_aligned))
        lab_d = copy.deepcopy(drone)
        lab_d.paint_uniform_color(DRONE_COLOR)
        lab_a = copy.deepcopy(amr_aligned)
        lab_a.paint_uniform_color(AMR_COLOR)
        stage("merged_label.ply", lambda p: _write_cloud(p, lab_d + lab_a))
    for tmp, final in staged:
        os.replace(tmp, final)
    return [final for _, final in staged]


def show(src_fine, tgt_fine, T_before: np.ndarray, T_after: np.ndarray) -> None:
    """확인용 창. 화면이 없는 환경 등에서 실패해도 정합 결과에는 영향을 주지 않는다."""
    try:
        for title, T in (("정합 전 (빨강=드론, 초록=AMR)", T_before), ("정합 후 (빨강=드론, 초록=AMR)", T_after)):
            s = copy.deepcopy(src_fine).transform(T)
            s.paint_uniform_color(AMR_COLOR)
            t = copy.deepcopy(tgt_fine)
            t.paint_uniform_color(DRONE_COLOR)
            o3d.visualization.draw_geometries([t, s], window_name=title)
    except Exception as e:
        warn(f"--show 창을 열지 못했습니다: {e}")


def fmt_T(T: np.ndarray) -> str:
    return "\n".join("    " + " ".join(f"{v: .6f}" for v in row) for row in T)


# ----------------------------------------------------------------------------- 메인
def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    default_cfg = here / "config.yaml"
    ap = argparse.ArgumentParser(description="드론-AMR RTAB-Map 점군 정합 (FPFH + RANSAC + Colored ICP + 품질 검증)")
    ap.add_argument("--source", required=True, type=Path, help="움직일 점군 = AMR 맵 (.ply/.pcd)")
    ap.add_argument("--target", required=True, type=Path,
                    help="기준 점군 = 드론 맵 (.ply/.pcd). 변환 추정/평가에 사용 (겹치는 구역만 잘라낸 것 권장)")
    ap.add_argument("--target-full", type=Path, default=None,
                    help="최종 병합에 쓸 전체 드론 점군 (--target 과 같은 좌표계). 없으면 crop 전 --target 을 사용")
    ap.add_argument("--config", type=Path, default=default_cfg if default_cfg.exists() else None,
                    help="파라미터 파일 (기본: register.py 옆의 config.yaml)")
    ap.add_argument("--out", type=Path, default=None, help="결과 폴더 (기본: results/<날짜_시간>)")
    ap.add_argument("--init", type=Path, default=None,
                    help="초기 변환 4x4 txt. 주면 전역 정합(FPFH+RANSAC)을 건너뛰고 ICP 와 품질 검증만 수행")
    ap.add_argument("--gt", type=Path, default=None, help="정답 변환 4x4 txt. 주면 e_t, e_r 계산 (판정에는 쓰지 않음)")
    ap.add_argument("--show", action="store_true", help="정합 전/후를 Open3D 창으로 표시")
    return ap.parse_args()


def run(args, cfg: dict, out: Path, result: dict) -> int:
    pre, grav = cfg["preprocess"], cfg["gravity"]
    timings = result["timings_s"]
    try:
        o3d.utility.random.seed(0)
    except AttributeError:
        pass

    # 1) 읽기 + 전처리 ---------------------------------------------------------
    log("\n[1] 점군 읽기 / 전처리")
    src_raw, tgt_raw = load_cloud(args.source), load_cloud(args.target)
    for name, p in (("source", src_raw), ("target", tgt_raw)):
        log(f"  {name}: 점 {len(p.points):,}개, 색 {'있음' if p.has_colors() else '없음'}, "
            f"normal {'있음' if p.has_normals() else '없음'}")
    src_had_n, tgt_had_n = src_raw.has_normals(), tgt_raw.has_normals()
    with timed(timings, "preprocess"):
        src_fine = clean_cloud(src_raw, pre, pre["crop_source_bbox"])
        tgt_fine = clean_cloud(tgt_raw, pre, pre["crop_target_bbox"])
        if len(src_fine.points) < 100 or len(tgt_fine.points) < 100:
            raise InputError(f"전처리 후 점이 너무 적습니다 (source {len(src_fine.points)}, target {len(tgt_fine.points)}). "
                             "crop 범위나 voxel 크기를 확인하세요.")
        src_c = make_coarse(src_fine, pre, src_had_n)
        tgt_c = make_coarse(tgt_fine, pre, tgt_had_n)
    del src_raw, tgt_raw
    log(f"  정리 후 ({pre['clean_voxel']} m): source {len(src_fine.points):,} / target {len(tgt_fine.points):,}"
        + ("  (target 은 crop_target_bbox 적용)" if pre["crop_target_bbox"] else ""))
    log(f"  FPFH 용 ({pre['voxel']} m)  : source {len(src_c.points):,} / target {len(tgt_c.points):,}")

    if args.target_full is not None:
        chk = check_same_frame(tgt_fine, load_cloud(args.target_full), pre)
        result["target_full_check"] = chk
        log(f"  --target-full 좌표계 확인: --target 표본 {chk['samples']}개 중 {chk['within_5cm_ratio'] * 100:.0f}% 가 "
            f"5 cm 안에 있음 (중앙값 {chk['median_m'] * 100:.1f} cm)")
        if chk["within_5cm_ratio"] < 0.9:
            raise InputError("--target-full 이 --target 과 같은 좌표계의 드론 지도가 아닌 것 같습니다 "
                             f"(--target 점의 {chk['within_5cm_ratio'] * 100:.0f}% 만 5 cm 안에 대응). 같은 db 에서 내보낸 점군인지 확인하세요.")

    # 2) 바닥 평면 = 중력 방향 단서 ------------------------------------------------
    log("\n[2] 바닥 평면 검출 (중력 방향 단서)")
    floor_dist = max(pre["voxel"], 0.02)
    floors = {}
    for name, p in (("source", src_c), ("target", tgt_c)):
        f = find_floor(p, dist=floor_dist)
        floors[name] = f
        if f is None:
            log(f"  {name}: 수평에 가까운 큰 평면을 찾지 못함")
        else:
            log(f"  {name}: 바닥 기울기 {f['tilt_deg']:.1f}도 (바닥 점 비율 {f['ratio'] * 100:.0f}%)")
    use_gravity = bool(grav["check"])
    floor_cue = use_gravity and all(f is not None and f["tilt_deg"] <= grav["max_floor_tilt_deg"] for f in floors.values())
    if not use_gravity:
        log("  -> gravity.check = false: 바닥을 중력 단서로 쓰지 않음")
    elif floor_cue:
        log(f"  -> 두 맵 모두 바닥이 {grav['max_floor_tilt_deg']}도 이내: 중력 정렬 단서 있음")
    else:
        warn("두 맵 중 바닥 단서가 없는 맵이 있습니다. (RTAB-Map 에서 IMU 사용 여부 확인)")
    result["gravity"] = {"floors": floors, "floor_cue": floor_cue, "use_gravity": use_gravity}

    qctx = QualityContext(src_fine, tgt_fine, floors, cfg["quality"], grav, floor_cue)
    ctx = SimpleNamespace(cfg=cfg, src_fine=src_fine, tgt_fine=tgt_fine, src_c=src_c, tgt_c=tgt_c, floors=floors,
                          floor_cue=floor_cue, use_gravity=use_gravity, floor_dist=floor_dist, qctx=qctx,
                          timings=timings, corres=None, corr=None, T_init=None,
                          T_gt=load_matrix(args.gt) if args.gt is not None else None)

    # 3) 추정 방식 순서 ---------------------------------------------------------
    mode = cfg["global"]["method"]
    if args.init is not None:
        ctx.T_init = load_matrix(args.init)
        order = ["init"]
        mode_used = "init"
    else:
        log(f"\n[3] 대응점: keypoint({cfg['keypoints']['method']}) -> FPFH(r={cfg['features']['fpfh_radius']} m) -> 매칭")
        corres, cinfo = compute_correspondences(src_c, tgt_c, cfg, timings)
        result["correspondences"] = cinfo
        if len(corres) < 3:
            msg = (f"FPFH 대응점이 {len(corres)}개뿐이라 변환을 추정할 수 없음 (최소 3개). "
                   "겹치는 구역, voxel, fpfh_radius 를 확인하세요.")
            result["estimation"] = {"mode": mode, "order": [], "selected_method": None, "attempts": [], "retries": []}
            result.update(status="failed", reasons=[msg], published_files=[])
            log(f"  -> 실패: {msg}")
            return EXIT_REG_FAILED
        ctx.corres = corres
        thr = pre["voxel"] * cfg["global"]["distance_factor"]
        ctx.corr = (np.asarray(src_c.points)[corres[:, 0]], np.asarray(tgt_c.points)[corres[:, 1]], thr)
        if mode == "auto":
            order = ["4dof", "6dof"] if floor_cue else ["6dof"]
            log("  추정 방식: auto -> " + (" 실패 시 ".join(order) if floor_cue else "바닥 단서가 없어 6dof"))
        else:
            order = [mode]
        mode_used = mode

    # 4) 시도 (auto 는 실패 시 다음 방식으로 재시도) -----------------------------------
    attempts, retries = [], []
    for i, method in enumerate(order):
        att = run_attempt(method, ctx)
        attempts.append(att)
        if att["status"] == "ok":
            break
        if i + 1 < len(order):
            reason = f"{method} 결과가 '{att['status']}': " + " / ".join(att["reasons"])
            retries.append({"from": method, "to": order[i + 1], "reason": reason})
            log(f"\n  -> {order[i + 1]} 로 다시 시도합니다. 이유: {reason}")
    final = pick_final(attempts)
    status = final["status"]

    result["estimation"] = {"mode": mode_used, "order": order, "selected_method": final["method"],
                            "attempts": attempts, "retries": retries}
    result["status"] = status
    result["reasons"] = final["reasons"]
    if final.get("quality") is not None:
        result["quality"] = final["quality"]
    if final.get("gt_error") is not None:
        result["gt_error"] = final["gt_error"]

    T_final = final.get("T_final")
    log("\n[5] 결과  (p_drone = T_target_source @ p_amr)")
    log(f"  선택된 추정 방식: {final['method']}" + (f"  (재시도 {len(retries)}회)" if retries else ""))
    if T_final is not None:
        roll, pitch, yaw = rpy_deg(T_final)
        x, y, z = T_final[:3, 3]
        log(fmt_T(T_final))
        log(f"  이동 x {x:+.3f} m, y {y:+.3f} m, z {z:+.3f} m / 회전 roll {roll:+.2f}도, pitch {pitch:+.2f}도, yaw {yaw:+.2f}도")
        result["translation_m"] = [float(x), float(y), float(z)]
        result["rpy_deg"] = [roll, pitch, yaw]

    if status != "ok":
        if T_final is not None:
            result["T_candidate_unpublished"] = T_final  # 진단용. 발행하지 않음
        result["published_files"] = []
        for r in final["reasons"]:
            log(f"  - {r}")
        if args.show and T_final is not None:
            show(src_fine, tgt_fine, np.eye(4), T_final)
        return EXIT_REG_FAILED

    # 5) 성공: 전체 지도로 발행 ------------------------------------------------------
    with timed(timings, "publish"):
        drone_full, amr_full, map_info = load_final_clouds(args, pre, cfg["output"])
        files = publish_outputs(out, T_final, drone_full, amr_full, cfg["output"])
    result["T_target_source"] = T_final
    result["final_map"] = map_info
    result["published_files"] = [p.name for p in files]
    log(f"  최종 지도: 드론 = {map_info['drone_cloud']} ({map_info['drone_cloud_role']}, {map_info['drone_points']:,}점) "
        f"+ AMR = {map_info['amr_cloud']} ({map_info['amr_points']:,}점)")
    if args.show:
        show(src_fine, tgt_fine, np.eye(4) if args.init is None else ctx.T_init, T_final)
    return EXIT_OK


def main() -> int:
    args = parse_args()
    out = args.out or Path("results") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    removed = clear_previous_outputs(out)
    result = {
        "run_id": datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6],
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "status": "running", "reasons": [], "exit_code": None,
        "transform_convention": "p_drone = T_target_source @ p_amr",
        "source": str(args.source), "target": str(args.target),
        "target_full": str(args.target_full) if args.target_full else None,
        "init": str(args.init) if args.init else None, "gt": str(args.gt) if args.gt else None,
        "config_file": str(args.config) if args.config else None,
        "open3d": o3d.__version__, "published_files": [], "timings_s": {},
    }
    write_json_atomic(out / "result.json", result)

    log("=" * 74)
    log(" 드론-AMR 점군 정합  (FPFH 매칭 -> RANSAC -> 단계별 ICP -> 품질 검증)")
    log("=" * 74)
    log(f" source (AMR)  : {args.source}")
    log(f" target (드론) : {args.target}" + (f"   (최종 병합: {args.target_full})" if args.target_full else ""))
    log(f" config        : {args.config if args.config else '(기본값)'}")
    log(f" 결과 폴더     : {out}  (run_id {result['run_id']})")
    if removed:
        log(f" 이전 실행 결과 삭제: {', '.join(removed)}")

    try:
        cfg = load_config(args.config)
        result["config"] = cfg
        code = run(args, cfg, out, result)
    except InputError as e:
        result["status"], result["reasons"] = "error", [str(e)]
        log(f"\n[오류] {e}")
        code = EXIT_ERROR
    except Exception as e:  # 예기치 못한 오류도 result.json 에 남긴다
        result["status"], result["reasons"] = "error", [f"{type(e).__name__}: {e}"]
        result["traceback"] = traceback.format_exc()
        traceback.print_exc()
        code = EXIT_ERROR
    for p in out.glob("*.partial.*"):
        p.unlink()
    if result["status"] != "ok":  # 성공이 아니면 이 폴더에 발행물이 남지 않게 한다 (시작 시 이전 것은 이미 지움)
        for name in PUBLISHED_FILES:
            if (out / name).exists():
                (out / name).unlink()
        result["published_files"] = []
    result["exit_code"] = code
    result["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_json_atomic(out / "result.json", result)

    t = result["timings_s"]
    if t:
        log("\n  단계별 시간 (초): " + ", ".join(f"{k} {v:.2f}" for k, v in t.items()))
    log(f"  상태: {STATUS_KO.get(result['status'], result['status'])} ({result['status']}), 종료 코드 {code}")
    log("  발행: " + (", ".join(result["published_files"]) if result["published_files"] else "없음 (result.json 만 기록)"))
    return code


if __name__ == "__main__":
    sys.exit(main())
