#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
정합 코드 동작 확인용 가상 데이터 생성기 (실제 데이터 없이 register.py 를 시험할 때 사용)

가상 실내(무늬 있는 바닥 + 높이가 다른 상자 + 벽 2개)를 만들고
  - 드론: 2 m 높이에서 아래를 보는 D435i 가 방 위를 격자로 비행
  - AMR : 0.25 m 높이에서 앞을 보는 D435i 가 경로를 따라 이동 (끝에서 제자리 회전)
각 카메라에 실제로 보이는 점만 남겨(간단한 z-buffer 가림 처리 포함) 두 점군을 만든다.
AMR 점군은 임의의 (x, y, z, yaw) 변환을 걸어 다른 좌표계에 둔다 (두 맵 모두 중력 정렬 상태).

출력 (--out 폴더):
  drone.ply        드론 맵 전체 (target)
  drone_crop.ply   AMR 이 다닌 구역 주변만 자른 드론 맵 (CloudCompare 로 자른 것을 흉내)
  amr.ply          AMR 맵 (source, 자체 좌표계)
  T_gt.txt         정답 변환 (p_drone = T_gt @ p_amr)

예)
  python3 tools/make_synthetic.py --out test_data
  python3 register.py --source test_data/amr.ply --target test_data/drone_crop.ply --gt test_data/T_gt.txt
"""
import argparse
import math
from pathlib import Path

import numpy as np
import open3d as o3d

ROOM_X, ROOM_Y, WALL_H = 6.0, 5.0, 1.2
SPACING = 0.01

# (cx, cy, sx, sy, 높이, yaw[deg], 색)
BOXES = [
    (1.5, 2.3, 0.60, 0.40, 0.45, 0, (0.75, 0.55, 0.30)),
    (2.6, 1.9, 0.50, 0.50, 0.80, 20, (0.20, 0.35, 0.70)),
    (3.4, 3.0, 0.80, 0.40, 0.30, -35, (0.70, 0.20, 0.20)),
    (4.6, 1.6, 0.40, 0.40, 1.00, 0, (0.25, 0.60, 0.30)),
    (2.2, 3.6, 0.50, 0.70, 0.60, 50, (0.80, 0.75, 0.25)),
    (5.0, 3.7, 0.60, 0.60, 0.40, 10, (0.55, 0.30, 0.60)),
    (1.0, 0.6, 0.30, 0.30, 0.25, 0, (0.30, 0.65, 0.65)),
]
AMR_WAYPOINTS = [(0.5, 1.3), (3.3, 1.1), (3.9, 2.2), (4.0, 3.2)]
AMR_CAM_H = 0.25
DRONE_ALT = 2.0


# ----------------------------------------------------------------------------- 장면
def sample_rect(origin, u, v, rng):
    """origin + a*u + b*v (0<=a,b<=1) 위에 SPACING 간격으로 점 샘플."""
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    nu, nv = max(2, int(lu / SPACING)), max(2, int(lv / SPACING))
    a, b = np.meshgrid((np.arange(nu) + 0.5) / nu, (np.arange(nv) + 0.5) / nv, indexing="ij")
    a = (a + rng.uniform(-0.3, 0.3, a.shape) / nu).ravel()
    b = (b + rng.uniform(-0.3, 0.3, b.shape) / nv).ravel()
    return np.asarray(origin) + np.outer(a, u) + np.outer(b, v), a, b


def floor_colors(xy, rng):
    x, y = xy[:, 0], xy[:, 1]
    tile = 0.4
    tx, ty = np.floor(x / tile).astype(int), np.floor(y / tile).astype(int)
    shade = 0.58 + 0.08 * (((tx * 73856093) ^ (ty * 19349663)) % 7) / 6.0
    col = np.stack([shade, shade * 0.97, shade * 0.92], 1)
    grout = (np.abs(x - np.round(x / tile) * tile) < 0.006) | (np.abs(y - np.round(y / tile) * tile) < 0.006)
    col[grout] = 0.30
    for _ in range(30):  # 얼룩/스티커
        c = rng.uniform([0, 0], [ROOM_X, ROOM_Y])
        r = rng.uniform(0.04, 0.18)
        m = np.hypot(x - c[0], y - c[1]) < r
        col[m] = rng.uniform(0.05, 0.95, 3)
    for _ in range(4):  # 바닥 테이프
        p0 = rng.uniform([0, 0], [ROOM_X, ROOM_Y])
        ang = rng.uniform(0, math.pi)
        d = np.array([math.cos(ang), math.sin(ang)])
        rel = xy - p0
        along = rel @ d
        across = np.abs(rel @ np.array([-d[1], d[0]]))
        m = (across < 0.025) & (np.abs(along) < rng.uniform(0.6, 1.5))
        col[m] = (0.95, 0.85, 0.10)
    return col


def box_frame(cx, cy, sx, sy, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    ex, ey = np.array([c, s, 0.0]) * sx, np.array([-s, c, 0.0]) * sy
    corner = np.array([cx, cy, 0.0]) - ex / 2 - ey / 2
    return corner, ex, ey


def inside_any_box(xy):
    m = np.zeros(len(xy), dtype=bool)
    for cx, cy, sx, sy, _, yaw, _ in BOXES:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        rel = xy - np.array([cx, cy])
        lx, ly = rel @ np.array([c, s]), rel @ np.array([-s, c])
        m |= (np.abs(lx) < sx / 2) & (np.abs(ly) < sy / 2)
    return m


def build_scene(rng):
    P, N, C = [], [], []

    # 바닥 (상자 밑은 제외)
    pts, _, _ = sample_rect([0, 0, 0], [ROOM_X, 0, 0], [0, ROOM_Y, 0], rng)
    pts = pts[~inside_any_box(pts[:, :2])]
    P.append(pts), N.append(np.tile([0, 0, 1.0], (len(pts), 1))), C.append(floor_colors(pts[:, :2], rng))

    # 벽 2개 (x=0, y=ROOM_Y) + 포스터
    for origin, u, normal in (([0, 0, 0], [0, ROOM_Y, 0], [1.0, 0, 0]),
                              ([0, ROOM_Y, 0], [ROOM_X, 0, 0], [0, -1.0, 0])):
        pts, a, b = sample_rect(origin, u, [0, 0, WALL_H], rng)
        col = np.tile([0.82, 0.80, 0.76], (len(pts), 1))
        for _ in range(3):
            a0, b0 = rng.uniform(0.05, 0.8), rng.uniform(0.25, 0.6)
            m = (a > a0) & (a < a0 + 0.12) & (b > b0) & (b < b0 + 0.3)
            col[m] = rng.uniform(0.05, 0.95, 3)
        P.append(pts), N.append(np.tile(normal, (len(pts), 1))), C.append(col)

    # 상자: 윗면 + 옆면 4개, 가운데 테이프 띠
    for cx, cy, sx, sy, h, yaw, color in BOXES:
        corner, ex, ey = box_frame(cx, cy, sx, sy, yaw)
        ez = np.array([0, 0, h])
        faces = [
            (corner + ez, ex, ey, np.array([0, 0, 1.0])),
            (corner, ex, ez, -ey / np.linalg.norm(ey)),
            (corner + ey, ex, ez, ey / np.linalg.norm(ey)),
            (corner, ey, ez, -ex / np.linalg.norm(ex)),
            (corner + ex, ey, ez, ex / np.linalg.norm(ex)),
        ]
        for i, (o, u, v, n) in enumerate(faces):
            pts, a, b = sample_rect(o, u, v, rng)
            col = np.tile(color, (len(pts), 1))
            band = (np.abs(a - 0.5) < 0.06) if i == 0 else (np.abs(b - 0.5) < 0.08)
            col[band] = (0.92, 0.90, 0.85)
            P.append(pts), N.append(np.tile(n, (len(pts), 1))), C.append(col)

    return np.vstack(P), np.vstack(N), np.clip(np.vstack(C), 0, 1)


# ----------------------------------------------------------------------------- 카메라 / 가시성
def visible(P, N, cam, fwd, right, up, half_h=math.radians(43), half_v=math.radians(29),
            rmin=0.3, rmax=3.0, W=212, H=120):
    """D435i 깊이 카메라 한 장면에서 보이는 점 (시야각, 거리, 표면 방향, z-buffer 가림)."""
    d = P - cam
    z, x, y = d @ fwd, d @ right, d @ up
    dist = np.linalg.norm(d, axis=1)
    m = (z > rmin) & (dist < rmax)
    m &= (np.abs(x) < z * math.tan(half_h)) & (np.abs(y) < z * math.tan(half_v))
    m &= np.einsum("ij,ij->i", N, -d) > 0.15 * dist  # 너무 비스듬한 면은 depth 가 안 나옴
    idx = np.nonzero(m)[0]
    if len(idx) == 0:
        return idx
    u = ((x[idx] / z[idx]) / math.tan(half_h) * (W / 2) + W / 2).astype(int).clip(0, W - 1)
    v = ((y[idx] / z[idx]) / math.tan(half_v) * (H / 2) + H / 2).astype(int).clip(0, H - 1)
    pix = v * W + u
    zbuf = np.full(W * H, np.inf)
    np.minimum.at(zbuf, pix, z[idx])
    return idx[z[idx] <= zbuf[pix] + 0.03]


def drone_cameras():
    cams = []
    for x in np.arange(0.5, ROOM_X, 0.7):
        for y in np.arange(0.5, ROOM_Y, 0.7):
            cams.append((np.array([x, y, DRONE_ALT]), np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])))
    return cams


def amr_cameras():
    cams = []

    def cam_at(p, heading):
        f = np.array([math.cos(heading), math.sin(heading), 0.0])
        r = np.array([math.sin(heading), -math.cos(heading), 0.0])
        return (np.array([p[0], p[1], AMR_CAM_H]), f, r, np.array([0, 0, 1.0]))

    wp = np.asarray(AMR_WAYPOINTS, float)
    for a, b in zip(wp[:-1], wp[1:]):
        seg = b - a
        heading = math.atan2(seg[1], seg[0])
        for t in np.arange(0, 1, 0.1 / np.linalg.norm(seg)):
            cams.append(cam_at(a + t * seg, heading))
    for k in range(8):  # 끝에서 제자리 회전
        cams.append(cam_at(wp[-1], k * math.pi / 4))
    return cams


def observe(P, N, C, cams):
    seen = np.zeros(len(P), dtype=bool)
    for cam in cams:
        seen[visible(P, N, *cam)] = True
    return P[seen], N[seen], C[seen]


def to_pcd(P, N, C, with_normals):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pcd.colors = o3d.utility.Vector3dVector(C)
    if with_normals:
        pcd.normals = o3d.utility.Vector3dVector(N)
    return pcd.voxel_down_sample(SPACING)


def main():
    ap = argparse.ArgumentParser(description="정합 시험용 가상 드론/AMR 점군 생성")
    ap.add_argument("--out", type=Path, default=Path("test_data"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.004, help="점 위치 노이즈 표준편차 (m)")
    ap.add_argument("--no-normals", action="store_true", help="normal 없이 저장 (normal 없는 입력 시험용)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    P, N, C = build_scene(rng)
    print(f"장면 점 수: {len(P):,}")

    Pd, Nd, Cd = observe(P, N, C, drone_cameras())
    Pa, Na, Ca = observe(P, N, C, amr_cameras())
    Pd = Pd + rng.normal(0, args.noise, Pd.shape)
    Pa = Pa + rng.normal(0, args.noise, Pa.shape)
    Ca = np.clip(Ca * 0.85 + 0.02 + rng.normal(0, 0.02, Ca.shape), 0, 1)  # 두 카메라의 노출 차이
    Cd = np.clip(Cd + rng.normal(0, 0.02, Cd.shape), 0, 1)

    # 정답 변환 (중력 정렬 상태 -> x, y, z, yaw 만)
    yaw = rng.uniform(-math.pi, math.pi)
    T_gt = np.eye(4)
    T_gt[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
    T_gt[:3, 3] = [rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-0.2, 0.2)]
    T_inv = np.linalg.inv(T_gt)
    Pa_local = Pa @ T_inv[:3, :3].T + T_inv[:3, 3]
    Na_local = Na @ T_inv[:3, :3].T

    with_n = not args.no_normals
    drone = to_pcd(Pd, Nd, Cd, with_n)
    amr = to_pcd(Pa_local, Na_local, Ca, with_n)

    lo, hi = Pa.min(0) - [0.5, 0.5, 1.0], Pa.max(0) + [0.5, 0.5, 3.0]
    drone_crop = drone.crop(o3d.geometry.AxisAlignedBoundingBox(lo, hi))

    o3d.io.write_point_cloud(str(args.out / "drone.ply"), drone)
    o3d.io.write_point_cloud(str(args.out / "drone_crop.ply"), drone_crop)
    o3d.io.write_point_cloud(str(args.out / "amr.ply"), amr)
    np.savetxt(args.out / "T_gt.txt", T_gt, fmt="%.9f")

    print(f"drone.ply      : {len(drone.points):,} 점")
    print(f"drone_crop.ply : {len(drone_crop.points):,} 점")
    print(f"amr.ply        : {len(amr.points):,} 점")
    print(f"정답 변환: x {T_gt[0, 3]:+.3f}, y {T_gt[1, 3]:+.3f}, z {T_gt[2, 3]:+.3f} m, yaw {math.degrees(yaw):+.1f}도")
    print(f"저장 위치: {args.out}")


if __name__ == "__main__":
    main()
