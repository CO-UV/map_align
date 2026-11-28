# 드론-AMR RTAB-Map 맵 정합

드론(RealSense D435i, 아래를 봄)과 AMR(RealSense D435i, 앞을 봄)이 각각 RTAB-Map으로 만든 맵(.db)을 하나의 좌표계로 맞추는 코드입니다. 이 코드의 범위는 **DB에서 내보낸 `.ply` 또는 `.pcd` 두 개를 정합하는 단계**입니다.

- **기준(target)은 드론 맵, 움직이는 쪽(source)은 AMR 맵**입니다. 논문처럼 지상 로봇을 공중 맵 안에 위치시킵니다.
- 결과 변환은 AMR 좌표의 점을 드론 좌표로 옮깁니다: **`p_drone = T_target_source @ p_amr`**
- **품질 검증을 통과한 실행만** `T_target_source.txt`와 병합 PLY를 발행합니다. 실패하거나 근거가 부족하면 `result.json`에 사유만 남기고 종료 코드 3으로 끝납니다.
- 기반 논문: A. Gawel et al., *"3D Registration of Aerial and Ground Robots for Disaster Response: An Evaluation of Features, Descriptors, and Transformation Estimation"*, 2017 (arXiv:1709.00587). 원본 논문 외에 저장소 밖의 한글 번역본(`공중지상_맵정합_논문.pdf` 10–17쪽)을 참고했습니다.

---

## 1. 전체 흐름

```
 RTAB-Map DB ──▶ 컬러 PLY ──▶ 3D 특징 매칭 ──▶ RANSAC ──▶ ICP ──▶ 품질 검증 ──▶ 발행 (성공 시에만)
 (로봇 PC)      rtabmap-export   FPFH + 양방향      4자유도 →     point-to-plane   겹침 구역 기준     T, 전체 지도 병합 PLY
                                 최근접 매칭       (실패 시 6자유도)  → Colored ICP    ok / 검증 불가 / 실패
```

```
[Ubuntu]       drone.db, amr.db ── rtabmap-export ──▶ drone_cloud.ply, amr_cloud.ply   (색 + 점)
[CloudCompare] drone_cloud.ply 에서 AMR 이 다닌 구역만 잘라내기 ──▶ drone_crop.ply   (또는 config 의 crop_target_bbox)

[register.py]  --source amr_cloud.ply  --target drone_crop.ply  --target-full drone_cloud.ply
  ① 전처리        정리(1 cm) → 이상치 제거 → FPFH 용 다운샘플(3 cm) + normal
  ② 바닥 검출      각 맵의 가장 큰 수평면 = 중력 방향 단서
  ③ 3D 특징 매칭   keypoint → FPFH → 양방향 최근접 매칭 (이웃이 없어 0 벡터인 FPFH 는 제외)
  ④ RANSAC        auto: 바닥 단서가 있으면 4자유도(바닥으로 수평 보정) → 후보 0개/검증 실패 시 6자유도 재시도
  ⑤ 후보 검증      후보마다 ICP 첫 단계 + 품질 평가 → 근거가 가장 강한 후보 선택
  ⑥ ICP           point-to-plane(5 cm) → Colored ICP(2.5 cm) → Colored ICP(1 cm)
  ⑦ 품질 검증      겹침 구역 기준: 대응점 수·분포, 공통 구조물 일치율, 방향별 구속도, 빈 공간 침범, 바닥 법선
                  → ok / unverified / failed
  ⑧ 발행          ok 일 때만: T_target_source.txt + (전체 드론 지도 + 옮긴 AMR) 병합 PLY
```

- **정합 영역과 최종 지도는 다릅니다.**
  - 변환 추정과 품질 평가는 잘라낸 드론 맵(`drone_crop.ply` 또는 `crop_target_bbox`)으로 합니다.
  - 최종 병합 PLY는 자르지 않은 전체 드론 지도로 만듭니다. 자세한 내용은 5장에 있습니다.

### 논문 모듈과의 대응

| 논문 (IV장) | 논문에서 쓴 것 | 이 코드 |
|---|---|---|
| Feature extraction | ISS keypoint / segment | 다운샘플된 모든 점 (기본), ISS 선택 가능 |
| Descriptor | FPFH / SHOT / ESF | **FPFH** |
| Matching | FLANN 최근접 | KD-tree 최근접 + 양방향 일치 |
| Transformation estimation | RANSAC / FGR | **4자유도 RANSAC** (바닥 단서가 있을 때), 실패 시 **6자유도 RANSAC** |
| 정밀화 | ICP | **단계별 ICP, 마지막은 Colored ICP** |
| 성공 판정 | 정답 변환 대비 e_t < 3 m, e_r < 5° (실험 평가용) | 정답 없이 쓰는 **품질 검증** (4장). 정답이 있으면 `--gt`로 e_t, e_r도 계산 |
| 실험 설정 basic | 드론 맵을 지상 로봇 맵 구역만 잘라 사용 | CloudCompare 또는 `crop_target_bbox`로 잘라서 추정 |

---

## 2. 아이디어와 설계 근거

논문 방식을 그대로 가져오되, 우리 조건에 맞게 바꾼 부분입니다. 조건은 같은 D435i 센서, 위/옆으로 크게 다른 시점, 작은 실내, IMU 있음입니다. 각 결정은 가상 데이터 시험(8장)에서 확인한 근거와 함께 적었습니다.

### 2.1 겹치는 구역만 잘라서 정합 (= 논문의 basic 설정)

- 논문 표 II에서 FPFH(RANSAC)는 **basic 설정에서 실외 Montelibretti 1스캔(M_b = 1), 실내 Dortmund 2스캔(D_b = 2)** 만에 안정적으로 정합됐습니다.
- 넓은 범위에서는 FPFH가 크게 나빠졌습니다. 실외 intermediate/complex에서는 45, 60스캔이 필요했고, 실내 intermediate/complex에서는 끝내 안정적인 정합에 이르지 못했습니다(N/A).
- 논문은 지상 로봇 위치를 알고 잘랐지만(실험 조건), 우리는 사람이 CloudCompare에서 눈으로 보고 자르거나 `crop_target_bbox`로 좌표를 줍니다.
- 자른 영역은 **정합에만** 씁니다. 성공하면 최종 지도는 전체 드론 지도로 만듭니다(5장).

### 2.2 Colored ICP로 정밀화 (논문에 없는 부분)

- **문제:** 드론(위)과 AMR(옆)이 같이 보는 건 대부분 바닥입니다. 바닥은 평평해서 기하만 쓰는 ICP는 x, y, yaw 방향으로 미끄러집니다.
- **해결:** RTAB-Map 점군에는 D435i 컬러가 입혀져 있으므로, 기하와 색을 함께 맞추는 Colored ICP(Open3D `registration_colored_icp`)를 씁니다.
- **주의:** 처음부터 큰 스케일에서 색을 쓰면 반복되는 바닥 타일 무늬에 **타일 한 칸(0.40 m) 밀린 위치**로 맞는 경우가 있었습니다.
  - 그래서 첫 단계(5 cm)는 기하만(point-to-plane) 쓰고, 이후 단계(2.5 cm, 1 cm)에서만 색을 씁니다.
- **효과 (8장 추가 확인 2):** 바닥만 있는 영역에서 5 cm / 2° 어긋난 초기값을 point-to-plane만으로는 11.4 mm / 0.38°까지 줄였고, Colored ICP로는 4.9 mm / 0.11°까지 줄였습니다.
- **단, 색이 맞춰 줬다는 것만으로는 성공으로 판정하지 않습니다.** 품질 검증은 기하 근거(구조물, 대응점)만 봅니다(4장).

### 2.3 4자유도 RANSAC과 auto 재시도

- **아이디어:** D435i IMU를 쓴 RTAB-Map 맵은 z축이 중력 방향입니다. 그러면 두 맵 사이에는 x, y, z, yaw 4개만 남고, 대응점 2개로 가설을 만들 수 있습니다.
  - 6자유도는 대응점 3개가 필요합니다. 대응점 정답률이 5%일 때 한 번에 맞을 확률이 0.0125% → 0.25%로 20배가 됩니다.
- **바닥 평면은 '단서'로만 씁니다.**
  - 각 맵의 가장 큰 수평면이 z축과 `max_floor_tilt_deg`(10°) 이내면 단서가 있다고 보고, auto 모드에서 4자유도를 **먼저 시도**합니다.
  - 각 맵이 10° 이내여도 두 맵 사이의 상대 기울기는 남을 수 있습니다. 그래서 4자유도 추정 전에 **각 맵을 자기 바닥 법선으로 수평 보정**합니다(`level_with_floor`).
  - 보정 없이는 상대 기울기 8°에서 정확한 대응점 6개로도 4자유도 후보가 0개였고, 보정하면 정확히 찾았습니다(8장).
- **auto 재시도:** 4자유도 후보가 0개이거나 결과가 품질 검증(4장)을 통과하지 못하면 **6자유도로 다시 시도**합니다. 6자유도 결과에도 같은 품질 기준을 적용합니다.
  - 어떤 방식이 선택됐는지와 재시도 이유는 `result.json`의 `estimation`에 남습니다(`selected_method`, `attempts`, `retries`).
- **명시적 지정은 그대로입니다.** `global.method: 4dof` 또는 `6dof`는 그 방식만 쓰고 재시도하지 않습니다. `--init`은 RANSAC 없이 ICP와 품질 검증만 합니다.
- **시험 결과 (같은 설정에서 추정 방식만 바꿈, 8장):** RANSAC 단계 오차 평균이 4자유도 10 mm / 0.18°, 6자유도 28 mm / 0.69°였습니다. 최종 결과는 둘 다 같았습니다.

### 2.4 후보 선택

- RANSAC 상위 후보 5개에 각각 ICP 첫 단계를 돌리고, 품질 검증(4장)을 적용합니다.
- 판정이 가장 좋고(ok > 검증 불가 > 실패), 구조물 근거가 가장 강한 후보를 고릅니다.
- 대응점 inlier 수가 가장 많은 후보가 오답인 경우도 있었습니다(seed 0: inlier 253개 후보의 구조물 근거 0.18, 정답 후보는 inlier 249개에 근거 0.96).

### 2.5 바닥 제거(gr)는 하지 않음

- 논문 표 II에서 FPFH + 바닥 제거(FPFH gr)는 모든 설정에서 N/A였습니다.
- 그래서 FPFH 계산에는 바닥을 포함하고, 바닥은 후보 채점과 품질 검증에서만 뺍니다.

### 2.6 keypoint와 FPFH 반경

- 시험 데이터에서 정답 변환으로 대응점 정답률을 직접 재 보았습니다 (voxel 3 cm).

  | 설정 | 대응점 수 | 정답 대응 | 정답률 |
  |---|---|---|---|
  | ISS keypoint, r = 0.6 m | 366 | 9 | 2.5% |
  | 모든 점, r = 0.25 m | 18,160 | 156 | 0.9% |
  | 모든 점, r = 0.4 m | 14,038 | 286 | 2.0% |
  | **모든 점, r = 0.6 m** | **9,736** | **466** | **4.8%** |
  | 모든 점, r = 0.9 m | 9,173 | 447 | 4.9% |

- 기본값은 다운샘플된 모든 점, r = 0.6 m입니다. 논문 방식인 ISS는 `keypoints.method: iss`로 쓸 수 있습니다.
- **`fpfh_max_nn`**(반경 안 이웃 수 상한)을 100으로 두면, 반경을 키워도 실제 반경이 약 0.17 m에서 멈춥니다. 기본값은 1000입니다.

### 2.7 논문 식 (3) 표기

- 논문 본문의 `e_r = arccos(trace(ΔR − I)/2)`는 ΔR = I일 때 90°가 나오는 표기 오류로 보입니다.
- 코드는 표준식 `e_r = arccos((trace(ΔR) − 1)/2)`를 씁니다.

---

## 3. 출력 판정과 발행 정책

| 상태 (`status`) | 의미 | 종료 코드 | 발행 파일 |
|---|---|---|---|
| `ok` (성공) | 모든 품질 검사를 통과 | **0** | `T_target_source.txt`, `source_aligned.ply`, `merged_rgb.ply`, `merged_label.ply` |
| `unverified` (검증 불가) | 틀렸다는 증거는 없지만, 맞다는 근거가 부족 (바닥만 겹침, 벽 하나뿐, 대응점이 한곳에 몰림 등) | **3** | 없음 |
| `failed` (실패) | 대응점 부족(0개 포함), RANSAC 후보 없음, 또는 어긋났다는 증거 | **3** | 없음 |
| `error` (오류) | 입력 파일·설정 문제, `--target-full` 좌표계 불일치, 예외 | **1** | 없음 |

명령행 인자가 잘못되면 argparse가 종료 코드 2로 끝냅니다.

- **`result.json`은 항상 남습니다.**
  - `status`, `reasons`(사유 목록), `exit_code`, `run_id`, 검사별 값과 기준(`quality.checks`), 시도 기록(`estimation`)이 들어 있습니다.
  - 실패한 실행의 변환은 진단용으로만 `T_candidate_unpublished`에 남고, 파일로는 발행하지 않습니다.
- **출력 폴더를 다시 쓸 때:**
  - 시작하자마자 그 폴더의 이전 발행 파일 4개와 `result.json`을 지우고, `status: running`인 새 `result.json`(새 `run_id`)을 씁니다.
  - 그래서 이번 실행이 실패하거나 중간에 끊겨도 이전 결과가 이번 성공으로 보이지 않습니다.
- **원자적 발행:** 성공하면 발행 파일을 모두 임시 이름(`*.partial.*`)으로 쓴 뒤 한꺼번에 최종 이름으로 바꿉니다. 쓰다가 실패하면 발행물이 남지 않습니다.
- 자동화 스크립트에서는 **종료 코드 0과 `result.json`의 `status == "ok"`를 함께** 확인하세요.

---

## 4. 실패 판정 방식 (품질 검증)

ICP가 끝난 결과 T를 **겹침 구역 기준**으로 평가합니다. 정답 변환 없이 동작합니다.

### 4.1 왜 필요한가

- **바닥만 겹치는 경우:** 무늬 없는 바닥만 겹치는 점군에 x로 40 cm 밀린 `--init`을 주면, 이전 버전은 ICP 후에도 40 cm 어긋난 채로 fitness 0.921, `status: ok`를 냈습니다.
  - 바닥은 x, y, yaw가 틀려도 겹쳐 보이기 때문입니다.
- **구조물이 있어도 일어납니다:** 상자 폭과 같은 40 cm만큼 밀리면 상자 옆면이 같은 상자의 반대쪽 면과 우연히 겹칩니다.
  - 개정 도중 이 경우가 공통 구조물 일치율 0.66으로 `ok`가 된 것을 시험에서 확인했고, 빈 공간 침범 검사(4.3의 7번)를 추가해 잡았습니다.
- 그래서 **fitness나 바닥 일치만으로는 성공을 판정하지 않고**, x, y, yaw를 실제로 고정하는 근거와 모순이 없는지를 확인합니다.

### 4.2 용어

- **겹침 구역:** 드론 점군을 위에서 본 격자 칸(`footprint_cell` 10 cm, 1칸 팽창) 안에 들어온 AMR 점입니다.
  - 드론 맵이 AMR 맵보다 넓어도, AMR이 드론 맵 밖까지 봤어도, 겹침 구역 밖의 점은 평가에서 빠집니다.
  - 그래서 부분 겹침에서 올바른 정합이 불이익을 받지 않습니다. 8장에서 드론 맵이 AMR 구역의 절반만 덮는 경우로 확인했습니다.
- **공통 구조물:** 바닥면보다 `structure_min_height`(5 cm) 위에 있는 AMR 점 중, `common_radius`(30 cm) 안에 드론의 구조물 점이 있는 점입니다. 상자, 벽, 기둥처럼 두 맵이 함께 본 것입니다.
- **일치:** `eval_distance`(5 cm) 안에 상대 점이 있는 것입니다.
- **방향별 구속도:** 일치한 구조물 점들이 x, y, yaw를 각각 얼마나 고정하는지입니다.
  - 각 점의 수평 법선 `n = (nx, ny)`와 중심에서의 위치 `r`로 행 `[ (r × n)_z / yaw_lever_m, nx, ny ]`를 만들고, 이 행들의 3×3 정보 행렬을 봅니다.
  - 가장 작은 고윳값은 가장 약한 방향을 고정하는 유효 점 수입니다. 벽 하나뿐이면 벽을 따라가는 방향이 0에 가깝습니다.
  - **방향별 일치율**은 각 방향을 고정하는 구조물 중 일치한 비율의 최솟값입니다(일반화 고유값). 벽 하나는 맞고 나머지가 밀린 정합을 잡아냅니다.
- **빈 공간 침범률:** 드론은 위에서 내려다보므로, 드론 점군으로 칸별(5 cm) 최고 높이 지도(height map)를 만들 수 있습니다.
  - 겹침 구역의 AMR 구조물 점이 주변 3×3 칸에서 드론이 본 최고 높이보다 `freespace_tolerance`(10 cm) 넘게 위에 있으면 '침범'입니다. 드론이 바닥만 본 자리에 상자가 놓인 셈입니다.
  - 드론 관측이 없는 칸의 점은 세지 않습니다.
  - 공통 구조물이 아니라 구조물 전체로 세기 때문에, 빈 바닥 위로 밀려난 상자 면도 잡힙니다. 첫 번째 논문(Forster)의 height map 아이디어입니다.

### 4.3 검사 항목과 기본 기준 (`config.yaml`의 `quality`, `gravity`)

| # | 검사 | 기본 기준 | 못 미치면 | 잡아내는 경우 |
|---|---|---|---|---|
| 1 | 겹침 구역 AMR 점 수 | ≥ 500 | 검증 불가 | 겹침이 거의 없음 |
| 2 | 겹침 구역 일치율 (바닥 포함) | ≥ 0.30 | 실패 | 크게 어긋남 |
| 3 | 공통 구조물 점 수 | ≥ 200 | **검증 불가** | **바닥만 겹침** (40 cm 오정합 사례) |
| 4 | 공통 구조물 일치율 | ≥ 0.50 | 실패 | 구조물이 어긋남 |
| 5 | 가장 약한 방향(x/y/yaw)의 구속 점 수 | ≥ 100 | 검증 불가 | 벽 하나뿐, 일직선 구조 |
| 6 | 방향별 구조물 일치율 최솟값 | ≥ 0.50 | 실패 | 한 방향으로 밀린 정합 |
| 7 | 빈 공간 침범률 | ≤ 0.10 | 실패 | **드론이 바닥만 본 자리에 AMR 구조물이 놓임** (구조물이 있는 40 cm 오정합 사례) |
| 8 | 두 맵 바닥 법선 각도 | ≤ 5° | 실패 | 4자유도인데 두 맵 사이 기울기가 남음 (바닥 단서가 있을 때만) |
| 9 | 지지 대응점 수 (결과 T에서 4.5 cm 안에 맞는 FPFH 대응점) | ≥ 20 | 실패 | 대응점 근거 없음 (`--init`에서는 해당 없음) |
| 10 | 지지 대응점 분포 칸 수 (25 cm 격자) | ≥ 4 | 검증 불가 | 대응점이 한곳에 몰림 |
| 11 | 지지 대응점 짧은 축 표준편차 | ≥ 0.10 m | 검증 불가 | 대응점이 일직선 |

- 하나라도 **실패**면 `failed`, 실패는 없고 **검증 불가**가 있으면 `unverified`, 모두 통과해야 `ok`입니다.
- 앞 검사가 근거 부족이면 뒤 검사는 계산하지 않고 "해당 없음"으로 둡니다. 예를 들어 공통 구조물이 없으면 4–6번은 해당 없음입니다.
- 점 수 기준은 `eval_voxel`(2 cm) 해상도 기준입니다.
- **기준값은 가상 데이터로 정했습니다.** 실기기 데이터로 보정이 필요합니다(9장). 가상 데이터에서 나온 값은 다음과 같습니다.

  | | 공통 구조물 일치율 | 방향별 일치율 | 빈 공간 침범률 |
  |---|---|---|---|
  | 올바른 정합 13건 (부분 겹침 포함) | 0.96–0.98 | 0.86–0.96 | 0.000 |
  | 구조물 있는 장면 + 40 cm 밀림 (ICP 후) | 0.66 | 0.36 | 0.28 |
  | 기준 | ≥ 0.50 | ≥ 0.50 | ≤ 0.10 |

### 4.4 콘솔 출력 예

```
  품질 검증 (겹침 구역 기준)
    [통과] 겹침 구역 AMR 점 수: 75,039 (기준 >= 500)
    [통과] 공통 구조물 일치율: 0.980 (기준 >= 0.3)
    [근거부족] 공통 구조물 점 수: 0 (기준 >= 200)      ← 바닥만 겹칠 때
    ...
  -> 품질 판정: 성공 (ok)
```

---

## 5. 정합 영역과 최종 지도

| 입력 | 변환 추정·평가에 쓰는 드론 점군 | 최종 병합 PLY의 드론 점군 |
|---|---|---|
| `--target drone_cloud.ply` + `crop_target_bbox` | bbox 안쪽 | `drone_cloud.ply` 전체 |
| `--target drone_crop.ply --target-full drone_cloud.ply` | `drone_crop.ply` | `drone_cloud.ply` 전체 |
| `--target drone_crop.ply`만 | `drone_crop.ply` | `drone_crop.ply` (전체 지도가 필요하면 `--target-full`을 주세요) |

- **AMR**은 `crop_source_bbox`를 주더라도 최종 병합에는 자르기 전 `--source` 전체를 씁니다.
- **`--target-full` 좌표계 확인:** `--target` 점 2000개를 표본으로 뽑아, 90% 이상이 `--target-full`의 5 cm 안에 있는지 봅니다. 아니면 `error`(종료 코드 1)로 끝납니다. 같은 db에서 내보낸 점군인지 확인하세요.
- **해상도:** 최종 병합 점군은 입력 해상도 그대로입니다. 줄이려면 `output.merge_voxel`을 설정하세요.
- **기록:** `result.json`의 `final_map`에 사용한 드론 점군 경로(`drone_cloud`), 역할(`drone_cloud_role`), 점 수가 남습니다.

---

## 6. 파일 구성

```
map/
├─ register.py            정합 파이프라인 (실행 파일)
├─ config.yaml            파라미터 (주석에 의미/조정 방향)
├─ requirements.txt       open3d, numpy, scipy, pyyaml
├─ README.md              이 문서
├─ .gitignore             results/, test_data/, 가상환경, PDF 제외
└─ tools/
   └─ make_synthetic.py   시험용 가상 데이터 생성기 (정답 변환 포함)
```

논문 번역본 PDF(`공중지상_맵정합_논문.pdf`)는 용량과 저작권 문제로 저장소에 넣지 않았습니다.

`register.py` 내부 구성:

| 구역 | 함수 / 클래스 | 역할 |
|---|---|---|
| 전처리 | `clean_cloud`, `make_coarse`, `check_same_frame` | 다운샘플, 이상치 제거, normal, `--target-full` 좌표계 확인 |
| 바닥 | `find_floor`, `above_floor`, `level_rotation`, `floor_angle` | 수평면 검출, 바닥/구조물 구분, 수평 보정, 바닥 법선 각도 |
| 3D 특징 매칭 | `compute_correspondences` (`select_keypoints`, `compute_fpfh`, `valid_descriptor_rows`, `match_features`) | keypoint, FPFH, 0 벡터 제외, 양방향 최근접 매칭 |
| RANSAC | `estimate_candidates` (`ransac_4dof`, `ransac`) | 4자유도(수평 보정 포함) / 6자유도 후보 |
| 후보 선택 | `verify_candidates`, `choose_candidate` | ICP 첫 단계 + 품질 평가로 선택 |
| ICP | `refine` | 단계별 ICP (point2plane / colored) |
| 품질 검증 | `QualityContext.evaluate`, `QualityContext.drone_top` | 4장의 검사 11개 (드론 height map 포함), 판정 |
| 시도/재시도 | `run_attempt`, `pick_final`, `run` | 4dof → 6dof 재시도, 최종 시도 선택 |
| 발행 | `clear_previous_outputs`, `load_final_clouds`, `publish_outputs` | 이전 결과 정리, 전체 지도 병합, 원자적 발행 |

---

## 7. 설치와 사용법

### 7.1 설치 (Ubuntu)

```bash
cd map
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

- 코드는 Python 3.8 이상, Open3D 0.16 이상 API 기준으로 작성했습니다. 실제 시험은 Python 3.11 + Open3D 0.20 (Windows)에서만 했습니다.

**설치 확인 (가상 데이터, 약 1분):**

```bash
python3 tools/make_synthetic.py --out test_data
python3 register.py --source test_data/amr.ply --target test_data/drone_crop.ply --target-full test_data/drone.ply --gt test_data/T_gt.txt
echo $?   # 0 이고, "정답 대비 오차: e_t 0.000x m" 수준이면 정상
```

### 7.2 RTAB-Map .db → 컬러 PLY (로봇 PC)

```bash
rtabmap-export --max_range 3 --voxel 0.01 --output_dir export drone.db
rtabmap-export --max_range 3 --voxel 0.01 --output_dir export amr.db
# → export/drone_cloud.ply, export/amr_cloud.ply (최적화된 포즈로 합친 컬러 점군)
```

- `--max_range 3`: D435i는 멀수록 depth 노이즈가 커지므로 3 m 넘는 점은 버립니다.
- 옵션 이름과 출력 파일 이름은 RTAB-Map 버전에 따라 다를 수 있으니 `rtabmap-export --help`로 확인하세요.
- **색이 포함된 PLY**여야 Colored ICP가 동작합니다. 색이 없으면 point-to-plane으로 대체합니다.

### 7.3 드론 맵에서 겹치는 구역 잘라내기

**CloudCompare로 자르는 경우:**
1. `drone_cloud.ply`와 `amr_cloud.ply`를 같이 엽니다. 두 맵은 서로 다른 좌표계라 겹쳐 보이지 않는 게 정상입니다.
2. AMR 맵 모양(상자 배치, 벽)을 보고 드론 맵에서 대응하는 구역을 찾습니다.
3. 드론 맵을 선택하고 Segment(가위) 도구로 그 구역을 넉넉하게(주변 0.5–1 m 여유) 감싼 뒤 안쪽만 남깁니다.
4. 결과를 `drone_crop.ply`로 저장합니다. 최종 지도에는 원본 `drone_cloud.ply`를 `--target-full`로 같이 주세요.

**좌표로 자르는 경우:** CloudCompare 대신 `config.yaml`의 `preprocess.crop_target_bbox: [xmin, ymin, zmin, xmax, ymax, zmax]`를 쓸 수 있습니다. 이때는 `--target`에 전체 드론 지도를 주면 됩니다.

### 7.4 실행

```bash
python3 register.py --source export/amr_cloud.ply --target drone_crop.ply --target-full export/drone_cloud.ply --out results/run1
echo $?   # 0 = 성공, 3 = 실패/검증 불가, 1 = 입력 오류
```

| 옵션 | 설명 |
|---|---|
| `--source` | AMR 점군 (움직일 쪽, .ply/.pcd) |
| `--target` | 드론 점군 (기준). 변환 추정·평가에 사용. 잘라낸 것 권장 |
| `--target-full` | 최종 병합에 쓸 전체 드론 점군 (`--target`과 같은 좌표계) |
| `--config` | 파라미터 파일 (기본: `register.py` 옆의 `config.yaml`) |
| `--out` | 결과 폴더 (기본: `results/<날짜_시간>`). 다시 쓰면 이전 결과는 시작할 때 지워짐 |
| `--init T.txt` | 초기 변환을 직접 주고 ICP와 품질 검증만 수행 |
| `--gt T.txt` | 정답 변환과 비교해 e_t, e_r 기록 (판정에는 쓰지 않음) |
| `--show` | 정합 전/후를 Open3D 창으로 표시 (화면이 있는 PC에서) |

### 7.5 출력

| 파일 | 언제 | 내용 |
|---|---|---|
| `result.json` | 항상 | 상태, 사유, 종료 코드, 검사별 값, 시도/재시도 기록, 시간, 설정, (성공 시) `T_target_source`와 `final_map` |
| `T_target_source.txt` | 성공 시만 | 4×4 행렬. `p_drone = T @ p_amr`. CloudCompare `Edit > Apply transformation`에 붙여 넣을 수 있음 |
| `source_aligned.ply` | 성공 시만 | 드론 좌표로 옮긴 AMR 점군 (자르기 전 전체) |
| `merged_rgb.ply` | 성공 시만 | **전체 드론 지도** + 옮긴 AMR (원래 색) |
| `merged_label.ply` | 성공 시만 | 같은 병합, 드론 = 빨강 / AMR = 초록 |

### 7.6 결과 검증 (ArUco 마커)

- AMR 경로 근처 바닥(1 m 이내)에 15–20 cm 크기의 ArUco 마커를 몇 개 둡니다.
- 마커 무늬는 두 맵의 컬러 점군에 모두 찍힙니다. `merged_rgb.ply`를 CloudCompare에서 열고, 같은 마커 모서리를 두 맵에서 찍어 거리를 재면 정합 오차가 됩니다.
- 이렇게 얻은 정합 오차를 4장 기준값을 보정하는 데 쓰세요(9장).

---

## 8. 검증 결과 (가상 데이터 + 작은 재현용 점군)

가상 장면은 `tools/make_synthetic.py`로 만들었습니다.
- 6 × 5 m 방, 무늬 있는 바닥(0.4 m 타일), 높이가 다른 상자 7개, 벽 2개
- 드론은 2 m 높이에서 아래를 보고, AMR은 0.25 m 높이에서 앞을 봅니다.
- 시야각, 3 m 거리 제한, 가림, 4 mm 노이즈, 두 카메라 밝기 차이를 넣었습니다.

### 8.1 실패 판정·재시도·최종 지도 시나리오 (16/16 통과)

| # | 시나리오 | 결과 |
|---|---|---|
| 1 | seed 0, 드론 맵 잘라냄 | `ok` (4dof), e_t 0.4 mm, e_r 0.025° — 개정 전과 같은 정확도 |
| 2 | seed 0, 드론 맵 전체 (드론이 더 넓은 부분 겹침) | `ok` (4dof), e_t 0.4 mm, e_r 0.023° |
| 3 | 무늬 없는 바닥만 + x 40 cm 밀린 `--init` | **`unverified`, 종료 코드 3, 발행 없음.** 공통 구조물 0개. ICP 후 실제 오차 0.29 m |
| 4 | 무늬 없는 바닥만 + 전역 정합 | `failed`, 종료 코드 3. 4dof → 6dof 재시도 후에도 근거 없음 |
| 5 | 대응점 0개 (이웃이 없는 성긴 점군) | **`failed`, 종료 코드 3.** 사유 "FPFH 대응점이 0개" |
| 6 | 출력 폴더 재사용 (성공 결과가 있는 폴더에 실패 실행) | 이전 발행물 4개 삭제, `result.json`은 새 `run_id`로 `failed` |
| 7 | 4dof 단위 재현 (정확한 대응점 6개, 상대 기울기 8°) | 수평 보정 없음: 후보 0개 → 바닥 법선 보정: 후보 1개, 오차 0 |
| 8 | AMR 맵 8° 기울임, auto (수평 보정 켬) | `ok`, 4dof로 바로 성공, e_t 0.4 mm |
| 9 | AMR 맵 8° 기울임, auto (수평 보정 끔) | **4dof `failed` → 6dof 재시도 → `ok`**, e_t 0.4 mm. `retries`에 이유 기록 |
| 10 | AMR 맵 8° 기울임, 명시적 `4dof` (수평 보정 끔) | `failed`, 재시도 없음 (명시 방식 유지) |
| 11 | `crop_target_bbox` + 전체 드론 입력 | `ok`, **병합 PLY에 잘린 바깥 구역 점 66,370개가 모두 포함** |
| 12 | `--target drone_crop.ply --target-full drone.ply` | `ok`, 병합 점 575,845개 = 전체 드론 384,054 + AMR 191,791 |
| 13 | `--target-full`에 다른 좌표계 점군 | `error`, 종료 코드 1, 발행 없음 |
| 14 | 구조물 있음 (seed 1) + x 40 cm 밀린 `--init` | **`failed`, 종료 코드 3.** 방향별 일치 0.36, 빈 공간 침범률 0.28. 빈 공간 검사를 넣기 전에는 `ok`로 잘못 판정됐던 경우 |
| 15 | 드론 맵이 AMR 구역의 절반만 덮음 + 정답 `--init` | `ok` (겹침 비율 0.52, 겹침 구역 일치율 0.948). 겹침 밖 AMR 점에 불이익 없음 |
| 16 | (참고) 15와 같은 데이터 + 전역 정합 | `ok`, e_t 0.6 mm |

### 8.2 정확도 회귀 확인 (seed 0–5 × 드론 맵 잘라냄/전체, 12건)

- **12/12 `ok`, 모두 4dof로 선택됐습니다.**
  - e_t는 0.3–1.7 mm, e_r은 0.025° 이하였습니다. 공통 구조물 일치율은 0.974–0.980, 방향별 일치율은 0.952–0.962, 지지 대응점은 178–444개였습니다.
- 이 12건은 빈 공간 검사를 넣기 직전 버전(일치율 기준 0.30 / 0.25)으로 돌렸습니다.
  - 같은 결과에 빈 공간 침범률을 따로 계산해 보니 12건 모두 0.000이었습니다.
  - 일치율도 새 기준(0.50)보다 충분히 높아서, 현재 기준으로도 모두 `ok`입니다.
- 시간은 회당 약 30–55초입니다(Windows 노트북 CPU). 대부분이 FPFH 계산과 매칭입니다.

### 8.3 이전 버전에서 확인한 설계 근거

**4자유도 vs 6자유도 RANSAC** (드론 맵 잘라냄, 나머지 설정 동일, RANSAC 단계 e_t / e_r)

| seed | 0 | 1 | 2 | 3 | 4 | 5 | 평균 |
|---|---|---|---|---|---|---|---|
| 4자유도 | 6 mm / 0.39° | 8 / 0.04 | 1 / 0.01 | 31 / 0.42 | 10 / 0.17 | 6 / 0.07 | **10 mm / 0.18°** |
| 6자유도 | 15 mm / 0.68° | 30 / 0.56 | 37 / 0.28 | 33 / 0.65 | 23 / 0.55 | 32 / 1.40 | **28 mm / 0.69°** |

**바닥만 있을 때 Colored ICP** (상자·벽 없는 바닥 영역, 초기값 5 cm / 2° 어긋남): point-to-plane만 11.4 mm / 0.38°, 기본(point-to-plane → Colored → Colored) 4.9 mm / 0.11°.

**한계:** 가상 데이터는 실제보다 쉽습니다. 형상이 완벽하고, D435i 특유의 depth 노이즈와 반사가 없고, RTAB-Map drift도 없습니다.

---

## 9. 실기기 DB로 추가 확인이 필요한 항목

1. **품질 기준값 보정 (가장 중요):** 4장의 기준값은 가상 데이터로 정했습니다.
   - ArUco로 오차를 확인한 실제 정합 몇 쌍에서 `result.json`의 `quality.metrics`를 모아, 올바른 정합의 값 분포를 보고 기준을 정하세요.
   - 특히 공통 구조물 일치율, 방향별 일치율, 빈 공간 침범률, 겹침 구역 일치율을 보세요.
   - 빈 공간 침범률은 드론이 물체 윗면을 놓친 곳(검은색·반사 재질, depth 구멍, 드론 고도보다 높은 벽)에서 올바른 정합도 올라갈 수 있습니다. 실데이터 값이 0.1에 가까우면 `freespace_tolerance`나 `max_freespace_violation`을 조정하세요.
   - 기준이 너무 엄하면 올바른 정합이 `failed`/`unverified`가 되고, 너무 느슨하면 오정합이 `ok`가 됩니다.
2. **드론 하향 카메라가 구조물 옆면을 얼마나 보는지:** 드론이 상자 옆면을 거의 못 보면 공통 구조물 점 수와 일치율이 낮게 나옵니다. 비행 경로를 구조물 바깥쪽으로 넓히면 옆면이 더 찍힙니다.
3. **바닥 평면 검출:** 큰 테이블이나 단상이 '가장 큰 수평면'으로 잡히면 구조물/바닥 구분이 어긋납니다. 로그의 바닥 점 비율과 기울기를 확인하세요.
4. **IMU 중력 정렬:** 두 맵의 바닥 기울기 로그를 확인하세요. 대부분 4자유도로 성공하는지, 6자유도 재시도가 잦은지도 봅니다(`estimation.retries`).
5. **rtabmap-export 결과:** 색과 normal 포함 여부, 옵션 이름. `--target-full` 확인 기준(5 cm 안 90%)이 export 설정(voxel 등) 차이로 걸리지 않는지 봅니다.
6. **RTAB-Map drift:** 맵 내부가 휘어 있으면 강체 변환 하나로 다 맞지 않아 일치율이 떨어집니다. 넓은 맵일수록 겹치는 구역만 잘라 쓰세요.
7. **두 카메라의 노출 차이:** Colored ICP가 불안정하면 `refine.lambda_geometric`를 0.99 쪽으로 올리세요.
8. **실행 시간과 메모리:** 큰 맵에서는 FPFH와 매칭이 대부분입니다. 가상 데이터에서는 회당 약 35초였습니다.

---

## 10. 파라미터 조정 가이드

| 증상 | 조정 |
|---|---|
| 올바른데 `unverified` (공통 구조물 부족) | 겹치는 구역에 상자 등 구조물 추가, 드론 맵을 덜 좁게 자르기. 실데이터 분포를 보고 `min_structure_points` 보정 |
| 올바른데 `failed` (일치율 기준) | 실데이터 분포를 보고 `min_structure_agreement`, `min_directional_agreement`, `min_overlap_fitness`를 보정. `eval_distance`는 D435i 노이즈를 감안해 5 cm |
| 올바른데 `failed` (빈 공간 침범) | 드론이 물체 윗면을 못 본 곳이 많은 경우. `freespace_tolerance`를 0.15–0.2로 올리거나 `max_freespace_violation` 보정 |
| 후보들의 근거가 모두 낮음 (정답 후보가 안 보임) | `features.fpfh_radius`를 0.4–0.9로 바꿔 보기. 드론 맵을 더 좁게 자르기 |
| 너무 느림 | `preprocess.voxel` 0.04, `features.fpfh_max_nn` 500, 또는 `keypoints.method: iss` |
| 4자유도가 자주 실패하고 6자유도로 재시도됨 | RTAB-Map에서 D435i IMU 사용 여부 확인. 바닥 검출이 맞는지 확인 |
| 결과가 타일 한 칸만큼 밀림 | `refine.methods`의 첫 단계가 `point2plane`인지 확인. 이런 정합은 대개 방향별 일치율 검사에서 `failed`가 됨 |
| 전역 정합이 계속 실패 | CloudCompare에서 대략 맞춘 행렬을 `--init`으로 주고 ICP와 품질 검증만 수행 |

**데이터 수집 팁:**
- 높이가 다른 상자들을 비대칭으로 배치하세요. FPFH와 품질 검증 모두 구조물이 근거입니다.
- 바닥에 무늬나 마커를 두세요.
- 드론 고도는 1.5–2.5 m로 하세요.
- AMR은 제자리 회전을 섞으세요.

---

## 11. 다음 단계 (선택)

1. **정사영(위에서 본) 이미지 매칭 + ArUco:** 두 컬러 점군을 위에서 본 2D 이미지로 렌더링해 SIFT나 ArUco로 맞춥니다. 색 정보도 판정 근거로 쓸 수 있게 됩니다.
2. **RTAB-Map 뷰어에서 보기:** `rtabmap-reprocess`로 두 db를 multi-session db로 합친 뒤, 구한 T를 두 세션 노드 사이의 링크로 추가합니다.
3. **SHOT descriptor:** 논문 최고 성능이었지만 PCL(C++)이 필요합니다.
