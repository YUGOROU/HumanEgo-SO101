# HumanEgo Aria 依存マッピングと iPhone 16 Pro × SO-101 フォーク実現可能性判定

> Phase 0 調査レポート。対象コミット: `TX-Leo/HumanEgo` (shallow clone, `HumanEgo/`)。
> 解析のみ。HumanEgo のコード変更なし(`git diff` 空を確認済み)。

---

## 0. 結論(先出し): **GO**

iPhone 16 Pro + Record3D + 既存 MediaPipe へのフォークは**現実的**。理由は3点:

1. **訓練ステージは Aria に一切依存しない。** `training/` は `preprocess/all_data/<frame>/training_data.json` という中間 JSON だけを読む。Aria の `.vrs` も `projectaria_tools` も import していない。Aria 依存は完全に `preprocess/` の 4 ステージ(AriaCam / AriaHands / AriaSlam / AriaPhases)に隔離されている。
2. **非 Aria 入力パスが既に実装済み。** `RobotPreprocess.py` + `RobotDatasetGen.py` + `DepthLifter.py` が「VRS/MPS provider なし・深度マップで 2D→3D・同一 `training_data.json` を生成」する完全な代替パイプラインとして存在する。これが iPhone フォークのほぼそのままの青写真。
3. **画像ベース手トラッキングが既にスキーマに織り込み済み。** `MediaPipeHands.py` / `WiLoRHands.py` / `HaMeRHands.py` が「AriaHands 互換出力」を生成し、dataloader が `hand_tracking_method` で切り替え可能。MediaPipe パスは既に「単眼 RGB → camera frame metric 3D → world(c2w 変換)」を実装している。

iPhone フォークの本質は、**Aria パイプライン(移動カメラ・per-frame 6DoF 姿勢)と Robot パイプライン(深度マップで 2D→3D)のハイブリッド**を作ること。新規実装は「Record3D の出力を AriaCam の per-frame `aria_cam_rgb.json` 相当に変換するアダプタ」と「MediaPipe の深度推定を LiDAR 深度で置換する改良」の 2 点に集約される。

---

## 1. Policy が出力する action の形式と次元(SO-101 アダプタの分岐点)

`training/FlowMatchingDataloader.py` と `FlowMatchingTrainer.py:581-606` から確定:

| 項目 | 内容 |
|---|---|
| **action 種別** | **エンドエフェクタ SE(3) ポーズ + grasp**。**関節角度ではない。** |
| **回転表現** | 6D 連続回転表現(rot6d / `rotmat_to_o6d`) |
| **次元(片手)** | **10D** = `position(3) + rot6d(6) + grasp(1)` |
| **次元(両手)** | **20D** = `position(6) + rot6d(12) + grasp(2)` |
| **aux 物体動力学を足すと** | +9D/手相当(`y_obj_action`: pos3+rot6d6)、合計 19D/29D |
| **予測ホライズン** | `pred_horizon=50` ステップのチャンク(action chunking) |
| **生成方式** | Flow Matching(ODE Euler 積分、`num_inference_steps=10〜20`) |
| **grasp** | 二値(`grasp > 0.5` で 1.0 にバイナライズ。`y_g` は sigmoid + BCE/F1 評価) |
| **正規化** | position は dataset 統計(mean/std)で正規化、rot6d は `normalize_o6d` |
| **参照フレーム** | `frame_mode` で決まる: `camera_frame`(= 各サンプルのフレーム0カメラ)または `anchor_frame`(= virtual_static_anchor)。`serve_bread` 実機 cfg は **`camera_frame`** を使用 |

### SO-101 への含意

- Policy は **EE のポーズ(位置 + 向き)+ グリッパ開閉**を出力する。SO-101(5-DOF + グリッパ)へ流すには **IK(逆運動学)で EE pose → 5 関節角**へ変換するアダプタが必要。SO-101 は 5-DOF なので 6-DOF EE ポーズを完全には実現できず、**到達可能な姿勢への射影 / タスク優先 IK** の設計が要る(姿勢の自由度を1つ捨てる、もしくは grasp 軸を拘束する等)。
- grasp はバイナリ。SO-101 グリッパの開/閉に直結できる(`RobotDatasetGen._get_gripper_grasp` が逆向きに `gripper_q → grasp` を作っている前例あり)。
- action が**関節角でなく EE ポーズ**である点は SO-101 にとってむしろ好都合。人間の手の軌跡(関節構造が SO-101 と全く違う)を関節角ではなく EE 軌跡として転移できるため、ロボット形状の違いを IK 層で吸収できる。
- これは元実装の Trossen Arm(6-DOF)前提と同じ抽象化レベル。Trossen → SO-101 の差は「IK の対象が 6-DOF から 5-DOF になる」点のみで、policy の出力形式自体は変えなくてよい。

---

## 2. 訓練の入力契約 = `training_data.json`(Aria 非依存の境界面)

`FlowMatchingDataloader._build_index/_build_tokens/_build_targets` が読むフィールド。**これが「iPhone 側で何を作れば訓練が回るか」の唯一の真の契約。**

```
preprocess/all_data/<idx:05d>/training_data.json
├─ metadata
│   ├─ idx, ts, fps, w, h
│   ├─ k          : 3x3 内部パラメータ(flat 9 要素)
│   ├─ c2w        : 4x4 camera→world(★per-frame カメラ姿勢)
│   ├─ anchor_key : "obj1" など(virtual static anchor)
│   ├─ is_finished: done フラグ(phase==4 由来)
│   └─ world_transforms
│        ├─ cam0                   : 4x4(基準カメラ c2w)
│        └─ virtual_static_anchor  : 4x4(anchor→world)
├─ obs   : rgb_path, rgb_WoArm_*（LaMa inpaint 後画像), mask_* paths
└─ entities
    ├─ hands           : {left/right: {T_hand_to_world(4x4), grasp}}   ← aria_mps
    ├─ hands_mediapipe : 同一スキーマ or null
    ├─ hands_wilor / hands_hamer : 同上
    └─ objects         : {objN: {T_obj_to_world(4x4), is_dynamic}}
```

dataloader が実際に使う座標は **すべて world frame の 4x4 SE(3) 行列**(`T_hand_to_world`, `T_obj_to_world`, `c2w`)。訓練時は `T_w2ref`(camera_frame なら `inv(cam0)`、anchor_frame なら `inv(virtual_static_anchor)`)を掛けて参照フレームへ落とす。**つまり訓練が要求するのは「world 座標で一貫した手・物体・カメラの 6DoF」だけ**で、その生成元(Aria か iPhone か)は問わない。

---

## 3. 3つの入力 CSV → iPhone 等価出力(1対1 マッピング)

Aria MPS の CSV は `projectaria_tools` の `MpsDataProvider` API 経由で消費される(CSV を直接 pandas 等でパースする箇所はない)。

### 3.1 `slam/closed_loop_trajectory.csv` — 6DoF カメラ姿勢(世界座標)

| 項目 | 内容 |
|---|---|
| **消費箇所** | `preprocess/AriaCam.py:385` `mps_provider.get_interpolated_closed_loop_pose(ts)` → `pose.transform_world_device.to_matrix()` で `T_d2w`(device→world)を取得。`_get_extrinsics` で `T_c2w = T_d2w @ T_c2d` を算出 |
| **座標系** | world(MPS が定義する重力整合の固定世界座標)。device(IMU)frame 経由で camera frame へ |
| **下流** | `aria_cam_rgb.json` の `c2w` → `training_data.json` の `metadata.c2w` / `world_transforms.cam0`。手・物体の world 化にも全面的に使われる(`AriaHands._compute_and_assign_vel` の `c2w[:3,:3] @ p_cam + c2w[:3,3]`) |
| **iPhone 等価** | **Record3D が出す ARKit の per-frame 6DoF カメラ姿勢(4x4)を直接 `c2w` に充てる。** ARKit ワールドは重力整合で Aria MPS world と性質が同じ。`T_c2d`(camera↔device 変換)と fisheye 矯正は iPhone では不要(ARKit が既に pinhole + camera frame)。`get_interpolated_closed_loop_pose(ts)` の時刻補間は、Record3D 出力を RGB タイムスタンプに合わせて補間する小関数で代替 |
| **判定** | 🟢 **代替可能**(ARKit 姿勢が等価。むしろ device→camera の中間変換が消えて単純化) |

### 3.2 `slam/semidense_points.csv.gz` — スパース 3D 点群(世界座標)

| 項目 | 内容 |
|---|---|
| **消費箇所** | **なし。** `datacollection/AriaMPS.py:180` で MPS からダウンロードされるが、`preprocess/` `training/` のどこからも読まれていない(全ソース grep で消費ゼロを確認)|
| **座標系** | (世界座標だが未使用) |
| **下流** | dataloader の `x_pcd` / `objects_kpts.world` は **semidense ではなく** CoTracker 2D 追跡 + CamTriangulator/DepthLifter で生成される点群。semidense とは無関係 |
| **iPhone 等価** | 不要。点群が欲しければ LiDAR 深度から直接生成できる(DepthLifter が既にこれを行う) |
| **判定** | 🟢 **代替不要(死んだ依存)**。フォーク時に無視してよい |

### 3.3 `hand_tracking/hand_tracking_results.csv` — 手関節(世界座標、左右)

| 項目 | 内容 |
|---|---|
| **消費箇所** | `preprocess/Preprocess.py:136` `mps.hand_tracking.read_hand_tracking_results(...)` → `AriaHands._get_aria_hand_data`。`landmark_positions_device`(21点, **device frame の metric 3D**), `wrist_and_palm_normal_device`, `confidence` を使用 |
| **座標系** | **device frame の metric 3D**(README の「世界座標」は MPS ビューア表示の話。コード上は device frame で受け取り、`T_cam_dev`(d2c)で camera frame へ、`c2w` で world frame へ変換する)|
| **処理** | device→camera(`_transform_keypoints_to_camera`)→ 親指・人差し指中点に「グリッパフレーム」構築(`_compute_wrist_and_palm_pose`)→ camera→world(c2w)→ `AriaHandsOptimizer` で時間平滑化。grasp = 親指/人差し指 tip 間距離の閾値 |
| **下流** | `aria_hands.json` の `midpoint_translation_opt_world` / `midpoint_orientation_opt_world` / `grasp_state` → `DatasetGen._get_hand_pose_world` → `entities.hands.{side}.T_hand_to_world` |
| **iPhone 等価** | **既存の `MediaPipeHands.py` がそのまま代替**。単眼 RGB → MediaPipe 21点 → camera frame metric 3D 復元(`_recover_absolute_3d`)→ Aria 順序へ remap → c2w で world 化 → 同じ `MidpointFrameBuilder` / `AriaHandsOptimizer` を再利用 → `mediapipe_hands.json`(aria_hands.json と同一スキーマ)。**ただし現状の深度復元は「手の物理サイズ仮定(手首〜中指MCP=0.085m)」という脆い heuristic**(`HAND_SIZE_WRIST_TO_MIDDLE_MCP_M`)。ここを **Record3D の LiDAR 深度に置換**するのがフォークの主要な価値(真の metric 深度で手のスケール・絶対位置が安定する)|
| **判定** | 🟡 **要追加実装(土台は既存)**。MediaPipe パスは動くが、LiDAR 深度注入の改良で初めて Aria の metric 精度に近づく |

---

## 4. preprocess の各 Aria 依存ステージ → 3段階判定

`Preprocess.run()` の実行順と Aria 依存度。**重点は `preprocess_aria()` 内の 4 ステージのみ**で、以降の DINOSAM/CoTracker/CamTriangulator/Lama/VisualKpts/DatasetGen は RGB + カメラ姿勢で動く非 Aria 処理。

| ステージ / ファイル | 役割 | Aria 依存の核心 | iPhone 代替 | 判定 |
|---|---|---|---|---|
| `AriaCam.py` | VRS から RGB 抽出、fisheye→pinhole 矯正、`k`/`c2w` 算出 | VRS 画像、devignetting、MPS closed-loop pose | Record3D の RGB + ARKit `c2w` + ARKit/Record3D 内部パラメータ。矯正・devignetting・90度回転は**不要** | 🟢 代替可能(単純化) |
| `AriaHands.py` | MPS 手 → グリッパフレーム → world | MPS device-frame 21点 | `MediaPipeHands.py`(既存)+ LiDAR 深度 | 🟡 要追加実装 |
| `AriaSlam.py` | 6DoF 軌跡から速度/距離メトリクス算出 | MPS closed-loop pose | ARKit 姿勢列から同じ微分メトリクスを計算可能。ただし下記 AriaPhases 用途次第で**省略可** | 🟡 要追加実装 or 🟢 省略 |
| `AriaPhases.py` | 歩行/移動/操作フェーズの時間分割、`is_finished` 生成 | SLAM(移動量)+ 手の動き | **据置きテーブル上の SO-101 デモでは移動フェーズが存在しない。** `RobotPreprocess` 同様「全フレーム=単一操作エピソード」とし、`is_finished` は末尾フレーム自動マークで代替(RobotDatasetGen に前例あり) | 🟢 省略/簡略化(Robot 流儀) |
| `DINOSAM / KptsSelector / CoTracker` | 物体検出・マスク・2D 追跡 | なし(RGB のみ) | そのまま流用 | 🟢 非依存 |
| `CamTriangulator.py` | 多視点三角測量で物体 6DoF | カメラ姿勢列(c2w)に依存するが Aria 非依存 | **`DepthLifter.py`(既存)で置換**: LiDAR 深度 + intrinsics で単視点 2D→3D。`RobotPreprocess` が既にこの差し替えを実装 | 🟢 代替可能(DepthLifter 既存) |
| `Lama / VisualKpts` | arm inpaint・可視化 | なし | そのまま流用 | 🟢 非依存 |
| `DatasetGen.py` | `training_data.json` 生成、kinematic latching | per-frame `aria_*.json` を読むだけ | `RobotDatasetGen.py`(既存)が同等品。**ただし `c2w=identity`(静止カメラ前提)なので、移動 iPhone では per-frame ARKit c2w を入れる改修が必要** | 🟡 要小改修 |

### 重要な設計上の注意: `RobotDatasetGen` の `c2w=identity` 問題

`RobotPreprocess`/`RobotDatasetGen` は **静止 RealSense** 前提で `c2w = np.eye(4)`(カメラ frame = world frame)としている(`RobotDatasetGen.py:37,95`)。一方 HumanEgo の前提と iPhone egocentric 収録は**移動カメラ**。したがって iPhone フォークは:

- **DepthLifter(物体)・MediaPipeHands(手)** という Robot 系の部品を使いつつ、
- **per-frame の ARKit c2w を AriaCam 流に注入**(`c2w=identity` にしない)

という**両パイプラインのハイブリッド**になる。これが唯一の非自明な統合ポイント。

> **【確定事項 2026-05-30】収録運用 = 固定俯瞰。**
> iPhone を三脚固定し、SO-101 デプロイ用の俯瞰カメラと同位置/同角度で人間デモを収録する。これにより `c2w=identity` のまま `RobotPreprocess`/`RobotDatasetGen` をほぼ無改造で流用でき、ARKit ドリフトも無く、AriaSlam/AriaPhases も省略できる。**決め手は実装コストではなく「学習時カメラ視点 = デプロイ時カメラ視点」の一致**で、これがゼロショット転移(`rgb_WoArm_WArmObjKpts` ベースの視覚ブランチ)の前提を満たす。移動エゴセントリックはデプロイ側が固定俯瞰カメラである以上、視点不一致で転移前提を崩すため不採用。残リスクは「真上視点での MediaPipe 手トラッキング精度」のみで、LiDAR 深度注入と「完全真上でなくやや斜め俯瞰(デプロイカメラと同位置)」で緩和する。

---

## 5. cfg 構造(`--task` / `--job` が選ぶもの)

### 訓練側: `cfg/training/<task>/<job>.yaml`
`python -m training.FlowMatchingTrainer --task serve_bread --job HumanEgo` は `cfg/training/serve_bread/HumanEgo.yaml` を解決する。`--task` がフォルダ(= タスク)、`--job` がその中の YAML(= ablation 設定 1 本)を選ぶ。

`serve_bread/HumanEgo.yaml` の要点(実機デプロイ設定):
- `single_hand: True`, `single_hand_side: right`, `hand_tracking_method: "aria_mps"`
- `frame_mode: "camera_frame"`(anchor_frame ではない), `action_mode: "absolute"`, `pred_horizon: 50`
- `data_sources: {aria: 60}`, `eval_source: aria` → `data/serve_bread/aria/` 配下の 60 セッション、session 0 を eval に予約
- 物体動力学・visual foresight・contrastive は OFF(`use_aux_* : False`)

iPhone フォークでは `hand_tracking_method: "mediapipe"` に変え、`data_sources` を `{iphone: N}` のような新ソース型にする(`discover_session_paths` は `data_root/task/<source_type>/` を見るだけなので、新ソース型の追加は YAML だけで可能)。

### 前処理側: `cfg/preprocess/base/*.yaml` + `cfg/preprocess/tasks/<task>.yaml`
base がモジュール別デフォルト(AriaCam/AriaHands/.../DatasetGen)、tasks がタスク固有上書き(検出プロンプト、grasp 閾値、物体ポーズ手法など)。`serve_bread.yaml` 例では DINOSAM プロンプト(`obj1: "piece of bread"`, `obj2: "a plate"`, `arm: "human arms . human hands ."`)と pose_method を指定。**`DepthLifter` 用の設定キーも既に tasks YAML に存在**(`min/max_valid_depth_m` 等は DepthLifter 側デフォルト)。

---

## 6. GO の場合の Phase 1 着手ポイント(優先順)

> **収録運用は固定俯瞰で確定済み(§4.5 参照)。** よって `RobotPreprocess`/`RobotDatasetGen` を基盤に、`c2w=identity` を維持したまま進める。per-frame ARKit c2w 注入(旧 step 4)は不要になった。

1. **デプロイカメラ位置の先行確定**: SO-101 推論時の俯瞰カメラ(iPhone Continuity Camera, y≈28cm 想定)の位置/角度をまず固定し、**人間デモ収録もその同一位置で行う**。学習=デプロイ視点一致が転移成否の前提。完全真上で MediaPipe が不安定なら、やや斜め俯瞰に倒してデプロイ側も同じに合わせる。
2. **Record3D → セッションディレクトリ変換アダプタ**: Record3D の `.r3d`(RGB + depth + intrinsics)を、`preprocess/all_data/<idx>/{rgb.png, depth.png(uint16 mm)}` + `session_meta.json`(k, w, h, fps, `c2w=identity`)へ展開する小スクリプト。`DepthLifter` が要求する **uint16 ミリメートル PNG** 形式に合わせる。固定なので ARKit pose は使わない(三脚固定で姿勢一定)。
3. **MediaPipeHands の深度を LiDAR で置換**: `_recover_absolute_3d` の手サイズ heuristic を、同フレーム depth.png から 2D キーポイント位置の深度を読む実装に差し替え。出力は `mediapipe_hands.json`(既存スキーマ)。**固定俯瞰では真上手トラッキングが弱点なので、ここの depth 注入品質が最優先の検証対象。**
4. **訓練 cfg の新ソース型追加**: `cfg/training/<task>/<job>.yaml` で `hand_tracking_method: "mediapipe"`、`data_sources: {iphone: N}`、`frame_mode` は `camera_frame` 維持(固定カメラなら anchor_frame でも実質同等)。`discover_session_paths` は `data_root/task/<source_type>/` を見るだけなので YAML 追加のみで通る。
5. **SO-101 IK アダプタ(推論側)**: policy 出力 EE pose(10D)→ SO-101 5-DOF 関節角 + グリッパ。`inference/RobotArmTrossen.py` が Trossen 用の参照実装。SO-101 版を LeRobot API で新規作成。5-DOF で 6-DOF EE 姿勢を追従しきれない自由度の捨て方(grasp 接近軸の拘束)をここで決める。
6. **小規模 e2e 検証**: 1 セッション収録 → 前処理 → `training_data.json` 目視確認(`object_centric.ply`/`.png` で手・物体軌跡が妥当か)→ 数 epoch 訓練が回るか。特に **MediaPipe+LiDAR の手 world 軌跡が滑らかで物理スケールが正しいか**を最初の関門にする。データセット規模拡大は後。

### 想定される非自明リスク
- **MediaPipe の絶対スケール/手首向き精度** は Aria の専用ハードに劣る。LiDAR 深度注入が効くかが成否の鍵(判定 3.3)。
- **5-DOF IK の表現力**: 6-DOF EE 軌跡を 5-DOF で追従しきれない姿勢が出る。grasp 接近軸の拘束方針を Phase 1 で決める。
- **world 座標の長期一貫性**: ARKit のドリフト。1 デモ(数十秒)スケールなら実用上問題になりにくいが、`frame_mode: camera_frame` を使えば各サンプルがフレーム0基準に正規化されるためドリフト感度はさらに下がる。

---

## 付録: Aria import を持つファイル一覧(`projectaria_tools` 直接依存)

```
preprocess/AriaCam.py      preprocess/AriaHands.py     preprocess/AriaHandsOps.py
preprocess/AriaPhases.py   preprocess/AriaSlam.py      preprocess/Preprocess.py
preprocess/CoTrackerOffline.py(mps import のみ)        datacollection/AriaMPS.py
setup.sh(pip install projectaria_tools)
```
このうち **iPhone フォークで再実装/置換が要るのは AriaCam・AriaHands・(条件付きで AriaSlam/AriaPhases)** のみ。`training/` 配下は `projectaria_tools` を一切 import していない。
