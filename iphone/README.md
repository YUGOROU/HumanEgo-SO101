# iphone — 入力アダプタ & プレビュー(自作 ARKit / Record3D 両対応)

HumanEgo フォークの iPhone 16 Pro 入力系。収録運用は **固定俯瞰** で確定
(`Docs/aria_dependency_map.md` §4.5)。iPhone を三脚固定し、SO-101 デプロイ用の
俯瞰カメラと同位置/同角度で人間デモを収録する → カメラ姿勢一定 → `c2w = identity`。

収録経路は 2 つ:
- **自作 ARKit アプリ `EgoCaptureApp/`(推奨)** — HumanEgo セッション形式
  (`rgb.png` / `depth.png`(uint16 mm)/ `session_meta.json`)を端末上で**直接**書き出す。
  Python 変換・`pyliblzfse` 不要。zip を AirDrop → 展開して `data/<task>/iphone/` に置くだけ。
- Record3D(有料アプリ)+ `record3d_adapter.py` — 従来経路。`.r3d` を Mac で変換する。

## 構成
| ファイル | 役割 |
|---|---|
| `EgoCaptureApp/` | 自作 ARKit 収録アプリ(Swift/SwiftUI)。RGB + LiDAR 深度 + 信頼度 + 姿勢を取得し、HumanEgo セッション形式 zip を直接出力。`record3d_adapter` 相当の変換を端末上で実施 |
| `record3d_adapter.py` | `.r3d`(RGB + LiDAR深度)→ HumanEgo セッションディレクトリ(`rgb.png` / `depth.png`(uint16 mm) / `session_meta.json`)へ変換 |
| `preview_server.py` | SO-101 URDF + 変換済みセッションをブラウザ(ローカルポート)でプレビューするローカルHTTPサーバ |
| `viewer/index.html` | three.js + urdf-loader による SO-101 URDF 描画・関節GUI・収録点群オーバレイ |
| `test_record3d_adapter.py` | 合成 `.r3d` による変換のセルフテスト(ハードウェア不要) |

## セットアップ(MacBook, データ収集用)
```bash
cd HumanEgo
uv venv .venv-iphone --python 3.12
uv pip install --python .venv-iphone/bin/python -r iphone/requirements.txt
```

## 自作 ARKit アプリ `EgoCaptureApp/`(推奨経路)

### ビルド(Mac, Xcode 16+ / iOS 17+)
```bash
cd HumanEgo/iphone/EgoCaptureApp
xcodegen generate            # EgoCapture.xcodeproj を生成(brew install xcodegen)
open EgoCapture.xcodeproj    # Signing で自分の Team を選び、実機(LiDAR 搭載機)へ Run
```
CLI で型チェックだけしたい場合:
```bash
xcodebuild -project EgoCapture.xcodeproj -scheme EgoCapture \
  -sdk iphoneos -destination 'generic/platform=iOS' \
  CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO build
```

### 収録
1. iPhone 16 Pro を三脚で**俯瞰固定**(中央クロスと pitch/roll 表示で真下・水平を合わせる)。
2. `task` 名を入力(例 `grasp_almond`)、必要なら解像度 / `min_conf` / `max_depth` を調整。
3. 赤ボタンで収録開始 → デモ動作 → 停止。停止時に変換が走り、共有シートが開く。
4. `iphone_<task>_NNN.zip` を **AirDrop で Mac** へ(Files アプリ / Finder からも取得可)。

### 収録設定(UI の 6 項目)と推奨値

俯瞰固定・SO-101 grasp 向けの推奨。`ExportSettings`(`SessionWriter.swift`)に対応。

| UI 項目 | 推奨 | 既定 | 理由 |
|---|---|---|---|
| **RGB 形式** | **JPEG** | JPEG | PNG の約 1/6〜1/8・高速。深度は常に可逆 uint16 PNG |
| **縮小** | **1x(最大でも ½)** | 1x | ⚠️ 後述。作業解像度は**行動ラベル(qpos)の精度**にも効く。⅓ は非推奨 |
| **fps 間引き** | **検証は全(30fps)/ スケール時 ½(15fps)** | 全 | ACT は 15fps で十分。フレーム半減 = AirDrop も **ZeroGPU LaMa 時間/コストも半減** |
| **max_depth** | **1.0〜1.2m に下げる** | 3.0m | 俯瞰のワークスペースは <1m。3.0 だと床/背景の深度を拾い**手 EE の z 推定が乱れる** |
| **min_conf** | **1** | 1 | 俯瞰固定なら 1 で安定。2 は厳しすぎて深度欠損が増える |
| **解像度** | **RGB** | RGB | 検出品質優先。深度解像度側に落とすと手検出が粗くなる |

> **⚠️ 「縮小」の注意(README 既述の "ACT は低解像で十分" の補足)**:
> 低解像で十分なのは **観測画像** の話。観測は Mac 側 `to_lerobot.py` が **640×480 へリサイズ**
> するので、端末で下げても最終的な観測解像度は変わらない。一方、作業解像度は同時に
> **MediaPipe 手検出 + LiDAR 深度逆投影 → retarget の行動ラベル(qpos)** にも効くため、
> **下げるとラベル精度だけが削れる**。サイズ削減は主に **fps 間引き** で稼ぐのが、ラベル品質を
> 守りつつ転送/GPU コストを下げる最適点。

**効きどころ**: 縮小と max_depth が最重要。縮小は等倍推奨(ラベル精度)、max_depth は俯瞰なら
絞った方が深度が安定。容量は fps 間引きで落とす。

例: JPEG + 全 + max_depth 1.2 で **3GB 級 → 数百 MB**(縮小せずラベル精度を保ったまま)。
さらに切り詰めるなら fps ½ を追加。出力は `rgb.jpg` になり、Mac 側の reader
(`extract_hand_trajectory` / `preview_server` / `render_overlay_video`)と `ingest.py` は
`rgb.jpg` / `rgb.png` の両方を自動で読む。

### Mac で配置(変換不要)
```bash
cd HumanEgo
mkdir -p data/grasp_almond/iphone
unzip ~/Downloads/iphone_grasp_almond_000.zip -d data/grasp_almond/iphone/
# → data/grasp_almond/iphone/iphone_grasp_almond_000/preprocess/{session_meta.json, all_data/...}
```
あとは下記「3. ブラウザで SO-101 URDF プレビュー」へ(`--session` にこのディレクトリを指定)。

> 出力は `record3d_adapter.convert_r3d_to_session` と同一構造(`source_type:"iphone"`,
> `k` 3x3, `cameras.cam0.c2w=identity`, `dual_arm:false`)。固定俯瞰用に per-frame 姿勢は
> `_capture.poses` / `_capture.transforms` に保存(将来のカメラ↔ロボットキャリブ用)。

## 実機テストの 3 ステップ(Record3D 経路・従来)

### 1. iPhone で 1 件レコード(Record3D アプリ)
- iPhone 16 Pro を三脚で**俯瞰固定**(SO-101 デプロイ時のカメラ位置に合わせる)。
- Record3D で LiDAR モード収録 → `.r3d` を「Share/Export」で MacBook へ転送
  (AirDrop / Files / `Export as .r3d`)。数秒の操作デモ 1 本でよい。

### 2. MacBook で変換
```bash
cd HumanEgo
.venv-iphone/bin/python -m iphone.record3d_adapter \
  --r3d ~/Downloads/<収録>.r3d \
  --out ./data/grasp_almond/iphone/iphone_grasp_almond_000 \
  --rgb_format jpg --frame_stride 1   # 軽量化: --rgb_format jpg(既定) / --frame_stride 2 等
```
→ `.../preprocess/all_data/<idx>/{rgb.jpg|rgb.png, depth.png}` と `session_meta.json` を生成。
`--rgb_format png` で従来どおり可逆 PNG、`--frame_stride N` で fps を 1/N に間引く。

### 3. ブラウザで SO-101 URDF プレビュー
```bash
cd HumanEgo
.venv-iphone/bin/python -m iphone.preview_server \
  --urdf ~/SO-101/maniskill3_env/assets/robot/so101.urdf \
  --session ./data/grasp_almond/iphone/iphone_grasp_almond_000 \
  --port 8723
```
→ ブラウザが自動で `http://127.0.0.1:8723/` を開く。右上スライダで SO-101 の
6 関節を操作、収録シーンの深度点群が重畳表示される。

> SO-101 のみ(軌道なし)の場合は手動関節スライダで姿勢確認のみ。
> 下記「4. 人間動作 → SO-101 Action 変換」を実行すると、ビューアに再生 UI が出て
> 人間動作を SO-101 が追従するアニメ + 収録点群の重畳(robot base frame へ registration
> 適用)が再生できる。

## 4. 人間動作 → SO-101 Action 変換(MediaPipe + LiDAR + IK)

固定俯瞰セッション(camera frame = world frame)から手の EE 軌跡を抽出し、SO-101 の
**関節 Action 軌道**へ変換する 3 段パイプライン:

```bash
cd HumanEgo
# 依存(初回のみ): mediapipe + scipy
uv pip install --python .venv-iphone/bin/python mediapipe scipy
# hand_landmarker.task(初回のみ)
mkdir -p iphone/models && curl -sSL -o iphone/models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

S=./data/grasp_almond/iphone/iphone_grasp_almond_000

# (1) 手 EE+grasp 軌跡抽出 → preprocess/hand_trajectory.json
.venv-iphone/bin/python -m iphone.extract_hand_trajectory --session $S --side auto

# (2) SO-101 関節 Action へ retarget(FK+IK) → preprocess/so101_trajectory.json
.venv-iphone/bin/python -m iphone.retarget_to_so101 --session $S

# (3a) ブラウザで再生確認(再生 UI が出る)
.venv-iphone/bin/python -m iphone.preview_server --session $S \
  --urdf ~/SO-101/maniskill3_env/assets/robot/so101.urdf --port 8723
# (3b) ブラウザを開かずに重ね合わせ検証動画 → preprocess/overlay_<side>.mp4
.venv-iphone/bin/python -m iphone.render_overlay_video --session $S
```

| モジュール | 役割 | 出力 |
|---|---|---|
| `extract_hand_trajectory.py` | MediaPipe Hands(Tasks API)+ LiDAR 深度で手 EE(pinch 中点)位置・wrist 向き・grasp 比を camera frame で時系列抽出。grasp は ratio 分布で自動較正 | `hand_trajectory.json` |
| `retarget_to_so101.py` | URDF から自前 FK 構築、camera→robot 相似変換(M/scale/offset)で軌跡を可達域へ配置、scipy 減衰最小二乗 IK で 5 関節 + gripper を解く | `so101_trajectory.json` |
| `render_overlay_video.py` | registration 適用の収録点群 + FK で描いた SO-101 を各フレーム重ねた検証 mp4 | `overlay_<side>.mp4` |

> **registration**: カメラ↔ロボットの実外部キャリブは無いため、手軌跡の camera frame を
> 相似変換(回転 M + 一様スケール + オフセット)で SO-101 可達域へ写像する。同じ変換を点群にも
> 適用することで「グリッパが収録シーン内の手位置を追う」重ね合わせが成立する(スケールは実寸ではない)。
> `--scale` / `--offset` / `--max_reach` / `--w_orient` で調整可。両手が写る作業でも SO-101 は
> 単腕なので `--side`(既定 auto)で片手を選ぶ。

## 5. ACT 学習用「腕なし観測 rgb_WoArm」の生成(inpaint)

学習画像に人間の腕が写ると展開時(SO-101 の腕)との見た目差がポリシーの誤手がかりになる(domain
gap)。HumanEgo は腕を inpaint で消した `rgb_WoArm` 系をポリシー入力にする(`IMG_NAME =
rgb_WoArm_WArmObjKpts.png`, Aria は `Lama.py` + DINOSAM マスク)。iPhone フォークでは**マスク源を
MediaPipe Hands に差し替え**た:

```bash
.venv-iphone/bin/python -m iphone.inpaint_arm --session $S --save_mask
# → 各 all_data/<idx>/rgb_WoArm.jpg、QA: preprocess/woarm_qa.png(原画|マスク|除去後)
```

| モジュール | 役割 | 出力 |
|---|---|---|
| `inpaint_arm.py` | MediaPipe Hands の両手 21 点から「手の凸包 + 手首→身体側の前腕ウェッジ」を union したマスクを作り、腕を inpaint で除去 | `rgb_WoArm.jpg`(各フレーム) |

- **マスク方式**: 俯瞰一人称では MediaPipe Pose が不安定(肩が画面外)なため不採用。検出が堅牢な
  Hands から手＋前腕を被覆。`--dilate_px` でマスク膨張、`--num_hands` で両手対応。
- **inpaint バックエンド**: 既定 `cv2`(Telea, モデル不要・オフライン・机が一様なら実用十分)。
  高品質が要るなら `--backend lama`(LaMa ONNX, `preprocess/Lama.py`, CUDA の Vast.ai 推奨)。
- ACT 観測としては `rgb_WoArm` を画像入力、`so101_trajectory.json` の qpos を state/action ラベルに
  使う。HumanEgo の `_WArmObjKpts`(キーポイント重畳)を足すのは更に次段。

## 設計メモ
- `--target` (既定 `rgb`): 作業解像度。`rgb`=RGB解像度・深度をアップサンプル(検出品質優先)/
  `depth`=深度解像度・K再スケール / `WxH`=任意。
- 深度は `.depth`(LZFSE float32 メートル)→ uint16 ミリメートル PNG(DepthLifter が要求)。
- `--min_conf`(既定1)で低信頼 LiDAR 画素、`--max_depth_m`(既定3.0)で遠景を無効化。
