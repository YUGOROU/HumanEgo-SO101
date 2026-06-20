# HumanEgo iPhone → SO-101 retarget 引継書

> 最終更新: 2026-05-31。`/clear` 後の再開用。これ単体で文脈を復元できるように書いてある。
> 旧 `Docs/HANDOFF.md` は Phase 0(Aria 依存解析)の依頼書。本書はその後に実装した
> 「人間の手の動き → SO-101 関節 Action 変換 + ACT 学習データ化」の進捗。

---

## 0. ゴールと現状サマリ

**達成済み**: iPhone 固定俯瞰セッション(`data/iphone_grasp_almond_000`)を
**SO-101 の関節 Action 軌道**(951 フレーム × [5関節+gripper])へ変換し、ブラウザの
プレビュービューアで「SO-101 が人間動作を追従＋収録シーンを重畳」した**動画として再生確認**できる。
さらに ACT 学習に向けて **エクスポート高速化(JPEG)** と **人間の腕除去(rgb_WoArm)** を実装済み。

この3つは完了:
1. ✅ 人間動作 → 関節 Action 変換 + ビューア動画オーバレイ
2. ✅ iPhone エクスポート高速化(RGB→JPEG + 縮小 + fps間引き)
3. ✅ ACT 用「腕なし観測」生成(MediaPipe マスク + inpaint)

**未着手の次段**: ④ ツールを持つタスク(包丁等)の tooltip retarget、⑤ 実機での新形式(rgb.jpg)通し確認。

---

## 1. 環境

- 作業ルート: `~/SO-101/human-robot/HumanEgo`
- Python env: **`HumanEgo/.venv-iphone`(uv, Python 3.12)**。`uv run` ではなく
  `.venv-iphone/bin/python` を直接叩く運用。導入済み: numpy, opencv-python, pyliblzfse,
  **mediapipe 0.10.35**(Tasks API のみ。legacy `mp.solutions` は無い), **scipy**, matplotlib。
- 別 env: `~/SO-101/.venv`(py3.10, mani_skill/sapien/torch) は触っていない。
- MediaPipe モデル: `iphone/models/`
  - `hand_landmarker.task`(必須・使用中)
  - `pose_landmarker.task`(DL 済みだが**不使用**: 俯瞰一人称で不安定だったため)
- URDF: `~/SO-101/maniskill3_env/assets/robot/so101.urdf`(+ `meshes/*.stl`)
- ffmpeg, node は PATH にあり。

---

## 2. 対象セッションの事実(重要)

`data/iphone_grasp_almond_000`:
- 951 フレーム, 30fps, 1920×1440, `source_type: iphone`, `dual_arm: false`。
- 名前は almond だが**中身は包丁で葉物(大葉?)を切る両手作業**(俯瞰一人称)。
- **カメラはほぼ完全固定**(並進 std 0.1mm, 全行程 26mm, 回転計 1.8°)→ `camera frame = world frame`
  (`cameras.cam0.c2w = identity`)で扱える。per-frame 姿勢 `_capture.transforms`/`_capture.poses`
  は存在するが**未使用**(固定なので不要)。
- 各 `all_data/<idx:05d>/` に `rgb.png` + `depth.png`(uint16 mm)。
  inpaint 実行後は `rgb_WoArm.jpg` も入っている。

---

## 3. 実装したパイプライン(`iphone/` の新規モジュール)

順に実行する。`$S` をセッションディレクトリに。

```bash
cd ~/SO-101/human-robot/HumanEgo
S=./data/iphone_grasp_almond_000
URDF=~/SO-101/maniskill3_env/assets/robot/so101.urdf

# (1) 手 EE+grasp 軌跡抽出(MediaPipe Hands + LiDAR深度) → preprocess/hand_trajectory.json
.venv-iphone/bin/python -m iphone.extract_hand_trajectory --session $S --side auto

# (2) SO-101 関節 Action へ retarget(自前FK + scipy IK) → preprocess/so101_trajectory.json
.venv-iphone/bin/python -m iphone.retarget_to_so101 --session $S

# (3) ブラウザで再生確認(再生UIが出る)
.venv-iphone/bin/python -m iphone.preview_server --session $S --urdf $URDF --port 8723
#    ブラウザ http://127.0.0.1:8723/ → 右上GUI「▶ 人間動作 → SO-101 Action 再生」

# (3') ブラウザ無しの検証動画 → preprocess/overlay_<side>.mp4
.venv-iphone/bin/python -m iphone.render_overlay_video --session $S

# (4) ACT用 腕除去観測 → 各 all_data/<idx>/rgb_WoArm.jpg + preprocess/woarm_qa.png
.venv-iphone/bin/python -m iphone.inpaint_arm --session $S --save_mask
```

| モジュール | 役割 | 出力 | 検証済み結果 |
|---|---|---|---|
| `extract_hand_trajectory.py` | Hands(両手検出→side選択)+ depth逆投影で手EE(thumb/index中点)位置・wrist向き・grasp比を camera frame で時系列化。grasp は ratio の p10/p90 で自動較正 | `hand_trajectory.json` | Left手 872/951検出, span 44..928 |
| `retarget_to_so101.py` | URDFを汎用パースしFK構築、camera→robot 相似変換(M/scale/offset)で軌跡を可達域へ配置、減衰最小二乗IK(scipy, 関節リミット, warm-start)で qpos を解く。grasp→gripper角 | `so101_trajectory.json`(951×6関節) | IK位置誤差 **median 3.0mm / mean 4.5mm**(w_orient=0.03) |
| `preview_server.py` + `viewer/index.html` | three.js+urdf-loader。`/trajectory.json` と registration適用点群を配信、ビューアに再生/スクラブ/速度UI | (サーバ) | フルロード確認済 |
| `render_overlay_video.py` | registration適用点群 + FKで描いたSO-101 を重畳した検証mp4 | `overlay_<side>.mp4` | 3フレーム目視で追従確認 |
| `inpaint_arm.py` | Hands両手21点→「手凸包+前腕ウェッジ」マスク→cv2.inpaintで腕除去 | `rgb_WoArm.jpg` | 886/951マスク適用, QA目視OK |

### 既存生成物(再実行不要、`data/iphone_grasp_almond_000/preprocess/`)
- `hand_trajectory.json` / `so101_trajectory.json` / `overlay_Left.mp4` / `woarm_qa.png`
- `all_data/*/rgb_WoArm.jpg`(951枚)

---

## 4. 重要な技術判断・前提(必読)

- **HumanEgo policy の action は手EE軌道(単腕10D=pos3+rot6d+grasp1)であって関節角ではない**。
  SO-101 へは IK retarget が必須。これが調査の核心結論。
- **registration は実キャリブではない**。camera↔robot の外部キャリブが無いので、手軌跡を
  相似変換(回転 `M_CAM_TO_ROBOT` + 一様スケール + オフセット)で SO-101 可達域へ押し込んでいる。
  動きの「形」は忠実(IK 3mm)だが**絶対スケール/位置は任意**。点群にも同じ変換を適用して
  重ね合わせを成立させている。`--scale`/`--offset`/`--max_reach`/`--w_orient` で調整。
- **camera固定が前提**。手持ち撮影だと camera frame が一貫しないので、その場合は
  `_capture.transforms`(per-frame ARKit c2w)で world 登録する拡張が必要(未実装)。
- **単腕**。両手映っても SO-101 は単腕 → `--side`(既定 auto=検出多い手, 今回 Left)。
- **MediaPipe Pose は俯瞰一人称で不安定**(肩が画面外)。腕マスクは Hands ベースのウェッジで作る。
- **cv2 inpaint は塗りがスメアする**。本番品質は `--backend lama`(`preprocess/Lama.py`, ONNX, CUDAのVast.ai)。
- これは**運動学 retarget であって学習方策ではない**。衝突/速度/把持実現性は未チェックの開ループ。

---

## 5. エクスポート高速化(実装済み・実機未検証)

`iphone/EgoCaptureApp/`(Swift, iOS)を改修。**`xcodebuild -sdk iphoneos ... CODE_SIGNING_ALLOWED=NO build`
は BUILD SUCCEEDED**。ただし**実機での挙動は未確認**。

- RGB を **JPEG 出力(既定)** に(PNG比 約1/6〜1/8)。深度は常に可逆 uint16 PNG。
- 収録UIに **RGB形式(JPEG/PNG) / 縮小(1x/½/⅓) / fps間引き(全/½/⅓)** を追加(`ExportSettings`)。
- `record3d_adapter.py` にも `--rgb_format jpg`(既定) / `--jpeg_quality` / `--frame_stride` 追加。
- **Mac側 reader 3本(extract/preview/render)+ inpaint は `rgb.jpg`/`rgb.png` 両対応**(resolver化)。
- 効果見込み: JPEG+½+fps½ で **3GB級 → ~60MB**。

実機ビルド手順: `cd iphone/EgoCaptureApp && open EgoCapture.xcodeproj` → Signing で自分のTeam選択
→ 実機(LiDAR機)へ Run。`xcodegen` 再生成は不要(新規ファイル追加していない)。

---

## 6. ACT 学習への接続

| ACT が要るもの | 供給元 |
|---|---|
| 画像観測(人間の腕なし) | `rgb_WoArm.jpg`(inpaint_arm.py) |
| state / action(関節 qpos) | `so101_trajectory.json` の qpos(retarget) |

HumanEgo は `IMG_NAME = rgb_WoArm_WArmObjKpts.png`(腕除去 + 腕/物体キーポイント重畳)を入力にする。
今回は `rgb_WoArm` まで。`_WArmObjKpts`(キーポイント重畳)を足すのは次段。

---

## 7. 次にやる候補(優先順は要相談)

1. **④ ツールを持つタスクの retarget**(包丁等): pinch ではなく **ツール先端の軌跡**を対象に。
   ロボットも同ツール把持・grasp固定、`tooltip = wrist_pose · T_手→刃先`(剛体仮定で先端オフセット)。
   `AriaPhases` の「把持フェーズ/使用フェーズ」分割が効く。向き拘束(`w_orient`)を上げる必要。
2. **⑤ 実機で新形式(rgb.jpg)を1本撮って通し確認**(上記 §3 を新セッションで回すだけ)。
3. 本番データの **LaMa 高品質 inpaint**(Vast.ai)。
4. `_WArmObjKpts` キーポイント重畳の追加。
5. 手持ち撮影対応(`_capture.transforms` で world 登録)。

---

## 8. 注意・運用メモ

- プレビューサーバはバックグラウンド起動だった。再開時は再起動: §3 の (3)。
  ログを見たいときは `iphone/preview_server.py` の `log_message` が stderr 出力する状態(デバッグ用に有効化済み)。
- ビューアの既知の落とし穴: `index.html` の `stepPlayback` は `playbackReady` ガードで初期化中の
  TDZ を回避している(モジュール初期化中に `animate()` が同期実行されるため)。ここを壊すと「初期化中…」で固まる。
- iOS の SourceKit は macOS 上で UIKit/クロスファイル型を「Cannot find」と誤検出する。
  真の検証は `xcodebuild`。
- 自動メモリにも要約あり: `~/.claude/.../memory/project_humanego_iphone_retarget.md`。
- 詳細手順は `iphone/README.md` §1〜5。
