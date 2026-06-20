# HumanEgo データ収集スケーリング・パイプライン 設計書

> 作成: 2026-06-01。本書は **設計のみ**(実装は未着手)。`/clear` 後の再開起点。
> 前提文脈は `Docs/HANDOFF_iphone_retarget.md`(F/S 完了済みの単一セッション変換パイプライン)。
> 本書はそれを **無人/数十件バッチ** で回すためのスケーリング層を設計する。

---

## 0. ゴールと確定事項

**ゴール**: 「iPhone 収集 → MacBook で変換 → HF アップロード → まとめてプレビュー」を、
**Claude Code の介在ゼロ**で回す。人間の介入はブラウザ上の ✓/✗ だけ。

**ユーザー確定事項(2026-06-01 のヒアリング)**:

| 論点 | 決定 |
|---|---|
| QA 方式 | **バッチ contact sheet**(数十件の overlay 動画 + メトリクスを 1 画面に並べ、人がまとめて採否) |
| HF 形式 | **LeRobot dataset 形式へ変換**(ACT 学習が直接読める) |
| inpaint バックエンド | **HF Space ZeroGPU(H200) で LaMa**。プレビュー GUI と同居 |
| Mac 側 ingest 起動 | **1 コマンドバッチ**(`make ingest`。watch 全自動は採らない) |
| LeRobot 変換タイミング | **Space 上で inpaint 直後に**(✓採用→GPU inpaint→そのまま parquet 化→push) |
| 本書の位置づけ | **設計書だけ先に**。実装は本書承認後 |

**核心の順序設計**: contact sheet で **人が採否 → 合格セッションだけ GPU inpaint**。
不合格データに ZeroGPU クォータを使わない(後述 §6 のクォータ事情のため必須)。

---

## 1. アーキテクチャ全体図

```
[iPhone 16 Pro] EgoCaptureApp が端末で **セッション zip** を直接書き出し
   │  (zip 中身 = preprocess/all_data/<idx>/{rgb.jpg,depth.png} + session_meta.json)
   │  AirDrop / Files で Mac の inbox/ へ
   ▼
┌─[MacBook M3]──────────────────────────────────────────────────────┐
│  make ingest   (CPU のみ・Claude 介入なし・1 コマンドで全未処理を処理) │
│    1) zip 展開のみ(既に session 形式。record3d_adapter は不要)        │
│       ※ レガシー: 市販 Record3D の .r3d だけ record3d_adapter で変換   │
│    2) extract_hand_trajectory → hand_trajectory.json               │
│    3) retarget_to_so101       → so101_trajectory.json (IK)         │
│    4) render_overlay_video    → overlay_<side>.mp4                 │
│    5) collect_metrics         → metrics.json (既存 JSON の集約)      │
│    6) hf upload  (inpaint 前の "raw" セッションを push)              │
└────────────────────────────────────────────────────────────────────┘
   ▼
[HF Dataset: YUGOROU/humanego-so101-raw]   ← 中間置き場(inpaint 前)
   ▲ status.json で各セッションの状態管理(new/approved/inpainted/done/rejected)
   │
   ▼
┌─[HF Space (ZeroGPU): YUGOROU/humanego-qa]  gradio・どこからでもブラウザ─┐
│  ① contact sheet : raw repo の全 new セッションを                      │
│       overlay.mp4 + メトリクス表(検出率/IK誤差/grasp較正/frames) で一覧 │
│  ② 人が ✓(approve) / ✗(reject) を数十件まとめてクリック               │
│  ③ ✓ → @spaces.GPU で LaMa inpaint(フレームをチャンク分割実行)        │
│  ④ inpaint 済み rgb_WoArm を使い LeRobot parquet 化 → push           │
│       status.json を done に更新                                      │
└──────────────────────────────────────────────────────────────────────┘
   ▼
[HF Dataset: YUGOROU/humanego-so101-lerobot]   ← ACT 学習が直接読む最終形
```

**介入点は ② の ✓/✗ のみ。** ①③④⑤⑥ と Mac の 1〜4 は全自動。

---

## 2. リポジトリ / Space 構成(新規作成物)

| 名前 | 種別 | 役割 | 可視性 |
|---|---|---|---|
| `YUGOROU/humanego-so101-raw` | HF Dataset | inpaint 前セッション置き場 + `status.json` で状態管理 | private 推奨 |
| `YUGOROU/humanego-so101-lerobot` | HF Dataset | ACT 学習用 LeRobot 形式(最終形) | private 推奨 |
| `YUGOROU/humanego-qa` | HF Space(ZeroGPU/gradio) | contact sheet + GPU inpaint + LeRobot 変換 | private(自分だけ) |
| ローカル `~/SO-101/human-robot/HumanEgo/inbox/` | ディレクトリ | EgoCapture **zip**(本命)/ 展開済み dir / .r3d(レガシー)の投入口(git 管理外) | — |
| ローカル `Makefile` or `iphone/pipeline/` | コード | `make ingest` 等の駆動 | リポジトリ内 |

> Space 数は PRO で 10 個まで。1 Space に QA GUI と inpaint を同居させるので問題なし。

---

## 3. ステージ別データスキーマ

### 3.1 raw repo 内の 1 セッション(`sessions/<session_id>/`)
```
sessions/iphone_grasp_almond_001/
  all_data/<idx:05d>/rgb.jpg          # 観測 RGB(inpaint 前。腕が写っている)
  all_data/<idx:05d>/depth.png        # uint16 mm(LaMa では未使用だが将来用に保持)
  preprocess/hand_trajectory.json     # 既存スキーマ(§3.3)
  preprocess/so101_trajectory.json    # 既存スキーマ(§3.3)。★これが Action の源
  preprocess/overlay_<side>.mp4       # contact sheet 表示用
  preprocess/metrics.json             # ★新規(§3.2)。contact sheet の表の素
  meta.json                           # session_id, task_label, source .r3d名, fps, n_frames, created_at
```
> inpaint 後に Space が `all_data/<idx>/rgb_WoArm.jpg` を **同じ repo に書き戻す**(LeRobot 化で参照)。

### 3.2 `metrics.json`(新規・contact sheet の 1 行になる)
**新規計算は不要。既存 2 JSON からの集約だけ**で組める:

| フィールド | 出所 | 意味・しきい値の目安 |
|---|---|---|
| `session_id` | meta | |
| `n_frames` | so101.`n_frames` | |
| `fps` | so101.`fps` | |
| `side` | so101.`side` | 採用した手 |
| `detect_rate` | hand.`n_detected` / `n_frames` | 手検出率。**< 0.85 で要注意** |
| `detect_span` | hand.`detect_span` | 検出の始端/終端フレーム |
| `ik_err_median_mm` | so101.`ik_pos_err_mm.median` | **> 8mm で要注意** |
| `ik_err_p95_mm` | so101.`ik_pos_err_mm.p95` | **> 20mm で要注意** |
| `ik_err_max_mm` | so101.`ik_pos_err_mm.max` | 外れフレーム検出 |
| `grasp_p10` / `grasp_p90` | so101.`frames[].grasp` の分位 | grasp 較正の開閉レンジが妥当か |
| `reg_scale` / `reg_extent_m` | so101.`registration` | 相似変換の妥当性 |
| `qpos_jerk_max` | so101.`frames[].qpos` の 2 階差分 max | **新規計算**。軌道の暴れ検出(ACT 学習を壊す外れ) |
| `flags` | 上記しきい値判定の配列 | contact sheet で赤バッジ表示 |

> `qpos_jerk_max` のみ新規計算(qpos 列の数値微分)。他は読み出すだけ。

### 3.3 既存 JSON スキーマ(`iphone/` が既に出力。再掲・確認済み)
```
hand_trajectory.json : {session, n_frames, fps, side, k(内部参照),
                        detect_span[2], n_detected, frames[...]}
so101_trajectory.json: {session, n_frames, fps, side, joint_names[6], joint_limits[6][2],
                        registration{scale,extent,offset,...}, ik_pos_err_mm{mean,median,p95,max},
                        frames[{frame, qpos[6], ee_target[3], ee_pos_fk[3], pos_err_mm, grasp}]}
```

### 3.4 `status.json`(raw repo ルート・状態機械)
```json
{
  "iphone_grasp_almond_001": {"state": "new",       "updated_at": "..."},
  "iphone_grasp_almond_002": {"state": "approved",  "updated_at": "..."},
  "iphone_grasp_almond_003": {"state": "done",      "lerobot_episode": 12},
  "iphone_grasp_almond_004": {"state": "rejected",  "reason": "detect_rate 0.61"}
}
```
状態遷移: `new → (✓)approved → inpainted → done` / `new → (✗)rejected`。
Mac ingest は新規セッションを `new` で追記。Space が以降を更新。**唯一の同時編集リスク点**なので
Space 側で「読み→更新→commit」を直列化(gradio の単一ワーカーなら自然に直列)。

### 3.5 LeRobot dataset(最終形・`humanego-so101-lerobot`)
LeRobotDataset(現行フォーマット)。1 セッション = 1 episode。
```
features = {
  "observation.images.top": {dtype:"video", shape:[H,W,3], names:["height","width","channel"]},
  "observation.state":       {dtype:"float32", shape:[6], names: joint_names},   # qpos[t]
  "action":                  {dtype:"float32", shape:[6], names: joint_names},   # §7 で定義
}
robot_type = "so101", fps = セッションの fps, task = meta.task_label
```
- 画像は **rgb_WoArm.jpg**(腕除去後)を使用。カメラ名は `top`(俯瞰固定のため)。
- `observation.state` = `qpos[t]`(6 関節、6 列目 gripper)。
- `action` の定義は §7 参照(absolute joint target, `qpos[t+1]`)。
- 検出が無い区間(`detect_span` 外)は episode から除外 or マスク。**既定は span 内のみ採用**。

---

## 4. スクリプト責務一覧

### 4.1 新規(Mac 側 `iphone/pipeline/`)
| スクリプト | 入力 | 出力 | 責務 |
|---|---|---|---|
| `ingest.py` | `inbox/`(zip / dir / .r3d) | raw repo へ push | **連鎖ドライバ**。zip は展開のみ(record3d 不要)、.r3d だけ record3d_adapter。以降 extract→retarget→overlay→metrics、`status.json` に `new` 追記、hf upload。冪等。エラーは per-session で握り潰し次へ |
| `collect_metrics.py` | 既存 2 JSON | `metrics.json` | §3.2 の集約 + `qpos_jerk_max` 計算 + flags 判定 |
| `Makefile` の `ingest` ターゲット | — | — | `.venv-iphone/bin/python -m iphone.pipeline.ingest --inbox inbox/ --repo YUGOROU/humanego-so101-raw` |

### 4.2 新規(Space 側 `space/`)
| ファイル | 責務 |
|---|---|
| `app.py` | gradio。contact sheet(Gallery/DataFrame)+ ✓/✗ ボタン + 「採用分を処理」ボタン |
| `inpaint_gpu.py` | `@spaces.GPU(duration=…)` で LaMa 推論。**フレームをチャンク分割**(§6) |
| `to_lerobot.py` | inpaint 済みセッション → LeRobotDataset.add_frame/save_episode → push |
| `repo_state.py` | raw/lerobot repo と status.json の read/update/commit(直列化) |
| `requirements.txt` | gradio, spaces, huggingface_hub, lerobot, onnxruntime-gpu(LaMa), opencv |

### 4.3 既存(再利用・改変最小)
`record3d_adapter.py` / `extract_hand_trajectory.py` / `retarget_to_so101.py` /
`render_overlay_video.py` / `inpaint_arm.py`(LaMa backend は Space へ移植) は
**CLI そのまま** `ingest.py` から `subprocess` or import 呼び出し。引数は §HANDOFF_iphone_retarget §3 のとおり。

---

## 5. 介入フローと運用

**日常運用(Claude 不要)**:
1. iPhone で数本撮る → AirDrop で Mac の `inbox/` へ
2. Mac で `make ingest`(無人。数十本でも放置)
3. ブラウザで `humanego-qa` Space を開く → contact sheet で overlay を流し見、メトリクス赤バッジを見て ✓/✗
4. 「採用分を処理」ボタン → GPU inpaint → LeRobot push まで自動
5. ACT 学習側は `humanego-so101-lerobot` を読むだけ

**Claude を呼ぶのはどういう時か**: パイプライン自体の改修(新タスク種別、tooltip retarget §HANDOFF_iphone_retarget §7、しきい値調整)。**データ 1 件ごとには呼ばない**。

---

## 6. ZeroGPU 設計詳細(フィージビリティの肝)

**ZeroGPU 実制約(2026-05 時点・HF docs 確認済み)**:
| 項目 | 値 |
|---|---|
| ハードウェア | **NVIDIA H200 スライス**(注: "RTX Pro 6000 Blackwell" ではない。Blackwell 専有が要るなら別途有料 GPU Space) |
| 1 コール上限 | 既定 60 秒、`@spaces.GPU(duration=N)` で延長(数分) |
| 日次クォータ | PRO **40 分/日**、超過は **$1 / 10 分** のクレジット |
| Space 数 | PRO 10 個 |

**設計含意**:
- **951 フレームを 1 コールで回せない**。LaMa を **チャンク分割**(例 200 frame/コール ×複数)し、
  各コールに `@spaces.GPU(duration=)` を frame 数比例で設定。短い duration はキュー優先度も上がる。
- **クォータ節約のため inpaint は approved 限定**(本設計の核)。
- **コスト見積**: LaMa@H200 ~0.1–0.3s/frame(512px)→ 951 frame ≈ 2–5 分/セッション。
  → 無料 40 分枠で **~8–15 本/日**。数十本まとめると **$2–4 程度のクレジット**。
  事前に reject で落とせば実消費はさらに減る。
- **代替案(将来)**: クォータが重ければ Vast.ai RTX 4090 で LaMa バッチ(§HANDOFF_iphone_retarget の Lama.py)に退避。Space は QA GUI 専用にできる(疎結合に作っておく)。

---

## 7. LeRobot 変換仕様(要設計判断の明文化)

- **observation.state[t] = qpos[t]**(6 次元、6 列目 gripper 角)。
- **action[t] = qpos[t+1]**(absolute joint target)。最終フレームは `action = qpos[t]` で埋める。
  - 根拠: ACT は「観測 t を見て次に取る関節目標」を学ぶ。本データは開ループ運動学 retarget なので
    実機トルク/速度実現性は未保証(§HANDOFF_iphone_retarget §4)。delta action ではなく absolute を採用。
  - **要検証**: 実機 ACT 学習で `qpos[t+1]` か `qpos[t]`(同時)かどちらが安定するか。1 セッションで両方試す。
- **採用区間**: `detect_span` の内側のみ(手未検出フレームは IK が warm-start 引き摺りで不正確)。
- **task ラベル**: `meta.task_label`(例 "pick almond and place in bowl")。Space で編集可能にしておくと吉。
- **画像**: `rgb_WoArm.jpg`。dtype は `video`(LeRobot が ffmpeg エンコード)推奨。

---

## 8. 実装フェーズ分解(本書承認後の着手順)

> ユーザー選好: 手元で動くものを先に固める(Mac パイプライン → Space の順)。

- **Phase A — Mac ingest(無人連鎖)**
  - A1 `collect_metrics.py`(既存 JSON 集約 + jerk + flags)。単体で既存セッションに対し検証。
  - A2 `ingest.py`(1〜5 連鎖、冪等、per-session try/except)。inbox に既存 .r3d で実走。
  - A3 hf upload + `status.json` 追記。`make ingest` 化。**raw repo 作成**。
  - 完了条件: `make ingest` で raw repo に 1 セッションが metrics 付きで上がる。
- **Phase B — Space QA GUI(GPU なしで先に)**
  - B1 gradio contact sheet(raw repo 読み、overlay + metrics 表、赤バッジ)。
  - B2 ✓/✗ → `status.json` 更新(直列化)。**この時点で inpaint はまだダミー**。
  - 完了条件: ブラウザで採否が status に反映される。
- **Phase C — GPU inpaint 統合**
  - C1 `inpaint_gpu.py`(LaMa ONNX + `@spaces.GPU` + チャンク分割)。rgb_WoArm を raw repo へ書き戻し。
  - C2 approved 限定実行 + クォータ計測ログ。
- **Phase D — LeRobot 変換 + push**
  - D1 `to_lerobot.py`(§7 仕様)。**lerobot repo 作成**。inpaint 直後に呼ぶ。
  - D2 status を done に。LeRobot dataset を 1 episode ロードして ACT 学習側で疎通確認。
- **Phase E — 通し & ドキュメント**
  - 実 iPhone 新規 1 本を AirDrop→`make ingest`→Space ✓→lerobot repo まで通す。本書を更新。

---

## 9. リスク・未決事項

| # | リスク/未決 | 対応方針 |
|---|---|---|
| R1 | ZeroGPU クォータ超過コスト | approved 限定 inpaint で抑制。重ければ Vast.ai LaMa へ退避(疎結合設計) |
| R2 | `status.json` 同時編集衝突 | Space 単一ワーカーで read→update→commit を直列化。Mac は append のみ |
| R3 | LaMa ONNX が ZeroGPU(CUDA)で動くか | onnxruntime-gpu の provider 確認。不可なら torch 版 LaMa or simple-lama-inpainting |
| R4 | action = t+1 vs t の学習安定性 | §7 のとおり実機 ACT で両方試す(本パイプラインの外、学習側の実験) |
| R5 | depth.png をアップロードするとサイズ増 | LaMa は RGB のみ使用。raw repo に depth を**上げるか選択制**に(将来 3D 用に保持 or 破棄) |
| R6 | カメラ移動セッション(手持ち) | 現状 camera 固定前提。手持ちは `_capture.transforms` で world 登録が要る(§HANDOFF_iphone_retarget §4・未実装)。ingest で固定判定し非固定は flag |
| R7 | 大容量 .r3d の AirDrop/転送 | JPEG+間引きエクスポート(実装済・実機未検証 §HANDOFF_iphone_retarget §5)で削減。実機検証が前提 |

---

## 9.5 実装ノート(as-built / 2026-06-01)

Phase A〜D を実装・デプロイ済み。設計との差分と検証状況:

**実装物**
- Mac 側: `iphone/pipeline/{collect_metrics,ingest}.py` + `Makefile`(`make ingest`)。
  `.venv-iphone` に `huggingface_hub` を追加済み。
- Space 側: `space/{app,repo_state,inpaint_gpu,arm_mask,to_lerobot}.py` + `requirements.txt` + `README.md`
  + `models/hand_landmarker.task`。HF Space **`YUGOROU/humanego-qa`**(gradio/ZeroGPU `zero-a10g`,
  private, secret `HF_TOKEN` 設定済み)へデプロイ。
- raw repo **`YUGOROU/humanego-so101-raw`** 作成済み(status.json 初期化済み)。
- lerobot repo **`YUGOROU/humanego-so101-lerobot`** は Space の初回 push 時に自動 create。

**設計との差分**
- repo 内レイアウトはローカルを忠実にミラー: `sessions/<sid>/preprocess/all_data/<idx>/rgb.jpg`
  + `sessions/<sid>/preprocess/{*.json,overlay_*.mp4}` + `sessions/<sid>/meta.json`
  (§3.1 の図は all_data を session 直下に描いたが、実態は preprocess 配下)。
- depth.png は ingest で**既定除外**(`--include-depth` で含める。R5 を既定 OFF で確定)。
- `to_lerobot.convert_and_push` に `frame_limit`(episode 長上限/検証用)を追加。
- LeRobot features の shape は**必ず tuple**で渡す(lerobot 0.4.4 の `validate_frame` が
  `value.shape`(tuple)と厳密比較し、list `[6]` だと `(6,) != [6]` で弾く)。
- LeRobot 画像は全セッション **640×480 固定リサイズ**(共有 dataset の features 統一のため。
  `LEROBOT_IMG_W/H` で変更可)。

**検証済み**
- `collect_metrics`: 既存セッションで metrics.json 生成(detect_rate 0.92 / IK median 3.05mm / clean)。
- ingest の push 半分: 合成セッションで raw repo へ実 push → depth 除外・rgb 含む・status.json 往復
  (state=new)を実リポジトリで確認(テスト痕跡は削除済み)。
- `to_lerobot`: 実セッション 24 frame をローカル変換 → features 正(top video[480,640,3] /
  state,action float32[6])・video エンコード・parquet/stats/tasks 生成・robot_type so101 を確認。
- `arm_mask`: 実フレームで 2 手検出・マスク被覆 8.54% を確認(Phase C の CPU 半分)。

**未検証(環境依存・要実機/Space)**
- ingest の CPU 連鎖(extract→retarget→overlay)は **EgoCapture zip を模擬した自己整合
  テスト zip で全段通過を確認済み**(zip 展開→record3d スキップ→detect_rate 1.0/clean)。
  実機 zip での通しは未走(Phase E)。
- GPU LaMa inpaint は ZeroGPU 上でのみ実行可(`simple-lama-inpainting`)。Space 稼働後に
  ブラウザから approve して実走確認する。
- LeRobot 動画**読み戻し**は Mac ローカルでは torchcodec が ffmpeg dylib を読めず失敗するが、
  これは macOS 固有で **Linux の Space では無関係**(書き込み側は検証済み)。

**入口の確定(重要)**: EgoCaptureApp(`iphone/EgoCaptureApp/Sources/SessionWriter.swift`)は
端末上で `preprocess/all_data/<idx>/{rgb.jpg,depth.png}` + `session_meta.json`(`_capture` に
poses/transforms 込み)を直接書き、最後に **`<sessionName>.zip` に固めて共有**する。`.r3d` は
作らない。よって inbox に置くのは **EgoCapture の zip**(record3d_adapter は通さない)。
`record3d_adapter.py` は市販 Record3D アプリの `.r3d` 専用のレガシー入口として残す。

**次の実走手順(ユーザー)**
1. iPhone EgoCaptureApp で 1 本撮影 → 共有された **zip** を AirDrop で `HumanEgo/inbox/` へ
2. `make ingest` → raw repo に new で上がる
3. `YUGOROU/humanego-qa` Space をブラウザで開く → contact sheet で ✓ → 自動で inpaint+LeRobot push
4. `YUGOROU/humanego-so101-lerobot` を ACT 学習で読む

---

## 10. 参照
- 前段(単一セッション変換): `Docs/HANDOFF_iphone_retarget.md`
- 既存モジュール: `iphone/{record3d_adapter,extract_hand_trajectory,retarget_to_so101,render_overlay_video,inpaint_arm}.py`
- ZeroGPU: https://huggingface.co/docs/hub/spaces-zerogpu
- LeRobot dataset: https://github.com/huggingface/lerobot
- 自動メモリ: `~/.claude/projects/-Users-yugoito-SO-101/memory/`
