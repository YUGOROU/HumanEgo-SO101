# GYOZA 学習ポリシー戦略 — ACT プルーフ → SmolVLA 移行（決定記録）

> 確定日: 2026-06-01。HumanEgo iPhone→SO-101 で集めるデータを「何の学習に使うか」の方針決定。
> 関連: `Docs/HANDOFF_iphone_retarget.md`（収集パイプライン実装）, `Docs/HANDOFF_scaling_pipeline.md`（無人収集）。
> 自動メモリ: `project_humanego_iphone_retarget`, `project_humanego_scaling_pipeline`。

---

## 0. TL;DR（決定事項）

- **段階分離で進む**。まず **ACT 1タスクで実機プルーフ** → その後 **SmolVLA 450M（言語条件・多タスク）へ移行**。
- 移行の動機は **連続スキルパラメータ**（「強く混ぜる / ゆっくり混ぜる」）。これは **ACT が構造的に苦手で VLA が活きる**領域。
- 連続値の表現は **言語バケット**（`gently` / `normally` / `vigorously`）で確定。真のスカラー条件(0–1)は将来拡張。
- ラベルスキーマを確定し、**端末で撮る＝正しい `task` 文字列が自動で付く**よう実装済み（§4）。

---

## 1. 背景：なぜこの決定が必要だったか

ランダムな単発タスク（basil / dressing / spices を各1本）を、ACT のアノテーション設計を考えずに収録していた。
そこで「固定タスク×N本で複数 ACT を積むか、VLA で黒箱化するか」を決める必要が生じた。

**重要な再フレーム**: 「ランダム収録」が問題になるのは **A（複数 ACT）だけ**。
**B（言語条件 VLA）なら多様性は資産**で、自然文ラベルが条件入力そのものになる。
（ただし今回の3本は各1本なので、どちらにせよ学習には使えない。価値は **パイプライン全体の実証**＝capture→retarget→viewer→ingest→LeRobot が通ること。）

---

## 2. A vs B 比較（SO-101 / MacBook / MI300X 制約下）

| | A. 複数 ACT（スキル別, VLM ルーティング） | B. 単一 VLA（言語条件・実質 **SmolVLA 450M**） |
|---|---|---|
| データ/タスク | **~160本/タスク**（scratch 学習） | 事前学習活用で **~30–50本/タスク**（few-shot） |
| 多様な収録 | 不利（混在は使えない） | **有利（多様性＋言語ラベルが効く）** |
| 拡張コスト | タスク毎に新ポリシー＋160本（= #1 ボトルネック） | demo 追加だけ、新ポリシー不要 |
| デプロイ(MacBook) | ◎ 極小・実績あり(act_almond/ginko) | ○ 450M は可（π0/π0.5 の 2.3B は不可寄り） |
| 学習計算 | 軽(RTX4090 で各 $数) | 重（**MI300X 向き**） |
| デバッグ性 | ◎ タスク毎に切り分け | △ ブラックボックス |
| 既存計画との整合 | VLM/ACT 境界の設計どおり | **MI300X スプリント(π0.5 demo-gen→SmolVLA Phase3) と直結** |
| **連続スキルパラメータ** | **✗ 外部パラメータ入力を持たない** | **◎ 言語で段階表現・補間** |
| ラベルの意味 | ルーティングキー(弱) | **条件入力そのもの(強)** |

### 効くポイント
- **デプロイ制約**で「黒箱 VLA」の現実解は π0/π0.5(2.3B) ではなく **SmolVLA 450M** 一択。π0.5 は **demo 生成器**として MI300X で使う役回り。
- **データ効率**は逆説的に B が有利になり得る（事前学習 VLA は数十本で fine-tune、scratch ACT は160本）。最大の壁＝拡張コストを直接緩和。
- どちらも **同じ LeRobot データセットを食う**。収集パイプラインは両対応。分岐は **学習側＋ラベル規律**だけ。

---

## 3. 連続スキルパラメータ（移行の核心動機）

「強く混ぜる / ゆっくり混ぜる」のような **graded control** が欲しい。

- **ACT が苦手な理由**: 観測（画像＋state）だけが条件で、外部パラメータ入力を持たない。
  設定ごとに別ポリシー（組合せ爆発）か、条件ベクトルを足す自前改造が必要。
- **SmolVLA が可能な理由**: 言語条件なので "mix gently / vigorously" を自然に表現し、語彙間を補間する。

### 前提（収録設計に直結）
1. **言語は "段階的" であって "真の連続値" ではない**。「0.73 の強さ」は安定しない。
   - 採用: **(a) 言語バケット**（gently / normally / vigorously）。SmolVLA ネイティブ・最簡。
   - 将来: (b) 明示スカラー条件(0–1)。真の連続つまみだが自前実装＋データ多め。
2. **デモが勾配を張っていないと出ない**。「強く」は中くらいのデモだけからは **絶対に出ない**。
   収録時に **意図的に強度を振り**、各本に対応ラベルを付ける。
3. **「混ぜる」＝ツールタスク**（スプーン/泡立て器）。`HANDOFF_iphone_retarget.md` §7 の
   **未実装④ tooltip retarget** が前提。連続パラメータ実験はツール対応と同時に来る。

---

## 4. ラベルスキーマ（確定・実装済み）

```
base      : 基本スキル（端末の task 名）       例 "pick basil" / "mix the batter"
modifier  : 段階修飾（言語バケット）            none / gently / normally / vigorously
task_label: LeRobot の "task" 文字列 = 合成自然文  例 "mix the batter vigorously"
            （modifier=none のときは base のみ）
```

### データフロー
```
iPhone(metadata._egocapture.task_label, modifier)
  → record3d_adapter が session_meta.json へ task_label/skill_modifier を引き継ぎ
  → ingest._write_meta が session_meta.task_label を優先（無ければ --task-label）
  → to_lerobot が LeRobot の "task" 文字列に設定
```

### 実装タッチポイント（2026-06-01, iOS BUILD SUCCEEDED / py OK）
- iOS `EgoCaptureApp/Sources/SessionWriter.swift`: `enum SkillModifier`、`ExportSettings.{modifier,taskLabel}`、
  `exportRawBundle` の metadata `_egocapture.task_label/modifier`、`exportSession` の session_meta に task_label。
- iOS `CaptureCoordinator.swift`: 停止時に `taskName + modifier` から `settings.taskLabel` を合成。
- iOS `ContentView.swift`: 「強度」セグメントピッカー＋合成 task のプレビュー表示。
- Mac `iphone/record3d_adapter.py`: `_egocapture.task_label/modifier` を `session_meta` へ引き継ぎ。
- Mac `iphone/pipeline/ingest.py` `_write_meta`: `session_meta.task_label` を優先、`--task-label` はフォールバック。

→ **撮る＝正しい task が自動で付く**。Step 2 の強度収録でも取り違えない。

---

## 5. 進め方（ロードマップ）

### Step 1 — ACT プルーフ（近期・最小リスク）
- **道具なし・パラメータなしの単純 pick-place 1タスク**を ~30本（枠取りコーチ付き）。
- 固定セットアップ（カメラ位置・ボウル位置・対象物の置き場）を決めて固定。
- 目的: **HumanEgo→SO-101 が実機で動くことだけ**を確証。成功率を見る。
- 学習: RTX4090（各 $数）。既存 ACT 資産（act_grasp_almond_v2 / act_grasp_ginko）と同じ要領。

### Step 2 — SmolVLA 多タスク（戦略・拡張）
- 「混ぜる」を **強度バケットで多数収録**（gently/normally/vigorously を各N本、強度を振る）。
- **tooltip retarget（④）** を実装してツールタスク対応。
- π0.5（MI300X）で **合成 demo を増量**。
- SmolVLA 450M を言語条件で fine-tune → MacBook デプロイ。
- ここで多様性とラベルが本領発揮。MI300X スプリント（π0.5 demo-gen → SmolVLA Phase3）と一直線。

---

## 6. 未決・次に詰めること

- Step 1 の具体タスク選定（pick basil? almond?）と固定セットアップの確定。
- Step 1 の検証本数（20–30 でループ確認 → 160 へスケールの分岐条件）。
- tooltip retarget（④）の着手タイミング（Step 2 の前提）。
- SmolVLA fine-tune の最小データ量の実測（事前学習の効きを測る）。
- 将来の (b) スカラー条件への拡張可否（言語バケットで頭打ちになったら）。
