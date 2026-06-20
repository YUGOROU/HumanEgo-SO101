# HumanEgo フォーク Phase 0: Aria 依存マッピングと実現可能性判定

> Claude Code への実装依頼。着手前にこのファイルを読むこと。
> これは解析フェーズ（Phase 0）であり、コードの改造はしない。出力は 1 本の調査レポート。

## ゴール
`HumanEgo` の `preprocess/` と `training/` を読み切り、Project Aria への依存箇所をすべて列挙した上で、iPhone 16 Pro × SO-101 へのフォークが現実的か判定するレポート `docs/aria_dependency_map.md` を生成する。

## 対象
- リポジトリ / パス: `github.com/TX-Leo/HumanEgo` を clone（自分の fork があればそちらに差し替えてよい）
- 重点ディレクトリ: `preprocess/`, `training/`, `datacollection/`, `cfg/`, `utils/`
- スタック: Python 3.11 / PyTorch + CUDA（実行環境は Vast.ai を想定）/ conda env `humanego`
- 環境構築は `bash setup.sh`。ただし Phase 0 は読解中心なので、依存解決に詰まったら全インストールせず import 文の静的解析で進めてよい。

## 設計判断（確定事項）
- CUDA は Vast.ai で解決済み。ROCm 対応は考えない。
- Aria 代替の本命は iPhone 16 Pro + Record3D（RGB + LiDAR 深度 + ARKit 6DoF 姿勢を同期取得）。
- 手トラッキングは HumanEgo に既存の MediaPipe を使い、ARKit のカメラ姿勢でカメラ座標→世界座標へ変換する方針。Aria の `hand_tracking_results.csv` は世界座標で出る点が代替の核心。
- ターゲットロボットは SO-101（5-DOF + グリッパ）。元実装は Trossen Arm。
- GYOZA 本体の VLM/ACT 境界には触れない。これは独立した実験。

## 制約・非ゴール
- 実装・改造・リファクタは一切しない。Phase 0 は解析と報告のみ。
- HumanEgo データセットは未公開なので DL しない。コードと設定ファイルだけ読む。
- Aria 実機・`.vrs` ファイルは無い前提。`projectaria_tools` / `aria_studio` の実行は試みない。
- 「Aria を買えば解決」は非ゴール。iPhone 代替が成立するかだけを判定する。

## 調査タスク
- [ ] clone して全ソースの依存関係を把握（`projectaria_tools`, `aria`, `vrs`, `mps` を grep して import 箇所を全列挙）
- [ ] `training/FlowMatchingTrainer` を読み、**policy が出力する action の形式と次元**を特定する（エンドエフェクタ SE(3) か、関節角度か。グリッパ次元の有無）。これが SO-101 アダプタ設計の分岐点。
- [ ] `preprocess/` を読み、下記 3 CSV が「どのカラムで」「どの座標系で」読み込まれているかを特定する
- [ ] 座標系の定義を整理（world / camera / robot frame の関係、原点とスケールの決め方）
- [ ] `cfg/training/<task>/*.yaml` の構造を 1 例分解説（`--task` / `--job` が何を選ぶか）
- [ ] 各 Aria 依存に対し「iPhone で代替可能 / 要追加実装 / 代替困難」の 3 段階で判定を付ける
- [ ] go / no-go の結論と、go の場合の Phase 1 着手ポイントを `docs/aria_dependency_map.md` に出力

## 契約（既知の入力データスキーマ）
Aria MPS が吐く 3 ファイル。`preprocess/` がこれらをどう消費するかを確認する基準にする。実際のカラム名・単位はコードと突き合わせて確定すること（下記は datacollection README からの既知情報）。

```
slam/closed_loop_trajectory.csv   # 6DoF カメラ姿勢（世界座標）: timestamp, t_xyz, q_xyzw 系
slam/semidense_points.csv.gz      # スパース 3D 点群（世界座標）
hand_tracking/hand_tracking_results.csv  # 手関節（世界座標、左右）
```

レポートには、この 3 つそれぞれについて「iPhone 側で何を出せば等価になるか」を 1 対 1 で記述する。

## 参照
- HumanEgo 本体: https://github.com/TX-Leo/HumanEgo
- データ収集仕様（Aria の出力構造）: https://github.com/TX-Leo/HumanEgo/blob/main/datacollection/README_data_collection.md
- 論文（手法と座標表現の根拠）: https://arxiv.org/abs/2605.24934
- Project Aria MPS 出力仕様: https://facebookresearch.github.io/projectaria_tools/docs/intro
- Record3D（iPhone で RGB+深度+姿勢を取得）: https://record3d.app/
- MediaPipe Hands: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
- LeRobot SO-101: https://github.com/huggingface/lerobot

## 完了条件
- `docs/aria_dependency_map.md` が生成されている。
- policy の action 形式（種別・次元）が明記されている。
- 3 つの入力 CSV について、消費箇所・座標系・iPhone 代替方法が 1 対 1 で記載されている。
- 各 Aria 依存に 3 段階判定が付き、最後に go / no-go の結論がある。
- コードの変更が無い（`git diff` が空であること）。
