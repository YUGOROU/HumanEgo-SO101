---
title: HumanEgo QA
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
short_description: contact sheet QA + ZeroGPU LaMa inpaint + LeRobot 変換
---

# HumanEgo QA Space

HumanEgo iPhone→SO-101 データ収集パイプラインの QA + 後処理 Space。

- **contact sheet**: raw repo(`YUGOROU/humanego-so101-raw`)の `new` セッションを
  メトリクス表 + overlay 動画で一覧。
- **✓ approve / ✗ reject**: 人が数十件まとめて採否。
- **approve → 自動**: ZeroGPU(H200)で LaMa inpaint(腕除去)→ rgb_WoArm を raw repo へ書き戻し
  → LeRobot dataset(`YUGOROU/humanego-so101-lerobot`)へ 1 episode として push。

設計: リポジトリの `Docs/HANDOFF_scaling_pipeline.md`。

## 環境変数(Space settings)
- `RAW_REPO`(既定 `YUGOROU/humanego-so101-raw`)
- `LEROBOT_REPO`(既定 `YUGOROU/humanego-so101-lerobot`)
- `LAMA_CHUNK_FRAMES`(既定 300)/ `LAMA_GPU_DURATION`(既定 120 秒)
- `LEROBOT_IMG_W` / `LEROBOT_IMG_H`(既定 640×480)
- `HF_TOKEN`(書き込み用。Space secret に設定)
