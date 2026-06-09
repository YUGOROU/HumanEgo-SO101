# HumanEgo データ収集スケーリング・パイプライン(Mac 側)
# 設計: Docs/HANDOFF_scaling_pipeline.md
PY := .venv-iphone/bin/python
RAW_REPO := YUGOROU/humanego-so101-raw

.PHONY: ingest ingest-local metrics help

help:
	@echo "make ingest        # inbox/*.r3d を一括処理 → $(RAW_REPO) へ push + status.json 追記"
	@echo "make ingest-local  # 処理のみ(HF push しない)"
	@echo "make metrics S=data/<session>  # 単体で metrics.json 再生成"

# inbox の .r3d を全部処理して raw repo へ push(冪等)
ingest:
	$(PY) -m iphone.pipeline.ingest --inbox inbox --data data --repo $(RAW_REPO)

# HF に上げず処理だけ(オフライン検証用)
ingest-local:
	$(PY) -m iphone.pipeline.ingest --inbox inbox --data data --no-upload

metrics:
	$(PY) -m iphone.pipeline.collect_metrics --session $(S)
