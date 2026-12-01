.PHONY: ingest train serve test

ingest:
python scripts/generate_synthetic_data.py
python scripts/run_pipeline.py --stage ingest

train:
python scripts/run_pipeline.py --stage train

serve:
uvicorn src.serving.app:app --reload --host 0.0.0.0 --port 8000

test:
pytest tests/ -v --tb=short
