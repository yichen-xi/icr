.PHONY: install test audit verify-results build-splits
install:
	python3 -m pip install -r requirements/cuda121.txt
	python3 -m pip install -e '.[dev]'
test:
	pytest -q
audit:
	python3 scripts/audit_publication.py .
verify-results:
	python3 scripts/verify_result_manifest.py
build-splits:
	python3 -m icr_repro.data.build_splits --output outputs/icr_full/splits --cache-dir .cache/huggingface/datasets
