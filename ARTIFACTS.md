# Artifact policy and regeneration

The following artifacts were intentionally excluded from Git because of size, licensing, or privacy risk:

| Artifact | Completed-run scale | Regeneration |
| --- | ---: | --- |
| Model weights | multiple GB per model | `python scripts/download_models.py` |
| Dataset caches | provider-dependent | `python -m icr_repro.data.build_splits ...` |
| PID prompt JSONL | 30,000 rows, about 117MB in the recorded run | split builder |
| Llama raw Q/K | 256 files, about 15GB | `icr_repro.pids.extract_qk` |
| Qwen raw Q/K | 224 files, about 12GB | `icr_repro.pids.extract_qk` |
| PCA PID bases | 64 Llama tensors and 56 Qwen tensors | `icr_repro.pids.fit_pca` |
| Router checkpoints | model/config dependent | `icr_repro.router.train` |
| Prediction files | 24 files for 2 models × 3 seeds × 4 ranks | `icr_repro.eval.run_eval` |
| Runtime logs | host/topology-specific | portable shell wrappers |

All generated files belong under `outputs/`, which is ignored by Git. The committed `results/` directory contains only compact aggregate tables and reports. Check those files with `python scripts/verify_result_manifest.py`.
