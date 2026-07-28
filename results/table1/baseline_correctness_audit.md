# Baseline Correctness Audit

Date: 2026-07-09

## Verdict

The local I2CL, LIVE, and M2IV baseline outputs are complete and internally
aggregated correctly, but they should not be interpreted as correct official
reruns of the paper baselines. They are executable vector-proxy checks built
from the paper descriptions because the released upstream repository still
does not include runnable baseline implementations.

The large gaps are therefore mostly methodological, not a file coverage or
aggregation failure. The clearest symptom is prediction collapse: local I2CL
often predicts one label for every example in a dataset.

## Coverage Checks

- Upstream repository check: local clone is clean at `d6a5109`, and
  `origin/HEAD` resolves to the same commit. The repository contains only
  `README.md` and assets, not I2CL/LIVE/M2IV code.
- Llama2-7B local proxy outputs: 24 prediction files, 54,000 rows, covering
  3 methods x 3 seeds x 8 ranks.
- Qwen2.5-7B local proxy outputs: 24 prediction files, 54,000 rows, covering
  3 methods x 3 seeds x 8 ranks.
- Each method has 18,000 rows per model, with 1,500 rows for each of the
  12 datasets.
- Aggregation groups by `method,dataset,seed`, averages accuracy within each
  seed, then averages over seeds. With equal dataset size per seed, this is
  equivalent to the expected Table 1 dataset mean.

## Collapse Evidence

Local I2CL is the main outlier:

| Model | Method | Paper Avg | Local Avg | Collapse pattern |
|---|---:|---:|---:|---|
| Llama2-7B | I2CL | 55.04 | 35.80 | 12/12 inspected datasets are single-label predictions |
| Qwen2.5-7B | I2CL | 75.75 | 34.38 | 11/12 below zero-shot; 9/12 hard or near-hard label collapse |
| Llama2-7B | LIVE | 56.60 | 51.97 | mixed, but weak on TREC/COPA/CREAK |
| Qwen2.5-7B | LIVE | 75.70 | 66.68 | mixed, but weak on TREC/SST-2 |
| Llama2-7B | M2IV | 56.94 | 50.54 | partial label bias |
| Qwen2.5-7B | M2IV | 76.17 | 66.12 | partial label bias |

Examples:

- Llama2 I2CL predicts `Technology` for all 1,500 AGNews examples.
- Llama2 I2CL predicts `Entity` for all 1,500 TREC examples.
- Qwen2.5 I2CL predicts `E` for all 1,500 CSQA examples.
- Qwen2.5 LIVE predicts `Entity` for 1,473/1,500 TREC examples.

These patterns point to intervention behavior, not missing files.

## Method Mismatch

The local proxy computes average dataset-level deltas from few-shot prompt
representations minus zero-shot prompt representations, then injects them into
all layers with fixed scales:

- I2CL proxy: residual stream hidden-state delta, scale 1.0.
- LIVE proxy: attention branch delta, scale 1.0.
- M2IV proxy: attention and MLP branch deltas, scales 0.5 and 0.5.

The paper baselines are training-based implicit ICL methods with method-specific
calibration, learned vectors, learned branch weights, or self-distillation.
Those details are not present in the released repository and are not equivalent
to fixed average vector injection.

Vector magnitudes also support this diagnosis. Llama2 hidden deltas have mean
layer norms around 32-44 and MLP deltas can exceed 300. Qwen2.5 deltas are
larger, with hidden means around 50-75 and attention/MLP maxima up to roughly
189/354. Fixed all-layer injection at these magnitudes can dominate option
scores and induce label collapse.

## Data Cleanup Finding

AI2SciE had a small answer-label issue in the existing split files: 53/1,500
unique eval examples have numeric answers such as `1` while the scoring options
are `A/B/C/D`. This caps AI2SciE accuracy by 3.53 points and the 12-dataset
average by about 0.29 points. It cannot explain the large baseline gaps.

The prompt renderer has been fixed so future split rebuilds map numeric
AI2SciE labels back to the local option labels.

## Conclusion

The current baseline numbers are correct as local proxy runs, but not correct
as official reproductions of Table 1 I2CL/LIVE/M2IV. For paper-faithful claims,
use the paper-reported I2CL/LIVE/M2IV rows as references until official code or
full method specifications are available. The local proxy rows should be used
only for sensitivity analysis and implementation diagnostics.
