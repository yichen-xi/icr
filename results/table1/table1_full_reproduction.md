# Full Table 1 Reproduction

This report reproduces all main Table 1 columns for the local aligned setup. Zero-shot, few-shot, and ICR are from the completed aligned reproduction. I2CL, LIVE, and M2IV are local vector-proxy reproductions because the released upstream repository does not include runnable official baseline implementations.

## Average Comparison

| Model | Method | Paper Avg (%) | Local Avg (%) | Delta (%) | Paper Collapse | Local Collapse |
| --- | --- | --- | --- | --- | --- | --- |
| Llama2-7B | Few-shot | 66.84 | 66.49 | -0.35 | 1 | 1 |
| Llama2-7B | I2CL | 55.04 | 35.80 | -19.24 | 2 | 9 |
| Llama2-7B | ICR | 59.87 | 55.82 | -4.04 | 0 | 3 |
| Llama2-7B | LIVE | 56.60 | 51.97 | -4.63 | 2 | 3 |
| Llama2-7B | M2IV | 56.94 | 50.54 | -6.40 | 0 | 5 |
| Llama2-7B | Zero-shot | 50.52 | 45.71 | -4.82 | 0 | 0 |
| Qwen2.5-7B | Few-shot | 77.47 | 83.04 | 5.57 | 1 | 3 |
| Qwen2.5-7B | I2CL | 75.75 | 34.38 | -41.37 | 3 | 11 |
| Qwen2.5-7B | ICR | 80.22 | 81.59 | 1.38 | 0 | 3 |
| Qwen2.5-7B | LIVE | 75.70 | 66.68 | -9.02 | 4 | 5 |
| Qwen2.5-7B | M2IV | 76.17 | 66.12 | -10.05 | 3 | 7 |
| Qwen2.5-7B | Zero-shot | 71.29 | 68.57 | -2.72 | 0 | 0 |

## Local Reproduced Table 1

| model_label | method_label | agnews | sst2 | trec | csqa | piqa | sst5 | mr | mrpc | cb | copa | creak | ai2scie | average | collapse_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama2-7B | Zero-shot | 69.47 | 68.47 | 10.40 | 21.07 | 48.33 | 25.47 | 64.47 | 68.33 | 36.40 | 55.00 | 51.13 | 29.93 | 45.71 | 0 |
| Llama2-7B | Few-shot | 85.40 | 94.73 | 82.93 | 55.20 | 57.93 | 40.40 | 83.40 | 67.73 | 50.60 | 71.67 | 51.13 | 56.80 | 66.49 | 1 |
| Llama2-7B | I2CL | 23.67 | 48.53 | 18.80 | 19.20 | 51.80 | 18.53 | 50.13 | 31.00 | 50.07 | 45.00 | 48.87 | 24.00 | 35.80 | 9 |
| Llama2-7B | LIVE | 73.53 | 79.93 | 25.80 | 31.13 | 53.27 | 28.07 | 83.20 | 55.60 | 41.87 | 45.00 | 48.87 | 57.40 | 51.97 | 3 |
| Llama2-7B | M2IV | 79.47 | 62.73 | 66.20 | 17.20 | 48.27 | 28.67 | 57.27 | 69.00 | 41.87 | 55.00 | 48.87 | 31.93 | 50.54 | 5 |
| Llama2-7B | ICR | 85.27 | 85.73 | 88.60 | 28.47 | 51.80 | 29.93 | 81.13 | 47.00 | 29.40 | 54.60 | 51.40 | 36.53 | 55.82 | 3 |
| Qwen2.5-7B | Zero-shot | 66.60 | 58.33 | 47.00 | 78.73 | 72.33 | 28.13 | 55.07 | 73.67 | 81.93 | 84.73 | 83.60 | 92.73 | 68.57 | 0 |
| Qwen2.5-7B | Few-shot | 84.87 | 95.47 | 88.80 | 82.67 | 84.20 | 43.60 | 90.40 | 69.53 | 80.53 | 96.13 | 89.13 | 91.13 | 83.04 | 3 |
| Qwen2.5-7B | I2CL | 36.73 | 48.53 | 16.40 | 19.27 | 51.80 | 18.40 | 58.27 | 31.00 | 15.87 | 45.00 | 51.00 | 20.27 | 34.38 | 11 |
| Qwen2.5-7B | LIVE | 83.20 | 65.20 | 20.60 | 81.73 | 74.07 | 28.87 | 56.93 | 70.47 | 82.20 | 83.40 | 61.27 | 92.27 | 66.68 | 5 |
| Qwen2.5-7B | M2IV | 70.40 | 77.73 | 52.40 | 67.87 | 64.00 | 26.47 | 73.73 | 70.47 | 69.07 | 75.67 | 83.80 | 61.80 | 66.12 | 7 |
| Qwen2.5-7B | ICR | 84.27 | 92.33 | 93.60 | 83.40 | 85.67 | 40.73 | 88.27 | 73.13 | 71.80 | 95.60 | 77.07 | 93.27 | 81.59 | 3 |

## Interpretation Notes

- The local I2CL/LIVE/M2IV rows are executable approximations of the paper-described intervention families, not official baseline reruns.
- The local full table is therefore useful for sensitivity and ranking checks, while the paper-reference rows remain the authoritative baseline numbers for exact paper comparison.
- A large negative gap for local vector-proxy baselines indicates that implementation details in the official baseline methods matter substantially.
