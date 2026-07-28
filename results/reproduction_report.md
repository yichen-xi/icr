# Paper-Aligned ICR Reproduction Report

## Scope

This run re-executed the local ICR reproduction from prompt audit through PID
extraction, PCA, router training, and three-seed evaluation under
`outputs/icr_paper_aligned/`. It used full 7B model replicas on 8 x RTX 3090
GPUs with data parallelism only; no tensor parallelism, FSDP, ZeRO, or
`device_map="auto"` weight sharding was used.

Paper target source: arXiv HTML Table 1,
`https://arxiv.org/html/2509.22854v2`.

## Configuration

- Models: Llama2-7B and Qwen2.5-7B.
- Seeds: 42, 43, 44.
- Evaluation: 12 datasets, 500 examples per dataset per seed.
- Methods: zero-shot, paper-style few-shot, and ICR.
- Alignment fixes: left truncation, left padding, 2048-token max length,
  paper-style ID/OOD few-shot counts, and regenerated PID/router artifacts.

## Output Verification

- Prediction files: 24 total, equal to 2 models x 3 seeds x 4 ranks.
- Row counts: each prediction file has 4500 rows, equal to 1500 rank-local
  examples x 3 methods.
- Aggregates:
  - `eval/llama2_7b/summary.csv`
  - `eval/llama2_7b/summary_overall.csv`
  - `eval/llama2_7b/summary_collapse.csv`
  - `eval/qwen2_5_7b/summary.csv`
  - `eval/qwen2_5_7b/summary_overall.csv`
  - `eval/qwen2_5_7b/summary_collapse.csv`

## Overall Results

| Model | Method | Reproduced | Paper Table 1 | Delta |
| --- | --- | ---: | ---: | ---: |
| Llama2-7B | Zero-shot | 45.71 | 50.50 | -4.79 |
| Llama2-7B | Few-shot | 66.49 | 66.80 | -0.31 |
| Llama2-7B | ICR | 55.82 | 59.90 | -4.08 |
| Qwen2.5-7B | Zero-shot | 68.57 | 71.30 | -2.73 |
| Qwen2.5-7B | Few-shot | 83.04 | 77.50 | +5.54 |
| Qwen2.5-7B | ICR | 81.59 | 80.20 | +1.39 |

## Collapse Counts

| Model | Method | Reproduced | Paper Table 1 |
| --- | --- | ---: | ---: |
| Llama2-7B | Few-shot | 1 | 1 |
| Llama2-7B | ICR | 3 | 0 |
| Qwen2.5-7B | Few-shot | 3 | 1 |
| Qwen2.5-7B | ICR | 3 | 0 |

## Conclusion

The full paper-aligned local pipeline succeeded operationally. The truncation
fix substantially corrected the few-shot baseline: Llama2 few-shot now matches
the paper average closely, and Qwen few-shot is stronger than the paper value.
Qwen ICR also exceeds the paper average. Remaining mismatches are concentrated
in Llama ICR average accuracy and collapse counts, likely reflecting unreleased
official implementation details such as exact dataset revisions, prompt
templates, sampling seeds, router hidden width, and training recipe choices.
