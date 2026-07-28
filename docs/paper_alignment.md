# ICR Paper Alignment Improvements

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: validate
- Origin Date: 2026-07-07
- Verification Status: ANALYZED

## Diagnosis

The largest mismatch with the paper was the few-shot baseline, while ICR
overall accuracy was already close to Table 1. The main implementation issue
was prompt truncation: paper-style ID few-shot prompts use 5 examples per class,
so AGNews, CSQA, PIQA, and OOD prompts often exceed 512 tokens. The old
tokenizer path used right truncation, which can drop the final query because
the query appears after the demonstrations.

## Implemented Fixes

- `load_tokenizer()` now sets `truncation_side = "left"` so long causal prompts
  preserve the final query and answer position.
- PID extraction now uses tokenizer batch padding with left padding and has a
  default `--max-length 2048`.
- Evaluation configs now use `max_length: 2048`.
- Few-shot shot counts are configurable:
  - `fewshot_id_shots_per_label: 5`
  - `fewshot_ood_shots_per_id_dataset: 3`
- `scripts/audit_prompt_lengths.py` checks prompt length and query
  tail preservation without loading 7B weights.
- `aggregate.py` now emits `summary_collapse.csv`, matching the paper's
  collapse-count reporting.
- Added non-overwriting paper-aligned configs under `configs/`:
  - `llama2_7b_icr_aligned.yaml`
  - `qwen2_5_7b_icr_aligned.yaml`
  - `llama2_7b_eval_aligned.yaml`
  - `qwen2_5_7b_eval_aligned.yaml`
- `scripts/run_eval_queue.sh` now accepts optional `[RUN_ROOT]`, so aligned
  runs can write to `outputs/icr_paper_aligned/`.
- `scripts/run_paper_aligned_commands.md` contains the full non-overwriting
  rerun command sequence.

## Audit Results

Prompt audits were written to:

- `outputs/icr_full/prompt_length_audit_llama2_7b.json`
- `outputs/icr_full/prompt_length_audit_qwen2_5_7b.json`

For 100 examples per dataset, both tokenizers report `truncation_side=left`,
zero few-shot prompts over 2048 tokens, and 100/100 query-tail preservation for
every dataset.

## Required Rerun Order

To fully use the fix, do not only rerun evaluation. The original PID basis was
extracted from potentially right-truncated 512-token prompts, so ICR should be
rerun from PID extraction:

1. Rebuild or reuse splits.
2. Run prompt audit for both tokenizers.
3. Re-extract Q/K PIDs with `--max-length 2048`.
4. Refit rank-8 PCA.
5. Retrain routers.
6. Rerun full evaluation and compare `summary.csv` plus
   `summary_collapse.csv` to paper Table 1.

Use `scripts/run_paper_aligned_commands.md` for the exact command sequence.

## Expected Effect

- Few-shot baselines should move closer to paper values because the final query
  is no longer truncated away.
- ICR may change after PID/router rerun because the PID extraction input is now
  faithful to full few-shot prompts.
- Collapse count may improve, but it still depends on exact templates, dataset
  versions, and unpublished official implementation details.
