# ICR Reproduction Observations and Conclusions

This document records observed phenomena, problems, decisions, and interim
conclusions during the reproduction.

## Current Observations

- The official GitHub repository is not yet runnable. It contains the paper
  overview and assets but no source code, dependency file, pretrained router,
  baseline scripts, or evaluation scripts.
- The reproduction must therefore implement ICR from the paper:
  - PID extraction from last-token Q/K projections;
  - rank-8 PCA directions;
  - frozen MiniLM-conditioned router;
  - attention-logit routing on the last one-third of layers;
  - next-token option scoring for evaluation.
- The local machine has 8 x RTX 3090 24GB, which is suitable for data-parallel
  7B inference/training with one complete model replica per GPU, but memory may
  be tight during router training because gradients still flow through routed
  attention operations.
- `/data` has limited free space, about 141GB at initial inspection. Duplicate
  model downloads and large raw Q/K dumps should be avoided.
- Python 3.11 is absent, so the reproduction environment uses Python 3.12.12.
  This is a documented deviation from the initial plan, not from the paper.

## Interim Conclusions

- The first executable milestone is not training; it is a faithful local
  implementation of the missing official code.
- The no-weight-sharding constraint is feasible for 7B model replicas on 24GB
  GPUs only if memory is managed carefully:
  - fp16 backbone loading;
  - local batch size 1 for DDP router training;
  - no KV cache during training;
  - eager attention hooks;
  - optional gradient checkpointing if OOM occurs.
- Router MLP hidden width is under-specified in the paper. The reproduction will
  make it configurable and record the chosen value in run manifests.

## Open Issues

- Exact official seeds are not specified; default plan uses `42,43,44`.
- Dataset source/revision choices, especially AI2SciE and MR, still need to be
  resolved and recorded in `outputs/icr_full/data_manifest.json`.
- I2CL, LIVE, and M2IV baselines require compatibility checks against available
  public implementations or paper-faithful local reimplementation.

## 2026-07-06 Environment Observation

- The first dependency install selected a CUDA 13.0 PyTorch wheel
  (`torch 2.12.1+cu130`), but the installed NVIDIA driver is too old for that
  runtime. CUDA initialization failed.
- Conclusion: pin PyTorch to a CUDA 12.1 wheel before any model or experiment
  work. This is an environment compatibility fix, not a methodological change.

## 2026-07-06 Environment Conclusion

- The CUDA mismatch is resolved with `torch==2.5.1+cu121`.
- Removing the stale CUDA 13 packages initially exposed missing shared-library
  links for CUDNN and NCCL; reinstalling the CUDA 12 CUDNN/NCCL wheels fixed
  the issue.
- The environment is now suitable for GPU execution on all 8 RTX 3090 cards.

## 2026-07-06 Implementation Observation

- Current Transformers attention implementation exposes a compact
  `LlamaAttention`/`Qwen2Attention` forward path that delegates to eager
  attention. Reproduction code patches this path directly so it can:
  - capture post-RoPE last-token Q/K vectors for PID extraction;
  - add the low-rank ICR bias before softmax during router training/eval.
- For 32-layer Llama-style models, the active late-layer set is layers 21-31.
  This matches the layer range shown in the paper's late-layer analysis.

## 2026-07-06 Model Download Observation

- The ModelScope Llama2 repository includes both safetensors and PyTorch `.bin`
  weight formats. Downloading the full repository is wasteful under the current
  131GB free-space budget.
- Conclusion: restrict model downloads to safetensors plus config/tokenizer
  files. Leave interrupted `.bin.incomplete` files untouched unless disk
  pressure requires explicit cleanup.

## 2026-07-06 Model Download Conclusion

- The safetensors-only filter successfully completed the Llama2 weight format
  needed by Transformers without downloading duplicate `.bin` weights.
- Qwen2.5-7B is smaller per shard but downloads four shards concurrently; this
  can temporarily create high disk and network load. No methodological change is
  required.
- Continue using local full-weight replicas on each GPU process. The download
  format choice does not introduce sharding during training or inference.

## 2026-07-06 Model Validation Observation

- Config/tokenizer parsing succeeds locally for both models without network or
  weight loading.
- Qwen2.5-7B has 28 hidden layers, so its late one-third active layer set will
  be layers 18-27. Llama2-7B uses layers 21-31.
- Llama2 still has two interrupted `.bin.incomplete` files from the first
  download attempt. They do not affect safetensors loading, but consume about
  3.1GB.

## 2026-07-06 Data Construction Observation

- Current Hugging Face dataset IDs differ from legacy short IDs; namespaced IDs
  are required for reproducible loading.
- `datasets==5.0.0` rejects older dataset scripts. `datasets==3.6.0` restores
  compatibility with TREC and PIQA loaders while remaining compatible with the
  rest of the reproduction code.
- AI2SciE is represented by ARC-Easy. The local loader uses Hugging Face's
  converted ARC-Easy parquet files to avoid an incomplete script-cache state.
- Some evaluation sets have fewer than 500 unique validation examples:
  - CB: 56.
  - COPA: 100.
  - MRPC: 408.
  For paper-faithful 500-example evaluation files, these are sampled with
  replacement by the split builder.

## 2026-07-07 PID Extraction Observation

- Llama2 PID extraction fits on 8 x RTX 3090 with full model replicas and no
  model-weight sharding. Initial observed memory is about 13.3GB per GPU.
- Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` for future torchrun stages to suppress
  deterministic CuBLAS warnings and make determinism settings explicit.
- Llama2 extraction completed successfully and produced the expected 256 raw
  Q/K files. Sample tensors are fp16 with shape `[3750, 4096]` per rank/layer.
- NCCL barrier warnings appeared only during shutdown after several ranks had
  already finished. The process exited with code 0. Conclusion: this was a
  process-group cleanup configuration issue, not an extraction failure; use
  `dist.barrier(device_ids=[local_rank])` in subsequent distributed stages.
- Qwen2.5 PID extraction loads full replicas at about 15.3GB per GPU on 8 x RTX
  3090. This is higher than Llama2 in this environment but still leaves enough
  memory headroom for batch size 1 and max length 512.
- Qwen2.5 extraction completed successfully and produced the expected 224 raw
  Q/K files. Sample tensors are fp16 with shape `[3750, 3584]` per rank/layer.
- No CuBLAS determinism warnings appeared after setting
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`; the explicit NCCL barrier device IDs also
  avoided the previous shutdown warning.

## 2026-07-07 PID PCA Observation

- Rank-8 PCA fitting completed for all extracted layers.
- The resulting PID basis files are small compared with raw Q/K captures:
  about 4.1MB for Llama2-7B and 3.1MB for Qwen2.5-7B.
- Conclusion: downstream router training can load only the late-layer PID
  bases, so it should not need the raw 27GB Q/K tensors in memory.

## 2026-07-07 Router Training Preparation Observation

- The original config paths still pointed to pre-PCA PID locations; these were
  corrected before training.
- MiniLM was not present locally, so it was downloaded from ModelScope and set
  explicitly in all train/eval configs.
- Freezing backbone parameters before router training is required to match the
  paper's "only router trainable" setup and reduce unnecessary gradient memory.

## 2026-07-07 Router Training Observation

- Foreground `torchrun` is preferable for the first full training launch because
  the earlier background `nohup` attempt exited without writing logs.
- The first Llama2 router run loaded 4 full model replicas successfully and
  reached training step 60 before failing on TREC label tokenization.
- TREC coarse labels such as `Abbreviation` are not guaranteed to be single
  tokens for Llama2. Conclusion: answer scoring must operate on candidate
  answer token sequences rather than requiring a single-token verbalizer.
- The training and evaluation code now scores each candidate answer by mean
  conditional log-probability. This preserves single-token behavior while
  supporting multi-token labels.
- When running two independent `torchrun` jobs on one host, set
  `--master_port` explicitly. Environment `MASTER_PORT` was not sufficient for
  this launch path, and Qwen2.5 initially collided with Llama2 on port 29500.
- Qwen2.5-7B local config declares `bfloat16`. Forcing it to fp16 produced NaN
  zero-shot scores before any ICR routing. Conclusion: load each model using
  its config dtype; this keeps Llama2 in fp16 and Qwen2.5 in bf16 without model
  weight sharding or quantization.

## 2026-07-07 Codex Continuity Observation

- The current Codex tool context cannot create a user message to itself or
  directly install a timed "continue" heartbeat.
- Official Codex documentation supports thread automations as heartbeat-style
  recurring wakeups for long-running commands and review loops.
- Practical workaround: create a thread automation in the Codex app every 2-5
  minutes with a durable prompt to inspect `${REPO_ROOT}`, check GPU
  processes/logs/docs, continue the reproduction plan, and report only when a
  phase completes, fails, or needs user authorization.
- This mitigates reconnect continuity but does not fix the underlying network
  transport error to `https://chatgpt.com/backend-api/codex/responses`.
- Local mitigation now in use: long-running evaluations are launched inside
  `tmux` sessions and write per-seed logs. This keeps compute running if the
  Codex response stream disconnects; recovery requires checking `tmux ls`,
  `outputs/icr_full/logs/eval/`, and this process document.
- Added a local `icr_watchdog` tmux session that writes GPU, queue, progress,
  and prediction-file state to `outputs/icr_full/logs/watchdog.log` every 120
  seconds. Conclusion: the robust mitigation is durable local execution and
  checkpointed status, not relying on the chat stream to stay open.

## 2026-07-07 Evaluation Observation

- Both router training runs completed full 2-epoch training and produced final
  checkpoints before evaluation.
- Evaluation initially failed because the few-shot prompt path imported a
  removed helper name. The evaluation code now uses the same label-bucket
  sampler as split construction.
- Evaluation result aggregation now recursively reads seed subdirectories.
- Evaluation queues are running through `tmux`:
  - `icr_eval_llama` on GPUs 0-3.
  - `icr_eval_qwen` on GPUs 4-7.
- As of 10:13 +0800, both seed 42 jobs are progressing normally with all eight
  GPUs active.
- Seed 42 completed successfully for both models, and each wrote all four
  rank-local prediction files. Conclusion: the evaluation code path for
  zero-shot, few-shot, and ICR now runs end-to-end under full data-parallel
  evaluation.
- The queue script correctly advanced both models from seed 42 to seed 43
  without manual intervention.
- Seed 43 completed successfully for both models and the queue script advanced
  both models to final seed 44. Conclusion: the queue runner is stable across
  repeated full distributed evaluation launches.
- Seed 44 completed successfully for both models, aggregation finished, and
  GPUs returned to idle.

## 2026-07-07 Main Experiment Result Observation

- Overall accuracy across 3 seeds and 12 datasets:
  - Llama2-7B: few-shot 41.33%, zero-shot 45.71%, ICR 59.22%.
  - Qwen2.5-7B: few-shot 47.30%, zero-shot 68.57%, ICR 79.05%.
- ICR improved Llama2-7B by +13.51 percentage points over zero-shot and +17.88
  points over few-shot.
- ICR improved Qwen2.5-7B by +10.48 percentage points over zero-shot and
  +31.75 points over few-shot.
- The gains are not uniform on every dataset: Qwen2.5 zero-shot remains
  stronger than ICR on AI2SciE, CB, CREAK, and MRPC, while ICR still wins the
  overall average.
- Conclusion: the reproduced main experiment supports the paper's central
  claim that in-context routing improves aggregate accuracy, but per-task
  behavior depends on the base model and dataset.
- The final report files under `outputs/icr_full/` explicitly separate
  reproduced results from unexecuted baselines, preventing unavailable baseline
  methods from being treated as completed results.

## 2026-07-07 Alignment Improvement Observation

- Paper-style few-shot prompts can exceed 512 tokens while placing the query at
  the end. Right truncation is therefore a severe protocol bug for both
  few-shot evaluation and PID extraction.
- After switching to left truncation and max length 2048, sampled prompts for
  all 12 datasets preserve the query tail for both Llama2 and Qwen2.5
  tokenizers.
- Conclusion: the next paper-alignment run should start at PID extraction, not
  only evaluation, because PIDs learned from truncated prompts may encode the
  wrong final-token context.

## 2026-07-07 Paper-Aligned Rerun Observation

- The corrected rerun has been launched under
  `outputs/icr_paper_aligned/` instead of modifying `outputs/icr_full/`.
- Early runtime status shows all eight GPUs active during Llama2-7B PID
  extraction, with per-GPU memory around 15-16GB and no immediate OOM.
- Llama2-7B 2048-token PID extraction completed successfully and produced the
  expected 256 rank/layer raw Q/K files plus a rank-8 PCA basis.
- The Llama2 aligned PID directory uses about 15GB. `/data` free space dropped
  to about 60GB, so Qwen2.5 extraction should still fit but disk space remains
  the main operational constraint.
- Qwen2.5-7B 2048-token PID extraction also completed successfully and
  produced the expected 224 rank/layer raw Q/K files plus a rank-8 PCA basis.
- The Qwen2.5 aligned PID directory uses about 12GB. After this stage,
  `/data` reports about 227GB free, so router training and evaluation have
  adequate working space.
- Both router-training logs show finite losses and gate values without NaN or
  CUDA errors in the first epoch.
- Conclusion: the 2048-token, left-truncation PID extraction path is feasible
  on the local 8x3090 machine so far, while keeping the required full-replica
  data-parallel setup.
- Seed 42 aligned evaluation is running with all eight GPUs active. The active
  process tree has four workers per model, so the rerun is using data
  parallelism rather than sharding a single model across devices.
- No evaluation-time CUDA, OOM, NaN, or router-loading errors have appeared so
  far. Conclusion: the corrected evaluation path is operational at full scale;
  final success still depends on completing seeds 42, 43, and 44 plus
  aggregation.
- Seed 42 aligned evaluation completed for both Llama2-7B and Qwen2.5-7B.
  Each model produced four rank-local prediction files with 4500 rows per file.
  Conclusion: the corrected full-scale evaluation path writes complete
  zero-shot, few-shot, and ICR outputs for at least the first seed, and the
  queue runner advances to the next seed without manual intervention.
- Qwen2.5-7B seed 43 also completed with complete rank-local output files,
  and the queue automatically started seed 44. Conclusion: the Qwen aligned
  evaluation runner is stable across repeated full distributed launches.
- Llama2-7B seed 43 also completed with complete rank-local output files, and
  both model queues are now on seed 44. Conclusion: both aligned evaluation
  queues have now demonstrated automatic seed-to-seed progression through two
  full distributed launches.
- Qwen2.5-7B seed 44 completed and aggregation succeeded. The aligned Qwen
  overall accuracies are: few-shot 83.04%, ICR 81.59%, zero-shot 68.57%.
  Initial conclusion: fixing truncation strongly improves few-shot prompting
  and changes the Qwen method ordering relative to the earlier `icr_full`
  rerun, so final paper comparison must discuss prompt-length alignment rather
  than only ICR-vs-zero-shot gains.

## 2026-07-07 Paper-Aligned Final Observation

- The aligned full rerun completed from prompt audit through final aggregation
  without OOM, NaN, rank failure, or manual restart.
- Final overall accuracies:
  - Llama2-7B: few-shot 66.49%, zero-shot 45.71%, ICR 55.82%.
  - Qwen2.5-7B: few-shot 83.04%, zero-shot 68.57%, ICR 81.59%.
- Compared with paper Table 1:
  - Llama2 few-shot is aligned closely: 66.49% reproduced vs 66.80% paper.
  - Qwen ICR is aligned or slightly higher: 81.59% reproduced vs 80.20% paper.
  - Llama ICR remains lower: 55.82% reproduced vs 59.90% paper.
  - Zero-shot remains lower for both models, which affects collapse analysis.
- Collapse counts remain less aligned than averages:
  - Llama few-shot: 1 collapse, matching paper.
  - Llama ICR: 3 collapses vs 0 in paper.
  - Qwen few-shot: 3 collapses vs 1 in paper.
  - Qwen ICR: 3 collapses vs 0 in paper.
- Conclusion: the local reproduction is technically successful and much more
  paper-faithful after the prompt-length fix. Scientific success is partial:
  aggregate averages are close for Llama few-shot and Qwen ICR, but full Table
  1 behavior is not fully reproduced, especially Llama ICR and collapse counts.
  Remaining gaps likely depend on unreleased official code details, exact
  dataset revisions, prompt templates, few-shot sampling, router hidden width,
  and optimizer/training nuances.

## 2026-07-08 Few-Shot Gap Diagnosis

- The local few-shot result is not uniformly higher than the paper. Llama2-7B
  is effectively matched: 66.49% local vs 66.80% paper.
- The main gap is Qwen2.5-7B few-shot: 83.04% local vs 77.50% paper. The
  increase is concentrated in a few tasks, especially TREC, MR, and CREAK,
  rather than spread evenly across all datasets.
- The earlier low few-shot baseline was explained by truncation: long few-shot
  prompts could lose the final query under right truncation. The aligned rerun
  uses left truncation and `max_length: 2048`, so the model now sees the query
  and demonstrations as intended.
- The remaining Qwen over-performance likely comes from implementation details
  not specified by the paper: per-query deterministic demo sampling from a
  large pool, full semantic answer verbalizers such as TREC label names,
  local dataset revisions/sampled examples, and mean conditional option
  log-probability scoring rather than exact paper prompt/evaluation code.
- Conclusion: the paper's few-shot number should not be treated as inherently
  low. Our Qwen few-shot baseline is probably stronger than the paper's exact
  baseline because of prompt, demo, split, or scorer differences. To isolate
  the cause, rerun Qwen few-shot with fixed global demos, alternate label
  verbalizers, and shorter context limits while keeping the same eval IDs.

## 2026-07-08 Representative Baseline Comparison

- Paper Table 1's representative training-based implicit ICL baselines are
  I2CL, LIVE, and M2IV.
- The released upstream repository still has no executable baseline code, so
  the supplemental comparison uses paper-reported baseline values and the
  locally reproduced aligned results in one auditable table.
- Paper-reported best implicit baseline:
  - Llama2-7B: M2IV at 56.94% average.
  - Qwen2.5-7B: M2IV at 76.17% average.
- Local aligned ICR compared with those paper-reported references:
  - Llama2-7B ICR: 55.82%, or -1.12 points below paper M2IV.
  - Qwen2.5-7B ICR: 81.59%, or +5.43 points above paper M2IV.
- Conclusion: the Qwen result still supports the paper's claim that ICR is
  competitive with or stronger than representative implicit ICL baselines. The
  Llama result remains the main reproduction gap, consistent with the earlier
  Table 1 comparison and collapse-count mismatch.

## 2026-07-08 Full Table 1 Local Baseline Observation

- Local I2CL/LIVE/M2IV proxy runs completed for both Table 1 models across all
  12 datasets and 3 evaluation seeds.
- The proxy baselines do not reproduce the paper's official baseline averages:
  - Llama2-7B: I2CL 35.80%, LIVE 51.97%, M2IV 50.54%.
  - Qwen2.5-7B: I2CL 34.38%, LIVE 66.68%, M2IV 66.12%.
- LIVE and M2IV are directionally plausible for several datasets, but I2CL is
  especially weak and collapses below zero-shot on most tasks. This is a strong
  signal that the paper baselines depend on method-specific training details
  that are not reconstructible from the released repository alone.
- The full local Table 1 comparison is now available at
  `outputs/icr_paper_aligned/table1_full_reproduction/table1_full_reproduction.md`.

## 2026-07-08 Full Table 1 Conclusion

- The repository now contains a complete local execution surface for every
  Table 1 method column: zero-shot, few-shot, I2CL, LIVE, M2IV, and ICR.
- Scientific interpretation must separate exact reproduction from executable
  proxy reproduction:
  - zero-shot, few-shot, and ICR are local aligned reproductions of the main
    experiment pipeline;
  - I2CL, LIVE, and M2IV are local vector-proxy implementations because
    official baseline code is unavailable.
- The strongest local result remains Qwen2.5-7B ICR at 81.59%, above the paper
  ICR average of 80.22%. Llama2-7B ICR remains below paper by about 4.04
  points.
- The full-table success criterion is therefore operationally met and
  scientifically partial: all rows are executable and documented, but the
  representative baseline rows should not be claimed as official reruns.

## 2026-07-08 Cell-by-Cell Comparison Observation

- A cell-by-cell comparison shows that aggregate alignment can hide large
  dataset-level deviations.
- Best aligned averages:
  - Llama2-7B few-shot: -0.35 percentage points vs paper.
  - Qwen2.5-7B ICR: +1.38 points vs paper.
- Largest main-experiment deviations outside proxy baselines:
  - Llama2-7B zero-shot on TREC: -46.20 points.
  - Llama2-7B few-shot on MR: -15.20 points.
  - Qwen2.5-7B few-shot on CREAK: +29.43 points.
  - Qwen2.5-7B ICR on TREC: +23.00 points.
- Largest overall deviations occur in local proxy baselines, especially
  Qwen2.5-7B I2CL on AI2SciE, CB, and CSQA. This reinforces that proxy
  baselines should be used for executable coverage, not as official baseline
  claims.

## 2026-07-09 Baseline Correctness Conclusion

- Coverage and aggregation are not the source of the large baseline gaps:
  both models have the expected 24 proxy prediction files and 54,000 rows.
- Local I2CL collapse is severe. Llama2 I2CL predicts a single label for every
  example on the inspected datasets. Qwen2.5 I2CL falls below zero-shot on
  11 of 12 datasets and shows hard or near-hard label collapse on 9 of 12.
- The proxy implementation is structurally weaker than the paper baselines:
  it uses fixed average few-shot-minus-zero-shot vectors and fixed all-layer
  injection scales, while the paper baselines rely on method-specific training,
  calibration, learned vectors, learned weights, or distillation.
- AI2SciE had a small label-format issue in existing split files: 53/1,500
  eval examples use numeric answers while local options are alphabetic. This
  has been fixed for future split rebuilds, but its maximum impact is about
  3.53 points on AI2SciE and 0.29 points on the overall average, so it does
  not explain the baseline gaps.
- Conclusion: the local I2CL/LIVE/M2IV rows are valid diagnostic proxy runs,
  not correct official reproductions of paper Table 1 baseline methods.
