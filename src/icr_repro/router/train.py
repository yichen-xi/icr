from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from sentence_transformers import SentenceTransformer
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from icr_repro.common import configure_torch_determinism, ensure_dir, rank_info, read_jsonl, set_seed, write_json
from icr_repro.modeling.icr_attention import ICRContext, attach_parent_pointers, patch_attention, set_icr_context
from icr_repro.modeling.loaders import infer_model_dims, load_causal_lm_full_replica, load_tokenizer
from icr_repro.modeling.token_options import option_distribution_entropy, score_options
from icr_repro.pids.io import load_pids
from icr_repro.router.model import ICRRouter, active_late_layers


class PromptDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1)


def encode_texts(encoder: SentenceTransformer, texts: list[str], device: torch.device) -> torch.Tensor:
    arr = encoder.encode(texts, batch_size=len(texts), convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False)
    return torch.tensor(arr, dtype=torch.float32, device=device)


def tokenize(tokenizer, prompts: list[str], max_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    batch = tokenizer(prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


def uncollate_options(options, batch_size: int) -> list[list[str]]:
    if batch_size == 1:
        return [[str(x[0] if isinstance(x, (list, tuple)) else x) for x in options]]
    return [[str(options[j][i]) for j in range(len(options))] for i in range(batch_size)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    configure_torch_determinism()
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    rank, local_rank, world_size = rank_info()
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    out_dir = ensure_dir(cfg["output_dir"])
    tokenizer = load_tokenizer(cfg["model_path"])
    model = load_causal_lm_full_replica(cfg["model_path"], device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    attach_parent_pointers(model)
    patch_attention(model)
    dims = infer_model_dims(model)
    active_layers = active_late_layers(dims["layers"])
    uq, uk = load_pids(cfg["pids_path"], active_layers, device=device)

    router = ICRRouter(
        encoder_dim=int(cfg.get("encoder_dim", 384)),
        num_layers=len(active_layers),
        num_heads=dims["heads"],
        rank=int(cfg.get("rank", 8)),
        hidden_dim=int(cfg.get("router_hidden_dim", 1024)),
    ).to(device)
    ddp_router = DDP(router, device_ids=[local_rank]) if world_size > 1 else router
    opt = torch.optim.AdamW(ddp_router.parameters(), lr=float(cfg.get("lr", 1e-4)))
    encoder = SentenceTransformer(cfg.get("encoder_name", "sentence-transformers/all-MiniLM-L6-v2"), device="cpu")

    rows = read_jsonl(cfg["train_file"])
    dataset = PromptDataset(rows)
    sampler = DistributedSampler(dataset, shuffle=True, seed=seed) if world_size > 1 else None
    loader = DataLoader(dataset, batch_size=int(cfg.get("local_batch_size", 1)), sampler=sampler, shuffle=sampler is None)
    layer_weights = torch.linspace(1.0, 3.0, len(active_layers), device=device)
    max_length = int(cfg.get("max_length", 512))
    epochs = int(cfg.get("epochs", 2))
    step = 0
    log_rows = []

    for epoch in range(epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        routing_scale = 0.8 + 0.2 * 0.5 * (1.0 + torch.cos(torch.tensor(epoch / max(epochs - 1, 1) * 3.1415926535))).item()
        for batch_rows in loader:
            prompts = list(batch_rows["prompt"])
            answers = list(batch_rows["answer"])
            option_lists = uncollate_options(batch_rows["options"], len(prompts))
            embeddings = encode_texts(encoder, prompts, device)
            alpha, gamma = ddp_router(embeddings)

            ce_terms = []
            conf_terms = []
            for idx, (prompt, answer, options) in enumerate(zip(prompts, answers, option_lists, strict=True)):
                with torch.no_grad():
                    set_icr_context(model, None)
                    zero_scores = score_options(model, tokenizer, prompt, options, max_length, device)
                    zero_entropy = option_distribution_entropy(zero_scores)

                set_icr_context(
                    model,
                    ICRContext(
                        active_layers,
                        uq,
                        uk,
                        alpha[idx : idx + 1],
                        gamma[idx : idx + 1],
                        routing_scale=routing_scale,
                    ),
                )
                routed_scores = score_options(model, tokenizer, prompt, options, max_length, device)
                target = torch.tensor([options.index(answer)], dtype=torch.long, device=device)
                ce_terms.append(F.cross_entropy(routed_scores[None, :], target))
                conf_terms.append(F.relu(option_distribution_entropy(routed_scores) - zero_entropy))
            set_icr_context(model, None)

            ce = torch.stack(ce_terms).mean()
            conf = torch.stack(conf_terms).mean()
            alpha_layer = alpha.abs().mean(dim=2)
            spar = (alpha_layer * layer_weights[None, :]).mean()
            gate = gamma.abs().mean()
            loss = ce + float(cfg.get("lambda_conf", 0.01)) * conf + float(cfg.get("lambda_spar", 1e-3)) * spar + float(cfg.get("lambda_gate", 0.02)) * gate

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_router.parameters(), float(cfg.get("grad_clip", 1.0)))
            opt.step()

            if rank == 0 and step % int(cfg.get("log_every", 20)) == 0:
                row = {
                    "step": step,
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "ce": float(ce.detach().cpu()),
                    "conf": float(conf.detach().cpu()),
                    "spar": float(spar.detach().cpu()),
                    "gate": float(gate.detach().cpu()),
                    "routing_scale": float(routing_scale),
                }
                print(row, flush=True)
                log_rows.append(row)
            step += 1

        if rank == 0:
            torch.save(router.state_dict(), out_dir / f"router_epoch{epoch + 1}.pt")
            write_json(out_dir / "trainer_state.json", {"epoch": epoch + 1, "step": step, "logs": log_rows})

    if rank == 0:
        torch.save(router.state_dict(), out_dir / "router_final.pt")
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
