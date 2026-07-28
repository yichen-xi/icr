from __future__ import annotations

import torch
import torch.nn.functional as F

from icr_repro.prompts import answer_variants


def answer_token_sequences(tokenizer, answers: list[str]) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = {}
    for answer in answers:
        candidates = []
        for variant in answer_variants(answer):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                candidates.append([int(x) for x in ids])
        if not candidates:
            raise ValueError(f"No tokenized variant for answer {answer!r}")
        mapping[answer] = min(candidates, key=len)
    return mapping


def single_token_options(tokenizer, answers: list[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    sequences = answer_token_sequences(tokenizer, answers)
    for answer, ids in sequences.items():
        if len(ids) != 1:
            raise ValueError(f"No single-token variant for answer {answer!r}; best variant has ids {ids}")
        mapping[answer] = ids[0]
    return mapping


def score_options(model, tokenizer, prompt: str, answers: list[str], max_length: int, device: torch.device) -> torch.Tensor:
    """Return mean conditional log-probability for each answer string."""
    sequences = answer_token_sequences(tokenizer, answers)
    scores: dict[str, torch.Tensor] = {}
    single = {answer: ids[0] for answer, ids in sequences.items() if len(ids) == 1}

    if single:
        batch = tokenizer([prompt], padding=False, truncation=True, max_length=max_length, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch, use_cache=False).logits[0, -1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        for answer, token_id in single.items():
            scores[answer] = log_probs[token_id]

    for answer, answer_ids in sequences.items():
        if answer in scores:
            continue
        max_prompt_length = max(max_length - len(answer_ids), 1)
        prompt_batch = tokenizer([prompt], padding=False, truncation=True, max_length=max_prompt_length, return_tensors="pt")
        prompt_ids = prompt_batch["input_ids"][0].tolist()
        full_ids = torch.tensor([prompt_ids + answer_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(full_ids, device=device)
        logits = model(input_ids=full_ids, attention_mask=attention_mask, use_cache=False).logits[0, :-1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        start = len(prompt_ids) - 1
        token_log_probs = log_probs[start : start + len(answer_ids)].gather(
            1, full_ids[0, start + 1 : start + 1 + len(answer_ids), None]
        )
        scores[answer] = token_log_probs.mean()

    return torch.stack([scores[answer] for answer in answers])


def option_distribution_entropy(scores: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(scores, dim=-1)
    log_probs = F.log_softmax(scores, dim=-1)
    return -(probs * log_probs).sum(dim=-1)
