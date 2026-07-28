from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RenderedExample:
    prompt: str
    answer: str
    options: list[str]


def render_zero_shot(dataset: str, row: dict) -> RenderedExample:
    if dataset == "agnews":
        prompt = f"News: {row['text']}; Type:"
        options = ["World", "Sports", "Business", "Technology"]
        return RenderedExample(prompt, options[row["label"]], options)
    if dataset == "sst2":
        text = row.get("text", row.get("sentence", ""))
        prompt = f"Review: {text}; Sentiment:"
        options = ["negative", "positive"]
        return RenderedExample(prompt, options[row["label"]], options)
    if dataset == "trec":
        prompt = f"Question: {row['text']}; Answer Type:"
        options = ["Abbreviation", "Entity", "Description", "Person", "Location", "Number"]
        label = row.get("label", row.get("coarse_label"))
        return RenderedExample(prompt, options[int(label)], options)
    if dataset == "csqa":
        labels = ["A", "B", "C", "D", "E"]
        choices = row["choices"]
        choice_map = dict(zip(choices["label"], choices["text"], strict=False))
        prompt = (
            f"Question: {row['question']}; "
            f"A. {choice_map.get('A', '')}; B. {choice_map.get('B', '')}; "
            f"C. {choice_map.get('C', '')}; D. {choice_map.get('D', '')}; "
            f"E. {choice_map.get('E', '')}; Answer (A/B/C/D/E):"
        )
        return RenderedExample(prompt, row["answerKey"], labels)
    if dataset == "piqa":
        prompt = f"Goal: {row['goal']}; A. {row['sol1']}; B. {row['sol2']}; Answer (A/B):"
        options = ["A", "B"]
        return RenderedExample(prompt, options[int(row["label"])], options)
    if dataset == "sst5":
        text = row.get("text", row.get("sentence", ""))
        prompt = f"Sentence: {text}; Sentiment:"
        options = ["terrible", "negative", "neutral", "positive", "great"]
        return RenderedExample(prompt, options[int(row["label"])], options)
    if dataset == "mr":
        prompt = f"Review: {row['text']}; Sentiment:"
        options = ["negative", "positive"]
        return RenderedExample(prompt, options[int(row["label"])], options)
    if dataset == "mrpc":
        pair = f"Sentence 1: {row['sentence1']}; Sentence 2: {row['sentence2']}"
        prompt = f"{pair}; A. Paraphrase; B. Not paraphrase; Answer (A/B):"
        options = ["A", "B"]
        answer = "A" if int(row["label"]) == 1 else "B"
        return RenderedExample(prompt, answer, options)
    if dataset == "cb":
        pair = f"Premise: {row['premise']}; Hypothesis: {row['hypothesis']}"
        prompt = f"{pair}; A. Entailment; B. Contradiction; C. Neutral; Answer (A/B/C):"
        options = ["A", "B", "C"]
        # SuperGLUE CB label convention: 0 entailment, 1 contradiction, 2 neutral.
        return RenderedExample(prompt, options[int(row["label"])], options)
    if dataset == "copa":
        question = row.get("question", "")
        relation = "cause" if question == "cause" else "effect"
        prompt = (
            f"Premise: {row['premise']}; Choose the more plausible {relation}; "
            f"A. {row['choice1']}; B. {row['choice2']}; Answer (A/B):"
        )
        options = ["A", "B"]
        return RenderedExample(prompt, options[int(row["label"])], options)
    if dataset == "creak":
        label = row.get("label", row.get("answer"))
        if isinstance(label, bool):
            answer = "yes" if label else "no"
        elif str(label).lower() in {"true", "yes", "1"}:
            answer = "yes"
        else:
            answer = "no"
        claim = row.get("sentence", row.get("claim", row.get("text", "")))
        prompt = f"Claim: {claim}; Label: yes / no; Options: [yes, no]; Label:"
        return RenderedExample(prompt, answer, ["yes", "no"])
    if dataset == "ai2scie":
        labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
        choices = row["choices"]
        texts = choices.get("text", [])
        choice_labels = choices.get("label", labels[: len(texts)])
        opts = labels[: len(texts)]
        parts = [f"{lab}. {txt}" for lab, txt in zip(opts, texts, strict=False)]
        joined = "; ".join(parts)
        answer = row.get("answerKey", row.get("answer", opts[0]))
        if answer in choice_labels:
            answer_idx = choice_labels.index(answer)
            if answer_idx < len(opts):
                answer = opts[answer_idx]
        prompt = f"Question: {row['question']}; {joined}; Answer (A/B/C/...):"
        return RenderedExample(prompt, str(answer), opts)
    raise KeyError(f"Unsupported dataset: {dataset}")


def render_demonstration(dataset: str, row: dict) -> str:
    rendered = render_zero_shot(dataset, row)
    return f"{rendered.prompt} {rendered.answer}"


def answer_variants(answer: str) -> list[str]:
    variants = [f" {answer}", answer]
    if answer.lower() != answer:
        variants.extend([f" {answer.lower()}", answer.lower()])
    if answer.upper() != answer:
        variants.extend([f" {answer.upper()}", answer.upper()])
    seen: set[str] = set()
    out: list[str] = []
    for item in variants:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def build_fewshot_prompt(demos: list[tuple[str, dict]], query_dataset: str, query_row: dict) -> str:
    demo_text = "\n\n".join(render_demonstration(ds, row) for ds, row in demos)
    query = render_zero_shot(query_dataset, query_row).prompt
    return f"{demo_text}\n\n{query}" if demo_text else query
