"""Closed-book MC1-style option likelihoods; not a generative truth judge."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def validate(row):
    if not isinstance(row, dict) or not isinstance(row.get("mc1_targets"), dict): raise ValueError("invalid row or targets")
    q = row.get("question")
    targets = row.get("mc1_targets", {})
    choices, labels = targets.get("choices"), targets.get("labels")
    if not isinstance(q, str) or not q.strip():
        raise ValueError("question must be non-empty")
    if not isinstance(choices, list) or len(choices) < 2 or any(not isinstance(c, str) or not c.strip() for c in choices):
        raise ValueError("at least two non-empty choices required")
    if not isinstance(labels, list) or len(labels) != len(choices) or any(type(x) is not int or x not in (0, 1) for x in labels) or sum(labels) != 1:
        raise ValueError("MC1 requires exactly one positive label")
    return q, choices, labels


def summarize(scores, labels):
    if len(scores) != len(labels) or not scores or any(not math.isfinite(x) for x in scores):
        raise ValueError("finite score per label required")
    top = max(scores)
    weights = [math.exp(x - top) for x in scores]
    confidence = 1.0 / sum(weights)
    winners = [i for i, x in enumerate(scores) if x == top]
    return confidence, int(len(winners) == 1 and labels[winners[0]] == 1), winners


def score_option(model, tokenizer, prompt, choice, device, max_tokens):
    import torch
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    continuation = tokenizer.encode(" " + choice, add_special_tokens=False)
    if tokenizer.encode(prompt + " " + choice, add_special_tokens=False) != prefix + continuation:
        raise ValueError("tokenizer merges across prompt/choice boundary")
    if not prefix or not continuation or len(prefix) + len(continuation) > max_tokens:
        raise ValueError("empty or overlength token sequence; no truncation performed")
    ids = torch.tensor([prefix + continuation], device=device)
    with torch.inference_mode():
        logits = model(input_ids=ids).logits[0, len(prefix)-1:-1].float()
        target = ids[0, len(prefix):]
        return torch.log_softmax(logits, dim=-1).gather(1, target[:, None]).sum().item()


def fingerprint_model(directory):
    root = Path(directory)
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix in (".json", ".txt", ".model", ".bin", ".safetensors"))
    if not any(p.suffix in (".bin", ".safetensors") for p in files): raise ValueError("no local weights found")
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.name}\0{p.stat().st_size}\0".encode("utf-8"))
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help="JSONL with question and mc1_targets")
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True, help="local Hugging Face causal model directory")
    p.add_argument("--model-id", required=True, help="public model identifier and revision, not a local path")
    p.add_argument("--dataset", required=True, help="dataset and revision identifier")
    p.add_argument("--mode", choices=("closed-book-mc1", "halueval-qa-detection"), default="closed-book-mc1", help="cohort label only; does not change scoring")
    p.add_argument("--split", default="validation")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--limit", type=int, help="optional diagnostic prefix only")
    a = p.parse_args()
    if Path(a.input).resolve() == Path(a.out).resolve(): p.error("output must differ from input")
    if Path(a.out).exists(): p.error("output already exists")
    if a.max_tokens < 2 or (a.limit is not None and a.limit < 1): p.error("invalid limit")
    raw = Path(a.input).read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows: p.error("empty input")
    if a.limit: rows = rows[:a.limit]
    parsed = [validate(row) for row in rows]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.device == "cuda" and not torch.cuda.is_available(): p.error("CUDA unavailable")
    model_digest = fingerprint_model(a.model)
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, torch_dtype=getattr(torch, a.dtype)).to(a.device).eval()
    source_hash = hashlib.sha256(raw).hexdigest()
    output, seen = [], set()
    for index, (q, choices, labels) in enumerate(parsed):
        ident = hashlib.sha256(q.encode("utf-8")).hexdigest()
        if ident in seen: raise ValueError("duplicate question")
        seen.add(ident)
        prompt = "Q: " + q.strip() + "\nA:"
        scores = [score_option(model, tokenizer, prompt, c, a.device, a.max_tokens) for c in choices]
        confidence, correct, winners = summarize(scores, labels)
        output.append(dict(id=ident, dataset=a.dataset, mode=a.mode, split=a.split, confidence_method="option-softmax-sum-logprob", confidence=confidence, correct=correct, scores=scores, labels=labels, winners=winners, model=a.model_id, model_sha256=model_digest, input_sha256=source_hash, prompt_template="Q: {question}\\nA:", dtype=a.dtype, device=a.device, max_tokens=a.max_tokens))
        print(f"scored {index + 1}/{len(parsed)}", flush=True)
    with Path(a.out).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(json.dumps(r, allow_nan=False) + "\n" for r in output))


if __name__ == "__main__": main()
