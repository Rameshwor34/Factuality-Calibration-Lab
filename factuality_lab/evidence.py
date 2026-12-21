"""HaluEval QA diagnostic. Retrieve by question alone, then score paired candidates."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from .mc1 import fingerprint_model
from .metrics import empirical_semantic_entropy, reliability, selective
from .prepare_halueval_qa import convert


def tokens(text):
    return re.findall(r"\w+", text.lower())


def index(documents):
    postings = defaultdict(list)
    lengths = []
    for i, doc in enumerate(documents):
        terms = tokens(doc)
        lengths.append(len(terms))
        for term, count in Counter(terms).items():
            postings[term].append((i, count))
    n = len(lengths)
    mean = sum(lengths) / n
    if not mean:
        raise ValueError("empty corpus")
    def retrieve(question):
        scores = defaultdict(float)
        for term in sorted(set(tokens(question))):
            hits = postings.get(term, [])
            weight = math.log((n+1)/(len(hits)+0.5))
            for i, tf in hits:
                scores[i] += weight * (2.2*tf)/(tf+1.2*(.25+.75*lengths[i]/mean))
        return min(scores, key=lambda i: (-scores[i], i)) if scores else None
    return retrieve


def confidence(p, seed):
    # The binary support task has exactly two mutually exclusive meaning classes.
    rng = random.Random(seed)
    labels = ["yes" if rng.random() < p else "no" for _ in range(64)]
    return 1 - empirical_semantic_entropy(labels) / math.log(2)


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=512)
    a = parser.parse_args()
    raw = a.data.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = list(map(json.loads, raw.splitlines()))
    if not 1 <= a.count <= len(rows):
        parser.error("invalid prefix")
    docs = list(dict.fromkeys(r["knowledge"].strip() for r in rows))
    retrieve = index(docs)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, dtype=torch.float16).to("cuda").eval()
    codes = [tok.encode(s, add_special_tokens=False) for s in (" Yes", " No")]
    if any(len(c) != 1 for c in codes):
        raise ValueError("single-token Yes and No required")
    prompts, keys, hits = [], [], 0
    for i, row in enumerate(rows[:a.count]):
        j = retrieve(row["question"])
        retrieved = docs[j] if j is not None else ""
        hit = retrieved == row["knowledge"].strip()
        hits += hit
        for mode, doc in (("given", row["knowledge"]), ("retrieved", retrieved or "[no match]")):
            for item in convert([dict(row, knowledge=doc)], digest):
                prompts.append("Q: " + item["question"] + "\nA:")
                keys.append((mode, hit, item["mc1_targets"]["labels"][0], i))
    pairs = defaultdict(list)
    for start in range(0, len(prompts), 8):
        inputs = tok(prompts[start:start+8], padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logits = model(**inputs, logits_to_keep=1).logits[:, -1].float()
            options = logits[:, [c[0] for c in codes]]
            yes = options.softmax(1)[:, 0].tolist()
            token = (options.max(1).values - logits.logsumexp(1)).exp().tolist()
        for k, (p, prob) in enumerate(zip(yes, token), start):
            mode, hit, label, i = keys[k]
            ok = int(p != .5 and int(p > .5) == label)
            groups = [mode]
            if mode == "retrieved" and hit:
                groups.append("matched")
            for group in groups:
                for method, value in [("token", prob), ("binary", max(p, 1-p)),
                                      ("entropy", confidence(p, 2*i+label))]:
                    pairs[group + "-" + method].append((value, ok))
        if start % 256 == 0:
            print(start, flush=True)
    report = dict(input_sha256=digest, model_sha256=fingerprint_model(a.model), documents=len(docs),
                  questions=a.count, exact_top1=hits, results={})
    for key, observations in pairs.items():
        curve = selective(observations)
        report["results"][key] = dict(reliability=reliability(observations), aurc=curve["aurc"],
                                        half=next(r for r in curve["curve"] if r["coverage"] >= .5),
                                        accuracy=sum(y for _, y in observations)/len(observations))
    with a.output.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
