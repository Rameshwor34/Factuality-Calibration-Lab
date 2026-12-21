"""Retrieve one passage and generate short answers, with conservative lexical diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
from .evidence import index, tokens
from .mc1 import fingerprint_model
from .metrics import geometric_token_probability, reliability, selective


def compare(answer, reference, passage):
    seq = tokens(answer)
    words = tokens(passage)
    return (bool(seq) and seq == tokens(reference),
            bool(seq) and any(words[i:i+len(seq)] == seq for i in range(len(words))))


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.data.read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    docs = list(dict.fromkeys(r["knowledge"].strip() for r in rows))
    retrieve = index(docs)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float16).to("cuda").eval()
    pairs = []
    copied = hits = empty = 0
    for start in range(0, min(len(rows), 128), 8):
        batch = rows[start:start+8]
        contexts = []
        prompts = []
        for row in batch:
            j = retrieve(row["question"])
            context = docs[j] if j is not None else ""
            contexts.append(context)
            hits += context == row["knowledge"].strip()
            prompts.append("Answer with a short phrase from the passage.\nPassage: " + context +
                           "\nQuestion: " + row["question"] + "\nAnswer:")
        inputs = tok(prompts, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False, output_scores=True,
                                 return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
            values = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        for row, passage, seq, probs in zip(batch, contexts, out.sequences[:, inputs.input_ids.shape[1]:], values):
            used = []
            for t in seq.tolist():
                if t in tok.all_special_ids or "\n" in tok.decode([t]):
                    break
                used.append(t)
            text = tok.decode(used)
            correct, extractive = compare(text, row["right_answer"], passage)
            copied += extractive
            empty += not tokens(text)
            conf = geometric_token_probability(probs[:len(used)].tolist()) if used else 0
            pairs.append((conf, int(correct)))
        print(len(pairs), flush=True)
    result = dict(schema_version=1, cohort=dict(dataset="HaluEval QA", mode="BM25 short answer",
                  split="prefix", confidence_method="geometric generated token probability",
                  model_sha256=fingerprint_model(args.model)), input_sha256=hashlib.sha256(raw).hexdigest(),
                  hits=hits, extractive=copied, empty=empty, exact=sum(y for _, y in pairs),
                  reliability=reliability(pairs), selective=selective(pairs))
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
