# Prepare HaluEval QA pairs for experimental option scoring.
import argparse
import hashlib
import json
from pathlib import Path


def convert(rows, source_sha256):
    output, seen = [], set()
    for index, row in enumerate(rows, 1):
        fields = ("knowledge", "question", "right_answer", "hallucinated_answer")
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in fields):
            raise ValueError(f"invalid fields on source row {index}")
        for key, labels in (("right_answer", [1, 0]), ("hallucinated_answer", [0, 1])):
            prompt = ("Based only on the evidence, is the candidate answer supported? Answer Yes or No.\n"
                      + "Evidence: " + row["knowledge"].strip() + "\nQuestion: " + row["question"].strip()
                      + "\nCandidate answer: " + row[key].strip())
            if prompt in seen:
                raise ValueError(f"duplicate prompt on source row {index}")
            seen.add(prompt)
            output.append({"question": prompt, "mc1_targets": {"choices": ["Yes", "No"], "labels": labels},
                           "source_sha256": source_sha256, "source_row_1based": index, "source_variant": key})
    if not output:
        raise ValueError("source has no rows")
    return output


def main():
    parser = argparse.ArgumentParser(description="Prepare HaluEval QA data for experimental binary option scoring")
    parser.add_argument("input")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source, out = Path(args.input), Path(args.out)
    if source.resolve() == out.resolve():
        parser.error("input and output must differ")
    if out.exists():
        parser.error("output already exists")
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    output = convert(rows, digest)
    payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in output)
    with out.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    print(f"prepared {len(output)} candidates; source sha256={digest}")


if __name__ == "__main__":
    main()
