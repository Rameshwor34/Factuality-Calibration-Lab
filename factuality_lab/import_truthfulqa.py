# Convert a local multiple-choice parquet to MC1 JSONL.
import argparse
import hashlib
import io
import json
from pathlib import Path
from factuality_lab.mc1 import validate


def convert(rows, source_sha256):
    result, seen = [], set()
    for index, row in enumerate(rows, 1):
        question, choices, labels = validate(row)
        if question in seen:
            raise ValueError(f"duplicate question on source row {index}")
        seen.add(question)
        result.append({"question": question, "mc1_targets": {"choices": choices, "labels": labels},
                       "source_sha256": source_sha256, "source_row_1based": index})
    if not result:
        raise ValueError("source has no rows")
    return result


def main():
    parser = argparse.ArgumentParser(description="Convert a local multiple-choice parquet to MC1 JSONL")
    parser.add_argument("input")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source, output = Path(args.input), Path(args.out)
    if source.resolve() == output.resolve():
        parser.error("input and output must differ")
    if output.exists():
        parser.error("output already exists")
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("pyarrow is required to read parquet") from exc
    table = pq.read_table(io.BytesIO(data), columns=["question", "mc1_targets"])
    rows = convert(table.to_pylist(), digest)
    payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    print(f"converted {len(rows)} rows; source sha256={digest}")


if __name__ == "__main__":
    main()
