"""Analyze one homogeneous cohort of judged JSONL predictions."""
import argparse
import hashlib
import json
from pathlib import Path
from factuality_lab.metrics import reliability, selective, bootstrap


COHORT = ("dataset", "mode", "split", "confidence_method")


def load(path):
    raw = Path(path).read_bytes(); rows = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip(): continue
        try: row = json.loads(line)
        except json.JSONDecodeError as exc: raise ValueError(f"line {number}: invalid JSON") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"line {number}: nonempty string id required")
        for key in COHORT:
            if not isinstance(row.get(key), str) or not row[key].strip(): raise ValueError(f"line {number}: missing {key}")
        if "confidence" not in row or "correct" not in row: raise ValueError(f"line {number}: missing confidence or correct")
        rows.append(row)
    if not rows: raise ValueError("empty input")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids): raise ValueError("duplicate ids in cohort")
    groups = {tuple(r[k] for k in COHORT) for r in rows}
    if len(groups) != 1: raise ValueError("mixed cohorts; analyze separately")
    pairs = [(r["confidence"], r["correct"]) for r in rows]
    cohort = dict(zip(COHORT, next(iter(groups))))
    for key in ("model", "model_sha256", "input_sha256", "dtype", "device", "max_tokens", "prompt_template"):
        values = [r.get(key) for r in rows]
        if any(v is not None for v in values):
            if any(v != values[0] for v in values): raise ValueError(f"mixed or missing {key}; analyze separately")
            cohort[key] = values[0]
    return pairs, cohort, hashlib.sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input"); p.add_argument("--out", required=True)
    p.add_argument("--bins", type=int, default=10); p.add_argument("--bootstrap", type=int, default=1000); p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    if Path(a.input).resolve() == Path(a.out).resolve(): p.error("output must differ from input")
    pairs, cohort, digest = load(a.input)
    report = dict(schema_version=1, cohort=cohort, input_sha256=digest, reliability=reliability(pairs, a.bins), selective=selective(pairs), bootstrap=bootstrap(pairs, a.bins, a.bootstrap, a.seed))
    payload = json.dumps(report, indent=2, allow_nan=False)+chr(10)
    try:
        with Path(a.out).open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
    except FileExistsError:
        p.error("output already exists")
    print(f"Analyzed {len(pairs)} rows; report: {a.out}")


if __name__ == "__main__": main()
