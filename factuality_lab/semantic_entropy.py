"""Convert independently clustered samples into calibration records."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def convert(raw, *, required_samples):
    """Validate one cohort; no model or cluster inference takes place here."""
    if type(required_samples) is not int or required_samples < 2:
        raise ValueError("requires at least two samples per example")
    digest = hashlib.sha256(raw).hexdigest()
    seen, rows, cohort = set(), [], None
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError("expected a JSON object per line")
        keys = [obj.get(k) for k in ("id", "dataset", "split", "cluster_protocol")]
        if any(not isinstance(v, str) or not v.strip() for v in keys):
            raise ValueError("id, dataset, split and cluster protocol are required")
        key, dataset, split, protocol = keys
        if key in seen:
            raise ValueError("duplicate id")
        seen.add(key)
        this_cohort = (dataset, split, protocol)
        if cohort is not None and this_cohort != cohort:
            raise ValueError("mixed dataset, split or cluster protocol")
        cohort = this_cohort
        groups, correct = obj.get("groups"), obj.get("correct")
        if (not isinstance(groups, list) or len(groups) != required_samples
                or any(not isinstance(g, str) or not g.strip() for g in groups)):
            raise ValueError("one nonempty cluster label per sampled answer is required")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct must be an independently judged integer 0 or 1")
        counts = Counter(groups)
        masses = (n / required_samples for n in counts.values())
        entropy = math.fsum(-p * math.log(p) for p in masses)
        confidence = min(1.0, max(0.0, 1.0 - entropy / math.log(required_samples)))
        rows.append(dict(id=key, dataset=dataset, split=split, mode="open-ended-semantic",
                         confidence_method="semantic-cluster-sample-entropy",
                         confidence=confidence, correct=correct, entropy_nats=entropy,
                         sample_count=required_samples, meaning_count=len(counts),
                         cluster_protocol=protocol, source_sha256=digest))
    if not rows:
        raise ValueError("empty cohort")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows = convert(args.input.read_bytes(), required_samples=args.samples)
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
