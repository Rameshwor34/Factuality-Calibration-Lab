"""Metrics for externally judged factuality/faithfulness records."""
from collections import Counter
import math
import random


def validate_pairs(pairs):
    data = []
    for p, y in pairs:
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("confidence must be a finite number in [0,1]")
        if y not in (0, 1) or isinstance(y, str):
            raise ValueError("label must be binary 0 or 1")
        data.append((float(p), int(y)))
    if not data: raise ValueError("at least one judged record is required")
    return data


def reliability(pairs, bins=10):
    data = validate_pairs(pairs)
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
        raise ValueError("bins must be a positive integer")
    groups = [[] for _ in range(bins)]
    for p, y in data: groups[min(int(p*bins), bins-1)].append((p, y))
    table, ece = [], 0.0
    for i, group in enumerate(groups):
        count = len(group)
        confidence = sum(p for p, _ in group)/count if count else None
        accuracy = sum(y for _, y in group)/count if count else None
        if count: ece += count/len(data)*abs(confidence-accuracy)
        table.append(dict(lower=i/bins, upper=(i+1)/bins, count=count, confidence=confidence, accuracy=accuracy))
    brier = sum((p-y)**2 for p, y in data)/len(data)
    return dict(n=len(data), ece=ece, brier=brier, bins=table)


def selective(pairs):
    data = sorted(validate_pairs(pairs), key=lambda x: x[0], reverse=True)
    n = len(data); correct = 0; accepted = 0; area = 0.0; curve = []
    while accepted < n:
        threshold = data[accepted][0]; start = accepted
        while accepted < n and data[accepted][0] == threshold:
            correct += data[accepted][1]; accepted += 1
        coverage = accepted/n; risk = 1 - correct/accepted
        area += (accepted-start)/n * risk
        curve.append(dict(threshold=threshold, accepted=accepted, coverage=coverage, risk=risk))
    return dict(aurc=area, curve=curve)


def bootstrap(pairs, bins=10, repeats=1000, seed=17):
    data = validate_pairs(pairs)
    if repeats < 2: raise ValueError("at least two bootstrap repeats required")
    rng = random.Random(seed); values = []
    for _ in range(repeats):
        sample = [data[rng.randrange(len(data))] for _ in data]
        values.append((reliability(sample, bins)["ece"], selective(sample)["aurc"]))
    def interval(index):
        ordered = sorted(v[index] for v in values)
        return [ordered[int(.025*(repeats-1))], ordered[int(.975*(repeats-1))]]
    return dict(repeats=repeats, seed=seed, method="percentile", ece_95=interval(0), aurc_95=interval(1))


def empirical_semantic_entropy(cluster_ids):
    """Entropy of empirical cluster frequencies; caller supplies semantic equivalence labels."""
    ids = list(cluster_ids)
    if not ids or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError("nonempty string cluster ids required")
    counts = Counter(ids); n = len(ids)
    return -sum((c/n)*math.log(c/n) for c in counts.values())


def geometric_token_probability(log_probs):
    """Length-normalized token probability proxy, not a probability of truth."""
    values = list(log_probs)
    if not values or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x > 0 for x in values):
        raise ValueError("finite nonpositive log probabilities required")
    return math.exp(sum(values)/len(values))
