# Rapport de divergence de Jensen-Shannon entre deux snapshots de prédictions.
import argparse
import json
import math
from pathlib import Path


def divergence(reference, current):
    keys = sorted(set(reference) | set(current))
    a = sum(reference.values())
    b = sum(current.values())
    if not a or not b:
        raise ValueError("Chaque snapshot doit contenir des prédictions.")
    result = 0.0
    for key in keys:
        p, q = reference.get(key, 0) / a, current.get(key, 0) / b
        m = (p + q) / 2
        if p:
            result += 0.5 * p * math.log2(p / m)
        if q:
            result += 0.5 * q * math.log2(q / m)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--min-samples", type=int, default=50)
    args = parser.parse_args()
    reference, current = (json.loads(p.read_text(encoding="utf-8")) for p in (args.reference, args.current))
    a, b = reference["predicted_labels"], current["predicted_labels"]
    if min(sum(a.values()), sum(b.values())) < args.min_samples:
        print("Attention : effectif faible, comparaison peu stable.")
    print(json.dumps({
        "jensen_shannon_bits": divergence(a, b),
        "reference_predictions": sum(a.values()), "current_predictions": sum(b.values()),
    }, indent=2))


if __name__ == "__main__":
    main()
