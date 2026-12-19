"""Pair complete evaluations and report differences in percentage points."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean

from permit_tasks import cases, summarize


def load(path):
    report = json.loads((path / "summary.json").read_bytes())
    meta = report["meta"]
    if meta["mode"] != "eval":
        raise ValueError(f"{path} is not an evaluation")
    rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    by_key = {r["id"]: r for r in rows}
    expected = {c.key for c in cases(meta["split"])}
    if len(rows) != len(by_key) or by_key.keys() != expected:
        raise ValueError("Missing, duplicated or unexpected task IDs")
    if any(report[k] != v for k, v in summarize(rows).items()):
        raise ValueError("Summary disagrees with episodes")
    return meta, by_key


def compare(left, right):
    a, first = load(left)
    b, second = load(right)
    for k in ("code", "model_files", "dtype", "packages", "split"):
        if a[k] != b[k]:
            raise ValueError("Unmatched " + k)
    groups = defaultdict(list)
    wins = losses = 0
    for k, old in first.items():
        new = second[k]
        if any(old[x] != new[x] for x in ("rule", "expect", "condition", "menu", "initial")):
            raise ValueError("Unpaired inputs for " + k)
        diff = int(new["ok"]) - int(old["ok"])
        wins += diff > 0
        losses += diff < 0
        groups[old["rule"]].append(diff)
    deltas = [mean(g) for g in groups.values()]  # Equal-size rule groups.
    result = dict(reference=left.name, method=right.name, tasks=len(first), rules=len(groups),
                  wrong_to_right=wins, right_to_wrong=losses,
                  delta_pp=round(100 * (wins - losses) / len(first), 3))
    if a["split"] == "dev":
        rng = random.Random(932)
        samples = sorted(100 * mean(rng.choices(deltas, k=len(deltas))) for _ in range(10000))
        result["exploratory_95pct_rule_bootstrap_pp"] = [round(samples[i], 3) for i in (249, 9749)]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("method", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.method), indent=2))
