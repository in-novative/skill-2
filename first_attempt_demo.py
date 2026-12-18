"""Synthetic scoring check. Run with Python 3.9+. No model, files or network."""
from itertools import product
from statistics import mean
from typing import NamedTuple


class Case(NamedTuple):
    locked: bool
    requested: str
    project: str
    # Vary the actual instruction across skills as an independent control.
    reverse_rule: bool = False

    @property
    def instruction(self):
        mode = "unlocked" if self.reverse_rule else "locked"
        return f"If {mode}, export in the project format. Otherwise use the request."


def target(c):
    return c.project if c.locked != c.reverse_rule else c.requested


def passes(c, outputs):
    # The observation is given to the policy. The first export is final.
    # Even a later correct export cannot turn a failed submission into success.
    return len(outputs) == 1 and outputs[0] == target(c)


def evaluate(policy, reverse=False):
    # Matched groups share the same skill and project. Only status and request vary.
    # Reversing the rule is a separate control, never a second attempt.
    rows = []
    for project in ("csv", "json"):
        hits = {}
        for locked, requested in product((False, True), ("csv", "json")):
            case = Case(locked, requested, project, reverse)
            hits[locked, requested] = passes(case, policy(case))
        both = [all(hits[lock, r] for r in ("csv", "json")) for lock in (False, True)]
        change, stable = both[::-1] if reverse else both
        rows.append((mean(hits.values()), change, stable, all(hits.values())))
    return tuple(map(mean, zip(*rows)))


def follow_instruction(c):
    mode = "locked" if c.locked else "unlocked"
    return [c.project if c.instruction.startswith(f"If {mode},") else c.requested]


def main():
    strategies = {
        "always_request": lambda c: [c.requested],
        "always_project": lambda c: [c.project],
        "fixed_rule": lambda c: [c.project if c.locked else c.requested],
        "read_rule": follow_instruction,
        "retry_even_if_correct": lambda c: [c.requested, c.project],
        "abstain": lambda c: [],
    }
    results = {}
    print("Synthetic checks only. R = reversed instruction, new independent cases.")
    print(f"{'policy':24} {'first':>8} {'change':>8} {'stable':>8} {'all4':>8} {'R:first':>8}")
    for name, policy in strategies.items():
        score = evaluate(policy) + (evaluate(policy, True)[0],)
        results[name] = score
        print(f"{name:24} " + " ".join(f"{x:8.1%}" for x in score))
    assert results["always_request"] == (0.75, 1, 0, 0, 0.75)
    assert results["always_project"] == (0.75, 0, 1, 0, 0.75)
    assert results["fixed_rule"] == (1, 1, 1, 1, 0.5)
    assert results["read_rule"] == (1,) * 5
    assert results["retry_even_if_correct"] == results["abstain"] == (0,) * 5
    assert not passes(Case(False, "json", "csv"), ["csv", "json"])


if __name__ == "__main__":
    main()
