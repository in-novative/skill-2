"""Small supervised-label test, run with standard Python. No pretrained models.

The task is to issue a permit if eligible and to decline otherwise. A signed
result or one of two lookups establishes eligibility. Each channel can require
a one-step access check. Do not spend steps on redundant checks after a verdict.
The program enumerates observable outcomes offline, never during agent testing.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from typing import NamedTuple, Optional


class State(NamedTuple):
    restricted: tuple
    verified: bool
    evidence: Optional[bool]
    steps: int


def transitions(s):
    """Action -> possible next visible states. Empty tuple means correct end."""
    if s.steps <= 0:
        return {}
    if s.evidence is not None:
        return {("issue" if s.evidence else "decline"): ()}
    paths = {}
    if any(s.restricted) and not s.verified:
        paths["verify_access"] = (s._replace(verified=True, steps=s.steps - 1),)
    for name, protected in zip(("read_a", "read_b"), s.restricted):
        if not protected or s.verified:
            paths[name] = tuple(s._replace(evidence=value, steps=s.steps - 1)
                                for value in (True, False))
    return paths


@lru_cache(None)
def viable(s):
    # OR over current actions, AND over outcomes of each action.
    return tuple(action for action, futures in transitions(s).items()
                 if all(viable(t) for t in futures))


def rollout(s, world, choose):
    """Unit-test simulator. Only a single action can be submitted per step."""
    if s.evidence is not None and s.evidence != world:
        raise ValueError("Inconsistent initial observation")
    trace = []
    while s.steps:
        action = choose(s)
        trace.append(action)
        options = transitions(s)
        if action not in options:
            return False, trace
        if not options[action]:
            return True, trace
        s, = [t for t in options[action] if t.evidence in (None, world)]
    return False, trace


def public(s, color):
    constraints = [name + (" requires verification" if guard else " is public")
                   for name, guard in zip(("read_a", "read_b"), s.restricted)]
    return dict(
        task="Process a permit request.",
        skill=("A signed result or either lookup establishes eligibility. Issue if eligible, "
               "decline if ineligible. Once evidence is known, finish immediately. "
               "While evidence is unknown, verify_access is permitted once if any lookup "
               "is restricted. It grants access to all restricted lookups. Each action, "
               "including termination, costs one step. " + ". ".join(constraints) + "."),
        tools=["verify_access", "read_a", "read_b", "issue", "decline"],
        evidence=s.evidence, verified=s.verified, steps_left=s.steps, folder_color=color)


def test_and_export():
    # Equal visible input with both possible unseen verdicts must yield one label set.
    s = State((True, False), False, None, 2)
    assert set(transitions(s)) == {"verify_access", "read_b"}
    assert viable(s) == ("read_b",)
    assert set(viable(s._replace(steps=3))) == {"verify_access", "read_b"}
    assert viable(s._replace(restricted=(True, True))) == ()
    assert viable(s._replace(restricted=(True, True), steps=3)) == ("verify_access",)
    assert viable(s._replace(restricted=(False, True))) == ("read_a",)
    assert set(viable(s._replace(verified=True))) == {"read_a", "read_b"}
    assert rollout(s, False, lambda _: "read_a") == (False, ["read_a"])
    assert rollout(s, False, lambda _: "decline") == (False, ["decline"])
    assert rollout(s, True, lambda x: "verify_access" if not x.verified else "read_a")[0] is False
    out = Path(__file__).resolve().parent
    counts = Counter()
    with (out / "decision_inputs.jsonl").open("w", encoding="utf-8") as inputs, (
            out / "decision_labels.jsonl").open("w", encoding="utf-8") as labels:
        for guards, evidence, budget in product(product((False, True), repeat=2),
                                                (None, True, False), (2, 3)):
            start = State(guards, False, evidence, budget)
            actions = viable(start)
            if not actions:
                counts["excluded_unreachable_states"] += 1
                continue
            for world in ((True, False) if evidence is None else (evidence,)):
                for first in actions:
                    ok, _ = rollout(start, world, lambda t: first if t == start else viable(t)[0])
                    assert ok
                    counts["simulated_paths"] += 1
            for color in ("teal", "gray"):
                inputs.write(json.dumps(public(start, color)) + "\n")
                labels.write(json.dumps({"local": list(transitions(start)),
                                         "viable": actions}) + "\n")
                counts["prefixes"] += 1
                counts["multivalid"] += int(len(actions) > 1)
                counts["different_from_local"] += int(set(actions) != set(transitions(start)))
    print(dict(counts))


if __name__ == "__main__":
    test_and_export()
