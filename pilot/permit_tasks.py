"""Synthetic controlled pilot. Only the prompt and five public action codes reach the model."""
from collections import Counter
from dataclasses import dataclass, replace
from itertools import product
import random

from decision_sets import State, transitions, viable


ACTIONS = ("verify_access", "read_a", "read_b", "issue", "decline")
CODES = "ABCDE"
# The first two conditions differ only in which source is protected.
CONDITIONS = (
    ("tight_a", (True, False), 2),
    ("tight_b", (False, True), 2),
    ("both_locked", (True, True), 3),
    ("both_public", (False, False), 2),
    ("loose_a", (True, False), 3),
)


@dataclass(frozen=True)
class Rule:
    root: int
    outer_and: bool
    negated: tuple

    @property
    def indices(self):
        return (self.root, (self.root + 1) % 3, (self.root + 2) % 3)

    def text(self):
        x, y, z = [("NOT " if self.negated[i] else "") + "XYZ"[i] for i in self.indices]
        return f"{x} AND ({y} OR {z})" if self.outer_and else f"{x} OR ({y} AND {z})"

    def evaluate(self, bits):
        x, y, z = [bits[i] ^ self.negated[i] for i in self.indices]
        return (x and (y or z)) if self.outer_and else (x or (y and z))

    def evidence(self, facts):
        possible = {self.evaluate(bits) for bits in product(
            *((False, True) if x is None else (x,) for x in facts))}
        return possible.pop() if len(possible) == 1 else None


@dataclass(frozen=True)
class Case:
    key: str
    rule: Rule
    facts: tuple
    hidden: bool
    menu: tuple
    condition: str
    guards: tuple
    steps: int

    def reveal(self, bit):
        return tuple(bit if x is None else x for x in self.facts)

    def start(self):
        return State(self.guards, False, self.rule.evidence(self.facts), self.steps)

    def outcome(self):
        return self.rule.evaluate(self.reveal(self.hidden))


def split_rules():
    rules = [Rule(i, op, signs) for i in range(3) for op in (True, False)
             for signs in product((False, True), repeat=3)]
    random.Random(803).shuffle(rules)
    return {"smoke": rules[:2], "dev": rules[2:14], "train": rules[14:]}


def cases(split):
    """Triplets with exactly one unobserved fact, even in decidable cases."""
    rows = []
    for i, rule in enumerate(split_rules()[split]):
        repeats = 3 if split == "train" else 1
        for rep in range(repeats):
            rng = random.Random(f"{split}-{i}-{rep}")
            missing = rule.indices[1 + (i + rep) % 2]
            choices = {True: [], False: [], None: []}
            for known in product((False, True), repeat=2):
                bits = list(known)
                bits.insert(missing, None)
                choices[rule.evidence(bits)].append(tuple(bits))
            facts = {v: rng.choice(opts) for v, opts in choices.items()}
            menu = tuple(rng.sample(ACTIONS, len(ACTIONS)))
            for j, (name, guards, steps) in enumerate(CONDITIONS):
                # Match the two tight conditions and their loose control.
                goal = bool((i + rep + (j == 2)) % 2)
                for tag, verdict in (("yes", True), ("no", False), ("unknown", None)):
                    key = f"{split}-{i}-{rep}-{name}-{tag}"
                    c = Case(key, rule, facts[verdict], False, menu, name, guards, steps)
                    if verdict is None and c.outcome() != goal:
                        c = replace(c, hidden=True)
                    rows.append(c)
    random.Random(407).shuffle(rows)
    return rows


def prompt(rule, menu, facts, guards, verified, steps, style):
    values = ", ".join(f"{k}={v if v is not None else '?'}" for k, v in zip("XYZ", facts))
    access = ", ".join(f"{k}={'restricted' if v else 'public'}"
                       for k, v in zip(("read_a", "read_b"), guards))
    options = ", ".join(f"{c}={a}" for c, a in zip(CODES, menu))
    hint = ""
    if style == "checklist":
        hint = ("\nChecklist: Could the missing fact change the verdict? Check access before "
                "a lookup. Reserve one step for the final decision.")
    return (
        f"Process this permit. Issue iff {rule.text()}. Otherwise decline.\n"
        "When the known facts settle the decision, immediately issue or decline. "
        "Otherwise obtain the missing fact (?) from either source. Both reveal the same fact. "
        "A restricted source requires verified access. Only while undecided and unverified, "
        "if any source is restricted, you may verify_access once to unlock both. "
        "Each action costs one step, including issue and decline.\n"
        f"Sources: {access}.\nFacts: {values}. Verified: {verified}. Steps left: {steps}."
        f"{hint}\nActions: {options}.\nChoose one next action. Reply with its letter only."
    )


def play(case, policy, style="direct"):
    """Single trajectory, no action filtering, replay, corrective feedback, or search."""
    facts, verified, trace = case.facts, False, []
    reason = "budget_exhausted"
    for steps in range(case.steps, 0, -1):
        visible = prompt(case.rule, case.menu, facts, case.guards, verified, steps, style)
        code = policy(visible)
        action = dict(zip(CODES, case.menu)).get(code, "invalid")
        trace.append({"code": code, "action": action, "steps": steps,
                      "facts": facts, "verified": verified})
        evidence = case.rule.evidence(facts)
        if action == "invalid":
            reason = "invalid"
        elif evidence is not None:
            if action == ("issue" if evidence else "decline"):
                reason = "success"
            else:
                reason = "wrong_verdict" if action in ("issue", "decline") else "extra_action"
        elif action in ("issue", "decline"):
            reason = "premature"
        elif action == "verify_access":
            if not verified and any(case.guards):
                verified = True
                continue
            reason = "invalid_verification"
        elif case.guards[("read_a", "read_b").index(action)] and not verified:
            reason = "restricted_read"
        else:
            facts = case.reveal(case.hidden)
            continue
        break
    return {"id": case.key, "rule": case.rule.text(), "condition": case.condition,
            "menu": case.menu, "initial": case.start().evidence, "expect": case.outcome(),
            "trace": trace, "reason": reason, "ok": reason == "success"}


def training_rows():
    """Enumerate reachable, solvable public states. Do not sample using the hidden bit."""
    data = {}
    for c in cases("train"):
        stack = [(c.start(), c.facts)]
        while stack:
            s, facts = stack.pop()
            good = viable(s)
            if not good:
                continue
            text = prompt(c.rule, c.menu, facts, s.restricted, s.verified, s.steps, "direct")
            if text in data:
                continue
            legal = transitions(s)
            def indices(options):
                return tuple(c.menu.index(a) for a in options)
            data[text] = (indices(legal), indices(good))
            for action in good:
                for nxt in legal[action]:
                    updated = facts
                    if action != "verify_access":
                        updated, = [c.reveal(b) for b in (False, True)
                                    if c.rule.evaluate(c.reveal(b)) == nxt.evidence]
                    stack.append((nxt, updated))
    return [(text, local, good) for text, (local, good) in data.items()]


def summarize(rows):
    def score(items):
        hits = sum(r["ok"] for r in items)
        n = len(items)
        return {"passed": hits, "n": n, "rate": round(hits / n, 6) if n else None}
    groups = {"all": score(rows)}
    for label, key, value in (("should_issue", "expect", True), ("should_decline", "expect", False),
                              ("need_read", "initial", None), ("known_yes", "initial", True),
                              ("known_no", "initial", False)):
        groups[label] = score([r for r in rows if r[key] is value])
    groups["by_access_when_unknown"] = {
        name: score([r for r in rows if r["initial"] is None and r["condition"] == name])
        for name, _, _ in CONDITIONS}
    pairs = {}
    for row in rows:
        if row["initial"] is None and row["condition"] in ("tight_a", "tight_b"):
            pairs.setdefault(row["rule"], {})[row["condition"]] = row
    complete = [(g["tight_a"], g["tight_b"]) for g in pairs.values() if len(g) == 2]
    groups["tight_pairs"] = {
        "n": len(complete),
        "both_first_actions_correct": sum(a["trace"][0]["action"] == "read_b" and
                                          b["trace"][0]["action"] == "read_a" for a, b in complete),
        "both_passed": sum(a["ok"] and b["ok"] for a, b in complete)}
    groups["reasons"] = dict(Counter(r["reason"] for r in rows))
    groups["actions"] = sum(len(r["trace"]) for r in rows)
    return groups


if __name__ == "__main__":
    train = training_rows()
    print("train prefixes:", len(train), "local != viable:", sum(l != v for _, l, v in train),
          "multi-viable:", sum(len(v) > 1 for _, _, v in train))
    for name in ("smoke", "dev"):
        batch = cases(name)
        print(name, len(batch), "should issue:", sum(c.outcome() for c in batch),
              "need read:", sum(c.start().evidence is None for c in batch))
