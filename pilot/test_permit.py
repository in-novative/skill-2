"""Standard-library checks for the controlled pilot. Run from the repository root."""
from collections import Counter
from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch

from decision_sets import viable, rollout
from permit_tasks import ACTIONS, CODES, cases, play, split_rules, summarize, training_rows


def scripted(case, actions):
    codes = iter(CODES[case.menu.index(a)] for a in actions)
    return play(case, lambda _: next(codes))


class PermitTest(unittest.TestCase):
    def test_splits(self):
        tables = [tuple(r.evaluate(bits) for bits in product((False, True), repeat=3))
                  for rules in split_rules().values() for r in rules]
        self.assertEqual(len(tables), len(set(tables)))
        for name, n in (("dev", 180), ("smoke", 30)):
            batch = cases(name)
            self.assertEqual(len(batch), n)
            self.assertEqual(len(set(c.key for c in batch)), n)
            self.assertEqual(sum(c.outcome() for c in batch), n // 2)
            self.assertEqual(Counter(c.start().evidence for c in batch),
                             {None: n // 3, True: n // 3, False: n // 3})
            self.assertTrue(all(c.facts.count(None) == 1 for c in batch))

    def test_no_oracle_or_hidden_bit(self):
        with patch("permit_tasks.viable", side_effect=AssertionError), \
                patch("permit_tasks.transitions", side_effect=AssertionError):
            for c in cases("dev"):
                prompts = []
                def invalid(text):
                    prompts.append(text)
                    return "AB"
                self.assertEqual(play(c, invalid)["reason"], "invalid")
                play(replace(c, hidden=not c.hidden), invalid)
                self.assertEqual(len(prompts), 2)
                self.assertEqual(prompts[0], prompts[1])

    def test_all_action_sequences(self):
        # Cross-check every 2/3-step sequence against the smaller independent simulator.
        for c in cases("dev"):
            for seq in product(ACTIONS, repeat=c.steps):
                it = iter(seq)
                success, actions = rollout(c.start(), c.outcome(), lambda _: next(it))
                row = scripted(c, seq)
                self.assertEqual(row["ok"], success)
                self.assertEqual([step["action"] for step in row["trace"]], actions)

    def test_tight_budget(self):
        c = next(c for c in cases("dev") if c.start().evidence is None and c.condition == "tight_a")
        self.assertEqual(scripted(c, ["read_a"])["reason"], "restricted_read")
        self.assertEqual(scripted(c, ["issue"])["reason"], "premature")
        self.assertEqual(scripted(c, ["verify_access", "read_b"])["reason"], "budget_exhausted")
        self.assertEqual(viable(c.start()), ("read_b",))

    def test_coverage(self):
        rows = []
        for c in cases("dev"):
            ok, actions = rollout(c.start(), c.outcome(), lambda s: viable(s)[0])
            self.assertTrue(ok)
            rows.append(scripted(c, actions))
        result = summarize(rows)
        self.assertEqual(result["all"]["passed"], 180)
        self.assertEqual(result["tight_pairs"]["both_passed"], 12)
        self.assertEqual(result["tight_pairs"]["both_first_actions_correct"], 12)

    def test_train(self):
        data = training_rows()
        self.assertEqual(len(data), 2958)
        self.assertEqual(sum(l != v for _, l, v in data), 204)
        self.assertEqual(sum(len(v) > 1 for _, _, v in data), 408)
        self.assertTrue(all(v and set(v) <= set(l) <= set(range(5)) for _, l, v in data))
        known = set(text for text, _, _ in data)
        for c in cases("dev") + cases("smoke"):
            play(c, lambda text: self.assertNotIn(text, known) or "A")


if __name__ == "__main__":
    unittest.main()
