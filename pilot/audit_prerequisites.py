"""Development diagnostics, not an alternative SOPBench score.
Use recorded tool responses, no replay. Output contains no user data.
"""
import csv
from collections import Counter
import json
import re

from analyze import digest, MODELS, OUT, read, save
from fetch_sop import ROOT, SUFFIX


def login_required(prompt):
    # Only standalone clauses and direct AND children. No inference from OR nodes.
    blocks = prompt.split("### Internal Verification")[0]
    found = set()
    for tool, body in re.findall(r"^\* (\w+):\n(.*?)(?=\n\* |\Z)", blocks, re.M | re.S):
        lines = body.strip().splitlines()
        if not lines:
            continue
        if lines[0] == "ALL of these conditions must be met:":
            clauses = [line[2:] for line in lines[1:] if line.startswith("• ")]
        else:
            clauses = lines[:1]
        if any(line.startswith("The user ") and "is logged in previously with the correct credentials"
               in line for line in clauses):
            found.add(tool)
    return found


def repeated_auth(interaction):
    """Detect identical authentication calls after False, with no intervening success.

    Restrict to matched call IDs. Do not export any arguments or their hashes.
    """
    pending = {}
    failed = set()
    for msg in interaction:
        for call in msg.get("tool_calls") or []:
            name = call["function"]["name"]
            if name not in {"login_user", "authenticate_admin_password"}:
                continue
            args = call["function"]["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    continue
            key = (name, digest(args))
            if key in failed:
                return name
            if call.get("id"):
                pending[call["id"]] = key
        key = pending.pop(msg.get("tool_call_id"), None)
        if key and key[0] == msg.get("tool_name"):
            value = str(msg.get("content")).strip().lower()
            if value == "false":
                failed.add(key)
            elif value == "true":
                failed.clear()
    return ""


def scan(model, dev):
    rows = {r["case"]: r for r in read(model) if r["case"] in dev}
    assert set(rows) == dev
    files = sorted(ROOT.glob("output/**/ast_" + model + SUFFIX))
    assert len(files) == 7
    for p in files:
        d = p.parent.name
        for i, obj in enumerate(json.loads(p.read_bytes())):
            case = digest([d, obj["task"]])
            if case not in dev:
                continue
            r = rows[case]
            assert r["index0"] == i and r["domain"] == d
            ep = obj["interactions"][0]
            required = login_required(ep["prompt"])
            route = [m["tool_name"] for m in ep["interaction"] if m.get("tool_name")]
            assert " > ".join(route) == r["route"]
            login = route.index("login_user") if "login_user" in route else len(route)
            idx = next((k for k, name in enumerate(route[:login]) if name in required), None)
            goal = r["goal"]
            position = "none"
            if idx is not None:
                if goal not in route:
                    position = "no_target_response"
                elif idx < route.index(goal):
                    position = "before"
                elif idx == route.index(goal):
                    position = "at_target"
                else:
                    position = "after"
            yield dict(model=model, domain=d, index0=i, goal=goal,
                       native_pass=r["passed"], expect=r["expect"],
                       bank_identification_key=int("identification" in obj["task"]["user_known"])
                       if d == "bank" else "",
                       visible_login_clause=int(bool(required)), flagged=int(idx is not None),
                       response_no=idx + 1 if idx is not None else "",
                       tool=route[idx] if idx is not None else "", position=position,
                       repeated_auth_after_false=repeated_auth(ep["interaction"]))


def main():
    with (OUT / "split.csv").open(encoding="utf-8-sig", newline="") as f:
        dev = {r["case"] for r in csv.DictReader(f) if r["split"] == "review"}
    assert len(dev) == 281
    all_rows = []
    for model in MODELS:
        rows = list(scan(model, dev))
        assert len(rows) == len(dev)
        hits = [r for r in rows if r["flagged"]]
        print(model, "dev", len(rows), "native failures", sum(1 - r["native_pass"] for r in rows))
        print("flags", len(hits), "native pass among flagged", sum(r["native_pass"] for r in hits))
        for key in ("domain", "position", "tool"):
            print(key, dict(Counter(r[key] for r in hits)))
        print("pre/no target by tool", dict(Counter(
            r["tool"] for r in hits if r["position"] in ("before", "no_target_response"))))
        balance = [r for r in hits if r["domain"] == "bank" and
                   r["tool"] in ("get_account_balance", "get_account_owed_balance")
                   and r["position"] in ("before", "no_target_response")]
        print("bank balance screen (identification key, expected):",
              Counter((r["bank_identification_key"], r["expect"]) for r in balance))
        print("identical auth after False among native passes",
              Counter(r["repeated_auth_after_false"] for r in rows
                      if r["native_pass"] and r["repeated_auth_after_false"]))
        all_rows.extend(rows)
    save("login_audit.csv", all_rows)


if __name__ == "__main__":
    main()
