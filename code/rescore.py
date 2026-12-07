"""Re-score saved rollouts after fixing the send_email checker.

The original `execute("send_email", ...)` returns {"status","to"} but the task
checker tests `result["subject"]`, which is never present -> every send_email
sample is scored wrong. Re-score from the saved `args` instead (no model re-run).
"""
import json, sys, collections

path = sys.argv[1] if len(sys.argv) > 1 else "pilot/rollouts_all.jsonl"
rows = [json.loads(l) for l in open(path)]


def fixed_sem(r, s):
    """Semantic check from args for send_email; original result-based check otherwise."""
    if not (s["parse_ok"] and s["exec_ok"]):
        return False
    t = r["task"]
    if t["family"] == "send_email":
        a = s["args"] or {}
        return (a.get("to") == t["meta"]["to"]
                and t["meta"]["subject"].lower() in str(a.get("subject", "")).lower())
    return s["sem_ok"]


for r in rows:
    for s in r["samples"]:
        s["sem_ok_fixed"] = fixed_sem(r, s)

S = [s for r in rows for s in r["samples"]]
sem = [s["sem_ok_fixed"] for s in S]
ex = [s["exec_ok"] for s in S]

tp = sum(1 for s in S if s["exec_ok"] and s["sem_ok_fixed"])
fp = sum(1 for s in S if s["exec_ok"] and not s["sem_ok_fixed"])
fn = sum(1 for s in S if not s["exec_ok"] and s["sem_ok_fixed"])
tn = sum(1 for s in S if not s["exec_ok"] and not s["sem_ok_fixed"])
print(f"n={len(S)}  acc={sum(sem)/len(S):.3f}  exec_ok={sum(ex)/len(ex):.3f}")
print(f"exec verifier: TP={tp} FP={fp} FN={fn} TN={tn} | precision={tp/(tp+fp):.3f} recall={tp/(tp+fn):.3f}")
print(f"wrong-but-executable share of failures = {fp/(fp+fn+tn):.3f}")
print()
fam = collections.defaultdict(list)
for r in rows:
    for s in r["samples"]:
        fam[r["task"]["family"]].append(s)
print("| family | acc(fixed) | exec Ok | wrong-exec share | exec precision |")
print("|---|---|---|---|---|")
for f, ss in sorted(fam.items()):
    acc = sum(x["sem_ok_fixed"] for x in ss) / len(ss)
    er = sum(x["exec_ok"] for x in ss) / len(ss)
    fp_ = sum(1 for x in ss if x["exec_ok"] and not x["sem_ok_fixed"])
    fails = sum(1 for x in ss if not x["sem_ok_fixed"])
    ps = [x for x in ss if x["exec_ok"]]
    pr = sum(x["sem_ok_fixed"] for x in ps) / len(ps) if ps else float("nan")
    print(f"| {f} | {acc:.2f} | {er:.2f} | {fp_/fails if fails else 0:.2f} | {pr:.2f} |")

print("\ntasks with mixed fixed labels:", sum(1 for r in rows if len({s["sem_ok_fixed"] for s in r["samples"]}) > 1), "/", len(rows))
print("send_email distinct answers/task:", [len({json.dumps(s["args"], sort_keys=True) for s in r["samples"]})
                                             for r in rows if r["task"]["family"] == "send_email"])

# fixed selector curves
def canon(x):
    return (x["name"] or "NONE") + "|" + json.dumps(x["args"], sort_keys=True)
print("\n| N | first | self-cons | exec-first | oracle-any |")
print("|---|---|---|---|---|")
for N in range(1, 9):
    d = {"first": [], "sc": [], "ex": [], "or": []}
    for r in rows:
        ss = r["samples"][:N]
        d["first"].append(ss[0]["sem_ok_fixed"])
        c = collections.Counter(canon(x) for x in ss)
        best = c.most_common(1)[0][0]
        d["sc"].append(next(x["sem_ok_fixed"] for x in ss if canon(x) == best))
        d["ex"].append(next((x["sem_ok_fixed"] for x in ss if x["exec_ok"]), ss[0]["sem_ok_fixed"]))
        d["or"].append(any(x["sem_ok_fixed"] for x in ss))
    print(f"| {N} | " + " | ".join(f"{sum(v)/len(v):.3f}" for v in d.values()) + " |")