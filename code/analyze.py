"""Analyze pilot rollouts: verifier precision/recall + selector curves + AUC."""
import json, sys, collections, statistics

def auc(scores, labels):
    """Rank-based AUC with ties handled; scores/labels lists."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg: return None
    # Mann-Whitney with ties = 0.5
    tot = 0.0
    for p in pos:
        for n in neg:
            tot += 1.0 if p > n else (0.5 if p == n else 0.0)
    return tot / (len(pos) * len(neg))

def main(path):
    rows = [json.loads(l) for l in open(path)]
    S = [s for r in rows for s in r["samples"]]
    n = len(S)
    sem = [s["sem_ok"] for s in S]
    ex = [s["exec_ok"] for s in S]
    pa = [s["parse_ok"] for s in S]

    def rate(xs): return sum(xs) / len(xs)

    tp = sum(1 for s in S if s["exec_ok"] and s["sem_ok"])
    fp = sum(1 for s in S if s["exec_ok"] and not s["sem_ok"])
    fn = sum(1 for s in S if not s["exec_ok"] and s["sem_ok"])
    tn = sum(1 for s in S if not s["exec_ok"] and not s["sem_ok"])
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")

    tp2 = sum(1 for s in S if s["parse_ok"] and s["sem_ok"])
    fp2 = sum(1 for s in S if s["parse_ok"] and not s["sem_ok"])
    fn2 = sum(1 for s in S if not s["parse_ok"] and s["sem_ok"])
    prec2 = tp2 / (tp2 + fp2) if tp2 + fp2 else float("nan")

    print(f"# Pilot analysis — {len(rows)} tasks, {n} samples")
    print(f"Sample accuracy (sem Ok): {rate(sem):.3f}")
    print(f"parse Ok: {rate(pa):.3f} | exec Ok: {rate(ex):.3f}")
    print()
    print("## Verifier confusion (positive = semantically correct)")
    print(f"exec: TP={tp} FP={fp} FN={fn} TN={tn} | precision={prec:.3f} recall={rec:.3f}")
    print(f"parse: TP={tp2} FP={fp2} FN={fn2} | precision={prec2:.3f} recall={tp2/(tp2+fn2):.3f}")
    tot_fail = fp + fn + tn
    print(f"Wrong-but-executable share of all failures: {fp/tot_fail if tot_fail else float('nan'):.3f}")
    print(f"AUC(exec score vs sem): {auc([1.0 if s['exec_ok'] else 0.0 for s in S], sem):.3f}")
    print(f"AUC(parse score vs sem): {auc([1.0 if s['parse_ok'] else 0.0 for s in S], sem):.3f}")
    print()

    # per-family
    print("## Per-family error profile")
    fam = collections.defaultdict(list)
    for r in rows:
        for s in r["samples"]: fam[r["task"]["family"]].append(s)
    print("| family | acc | exec Ok | wrong-exec share | exec precision |")
    print("|---|---|---|---|---|")
    for f, ss in sorted(fam.items()):
        acc = sum(x["sem_ok"] for x in ss)/len(ss)
        er = sum(x["exec_ok"] for x in ss)/len(ss)
        wb = sum(1 for x in ss if x["exec_ok"] and not x["sem_ok"])
        fails = sum(1 for x in ss if not x["sem_ok"])
        ps = [x for x in ss if x["exec_ok"]]
        pr = sum(x["sem_ok"] for x in ps)/len(ps) if ps else float("nan")
        print(f"| {f} | {acc:.2f} | {er:.2f} | {wb/fails if fails else 0:.2f} | {pr:.2f} |")
    print()

    # selector curves
    def majority_pick(ss):
        c = collections.Counter(canon(x) for x in ss)
        best, cnt = c.most_common(1)[0]
        for x in ss:
            if canon(x) == best: return x
        return ss[0]
    def canon(x):
        return x["name"] + "|" + json.dumps(x["args"], sort_keys=True) if x["name"] else "NONE"

    print("## Selector accuracy vs N (mean over tasks)")
    print("| N | first | self-cons | exec-first | parse-first | oracle-any |")
    print("|---|---|---|---|---|---|")
    for N in range(1, 9):
        accs = {"first": [], "sc": [], "ex": [], "pa": [], "or": []}
        for r in rows:
            ss = r["samples"][:N]
            accs["first"].append(ss[0]["sem_ok"])
            accs["sc"].append(majority_pick(ss)["sem_ok"])
            accs["ex"].append(next((x["sem_ok"] for x in ss if x["exec_ok"]), ss[0]["sem_ok"]))
            accs["pa"].append(next((x["sem_ok"] for x in ss if x["parse_ok"]), ss[0]["sem_ok"]))
            accs["or"].append(any(x["sem_ok"] for x in ss))
        print(f"| {N} | " + " | ".join(f"{sum(v)/len(v):.3f}" for v in [accs['first'], accs['sc'], accs['ex'], accs['pa'], accs['or']]) + " |")
    print()

    # selector-score AUC within tasks
    print("## Within-task AUC of selector scores (higher = better ranking)")
    aucs = collections.defaultdict(list)
    for r in rows:
        ss = r["samples"]
        labels = [x["sem_ok"] for x in ss]
        if len(set(labels)) < 2: continue
        cnt = collections.Counter(canon(x) for x in ss)
        aucs["self-consistency"].append(auc([cnt[canon(x)] for x in ss], labels))
        aucs["exec"].append(auc([1.0 if x["exec_ok"] else 0.0 for x in ss], labels))
        aucs["parse"].append(auc([1.0 if x["parse_ok"] else 0.0 for x in ss], labels))
    for k, v in aucs.items():
        v = [x for x in v if x is not None]
        print(f"{k}: mean AUC={statistics.mean(v):.3f} (n={len(v)} tasks with both classes)")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pilot/rollouts.jsonl")