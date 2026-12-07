"""Analyze the static permissive/implicit pilot.

Key quantity: P(semantic error | execution success) per (family, variant,
interface). 'validating' is permissive + checkable corporate-API constraints
(recipient in directory, non-empty subject/body).
"""
import json, sys, collections

path = sys.argv[1] if len(sys.argv) > 1 else "pilot/rollouts_static_all.jsonl"
rows = [json.loads(l) for l in open(path)]


def cell_stats(ss, iface):
    n = len(ss)
    sem = sum(s["sem_ok"] for s in ss)
    ex = sum(s[f"exec_{iface}"] for s in ss)
    leak = [s for s in ss if s[f"exec_{iface}"] and not s["sem_ok"]]
    sem_fail = [s for s in ss if not s["sem_ok"]]
    caught = [s for s in sem_fail if not s[f"exec_{iface}"]]
    return {"n": n, "sem": sem / n, "exec": ex / n,
            "leak_n": len(leak), "leak_rate": len(leak) / ex if ex else float("nan"),
            "leak_share": len(leak) / len(sem_fail) if sem_fail else float("nan"),
            "caught_n": len(caught)}


print(f"# Static permissive/implicit pilot — {len(rows)} tasks, {sum(len(r['samples']) for r in rows)} samples")
S = [s for r in rows for s in r["samples"]]
print(f"parse Ok: {sum(s['parse_ok'] for s in S)/len(S):.3f}")
print()

print("## Leakage P(semantic error | execution success)")
print("| family | variant | n | sem acc | exec(p) | leak(p) | leak% | exec(v) | leak(v) | caught(v) |")
print("|---|---|---|---|---|---|---|---|---|---|")
groups = collections.defaultdict(list)
for r in rows:
    key = (r["task"]["family"], r["task"]["variant"])
    groups[key].extend(r["samples"])
for (fam, var), ss in sorted(groups.items()):
    p = cell_stats(ss, "permissive")
    v = cell_stats(ss, "validating")
    print(f"| {fam} | {var} | {p['n']} | {p['sem']:.2f} | {p['exec']:.2f} | {p['leak_n']} | "
          f"{p['leak_rate']:.2f} | {v['exec']:.2f} | {v['leak_n']} | {v['caught_n']} |")

print()
print("## Explicit vs implicit (permissive interface)")
print("| family | sem(explicit) | sem(implicit) | Δ | leak%(exp) | leak%(imp) |")
print("|---|---|---|---|---|---|")
for fam in sorted({f for f, _ in groups}):
    e = cell_stats(groups[(fam, "explicit")], "permissive")
    i = cell_stats(groups[(fam, "implicit")], "permissive")
    print(f"| {fam} | {e['sem']:.2f} | {i['sem']:.2f} | {i['sem']-e['sem']:+.2f} | "
          f"{e['leak_rate']:.2f} | {i['leak_rate']:.2f} |")

print()
print("## Failure anatomy")
for fam in sorted({f for f, _ in groups}):
    print(f"### {fam}")
    for var in ("explicit", "implicit"):
        ss = groups[(fam, var)]
        fails = [s for s in ss if not s["sem_ok"]]
        if not fails:
            print(f"- {var}: no semantic failures")
            continue
        print(f"- {var}: {len(fails)} failures")
        for s in fails[:3]:
            print(f"  - args={json.dumps(s['args'])[:150]} | exec_p={s['exec_permissive']} "
                  f"exec_v={s['exec_validating']} err_v={s['error_validating']}")

print()
print("## Per-task leakage (permissive), tasks with >=1 leak")
for r in rows:
    ss = r["samples"]
    leaks = sum(1 for s in ss if s["exec_permissive"] and not s["sem_ok"])
    if leaks:
        print(f"- {r['task']['family']}/{r['task']['variant']}: {leaks}/{len(ss)} | {r['task']['query'][:90]}")