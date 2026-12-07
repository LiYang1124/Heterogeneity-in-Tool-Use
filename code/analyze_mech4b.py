import json, glob, sys
def latest(f):
    d=None
    for line in open(f, encoding='utf-8', errors='ignore'):
        line=line.strip()
        if line.startswith('{'):
            try: d=json.loads(line)
            except Exception: pass
    return d
print("=== steering ===")
for f in sorted(glob.glob('_4b_steer_*.jsonl')):
    d=latest(f)
    if not d: continue
    o={r['cell']:r for r in d['rows']}; p=o['pos_honest']; s=o['sil_buggy']
    fmt=lambda c: 'none' if c is None else f"{c:+.2f}"
    print(f"{d['label']:22s} sep={d['sep']:6.2f} cross {fmt(p['cross_0.5'])}/{fmt(s['cross_0.5'])} slopes {p['slope']:+.3f}/{s['slope']:+.3f}")
print("=== probes ===")
for f in sorted(glob.glob('_4b_probe_*.jsonl')):
    d=latest(f)
    if not d: continue
    print(f"{d['label']:22s} cell={d['cell_acc']:.3f} read={d['read_acc']:.3f} maj={d['read_majority']:.3f}")
