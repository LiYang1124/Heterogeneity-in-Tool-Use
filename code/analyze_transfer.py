import json, glob, itertools, sys
def latest(f):
    d=None
    for line in open(f, encoding='utf-8', errors='ignore'):
        line=line.strip()
        if line.startswith('{'):
            try: d=json.loads(line)
            except Exception: pass
    return d
def bal(cells,t):
    pos=[p for c,p in cells if c==0]; sil=[p for c,p in cells if c==1]
    if not pos or not sil: return float('nan')
    return 0.5*(sum(p>t for p in sil)/len(sil)+sum(p<=t for p in pos)/len(pos))
def load(pat):
    out={}
    for f in sorted(glob.glob(pat)):
        d=latest(f)
        if d: out[d['label']]=d
    return out
groups={
 '3B paired':load('_prop_3b_paired_s*.jsonl'),
 '3B shuffled':load('_prop_3b_shuf_s*.jsonl'),
 '4B paired':load('_prop_4b_paired_s*.jsonl'),
 '4B shuffled':load('_prop_4b_shuf_s*.jsonl'),
}
def matrix(name, g):
    if not g: return
    labels=sorted(g)
    print(f"--- {name}: threshold from row, held-out acc on column ---")
    print("src\\tgt " + " ".join(l.split('-s')[-1][:-6] or l for l in labels))
    for a in labels:
        row=[]
        for b in labels:
            row.append(f"{bal(g[b]['cal_ev'], g[a]['thr']):.3f}")
        print(f"{a:24s} " + " ".join(row))
for n,g in groups.items(): matrix(n,g)
# cross-model
for kind in ('paired','shuf'):
    g3=groups.get(f'3B { "paired" if kind=="paired" else "shuffled" }')
    g4=groups.get(f'4B { "paired" if kind=="paired" else "shuffled" }')
    if not g3 or not g4: continue
    print(f"--- cross-model {kind}: 3B thr -> 4B, 4B thr -> 3B ---")
    for a,da in sorted(g3.items()):
        print("3B", a, "thr", da['thr'], "-> 4B acc",
              " ".join(f"{bal(d4['cal_ev'], da['thr']):.3f}" for _,d4 in sorted(g4.items())))
    for a,da in sorted(g4.items()):
        print("4B", a, "thr", da['thr'], "-> 3B acc",
              " ".join(f"{bal(d3['cal_ev'], da['thr']):.3f}" for _,d3 in sorted(g3.items())))
