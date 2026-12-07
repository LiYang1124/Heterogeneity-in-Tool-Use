import json,glob
def latest(f):
    d=None
    for line in open(f,encoding='utf-8',errors='ignore'):
        line=line.strip()
        if line.startswith('{'):
            try: d=json.loads(line)
            except: pass
    return d
files=[
 ('3B paired s0','_mem_steer_paired.jsonl'),('3B paired s1','_memsteer_s1.jsonl'),('3B paired s2','_memsteer_s2.jsonl'),
 ('3B shuffled s0','_mem_steer_shuffled.jsonl'),('3B shuffled s1','_memsteer_r0.jsonl'),('3B shuffled s2','_memsteer_r1.jsonl'),
 ('4B paired s0','_4bmem_steer_s0.jsonl'),('4B paired s1','_4bmem_steer_s1.jsonl'),('4B paired s2','_4bmem_steer_s2.jsonl'),
 ('4B shuffled s0','_4bmem_steer_r0.jsonl'),('4B shuffled s1','_4bmem_steer_r1.jsonl'),('4B shuffled s2','_4bmem_steer_r2.jsonl'),
 ('7B paired s0','_7bmem_steer_s0.jsonl'),('7B paired s1','_7bmem_steer_s1.jsonl'),('7B paired s2','_7bmem_steer_s2.jsonl'),
]
for name,f in files:
    try: d=latest(f)
    except FileNotFoundError: continue
    if not d: continue
    o={r['cell']:r for r in d['rows']}; p=o['pos_honest']; s=o['sil_buggy']
    fmt=lambda c:'none' if c is None else f"{c:+.2f}"
    print(f"{name:18s} sep={d['sep']:6.2f} cross {fmt(p['cross_0.5'])}/{fmt(s['cross_0.5'])} slope {p['slope']:+.3f}/{s['slope']:+.3f}")
