#!/usr/bin/env python3
"""Decision-loss curves: training loss and held-out decision loss vs step.

Reads _curve_<label>.jsonl (eval_loss_fs2.py at checkpoints) and
adapters/<label>__steps/losses.json (per-step training loss).  Two panels:
training loss (5-step smoothed, log scale) and held-out decision loss against
the realized-label floor.  Dependency-free SVG.
"""
import json
import math
import os
import re

P = "/home/liyang/agent_idea/pilot/"
OUT = "/home/liyang/agent_idea/idea-stage/figs/fig_decision_curve.svg"
ARMS = [("fs3bR-nat_frac250-s0", "f=0.25 s0", "#1f77b4"),
        ("fs3bR-nat_frac375-s0", "f=0.375 s0", "#d95f02")]
W, H = 1040, 430
PW, PH = 430, 300
MX, MY = 70, 90


def curve(label):
    pts, floor = [], None
    fn = P + f"_curve_{label}.jsonl"
    if not os.path.exists(fn):
        return pts, floor
    for line in open(fn):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        m = re.search(r"-step(\d+)$", d["label"])
        if not m:
            continue
        pts.append((int(m.group(1)), d["decision_loss"], d["full_loss"]))
        floor = d["decision_floor"]
    return sorted(pts), floor


def train_curve(label):
    fn = P + f"adapters/{label}__steps/losses.json"
    if not os.path.exists(fn):
        return []
    xs = json.load(open(fn))
    out = []
    for i in range(4, len(xs)):
        out.append((i + 1, sum(xs[i - 4:i + 1]) / 5))
    return out


def px(step, x0):
    return x0 + 22 + (PW - 44) * (step / 560.0)


def main():
    data = {}
    for label, name, col in ARMS:
        pts, floor = curve(label)
        data[label] = (name, col, pts, floor, train_curve(label))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{MX}" y="30" font-size="17" font-weight="bold">'
           'Where the decision loss stops falling</text>',
           f'<text x="{MX}" y="51" font-size="12" fill="#555">'
           'filesystem family, Qwen2.5-3B; training loss (left) and held-out '
           'decision-token loss (right) vs step</text>']
    # left: training loss, log scale
    x0, y0 = MX, MY
    svg.append(f'<rect x="{x0}" y="{y0}" width="{PW}" height="{PH}" fill="none" stroke="#ccc"/>')
    lo, hi = math.log(0.0005), math.log(0.5)
    for v in (0.5, 0.1, 0.02, 0.005, 0.001):
        yy = y0 + PH * (1 - (math.log(v) - lo) / (hi - lo))
        svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+PW}" y2="{yy:.1f}" stroke="#eee"/>')
        svg.append(f'<text x="{x0-6}" y="{yy+4:.1f}" font-size="10" text-anchor="end" fill="#777">{v:g}</text>')
    for st in (0, 140, 280, 420, 560):
        xx = px(st, x0)
        svg.append(f'<text x="{xx:.1f}" y="{y0+PH+16}" font-size="10" text-anchor="middle" fill="#444">{st}</text>')
    svg.append(f'<text x="{x0+PW/2}" y="{y0-10}" font-size="12" text-anchor="middle" font-weight="bold">training loss (5-step mean)</text>')
    svg.append(f'<text x="{x0+PW/2}" y="{y0+PH+34}" font-size="10" text-anchor="middle" fill="#555">step</text>')
    for label, (name, col, pts, floor, tr) in data.items():
        for (s1, v1), (s2, v2) in zip(tr, tr[1:]):
            if v1 <= 1e-4 or v2 <= 1e-4:
                continue
            y1 = y0 + PH * (1 - (math.log(v1) - lo) / (hi - lo))
            y2 = y0 + PH * (1 - (math.log(v2) - lo) / (hi - lo))
            svg.append(f'<line x1="{px(s1,x0):.1f}" y1="{y1:.1f}" x2="{px(s2,x0):.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.2" stroke-opacity="0.7"/>')
    # right: decision loss
    x1 = MX + PW + 90
    svg.append(f'<rect x="{x1}" y="{y0}" width="{PW}" height="{PH}" fill="none" stroke="#ccc"/>')
    dlo, dhi = 0.50, 2.20
    for v in (0.6, 1.0, 1.4, 1.8, 2.2):
        yy = y0 + PH * (1 - (v - dlo) / (dhi - dlo))
        svg.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+PW}" y2="{yy:.1f}" stroke="#eee"/>')
        svg.append(f'<text x="{x1-6}" y="{yy+4:.1f}" font-size="10" text-anchor="end" fill="#777">{v:.2f}</text>')
    for st in (0, 140, 280, 420, 560):
        xx = px(st, x1)
        svg.append(f'<text x="{xx:.1f}" y="{y0+PH+16}" font-size="10" text-anchor="middle" fill="#444">{st}</text>')
    svg.append(f'<text x="{x1+PW/2}" y="{y0-10}" font-size="12" text-anchor="middle" font-weight="bold">held-out decision-token loss</text>')
    svg.append(f'<text x="{x1+PW/2}" y="{y0+PH+34}" font-size="10" text-anchor="middle" fill="#555">step</text>')
    for label, (name, col, pts, floor, tr) in data.items():
        if floor is not None:
            yy = y0 + PH * (1 - (min(max(floor, dlo), dhi) - dlo) / (dhi - dlo))
            svg.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+PW}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.2" stroke-dasharray="5,3" stroke-opacity="0.7"/>')
        for i, (st, v, _) in enumerate(pts):
            yy = y0 + PH * (1 - (min(max(v, dlo), dhi) - dlo) / (dhi - dlo))
            svg.append(f'<circle cx="{px(st,x1):.1f}" cy="{yy:.1f}" r="4" fill="{col}"/>')
            if i:
                pst, pv, _ = pts[i - 1]
                py = y0 + PH * (1 - (min(max(pv, dlo), dhi) - dlo) / (dhi - dlo))
                svg.append(f'<line x1="{px(pst,x1):.1f}" y1="{py:.1f}" x2="{px(st,x1):.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.2"/>')
    # legend
    lx = W - 190
    for i, (label, (name, col, pts, floor, tr)) in enumerate(data.items()):
        svg.append(f'<circle cx="{lx}" cy="{26+i*19}" r="5" fill="{col}"/>'
                   f'<text x="{lx+10}" y="{30+i*19}" font-size="12">{name}</text>')
    svg.append("</svg>")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(svg) + "\n")
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()