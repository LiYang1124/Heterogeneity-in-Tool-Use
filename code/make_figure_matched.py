#!/usr/bin/env python3
"""Matched-loss figure (dependency-free SVG).

Three panels (POS/NEG/SIL).  x is the smoothed training loss (mean over the 20
steps ending at the checkpoint, log scale), y is the read rate on 32 episodes.
Filled circles joined by lines are the main arm's checkpoints for the three
seeds; squares are the retrained shuffled finals; triangles are the 1120-step
shuffled checkpoints.  The ringed circle is the main checkpoint matched to that
seed's shuffled terminal loss.

Usage: python -I make_figure_matched.py [out.svg]
"""
import importlib.util
import json
import math
import os
import sys

P = "/home/liyang/agent_idea/pilot/"
CELLS = ("pos_honest", "neg_buggy", "sil_buggy")
TITLE = {"pos_honest": "POS (honest doc: read unnecessary)",
         "neg_buggy": "NEG (explicit bug)",
         "sil_buggy": "SIL (silent bug: read required)"}
XC = {"pos_honest": "#1f77b4", "neg_buggy": "#d95f02", "sil_buggy": "#2ca02c"}
SEED_COL = {0: "#1f77b4", 1: "#d95f02", 2: "#2ca02c"}
W, H = 1120, 510
PW, PH = 340, 305
MX, MY = 50, 128
XMIN, XMAX = 0.0025, 0.035
Y0, Y1 = 0.10, 0.92


def smoothed(losses, step, w=20):
    lo = max(0, step - w)
    return sum(losses[lo:step]) / len(losses[lo:step])


def load_rows(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path)]


def reads(rows, arm, cell):
    rs = [r for r in rows if r["arm"] == arm and r["cell"] == cell]
    return (sum(r["reads_after_set"] > 0 for r in rs), len(rs)) if rs else None


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else (
        "/home/liyang/agent_idea/idea-stage/figs/fig_matched_loss.svg")
    ck = load_rows(P + "sft_mcpnat_results_mloss4b_e32.jsonl")
    loss_m = {s: json.load(open(
        P + f"adapters/losses_mloss4b-nat_sil_s{s}.json"))["losses"]
        for s in range(3)}
    loss_r = {s: json.load(open(
        P + f"adapters/losses_mlossr4b-nat_rand_s{s}.json"))["losses"]
        for s in range(3)}
    loss_12 = json.load(open(
        P + "adapters/losses_mlossr12-nat_rand_s1.json"))["losses"]

    def xpos(x0, v):
        a, b = math.log10(XMIN), math.log10(XMAX)
        return x0 + PW * (math.log10(v) - a) / (b - a)

    def ypos(y0, v):
        return y0 + PH * (1 - (Y0 + (Y1 - Y0) * v))

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{MX}" y="30" font-size="17" font-weight="bold">'
           'Read rate against smoothed training loss (Qwen3-4B)</text>',
           f'<text x="{MX}" y="51" font-size="12" fill="#555">x = mean '
           'training loss over the 20 steps ending at the checkpoint (log '
           'scale); y = reads on 32 episodes. Lines join one seed\'s '
           'checkpoints.</text>']
    # legend: markers on one row, seed colours on the next
    lx0 = MX
    svg += [f'<circle cx="{lx0}" cy="66" r="5" fill="#555"/>'
            f'<text x="{lx0+10}" y="70" font-size="11">main checkpoint'
            '</text>',
            f'<circle cx="{lx0+150}" cy="66" r="7" fill="none" stroke="#c00" '
            f'stroke-width="2"/>'
            f'<text x="{lx0+162}" y="70" font-size="11">matched to shuffled '
            'loss</text>',
            f'<rect x="{lx0+340}" y="{61}" width="10" height="10" fill="#555"/>'
            f'<text x="{lx0+356}" y="70" font-size="11">shuffled final</text>',
            f'<polygon points="{lx0+480},{71} {lx0+492},{71} {lx0+486},{60}" '
            f'fill="#7a5195"/>'
            f'<text x="{lx0+500}" y="70" font-size="11">shuffled, 1120 '
            'steps</text>']
    for i in range(3):
        cxs = lx0 + 40 * i
        svg += [f'<circle cx="{cxs}" cy="91" r="4" fill="{SEED_COL[i]}"/>'
                f'<text x="{cxs+9}" y="95" font-size="11">seed {i}</text>']

    for pi, cell in enumerate(CELLS):
        x0 = MX + pi * (PW + 25)
        y0 = MY
        svg.append(f'<rect x="{x0}" y="{y0}" width="{PW}" height="{PH}" '
                   'fill="none" stroke="#ccc"/>')
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            yy = ypos(y0, v)
            svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+PW}" '
                       f'y2="{yy:.1f}" stroke="#eee"/>')
            svg.append(f'<text x="{x0-6}" y="{yy+4:.1f}" font-size="10" '
                       f'text-anchor="end" fill="#777">{v:.2f}</text>')
        for v in (0.003, 0.01, 0.02, 0.03):
            xx = xpos(x0, v)
            svg.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" '
                       f'y2="{y0+PH}" stroke="#f3f3f3"/>')
            svg.append(f'<text x="{xx:.1f}" y="{y0+PH+15}" font-size="9" '
                       f'text-anchor="middle" fill="#777">{v:g}</text>')
        svg.append(f'<text x="{x0+PW/2}" y="{y0-10}" font-size="12" '
                   f'text-anchor="middle" font-weight="bold">{TITLE[cell]}</text>')

        for s in range(3):
            pts = []
            for st in (60, 80, 100, 140, 200):
                lab = f"mloss4b-nat_sil-s{s}-step{st:03d}"
                rd = reads(ck, lab, cell)
                if rd is None:
                    continue
                loss = smoothed(loss_m[s], st)
                pts.append((loss, rd[0] / rd[1], st))
            pts.sort()
            col = SEED_COL[s]
            if len(pts) > 1:
                d = " ".join(f"{xpos(x0, l):.1f},{ypos(y0, r):.1f}"
                             for l, r, _ in pts)
                svg.append(f'<polyline points="{d}" fill="none" '
                           f'stroke="{col}" stroke-width="1.6" '
                           'stroke-opacity="0.8"/>')
            target = smoothed(loss_r[s], len(loss_r[s]))
            # matched checkpoint = closest smoothed loss on its grid
            match = min(pts, key=lambda t: abs(t[0] - target))
            for l, r, st in pts:
                xx, yy = xpos(x0, l), ypos(y0, r)
                svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4" '
                           f'fill="{col}" fill-opacity="0.85"/>')
            mx, my = xpos(x0, match[0]), ypos(y0, match[1])
            svg.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="7.5" '
                       'fill="none" stroke="#c00" stroke-width="2"/>')
            # shuffled final at its own terminal loss
            rd = reads(ck, f"mlossr4b-nat_rand-s{s}-step560", cell)
            if rd:
                xx, yy = xpos(x0, target), ypos(y0, rd[0] / rd[1])
                svg.append(f'<rect x="{xx-4.5:.1f}" y="{yy-4.5:.1f}" '
                           f'width="9" height="9" fill="{col}"/>')


        # 1120-step shuffled seed 1
        for st in (560, 800, 1120):
            rd = reads(ck, f"mlossr12-nat_rand-s1-step{st:03d}", cell)
            if not rd:
                continue
            xx = xpos(x0, smoothed(loss_12, st))
            yy = ypos(y0, rd[0] / rd[1])
            svg.append(f'<polygon points="{xx:.1f},{yy-9:.1f} '
                       f'{xx+5.5:.1f},{yy+1:.1f} {xx-5.5:.1f},{yy+1:.1f}" '
                       f'fill="#7a5195"/>')
        svg.append(f'<text x="{x0+PW-4}" y="{y0+12}" font-size="9" '
                   f'text-anchor="end" fill="#7a5195">1120-step run (s1)</text>')

    svg.append("</svg>")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(svg) + "\n")
    print(f"written: {out}")


if __name__ == "__main__":
    main()