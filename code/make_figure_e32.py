#!/usr/bin/env python3
"""Main figure for the outcome-multiplicity paper (dependency-free SVG).

One panel per evaluation cell (POS / NEG / SIL); x = model; each dot is one
training seed's read proportion; the dashed line is that model's base rate.
Written as SVG so the draft does not depend on matplotlib being installed.

Usage: python -I make_figure_e32.py [out.svg]
"""
import importlib.util
import math
import os
import sys

_spec = importlib.util.spec_from_file_location(
    "a32", "/home/liyang/agent_idea/pilot/analyze_e32.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

ORDER = ["Qwen2.5-3B", "Qwen3-4B", "Qwen2.5-7B", "Qwen3-8B", "Hermes-8B"]
CELLS = ["pos_honest", "neg_buggy", "sil_buggy"]
TITLE = {"pos_honest": "POS (honest doc: read is unnecessary)",
         "neg_buggy": "NEG (explicit bug: read or infer the update)",
         "sil_buggy": "SIL (silent bug: reading is the only way to know)"}
COL = {"nat_sil": "#1f77b4", "nat_neg": "#d95f02"}
LEG = {"nat_sil": "silence as negative", "nat_neg": "explicit negative"}
W, H = 1080, 450
PW, PH = 320, 300          # panel size
MX, MY = 40, 90            # margins
Y0, Y1 = 0.10, 0.92        # plot area inside a panel


def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else (
        "/home/liyang/agent_idea/idea-stage/figs/fig_outcomes.svg")
    data = {}
    for model in A.MODELS:
        rows = A.model_rows(model)
        if not rows:
            continue
        info, seq, n = {}, {}, 0
        for arm in sorted({r["arm"] for r in rows}):
            kind, seed = A.arm_seed(arm)
            for c in CELLS:
                rs = [x for x in rows if x["arm"] == arm and x["cell"] == c]
                n = len(rs)
                info[(kind, seed, c)] = (sum(x["reads_after_set"] > 0
                                             for x in rs), n)
        data[model] = info

    models = [m for m in ORDER if m in data]
    if not models:
        sys.exit("no data")
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{MX}" y="30" font-size="17" font-weight="bold">'
           'Read-after-set rate by model, arm and evaluation cell</text>',
           f'<text x="{MX}" y="51" font-size="12" fill="#555">each dot = one '
           'training seed (32 episodes/cell); dashed line = that model\'s base '
           'rate</text>']
    # legend
    lx = W - 300
    svg.append(f'<circle cx="{lx}" cy="26" r="5" fill="{COL["nat_sil"]}"/>'
               f'<text x="{lx+10}" y="30" font-size="12">{LEG["nat_sil"]}</text>')
    svg.append(f'<circle cx="{lx}" cy="45" r="5" fill="{COL["nat_neg"]}"/>'
               f'<text x="{lx+10}" y="49" font-size="12">{LEG["nat_neg"]}</text>')

    for pi, cell in enumerate(CELLS):
        x0 = MX + pi * (PW + 35)
        y0 = MY
        svg.append(f'<rect x="{x0}" y="{y0}" width="{PW}" height="{PH}" '
                   'fill="none" stroke="#ccc"/>')
        # y axis ticks
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            yy = y0 + PH * (1 - (Y0 + (Y1 - Y0) * v))
            svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+PW}" y2="{yy:.1f}" '
                       'stroke="#eee"/>')
            svg.append(f'<text x="{x0-6}" y="{yy+4:.1f}" font-size="10" '
                       f'text-anchor="end" fill="#777">{v:.2f}</text>')
        svg.append(f'<text x="{x0+PW/2}" y="{y0-10}" font-size="12" '
                   f'text-anchor="middle" font-weight="bold">{TITLE[cell]}</text>')

        span = PW / max(1, len(models))
        for mi, model in enumerate(models):
            info = data[model]
            cx = x0 + span * (mi + 0.5)
            # base rate
            base = info.get((None, None, cell))
            if base:
                by = y0 + PH * (1 - (Y0 + (Y1 - Y0) * base[0] / base[1]))
                svg.append(f'<line x1="{cx-span*0.42:.1f}" y1="{by:.1f}" '
                           f'x2="{cx+span*0.42:.1f}" y2="{by:.1f}" '
                           'stroke="#888" stroke-width="1.5" '
                           'stroke-dasharray="4,3"/>')
            for ai, kind in enumerate(("nat_sil", "nat_neg")):
                ss = sorted(s for (k, s, c) in info if k == kind and c == cell)
                if not ss:
                    continue
                dx = (-0.17 if ai == 0 else 0.17) * span
                for s in ss:
                    k, n = info[(kind, s, cell)]
                    yy = y0 + PH * (1 - (Y0 + (Y1 - Y0) * k / n))
                    j = ((s * 37) % 11 - 5) / 5 * 3.0
                    svg.append(f'<circle cx="{cx+dx+j:.1f}" cy="{yy:.1f}" r="4" '
                               f'fill="{COL[kind]}" fill-opacity="0.75"/>')
            svg.append(f'<text x="{cx:.1f}" y="{y0+PH+16}" font-size="10" '
                       f'text-anchor="middle" fill="#444">{esc(model)}</text>')
    svg.append("</svg>")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(svg) + "\n")
    print(f"written: {out}")


if __name__ == "__main__":
    main()