#!/usr/bin/env python3
"""Fractional-pairing figure: greedy read, read propensity, and loss floor.

Three panels for the filesystem family (Qwen2.5-3B), x = flip fraction f:
  A. pooled greedy read rate by cell, one dot per seed;
  B. read-branch probability P(read) from probe_read_prob.py;
  C. full-demonstration-set training loss against the demo-averaged entropy floor.
f=0 is the paired nat_sil arm, f=0.5 the shuffled nat_rand arm.  Dependency-free
SVG.

Usage: python -I make_figure_frac.py
"""
import glob
import json
import os

P = "/home/liyang/agent_idea/pilot/"
MAIN = P + "sft_mcpfs_results_fs_e32_randfix.jsonl"
FRAC = P + "sft_mcpfs_results_frac_e32.jsonl"
LOSS = "/home/liyang/agent_idea/idea-stage/frac_losses.json"
FULL = P + "_fullloss.jsonl"
OUT = "/home/liyang/agent_idea/idea-stage/figs/fig_frac.svg"
FRACS = (0.0, 0.25, 0.375, 0.5)
ARM2F = {"nat_sil": 0.0, "nat_frac250": 0.25, "nat_frac375": 0.375,
         "nat_rand": 0.5}
CELLS = ("pos_honest", "sil_buggy")
COL = {"pos_honest": "#1f77b4", "sil_buggy": "#d95f02"}
LEG = {"pos_honest": "POS (honest)", "sil_buggy": "SIL (silent)"}
W, H = 1320, 440
PW, PH = 350, 285
MX, MY = 62, 96


def split_label(label):
    model, rest = label.split("-", 1)
    if model.endswith("R"):
        model = model[:-1]
    if rest == "nat_base":
        return model, "base", None
    arm, seed = rest.rsplit("-s", 1)
    return model, arm, int(seed)


def load_greedy():
    out = {}
    for fn in (MAIN, FRAC):
        if not os.path.exists(fn):
            continue
        for line in open(fn):
            r = json.loads(line)
            model, arm, seed = split_label(r["arm"])
            if model != "fs3b" or arm not in ARM2F or seed is None:
                continue
            f = ARM2F[arm]
            key = (f, seed, r["cell"])
            k, n = out.get(key, (0, 0))
            out[key] = (k + (r["reads_after_set"] > 0), n + 1)
    return out


def load_prop():
    out = {}
    for fn in glob.glob(P + "_probe_*.txt"):
        d = None
        for line in open(fn):
            line = line.strip()
            if line.startswith("{"):
                try:
                    x = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "rows" in x:
                    d = x
        if not d or d.get("arm") not in ARM2F:
            continue
        f = ARM2F[d["arm"]]
        # The label carries the seed; the JSON has only the adapter label.
        seed = int(d["label"].rsplit("-s", 1)[1])
        by = {}
        for r in d["rows"]:
            by.setdefault(r["cell"], []).append(r["p_read"])
        for c, xs in by.items():
            out[(f, seed, c)] = sum(xs) / len(xs)
    return out


def load_losses():
    out = {}
    if os.path.exists(FULL):
        for line in open(FULL):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            f = ARM2F.get(d["arm"])
            if f is None:
                continue
            seed = int(d["label"].rsplit("-s", 1)[1])
            out[(f, seed)] = d["loss_per_example"]
    floors = {}
    if os.path.exists(LOSS):
        for r in json.load(open(LOSS)):
            floors[r["frac"]] = r["floor_demo"]
    floors.setdefault(0.0, 0.0)
    return out, floors


def xpos(f, x0):
    return x0 + 26 + (PW - 52) * (f / 0.5)


def ypos(v, y0, vmax=1.0):
    return y0 + 10 + (PH - 40) * (1 - v / vmax)


def panel(svg, x0, title, ylab, yticks, ymax):
    y0 = MY
    svg.append(f'<rect x="{x0}" y="{y0}" width="{PW}" height="{PH}" '
               'fill="none" stroke="#ccc"/>')
    for v in yticks:
        yy = ypos(v, y0, ymax)
        svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+PW}" '
                   f'y2="{yy:.1f}" stroke="#eee"/>')
        lab = f"{v:g}" if ymax <= 1 else f"{v:.3f}"
        svg.append(f'<text x="{x0-6}" y="{yy+4:.1f}" font-size="10" '
                   f'text-anchor="end" fill="#777">{lab}</text>')
    for f in FRACS:
        xx = xpos(f, x0)
        svg.append(f'<text x="{xx:.1f}" y="{y0+PH+16}" font-size="10" '
                   f'text-anchor="middle" fill="#444">{f:g}</text>')
    svg.append(f'<text x="{x0+PW/2}" y="{y0-10}" font-size="12" '
               f'text-anchor="middle" font-weight="bold">{title}</text>')
    svg.append(f'<text x="{x0+PW/2}" y="{y0+PH+34}" font-size="10" '
               'text-anchor="middle" fill="#555">flip fraction f</text>')
    svg.append(f'<text x="{x0-40}" y="{y0+PH/2}" font-size="10" fill="#555" '
               f'transform="rotate(-90 {x0-40} {y0+PH/2})" '
               f'text-anchor="middle">{ylab}</text>')


def jitter(seed):
    return ((seed * 37) % 11 - 5) / 5 * 2.4


def main():
    greedy = load_greedy()
    prop = load_prop()
    losses, floors = load_losses()
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{MX}" y="30" font-size="17" font-weight="bold">'
           'Fractional pairing in the filesystem family</text>',
           f'<text x="{MX}" y="51" font-size="12" fill="#555">'
           'Qwen2.5-3B; f is the fraction of paired read decisions flipped; '
           'f=0 is paired (nat_sil), f=0.5 shuffled (nat_rand); each dot is a '
           'training seed</text>']
    lx = W - 330
    for i, c in enumerate(CELLS):
        svg.append(f'<circle cx="{lx}" cy="{26+i*19}" r="5" fill="{COL[c]}"/>'
                   f'<text x="{lx+10}" y="{30+i*19}" font-size="12">'
                   f'{LEG[c]}</text>')

    xs = [MX, MX + PW + 55, MX + 2 * (PW + 55)]
    panel(svg, xs[0], "greedy read rate", "read rate", (0, .25, .5, .75, 1), 1)
    panel(svg, xs[1], "canonical-continuation read score", "P(read)", (0, .25, .5, .75, 1), 1)
    panel(svg, xs[2], "loss vs entropy floor", "loss (per example)",
          (0, .01, .02, .03), .03)

    # A. greedy, per-seed dots + pooled line.
    for c in CELLS:
        for f in FRACS:
            pts = [(s, k / n) for (ff, s, cc), (k, n) in greedy.items()
                   if ff == f and cc == c and n]
            for s, v in pts:
                svg.append(f'<circle cx="{xpos(f, xs[0])+jitter(s):.1f}" '
                           f'cy="{ypos(v, MY):.1f}" r="4" fill="{COL[c]}" '
                           'fill-opacity="0.75"/>')
        pts = sorted((f, sum(k for (ff, s, cc), (k, n) in greedy.items()
                             if ff == f and cc == c),
                      sum(n for (ff, s, cc), (k, n) in greedy.items()
                          if ff == f and cc == c)) for f in FRACS)
        for f, k, n in pts:
            if n:
                svg.append(f'<circle cx="{xpos(f, xs[0]):.1f}" '
                           f'cy="{ypos(k/n, MY):.1f}" r="6" fill="none" '
                           f'stroke="{COL[c]}" stroke-width="2"/>')

    # B. propensity, per-seed dots + mean line.
    for c in CELLS:
        means = []
        for f in FRACS:
            pts = [(s, v) for (ff, s, cc), v in prop.items()
                   if ff == f and cc == c]
            for s, v in pts:
                svg.append(f'<circle cx="{xpos(f, xs[1])+jitter(s):.1f}" '
                           f'cy="{ypos(v, MY):.1f}" r="4" fill="{COL[c]}" '
                           'fill-opacity="0.75"/>')
            if pts:
                means.append((f, sum(v for _, v in pts) / len(pts)))
            else:
                means.append((f, None))
        for (f1, v1), (f2, v2) in zip(means, means[1:]):
            if v1 is not None and v2 is not None:
                svg.append(f'<line x1="{xpos(f1, xs[1]):.1f}" '
                           f'y1="{ypos(v1, MY):.1f}" '
                           f'x2="{xpos(f2, xs[1]):.1f}" '
                           f'y2="{ypos(v2, MY):.1f}" stroke="{COL[c]}" '
                           'stroke-width="1.5" stroke-opacity="0.6"/>')

    # C. loss vs floor.
    ymax = .03
    for f in FRACS:
        pts = [(s, v) for (ff, s), v in losses.items() if ff == f]
        for s, v in pts:
            vv = min(v, ymax)
            svg.append(f'<circle cx="{xpos(f, xs[2])+jitter(s):.1f}" '
                       f'cy="{ypos(vv, MY, ymax):.1f}" r="4.2" fill="#333"/>')
        fl = floors.get(f, 0.0)
        yy = ypos(min(fl, ymax), MY, ymax)
        svg.append(f'<line x1="{xpos(f, xs[2])-24:.1f}" y1="{yy:.1f}" '
                   f'x2="{xpos(f, xs[2])+24:.1f}" y2="{yy:.1f}" '
                   'stroke="#c44" stroke-width="1.5" stroke-dasharray="5,3"/>')
    svg.append(f'<line x1="{xs[2]+PW-145}" y1="{MY+16}" x2="{xs[2]+PW-115}" '
               f'y2="{MY+16}" stroke="#c44" stroke-width="1.5" '
               'stroke-dasharray="5,3"/>')
    svg.append(f'<text x="{xs[2]+PW-109}" y="{MY+20}" font-size="10" '
               'fill="#444">demo-averaged entropy floor</text>')

    svg.append("</svg>")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(svg) + "\n")
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()