"""Build example-longitudinal.html from the results of analyze_longitudinal.py.

Usage: python build_longitudinal_page.py RESULTS_JSON RECOVERY_JSON OUT_HTML [R_CHECK_JSON]
"""
import sys, json, math, html
import numpy as np

R = json.load(open(sys.argv[1]))
REC = json.load(open(sys.argv[2]))
OUT = sys.argv[3]
RC = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
C1, C2, NEUTRAL = "#7b68d0", "#c2671b", "#aab3c5"      # two validated series colours and a neutral

# ------------------------------------------------------------------ helpers
def nice_ticks(lo, hi, n=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m; break
    t0 = math.ceil(lo / step - 1e-9) * step
    return [round(t0 + i * step, 10) for i in range(int((hi - t0) / step + 1e-9) + 1)]

class Plot:
    def __init__(self, W, H, xr, yr, ml=58, mr=16, mt=16, mb=46):
        self.W, self.H, self.xr, self.yr = W, H, xr, yr
        self.x0, self.x1, self.y0, self.y1 = ml, W - mr, H - mb, mt
        self.parts = []
    def x(self, v): return self.x0 + (v - self.xr[0]) / (self.xr[1] - self.xr[0]) * (self.x1 - self.x0)
    def y(self, v): return self.y0 + (v - self.yr[0]) / (self.yr[1] - self.yr[0]) * (self.y1 - self.y0)
    def axes(self, xlabel, ylabel, xt=None, yt=None, xf="{:g}", yf="{:g}", xgrid=True):
        xt = nice_ticks(*self.xr) if xt is None else xt
        yt = nice_ticks(*self.yr) if yt is None else yt
        for v in yt:
            self.parts.append(f"<line class='grid' x1='{self.x0}' x2='{self.x1}' y1='{self.y(v):.1f}' y2='{self.y(v):.1f}'/>"
                              f"<text class='tick' x='{self.x0 - 8}' y='{self.y(v) + 4:.1f}' text-anchor='end'>{yf.format(v)}</text>")
        for v in xt:
            if xgrid:
                self.parts.append(f"<line class='grid' x1='{self.x(v):.1f}' x2='{self.x(v):.1f}' y1='{self.y0}' y2='{self.y1}'/>")
            self.parts.append(f"<text class='tick' x='{self.x(v):.1f}' y='{self.y0 + 18}' text-anchor='middle'>{xf.format(v)}</text>")
        self.parts.append(f"<text class='axis' x='{(self.x0 + self.x1) / 2:.0f}' y='{self.H - 8}' text-anchor='middle'>{xlabel}</text>")
        self.parts.append(f"<text class='axis' transform='translate(14 {(self.y0 + self.y1) / 2:.0f}) rotate(-90)' text-anchor='middle'>{ylabel}</text>")
    def add(self, s): self.parts.append(s)
    def dot(self, x, y, tip, colour=C1, shape="circle", r=4.5):
        if shape == "circle":
            m = f"<circle cx='{self.x(x):.1f}' cy='{self.y(y):.1f}' r='{r}' fill='{colour}' stroke='#fff' stroke-width='1.5'/>"
        else:
            m = f"<rect x='{self.x(x) - r + .5:.1f}' y='{self.y(y) - r + .5:.1f}' width='{2 * r - 1}' height='{2 * r - 1}' rx='1' fill='{colour}' stroke='#fff' stroke-width='1.5'/>"
        self.parts.append(f"<g class='hit'><title>{html.escape(tip)}</title>{m}</g>")
    def line(self, pts, colour=C1, width=2, opacity=1, dash=None):
        d = " ".join(f"{self.x(a):.1f},{self.y(b):.1f}" for a, b in pts)
        self.parts.append(f"<polyline points='{d}' fill='none' stroke='{colour}' stroke-width='{width}' stroke-opacity='{opacity}' stroke-linejoin='round' stroke-linecap='round'" + (f" stroke-dasharray='{dash}'" if dash else "") + "/>")
    def identity(self, label="same as built in"):
        lo, hi = max(self.xr[0], self.yr[0]), min(self.xr[1], self.yr[1])
        self.parts.append(f"<line class='ident' x1='{self.x(lo):.1f}' y1='{self.y(lo):.1f}' x2='{self.x(hi):.1f}' y2='{self.y(hi):.1f}'/>")
        self.parts.append(f"<text class='note' x='{self.x(hi) - 6:.1f}' y='{self.y(hi) + 14:.1f}' text-anchor='end'>{label}</text>")
    def svg(self, label):
        return f"<svg viewBox='0 0 {self.W} {self.H}' role='img' aria-label='{html.escape(label)}'>{''.join(self.parts)}</svg>"

def pad(vals, frac=0.08):
    lo, hi = min(vals), max(vals); p = (hi - lo) * frac or 1
    return lo - p, hi + p

def legend(items):
    out = []
    for label, colour, shape in items:
        if shape == "circle": m = f"<circle cx='7' cy='7' r='5' fill='{colour}'/>"
        elif shape == "square": m = f"<rect x='2' y='2' width='10' height='10' rx='1' fill='{colour}'/>"
        elif shape == "bar": m = f"<rect x='3' y='1' width='8' height='12' rx='2' fill='{colour}'/>"
        elif shape == "dash": m = f"<line x1='0' x2='14' y1='7' y2='7' stroke='{colour}' stroke-width='2' stroke-dasharray='4 3'/>"
        else: m = f"<line x1='0' x2='14' y1='7' y2='7' stroke='{colour}' stroke-width='2.5'/>"
        out.append(f"<span><svg viewBox='0 0 14 14' width='14' height='14' aria-hidden='true'>{m}</svg>{label}</span>")
    return "<div class='legend'>" + "".join(out) + "</div>"

def fnum(v, d=3):
    s = f"{v:.{d}f}"
    return s.replace("-", "&minus;")

def recovery_table(rows, d=3, head="Effect"):
    body = ""
    for r in rows:
        ok = "yes" if r.get("covered") else "no"
        body += (f"<tr><td>{r['name']}</td><td class='num'>{fnum(r['est'], d)}</td><td>{fnum(r['lo'], d)} to {fnum(r['hi'], d)}</td>"
                 f"<td class='num'>{fnum(r['true'], d)}</td><td>{ok}</td></tr>")
    return (f"<div class='tblwrap'><table><thead><tr><th>{head}</th><th>Estimate</th><th>95% range</th><th>Built in</th><th>Recovered?</th></tr></thead>"
            f"<tbody>{body}</tbody></table></div>")

def pct(v, d=0): return f"{100 * v:.{d}f}%"

A, B, C, D, E, F, FH, G, H, I, J, K, L, DS = (R[k] for k in ["A", "B", "C", "D", "E", "F", "F_hist", "G", "H", "I", "J", "K", "L", "design"])

# ------------------------------------------------------------------- charts
# A. one child's sessions
ex = A["example"][A["example_id"]]
xs, ys = [p["session"] for p in ex], [math.exp(p["v"]) for p in ex]
p = Plot(520, 300, (0.5, 16.5), pad(ys, 0.15))
p.axes("Session", "Movement time (ms)", xt=[1, 4, 8, 12, 16], yf="{:.0f}")
p.line(list(zip(xs, ys)))
for a, b in zip(xs, ys): p.dot(a, b, f"Session {a}: {b:.0f} ms")
chartA = p.svg(f"Movement time across sessions for simulated child {A['example_id']}, falling with practice")

# C. growth curves
allv = [q["v"] for c in C["curves"] for q in c["pts"]]
p = Plot(520, 320, (0.5, 16.5), pad(allv, 0.04))
p.axes("Session", "Movement time (ms)", xt=[1, 4, 8, 12, 16], yf="{:.0f}")
for c in C["curves"]:
    p.line([(q["session"], q["v"]) for q in c["pts"]], width=1.2, opacity=0.28)
p.line([(q["session"], q["v"]) for q in C["mean_curve"]], colour="#1b2133", width=3)
last = C["mean_curve"][-1]
p.add(f"<text class='note' x='{p.x(last['session']) - 4:.1f}' y='{p.y(last['v']) - 10:.1f}' text-anchor='end' style='fill:#1b2133;font-weight:600'>average</text>")
chartC1 = p.svg("Movement time across sessions for all 48 simulated children on the easy level, one line each, with the average")

tv, ev = [q["true"] for q in C["points"]], [q["est"] for q in C["points"]]
r_ = pad(tv + ev)
p = Plot(420, 360, r_, r_)
p.axes("Practice slope built in", "Practice slope estimated", xf="{:.2f}", yf="{:.2f}")
p.identity()
for q in C["points"]: p.dot(q["true"], q["est"], f"{q['id']}: built in {q['true']:.3f}, estimated {q['est']:.3f}")
chartC2 = p.svg("Each child's estimated practice slope against the slope built into the simulation")

# E. wobble against age
p = Plot(520, 320, (5.7, 12.3), pad([100 * q["sd"] for q in E["points"]]))
p.axes("Age (years)", "Trial-to-trial wobble in movement time (%)", xt=[6, 7, 8, 9, 10, 11, 12], yf="{:.0f}")
for q in E["points"]:
    b_ = q["group"] == "B"
    p.dot(q["age"], 100 * q["sd"], f"{q['id']}: age {q['age']}, group {q['group']}, wobble {100 * q['sd']:.1f}%", C2 if b_ else C1, "square" if b_ else "circle")
chartE = p.svg("Trial-to-trial wobble in movement time against age for 48 simulated children in two groups; younger children and group B wobble more")

# F. distribution
p = Plot(520, 300, (0.5, 1.8), (0, max(FH["h"]) * 1.12))
p.axes("Movement time, as a multiple of that session's average", "Density", xt=[0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8], yt=[0, 1, 2, 3], xf="{:.1f}", yf="{:.0f}")
bw = (FH["x"][1] - FH["x"][0])
for a, h_ in zip(FH["x"], FH["h"]):
    xl, xr_ = p.x(a - bw / 2) + 1, p.x(a + bw / 2) - 1
    p.add(f"<g class='hit'><title>{a:.2f}: density {h_:.2f}</title><rect x='{xl:.1f}' y='{p.y(h_):.1f}' width='{xr_ - xl:.1f}' height='{p.y(0) - p.y(h_):.1f}' fill='{NEUTRAL}'/></g>")
p.line(list(zip(FH["xs"], FH["normal"])), colour=C2, dash="5 4")
p.line(list(zip(FH["xs"], FH["lognormal"])), colour=C1, width=2.5)
chartF = p.svg("Histogram of movement times with a normal curve and a lognormal curve; the lognormal follows the longer right tail")

# G. carry-over
tv, ev = [q["true"] for q in G["points"]], [q["est"] for q in G["points"]]
r_ = pad(tv + ev)
p = Plot(420, 360, r_, r_)
p.axes("Carry-over built in", "Carry-over estimated", xf="{:.1f}", yf="{:.1f}")
p.identity()
for q in G["points"]: p.dot(q["true"], q["est"], f"{q['id']}: built in {q['true']:.2f}, estimated {q['est']:.2f}")
chartG = p.svg("Each child's estimated trial-to-trial carry-over against the value built into the simulation")

# H. re-entries
p = Plot(520, 300, (-0.6, 6.6), (0, 80))
p.axes("Re-entries in a trial", "Share of trials (%)", xt=[0, 1, 2, 3, 4, 5, 6], yt=[0, 20, 40, 60, 80], yf="{:.0f}", xgrid=False)
for c in H["counts"]:
    v = 100 * c["observed"]; xl = p.x(c["k"]) - 13
    h_ = p.y(0) - p.y(v)
    p.add(f"<g class='hit'><title>{c['k']} re-entries: observed {v:.1f}%, Poisson {100 * c['poisson']:.1f}%, zero-inflated {100 * c['zip']:.1f}%</title>"
          f"<path d='M{xl:.1f},{p.y(0):.1f} v{-max(h_ - 4, 0):.1f} q0,-4 4,-4 h18 q4,0 4,4 v{max(h_ - 4, 0):.1f} z' fill='{NEUTRAL}'/></g>" if h_ > 4 else
          f"<g class='hit'><title>{c['k']} re-entries: observed {v:.2f}%, Poisson {100 * c['poisson']:.2f}%, zero-inflated {100 * c['zip']:.2f}%</title>"
          f"<rect x='{xl:.1f}' y='{p.y(v):.1f}' width='26' height='{max(h_, 1):.1f}' fill='{NEUTRAL}'/></g>")
for c in H["counts"]:
    p.dot(c["k"] - 0.17, 100 * c["poisson"], f"Poisson predicts {100 * c['poisson']:.1f}%", C2, "square", 4.5)
    p.dot(c["k"] + 0.17, 100 * c["zip"], f"Zero-inflated predicts {100 * c['zip']:.1f}%", C1, "circle", 4.5)
chartH = p.svg("Share of trials with 0 to 6 re-entries: observed, and as predicted by a Poisson model and a zero-inflated model")
tableH = "".join(f"<tr><td>{c['k']}</td><td>{100 * c['observed']:.1f}%</td><td>{100 * c['poisson']:.1f}%</td><td>{100 * c['zip']:.1f}%</td></tr>" for c in H["counts"])

# I. error cloud, in the target's own frame
lim = 0.16
p = Plot(420, 420, (-lim, lim), (-lim, lim), ml=58, mr=16, mt=16, mb=46)
tk = [-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15]
p.axes("Off to one side", "Short of the target  ·  past the target", xt=tk, yt=tk, xf="{:.2f}", yf="{:.2f}")
for q in I["cloud"]:
    if abs(q["t"]) < lim and abs(q["r"]) < lim:
        p.add(f"<circle cx='{p.x(q['t']):.1f}' cy='{p.y(q['r']):.1f}' r='2.2' fill='{C1}' fill-opacity='.35'/>")
rad = p.x(I["hard_radius"]) - p.x(0)
p.add(f"<circle cx='{p.x(0):.1f}' cy='{p.y(0):.1f}' r='{rad:.1f}' fill='none' stroke='#1b2133' stroke-width='1.5' stroke-dasharray='5 4'/>")
p.add(f"<text class='note' x='{p.x(0) + rad + 6:.1f}' y='{p.y(0) - rad + 4:.1f}' style='fill:#1b2133'>target</text>")
hard = [l for l in I["levels"] if l["level"] == "hard"][0]; easy = [l for l in I["levels"] if l["level"] == "easy"][0]
p.add(f"<g class='hit'><title>Average end point: {abs(hard['radial_mean']):.3f} short of the centre</title><path d='M{p.x(0) - 7:.1f},{p.y(hard['radial_mean']):.1f} h14 M{p.x(0):.1f},{p.y(hard['radial_mean']) - 7:.1f} v14' stroke='#1b2133' stroke-width='2.5'/></g>")
chartI = p.svg("Where 1,500 hard-level movements ended, relative to the target; the cloud is stretched along the reach and centred short of the target")

# J. within a child against between children
mts, errs = [q["mt"] for q in J["points"]], [q["err"] for q in J["points"]]
p = Plot(520, 340, pad(mts, 0.14), pad(errs, 0.2))
p.axes("Movement time (ms)", "Endpoint error", yf="{:.3f}", xf="{:.0f}")
for q in J["points"]:
    dx = 0.45 * q["spread"]
    p.line([(q["mt"] - dx, q["err"] - q["slope"] * dx), (q["mt"] + dx, q["err"] + q["slope"] * dx)], colour=C1, width=1.6, opacity=0.5)
for q in J["points"]:
    p.dot(q["mt"], q["err"], f"{q['id']}: average {q['mt']:.0f} ms, error {q['err']:.3f}; within this child r = {q['within']:.2f}", "#1b2133", "circle", 3.5)
chartJ = p.svg("Across children, slower children are less accurate; within each child, slower trials are more accurate")

# K. tremor spectra
lo_, hi_ = K["spectra"]
mx = math.sqrt(max(hi_["p"]))
p = Plot(520, 300, (3, 20), (0, 1.1))
p.axes("Frequency (cycles per second)", "Size of the shake (share of the larger peak)", xt=[4, 6, 8, 10, 12, 14, 16, 18, 20], yt=[0, 0.25, 0.5, 0.75, 1.0], yf="{:.2f}")
p.line([(f, math.sqrt(v) / mx) for f, v in zip(lo_["f"], lo_["p"])], colour=C2, width=2)
p.line([(f, math.sqrt(v) / mx) for f, v in zip(hi_["f"], hi_["p"])], colour=C1, width=2.5)
chartK = p.svg("Amplitude spectra of the fast part of the tilt signal for the simulated children with the smallest and largest tremor")

# ---------------------------------------------------------------- page text
odds = {o["name"]: o for o in D["odds"]}
def o_txt(name): o = odds[name]; return f"{o['est']:.2f} ({o['lo']:.2f} to {o['hi']:.2f})"
tableB = "".join(f"<tr><td>{b['measure']}</td><td class='num'>{pct(b['child'])}</td><td>{pct(b['session'])}</td><td>{pct(b['trial'])}</td></tr>" for b in B)
tableD = "".join(f"<tr><td>{n}</td><td class='num'>{odds[n]['est']:.2f}</td><td>{odds[n]['lo']:.2f} to {odds[n]['hi']:.2f}</td><td>{t}</td></tr>" for n, t in [
    ("Hard level", "Far lower odds of a hit on the smaller, faster target"),
    ("Practice (per unit of ln session)", "Odds of a hit rise with practice"),
    ("Age (per year)", "Older children hit more often"),
    ("Group B", "Lower odds of a hit in group B")])
def frow(f):
    d = f["delta"]; return f"<tr><td>{f['measure']}</td><td>{d['Normal']:.0f}</td><td>{d['Gamma']:.0f}</td><td class='num'>{d['Lognormal']:.0f}</td><td>{f['wins']['Lognormal']} of {sum(f['wins'].values())}</td></tr>"
tableF = "".join(frow(f) for f in F)
aic = H["aic_delta"]
recrows = "".join(f"<tr><td>{r['name']}</td><td class='num'>{r['covered']} of {r['n']}</td></tr>" for r in REC["rows"])
age_sd, grp_sd = 100 * (1 - E["sd_ratio_age"]), 100 * (E["sd_ratio_group"] - 1)
pm = G["post_miss"]
narrow = np.mean([(f["hi"] - f["lo"]) / (n["hi"] - n["lo"]) for f, n in zip(E["scale"][:2], E["scale_no_random"][:2])])
missed = [r["name"].split(" (")[0].lower() for r in E["scale_no_random"] if not r["covered"]]
missed_txt = ("and missed the built-in value for " + " and ".join(missed)) if missed else "though here they still happened to contain the built-in values"

# ------------------------------------------------- cross-check against R
r_section = ""
if RC:
    def pair(label, mine, theirs, pkg, d=4):
        return f"<tr><td>{label}</td><td class='num'>{fnum(mine, d)}</td><td class='num'>{fnum(theirs, d)}</td><td>{pkg}</td></tr>"
    rows = []
    rows.append(pair("Share of reaction-time variation between children", B[1]["child"], RC["B"]["Reaction time"]["child"], "lme4"))
    for r, k, nm in zip(C["fixed"], ["lns", "hard", "age_c", "grp"], ["practice", "hard level", "age", "group B"]):
        rows.append(pair(f"Movement time: {nm}", r["est"], RC["C"]["fixed"][k]["est"], "lme4"))
    for o, k, nm in zip(D["odds"], ["hard", "lns", "age_c", "grp"], ["hard level", "practice", "age", "group B"]):
        rows.append(pair(f"Hit, odds ratio: {nm}", o["est"], RC["D"]["odds"][k]["est"], "lme4"))
    for r, k, nm in zip(E["scale_no_random"], ["age_c", "grp", "hard"], ["age", "group B", "hard level"]):
        rows.append(pair(f"Wobble, simpler model: {nm}", r["est"], RC["E_glmmTMB"][k]["est"], f"glmmTMB (nlme: {fnum(RC['E_nlme'][k], 4)})"))
    rows.append(pair("Slower reaction after a miss", G["post_miss"]["est"], RC["G_post_miss"]["est"], "lme4"))
    for r, k, nm in zip(H["coefs"], ["hard", "lns", "age_c", "grp"], ["hard level", "practice", "age", "group B"]):
        rows.append(pair(f"Re-entries: {nm}", r["est"], RC["H"]["coefs"][k]["est"], "glmmTMB"))
    rows.append(pair("Re-entries: share of clean entries", H["clean"]["est"], RC["H"]["clean"]["est"], "glmmTMB"))
    worst = max(abs(a - b) for a, b in
                [(r["est"], RC["C"]["fixed"][k]["est"]) for r, k in zip(C["fixed"], ["lns", "hard", "age_c", "grp"])] +
                [(o["est"], RC["D"]["odds"][k]["est"]) for o, k in zip(D["odds"], ["hard", "lns", "age_c", "grp"])] +
                [(r["est"], RC["E_glmmTMB"][k]["est"]) for r, k in zip(E["scale_no_random"], ["age_c", "grp", "hard"])] +
                [(G["post_miss"]["est"], RC["G_post_miss"]["est"])] +
                [(r["est"], RC["H"]["coefs"][k]["est"]) for r, k in zip(H["coefs"], ["hard", "lns", "age_c", "grp"])] +
                [(H["clean"]["est"], RC["H"]["clean"]["est"]), (B[1]["child"], RC["B"]["Reaction time"]["child"])])
    sess = RC.get("G_session")
    sess_txt = (f" The session-to-session carry-over is one place where the two differ by design: nlme has to estimate the noise in each session's average, "
                f"where this pipeline takes it from the trials inside the session. nlme gave {sess['phi']:.2f} against {G['session_phi']:.2f} here (built in: {G['session_true']:.2f}).") if sess else ""
    r_section = f"""
<h2>Cross-check in R</h2>
<p>The models on this page were fitted with code written for this project. To check that code, the same models were refitted with the standard R packages used in the Change Lab tutorials: lme4, nlme and glmmTMB ({RC['R']}).</p>
<div class="tblwrap"><table><thead><tr><th>Estimate</th><th>This pipeline</th><th>R</th><th>R package</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>Every estimate in the table agrees to within {worst:.4f}.{sess_txt}</p>
<p class="small">The check caught one error. An earlier version of this pipeline stopped its search slightly early on one model and put the share of reaction-time variation between children at 8% where R gave 7%. The search was fixed and the two now agree. The full wobble model (with each child's own wobble) and the tremor analysis have no R counterpart here, so they rest on the built-in values alone.</p>
"""

HTML = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SYNC example longitudinal analysis</title><link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Architects+Daughter&family=Poppins:wght@400;500;600&display=swap">
<style>
:root{{color-scheme:light;
  --paper:#f7f8fa;--sheet:#ffffff;--ink:#1b2133;--ink-2:#465066;--ink-3:#647089;
  --rule:#e1e5ec;--rule-2:#c9d0dc;--grid:#eef1f5;--link:#2f52c4;
  --note-bg:#fdf5e4;--note-rule:#dca94a;--note-ink:#5a3d0a;
  --hand:"Architects Daughter","Bradley Hand","Segoe Print",cursive;
  --ui:"Poppins",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.6 var(--ui)}}
main{{margin:0 auto;padding:40px 20px 72px;max-width:760px}}
h1{{font:400 clamp(36px,5.4vw,48px)/1.1 var(--hand);margin:0 0 10px}}
h2{{font:400 clamp(28px,3.8vw,34px)/1.2 var(--hand);margin:56px 0 10px}}
h3{{font:600 19px/1.35 var(--ui);color:var(--ink);margin:40px 0 8px}}
h3 span{{color:var(--ink-3);font-weight:500;margin-right:6px}}
p{{max-width:68ch}}
.sub{{color:var(--ink-2);margin:0 0 20px;max-width:64ch}}
.part{{color:var(--ink-2);max-width:68ch}}
a{{color:var(--link);text-underline-offset:3px}}
.small{{color:var(--ink-3);font-size:14px;line-height:1.65;max-width:68ch}}
.warn{{background:var(--note-bg);color:var(--note-ink);border-left:3px solid var(--note-rule);padding:14px 18px;border-radius:0 8px 8px 0;max-width:68ch}}
.warn strong{{display:block;font-weight:600}}
.why{{border-left:3px solid var(--rule-2);padding:2px 0 2px 16px;color:var(--ink-2);max-width:66ch}}
.why b{{color:var(--ink);font-weight:600}}
.cards{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));margin:20px 0;border-top:1px solid var(--rule)}}
.card{{padding:14px 16px 14px 0;border-bottom:1px solid var(--rule);display:flex;flex-direction:column;gap:2px}}
.card b{{font:500 24px/1.25 var(--ui);font-variant-numeric:tabular-nums}}
.card span{{color:var(--ink-3);font-size:14px;line-height:1.45}}
.tblwrap{{overflow-x:auto;margin:14px 0}}
table{{width:100%;border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums}}
th,td{{text-align:left;padding:10px 14px 10px 0;border-bottom:1px solid var(--rule);vertical-align:top}}
th{{color:var(--ink-2);font-weight:600;border-bottom-color:var(--rule-2)}}
td{{color:var(--ink-2)}}td:first-child{{color:var(--ink)}}td.num{{color:var(--ink);font-weight:500}}tr:last-child td{{border-bottom:0}}
svg{{width:100%;height:auto;display:block}}
figure{{margin:24px 0}}
figure>svg{{max-width:520px;background:var(--sheet);border:1px solid var(--rule);border-radius:4px}}
figure.sq>svg{{max-width:420px}}
figcaption{{color:var(--ink-3);font-size:14px;margin-top:10px;max-width:62ch}}
.grid{{stroke:var(--grid);stroke-width:1}}.tick{{fill:var(--ink-3);font-size:11px;font-family:var(--ui)}}.axis{{fill:var(--ink-2);font-size:12px;font-family:var(--ui)}}
.note{{fill:var(--ink-3);font-size:11px;font-family:var(--ui)}}.ident{{stroke:var(--rule-2);stroke-width:1.5;stroke-dasharray:4 4}}
.hit:hover circle,.hit:hover rect,.hit:hover path{{filter:brightness(.82)}}
.legend{{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--ink-2);margin:0 0 8px}}
.legend span{{display:inline-flex;align-items:center;gap:6px}}.legend svg{{width:14px;height:14px;display:inline-block}}
ul,ol{{padding-left:1.2em;max-width:68ch}}li{{margin:6px 0;color:var(--ink-2)}}li strong{{color:var(--ink);font-weight:600}}
details{{margin:8px 0 0;font-size:14px;color:var(--ink-2)}}summary{{cursor:pointer;color:var(--link)}}
.toc{{columns:2;column-gap:28px;padding-left:1.4em;max-width:none}}.toc li{{margin:4px 0;break-inside:avoid}}
@media (max-width:560px){{.toc{{columns:1}}}}
</style></head>
<body><main>
<h1>SYNC: example longitudinal analysis</h1>
<p class="sub">What many sessions per child can show that a single test cannot, worked through end to end. This page follows the <a href="example-analysis.html">example analysis</a> and uses a larger simulated dataset.</p>

<div class="warn" role="note"><strong>Simulated data, with the answers known in advance</strong>Every number here comes from made-up data. No children or real participants are involved. Each effect was written into the simulation with a known true value, so every analysis below can be checked the same way: does it get back what was put in? This shows the methods work. It says nothing yet about real children.</div>

<h2>Question</h2>
<p>A standard motor test gives one score on one day. SYNC is built to be played many times, so it gives hundreds of trials per child, spread over weeks. That opens three kinds of question a single score cannot answer:</p>
<ul>
<li><strong>How much does a child's performance wobble,</strong> and at what time scale: from trial to trial, or from day to day?</li>
<li><strong>How does each child change with practice,</strong> at their own rate?</li>
<li><strong>What goes with what, inside one child,</strong> and is that the same as the pattern across children?</li>
</ul>

<h2>Data</h2>
<div class="cards">
<div class="card"><b>{DS['children']}</b><span>simulated children aged {DS['age_min']:.0f} to {DS['age_max']:.0f}, in two made-up groups (A: {DS['group_a']}, B: {DS['group_b']})</span></div>
<div class="card"><b>{DS['sessions_min']} to {DS['sessions_planned']}</b><span>sessions per child, twice a week, with some missed (average {DS['sessions_mean']})</span></div>
<div class="card"><b>{DS['trials']:,}</b><span>trials: 30 on an easy level and 30 on a hard level in every session</span></div>
<div class="card"><b>{DS['tilt_samples']:,}</b><span>raw tilt samples at 60 Hz</span></div>
</div>
<p class="small">Group B is a stand-in for any real characteristic that might go with more variable movement. It is not modelled on a diagnosis. The data are nested: trials sit inside sessions, and sessions sit inside children. Every model below respects that nesting, which is what "multilevel" means.</p>

<h2>How to read the results</h2>
<p>Each table gives the <strong>estimate</strong> from the analysis, its <strong>95% range</strong> (the span of values the data are compatible with), and the value <strong>built in</strong> to the simulation. "Recovered" means the built-in value falls inside the range.</p>
<ol class="toc">
<li><a href="#a">Wobble at two time scales</a></li><li><a href="#b">Where the variation sits</a></li><li><a href="#c">Each child's practice curve</a></li>
<li><a href="#d">Hits as a yes or no</a></li><li><a href="#e">What predicts the wobble</a></li><li><a href="#f">The shape of the times</a></li>
<li><a href="#g">Carry-over</a></li><li><a href="#h">Re-entries as a count</a></li><li><a href="#i">Error in two parts</a></li>
<li><a href="#j">Within a child, between children</a></li><li><a href="#k">Tremor in the tilt signal</a></li><li><a href="#l">One row per child</a></li>
</ol>

<h2>Part 1: what SYNC's design supports now</h2>
<p class="part">These six analyses need only what SYNC already records: trials, grouped into sessions, grouped by child.</p>

<h3 id="a"><span>1</span>Wobble at two time scales</h3>
<p>The spread of a child's scores (the intraindividual standard deviation, iSD) depends on what you take the spread across. Across the 30 trials inside a session, movement time varied by about <strong>{100 * A['isd_within_mean']:.0f}%</strong>. Across a child's session averages it varied by about <strong>{100 * A['isd_between_mean']:.1f}%</strong>. These are two different quantities and should be reported separately.</p>
<figure><svg style="display:none"></svg>{chartA}<figcaption>One simulated child ({A['example_id']}), easy level. This child improves steadily. The spread of these points (iSD) is {100 * A['example_isd']:.1f}%, but much of that is the downward slope of practice. Counting only the change from one session to the next (iMSSD) gives {100 * A['example_imssd']:.1f}%.</figcaption></figure>
<p>The iSD assumes the scores have no trend. Children get faster with practice, so that assumption fails here. A measure built on session-to-session differences (the mean square successive difference, iMSSD) ignores slow trends. Across all children it gave {100 * A['imssd_between_mean']:.1f}% against the iSD's {100 * A['isd_between_mean']:.1f}%: about <strong>{pct(A['trend_share'])}</strong> of the apparent day-to-day unsteadiness was really learning.</p>
<p class="why"><b>Why it matters for SYNC.</b> A child who is improving steadily would look "unsteady" on the simple measure. Reporting wobble at the trial level and the session level, with the trend taken out, keeps learning and unsteadiness apart.</p>

<h3 id="b"><span>2</span>Where the variation sits</h3>
<p>A three-level model splits the variation in each measure into three parts: differences between children, differences between one child's sessions, and differences between trials inside a session.</p>
<div class="tblwrap"><table><thead><tr><th>Measure</th><th>Between children</th><th>Between sessions</th><th>Between trials</th></tr></thead><tbody>{tableB}</tbody></table></div>
<p>Most of the variation in any single trial is trial-to-trial noise. Only {pct(B[2]['child'])} of the variation in one trial's endpoint error reflects the child. This is why SYNC averages many trials, and it is the same idea as the consistency score (ICC) on the <a href="example-analysis.html">example analysis</a> page: the share of variation that belongs to the person.</p>
<p class="why"><b>Why it matters for SYNC.</b> This table says how many trials and sessions a measure needs before it describes the child and not the noise. Smoothness carries the most child-level signal per trial; reaction time and endpoint error carry the least.</p>

<h3 id="c"><span>3</span>Each child's practice curve</h3>
<p>A growth-curve model gives every child their own starting level and their own rate of improvement, and estimates the average of each. Movement time is modelled on a log scale, so effects read as percentages.</p>
<figure>{chartC1}<figcaption>One thin line per simulated child, easy level, with the average in dark. On average, movement time was {C['faster_pct']:.0f}% shorter by session 16. Children differ in both where they start and how fast they improve.</figcaption></figure>
{recovery_table(C['fixed'])}
<p class="small">Effects are on the log of movement time: &minus;0.02 means about 2% faster. "ln session" is the natural log of the session number, which gives a curve that improves quickly at first and then levels off.</p>
<figure class="sq">{chartC2}<figcaption>Each child's own practice slope: estimated against built in (r = {C['r_slopes']:.2f}). The estimates follow the truth but loosely. With about 15 sessions, an individual child's learning rate is known only roughly. The spread of slopes between children was estimated at {C['slope_sd_est']:.3f} against {C['slope_sd_true']:.3f} built in.</figcaption></figure>
<p class="why"><b>Why it matters for SYNC.</b> A learning rate per child is a measure in its own right, and one a single test cannot give. The loose fit above is also a useful warning: individual learning rates need more sessions than group averages do.</p>

<h3 id="d"><span>4</span>Hits as a yes or no</h3>
<p>A hit is a yes-or-no outcome, so it is modelled with multilevel logistic regression instead of being averaged into a percentage first. Results are odds ratios: above 1 means better odds of a hit, below 1 means worse.</p>
<div class="tblwrap"><table><thead><tr><th>Effect</th><th>Odds ratio</th><th>95% range</th><th>Reading</th></tr></thead><tbody>{tableD}</tbody></table></div>
<p>For a typical child the model gives a hit rate of {pct(D['typical_easy_first'])} on the easy level at session 1, rising to {pct(D['typical_easy_last'])} by session 16. On the hard level it rises from {pct(D['typical_hard_first'])} to {pct(D['typical_hard_last'])}.</p>
<p class="small">Hits are not built into the simulation directly. They follow from where each movement ends, so there is no single true value to recover here. The check is that every effect points the way it should.</p>

<h3 id="e"><span>5</span>What predicts the wobble</h3>
<p>Standard models assume every child has the same amount of trial-to-trial wobble. A location-scale model drops that assumption. It models the average (location) and the wobble (scale) at the same time, and lets each child have their own wobble on top of what age and group predict.</p>
{legend([("Group A", C1, "circle"), ("Group B", C2, "square")])}
<figure>{chartE}<figcaption>Each point is one simulated child. Younger children and children in group B have more trial-to-trial wobble in movement time.</figcaption></figure>
{recovery_table(E['scale'])}
<p>In plain terms: each extra year of age went with about <strong>{age_sd:.0f}% less</strong> wobble, and group B had about <strong>{grp_sd:.0f}% more</strong> wobble than group A. The hard level did not change the wobble, which is also what was built in. Children's own wobble, beyond what age and group predict, varied with a spread of {E['child_scale_sd']['est']:.2f} ({E['child_scale_sd']['lo']:.2f} to {E['child_scale_sd']['hi']:.2f}; built in {E['child_scale_sd']['true']:.2f}).</p>
<p class="small">Effects are on the log of the trial-level variance. A model allowing unequal wobble fits far better than one assuming equal wobble (likelihood-ratio test, chi-square = {E['lr']:,.0f} on {E['lr_df']} degrees of freedom).</p>
<details><summary>A check that failed first, and what it showed</summary>
<p>A simpler version of this model has predictors of the wobble but no child-specific wobble. It gave nearly the same estimates with ranges about {narrow:.0f} times too narrow, {missed_txt}:</p>
{recovery_table(E['scale_no_random'])}
<p>It treats every trial as a separate piece of evidence about age and group, when there are only {DS['children']} children. Across all {REC['datasets']} simulated datasets, this simpler model's ranges contained the built-in age and group effects in only {REC['simple_scale']['covered']} of {REC['simple_scale']['n']} checks. The full model above fixes this. A second, simpler route (work out each child's wobble first, then relate it to age and group) agreed with the full model.</p></details>
<p class="why"><b>Why it matters for SYNC.</b> How unsteady a child's movement is may be as informative as how good it is on average. This model makes unsteadiness something that can be predicted, compared between groups, and followed over time.</p>

<h3 id="f"><span>6</span>The shape of the times</h3>
<p>Before modelling a measure, check what shape its values take. Movement and reaction times cannot go below zero and have a longer tail on the slow side.</p>
{legend([("Observed", NEUTRAL, "bar"), ("Lognormal", C1, "line"), ("Normal", C2, "dash")])}
<figure>{chartF}<figcaption>Movement times on the easy level, each divided by its session's average. The two curves are close. The lognormal sits slightly better on the peak and on the longer right-hand tail, and the fit numbers below show the difference is consistent.</figcaption></figure>
<div class="tblwrap"><table><thead><tr><th>Measure</th><th>Normal</th><th>Gamma</th><th>Lognormal</th><th>Lognormal best in</th></tr></thead><tbody>{tableF}</tbody></table></div>
<p class="small">Numbers are AIC differences from the best-fitting shape (0 is best; bigger is worse). The last column counts the children for whom lognormal fitted best. This is why the models above use the log of each time.</p>

<h2>Part 2: what needs long series per child</h2>
<p class="part">These analyses ask more of the data. They work here because each simulated child has about 900 trials. On real data they need the same depth.</p>

<h3 id="g"><span>7</span>Carry-over</h3>
<p>The measures above treat each trial as separate from the last. Three checks ask whether that is true.</p>
<p><strong>From one trial to the next.</strong> A child who was slower than usual on one trial tended to be slower on the next. The average carry-over was {G['trial_corrected_mean']:.2f} (built in: {G['trial_true_mean']:.2f}).</p>
<figure class="sq">{chartG}<figcaption>Each child's own carry-over: estimated against built in (r = {G['r_trial']:.2f}). Short runs of trials bias this estimate downwards (the raw average was {G['trial_raw_mean']:.2f}); a standard correction for series length is applied.</figcaption></figure>
<p><strong>After a miss.</strong> Reaction time was {100 * (math.exp(pm['est']) - 1):.1f}% slower on the trial straight after a miss, about {G['post_miss_ms']:.0f} ms (estimate {pm['est']:.3f}, range {pm['lo']:.3f} to {pm['hi']:.3f}; built in {pm['true']:.3f}). A plain comparison of trials after a miss with trials after a hit gave {G['post_miss_naive']:.3f}, which is {G['post_miss_naive'] / pm['true']:.1f} times too large. It mixes two things: this trial followed a miss, and this child misses often and is slow in general. Separating the two is what recovers the true value.</p>
<p><strong>From one session to the next.</strong> A good or bad day carried over to the next session with strength {G['session_phi']:.2f} (range {G['session_lo']:.2f} to {G['session_hi']:.2f}; built in {G['session_true']:.2f}). Simply correlating each session with the one before gave {G['session_simple_r']:.2f}, which would wrongly suggest no carry-over. Recovering it took a model that handles the practice trend, the missed sessions and the noise in each session's average together.</p>
<p class="why"><b>Why it matters for SYNC.</b> Carry-over is the answer to "how much of yesterday is still there today". It is also the hardest quantity on this page to estimate: the range above is wide even with 48 children and 15 sessions each.</p>

<h3 id="h"><span>8</span>Re-entries as a count</h3>
<p>A re-entry is when the light drifts out of the target and comes back. It is a count, and {pct(H['zero_share'])} of trials have none. That is more zeros than an ordinary count model (Poisson) expects.</p>
{legend([("Observed", NEUTRAL, "bar"), ("Poisson model", C2, "square"), ("Zero-inflated model", C1, "circle")])}
<figure>{chartH}<figcaption>The Poisson model predicts too few trials with zero re-entries and too many with one. The zero-inflated model matches at every count.</figcaption>
<details><summary>Show as a table</summary><div class="tblwrap"><table><thead><tr><th>Re-entries</th><th>Observed</th><th>Poisson</th><th>Zero-inflated</th></tr></thead><tbody>{tableH}</tbody></table></div></details></figure>
<p>A zero-inflated model treats the data as two kinds of trial: clean entries that can only give zero, and unsteady ones that give a count. It estimated the share of clean entries at <strong>{pct(H['clean']['est'], 1)}</strong> ({pct(H['clean']['lo'], 1)} to {pct(H['clean']['hi'], 1)}; built in {pct(H['clean']['true'])}).</p>
{recovery_table(H['coefs'])}
<p class="small">Effects are on the log of the expected count among unsteady trials. By AIC, the zero-inflated model beat the Poisson by {aic['Poisson']:,.0f} and the negative binomial by {aic['Negative binomial']:,.0f}.</p>

<h3 id="i"><span>9</span>Error in two parts</h3>
<p>Endpoint error is one number: how far from the centre. Turning each miss to face its target splits it into two: how far short or long, and how far to one side.</p>
<figure class="sq">{chartI}<figcaption>Where 1,500 hard-level movements ended, with every target turned to sit at the top. The cross is the average end point. The cloud is longer than it is wide, and sits short of the centre.</figcaption></figure>
<ul>
<li><strong>Short more often than long.</strong> On the hard level {pct(hard['short_share'])} of movements ended short of the centre, against {pct(easy['short_share'])} on the easy level. The faster beat leaves less time to finish the reach.</li>
<li><strong>More spread along the reach than across it.</strong> The ratio was {I['ratio_est']:.2f} (built in: {I['ratio_true']:.2f}).</li>
</ul>
<p class="why"><b>Why it matters for SYNC.</b> Two children with the same endpoint error can be missing for different reasons: one stops short, the other drifts sideways. Those point to different things to work on.</p>

<h3 id="j"><span>10</span>Within a child, between children</h3>
<p>Do slower movements go with bigger or smaller errors? The answer depends on where you look.</p>
<figure>{chartJ}<figcaption>Each dot is one child's average. Each short line shows the relation inside that child, across their own trials. Across children the cloud slopes up; inside every child the line slopes down.</figcaption></figure>
<ul>
<li><strong>Between children:</strong> children who are slower on average are also less accurate (r = {J['between_r']:.2f}).</li>
<li><strong>Within a child:</strong> on trials where a child moves slower than their own usual, they are more accurate (average r = {fnum(J['within_mean'], 2)}; negative in {J['within_negative']} of {DS['children']} children).</li>
</ul>
<p>Both are true at once, and they point in opposite directions. A study that only compared children would conclude that slowing down goes with worse accuracy, and would be wrong about the children in it. The strength of each child's own trade-off was recovered well (r = {J['r_coupling']:.2f} with the built-in values).</p>
<p class="why"><b>Why it matters for SYNC.</b> This is the central reason for collecting many trials per child. What holds across a group need not hold for any person in it (Molenaar, 2004). Only repeated measurement of the same child can show what is true for that child.</p>

<h3 id="k"><span>11</span>Tremor in the tilt signal</h3>
<p>The raw tilt signal holds more than the path of the reach. After the slow reaching movement is filtered out, what is left can be broken down by frequency (a spectrum) to find any regular fast shake.</p>
{legend([(f"Largest tremor ({hi_['id']})", C1, "line"), (f"Smallest tremor ({lo_['id']})", C2, "line")])}
<figure>{chartK}<figcaption>Two simulated children. Each has a peak near the tremor frequency built in for them ({hi_['true_hz']:.1f} and {lo_['true_hz']:.1f} cycles per second); the heights differ because their tremors differ in size.</figcaption></figure>
<p>Across all {DS['children']} children, the size of the peak tracked the built-in tremor size almost exactly (r = {K['r_amp']:.2f}), and the peak's position was within {K['hz_mae']:.1f} cycles per second of the built-in frequency on average.</p>
<p class="small">The simulated tremor is a clean, steady wave, which is the easiest case. Real tremor comes and goes and is mixed with the tablet's own sensor noise, so this is a best-case result.</p>

<h3 id="l"><span>12</span>One row per child</h3>
<p>The last step gathers everything above into one table with a row per child and {len(L['columns'])} columns: averages, wobble at each time scale, practice slope, carry-over, the within-child speed and accuracy relation, the two parts of error, and tremor. This is the form a larger study would use to describe a population, or to ask which children respond to an intervention. <a href="sync_longitudinal_person_features.csv">Download the table (CSV)</a>.</p>

<h2>How far to trust this</h2>
<p>One simulated dataset can recover the truth by luck. So the whole analysis was repeated on {REC['datasets']} separately generated datasets. A 95% range should contain the true value about 95% of the time.</p>
<div class="tblwrap"><table><thead><tr><th>Quantity</th><th>Built-in value inside the 95% range</th></tr></thead><tbody>{recrows}</tbody></table></div>
<p>Overall the built-in value fell inside the range in <strong>{REC['covered']} of {REC['total']}</strong> checks ({pct(REC['covered'] / REC['total'])}). {REC['datasets']} datasets is enough to catch a method that is badly wrong, not enough to certify one as exactly right.</p>

{r_section}
<h2>Limitations</h2>
<ul>
<li><strong>The data are simulated.</strong> These results show the pipeline works when the data behave as assumed. Real data will not behave as neatly.</li>
<li><strong>The models were chosen knowing the truth.</strong> Each model matches how its effect was built in. With real data, choosing the right model is part of the work, and a wrong choice gives a wrong answer.</li>
<li><strong>The simulated children are not modelled on real children.</strong> The sizes of the effects are placeholders, not estimates from the literature.</li>
<li><strong>Forty-eight children.</strong> Enough to estimate group effects roughly, as the wide ranges for age and group show. Describing a population needs far more.</li>
<li><strong>Not yet done:</strong> joint models of several measures at once, and person-specific network models. Both need longer series than this.</li>
</ul>

<h2>Files</h2>
<ul>
<li><a href="sync_longitudinal_trials.csv">Trial-level data (CSV, 3.6 MB)</a> and <a href="sync_longitudinal_people.csv">age and group for each child (CSV)</a></li>
<li><a href="sync_longitudinal_raw_tilt_sample.csv">Raw tilt traces, session 1, easy level (CSV, 3.7 MB)</a>. The full tilt stream is rebuilt by running the simulation.</li>
<li><a href="sync_longitudinal_truth.csv">Each child's built-in values (CSV)</a> and <a href="sync_longitudinal_true_values.json">the built-in effects (JSON)</a></li>
<li><a href="sync_longitudinal_person_features.csv">One row of features per child (CSV)</a></li>
<li>Code: <a href="generate_longitudinal.py">simulation</a>, <a href="analyze_longitudinal.py">analysis</a>, <a href="crosscheck_longitudinal.R">cross-check in R</a>, and <a href="build_longitudinal_page.py">this page</a></li>
</ul>
<p class="small">Methods follow the intensive longitudinal analysis tutorials of the <a href="https://thechangelab.stanford.edu/tutorials/intensive-longitudinal-analysis/">Stanford Change Lab</a>. References: Ram N, Gerstorf D. Time-structured and net intraindividual variability. <em>Psychology and Aging</em>, 2009. Bolger N, Laurenceau J-P. <em>Intensive Longitudinal Methods</em>. Guilford, 2013. Hedeker D, Mermelstein RJ, Demirtas H. An application of a mixed-effects location scale model for analysis of ecological momentary assessment data. <em>Biometrics</em>, 2008. Lambert D. Zero-inflated Poisson regression. <em>Technometrics</em>, 1992. Marriott FHC, Pope JA. Bias in the estimation of autocorrelations. <em>Biometrika</em>, 1954. Molenaar PCM. A manifesto on psychology as idiographic science. <em>Measurement</em>, 2004.</p>
</main></body></html>
"""
HTML = HTML.replace('<svg style="display:none"></svg>', "")
open(OUT, "w").write(HTML)
print("wrote", OUT, len(HTML))
