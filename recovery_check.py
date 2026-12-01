"""Count how often the analysis recovers the built-in values across several simulated datasets.

Usage: python recovery_check.py OUT_JSON RESULTS_JSON [RESULTS_JSON ...]
Each RESULTS_JSON is the longitudinal_results.json written by analyze_longitudinal.py
for one dataset (generate_longitudinal.py OUT_DIR SEED gives a new dataset per seed).
"""
import sys, json
out, files = sys.argv[1], sys.argv[2:]
runs = [json.load(open(f)) for f in files]
inside = lambda r: r["lo"] <= r["true"] <= r["hi"]
groups = [
    ("Movement time: practice, hard level, age, group", lambda R: [r["covered"] for r in R["C"]["fixed"]]),
    ("Wobble: age, group, hard level (full model)", lambda R: [r["covered"] for r in R["E"]["scale"]]),
    ("Spread of children's own wobble", lambda R: [inside(R["E"]["child_scale_sd"])]),
    ("Slower reaction after a miss", lambda R: [R["G"]["post_miss"]["covered"]]),
    ("Session-to-session carry-over", lambda R: [R["G"]["session_lo"] <= R["G"]["session_true"] <= R["G"]["session_hi"]]),
    ("Re-entries: hard level, practice, age, group", lambda R: [r["covered"] for r in R["H"]["coefs"]]),
    ("Re-entries: share of clean entries", lambda R: [inside(R["H"]["clean"])]),
]
rows = []
for name, f in groups:
    flags = [bool(v) for R in runs for v in f(R)]
    rows.append(dict(name=name, covered=sum(flags), n=len(flags)))
simple = [bool(r["covered"]) for R in runs for r in R["E"]["scale_no_random"][:2]]
res = dict(datasets=len(runs), rows=rows, covered=sum(r["covered"] for r in rows), total=sum(r["n"] for r in rows),
           simple_scale=dict(covered=sum(simple), n=len(simple)))
json.dump(res, open(out, "w"), indent=1)
for r in rows: print(f"{r['covered']:>3} of {r['n']:<3} {r['name']}")
print("overall", res["covered"], "of", res["total"], "| simpler wobble model, age and group:", res["simple_scale"])
