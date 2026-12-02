"""Longitudinal analysis pipeline for SYNC (run here on SIMULATED data).

Each step is checked against the true values written into the simulation
(generate_longitudinal.py). A step that recovers the truth is a step that can
be trusted on real data; a step that does not is flagged.

Part 1: models that fit SYNC's design now
  A. Variability at more than one time scale (iSD, iMSSD, iCV)
  B. Where the variation sits: between children, between sessions, between trials
  C. Growth curves: each child's own rate of improvement
  D. Hits as a yes/no outcome (multilevel logistic regression)
  E. What predicts how much a child wobbles (location-scale model)
  F. Which distribution fits movement and reaction time
Part 2: models that need long series per child
  G. Carry-over: trial to trial, after a miss, session to session
  H. Re-entries as a count with many zeros
  I. Error split into short/long of the target and off to one side
  J. Relations within a child versus between children
  K. Tremor in the tilt stream (power spectrum)
  L. One row of features per child

Usage: python analyze_longitudinal.py IN_DIR OUT_DIR
"""
import sys, json, warnings
import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy import stats, optimize
from scipy.signal import butter, filtfilt
from scipy.special import gammaln, expit
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
IN, OUT = sys.argv[1], sys.argv[2]
HZ = 60
R = {}                                    # everything the example page shows

trials = pd.read_csv(f"{IN}/sync_longitudinal_trials.csv", comment="#")
people = pd.read_csv(f"{IN}/sync_longitudinal_people.csv", comment="#")
truth = pd.read_csv(f"{IN}/sync_longitudinal_truth.csv", comment="#").set_index("participant")
TRUE = json.load(open(f"{IN}/sync_longitudinal_true_values.json"))
raw = np.load(f"{IN}/sync_longitudinal_raw_tilt_full.npz")
rx, ry, rn = raw["x"] / 100.0, raw["y"] / 100.0, raw["n"]
starts = np.concatenate([[0], np.cumsum(rn)[:-1]])

# ---------------------------------------------------------------- smoothness
b8, a8 = butter(4, 8 / (HZ / 2))
def ldlj(x, y, rt_ms, mt_ms):
    t = np.arange(len(x)) * 1000 / HZ
    keep = (t >= rt_ms) & (t <= rt_ms + mt_ms + 200)
    if keep.sum() < 20:
        return np.nan
    x, y = filtfilt(b8, a8, x[keep]), filtfilt(b8, a8, y[keep])
    dt = 1 / HZ
    jx = np.gradient(np.gradient(np.gradient(x, dt), dt), dt)
    jy = np.gradient(np.gradient(np.gradient(y, dt), dt), dt)
    dur, amp = len(x) * dt, np.hypot(x[-1] - x[0], y[-1] - y[0])
    return np.nan if amp < 1e-6 else -np.log((dur**5 / amp**2) * np.sum(jx**2 + jy**2) * dt)

trials["ldlj"] = [ldlj(rx[s:s + n], ry[s:s + n], r, m) if n else np.nan
                  for s, n, r, m in zip(starts, rn, trials.rt_ms, trials.mt_ms)]

# ------------------------------------------------------------------ set-up
trials = trials.merge(people, on="participant")
trials["hard"] = (trials.difficulty == "hard").astype(float)
trials["lns"] = np.log(trials.session)
trials["age_c"] = trials.age - 9
trials["grp"] = (trials.group == "B").astype(float)
trials["log_mt"] = np.log(trials.mt_ms)
trials["log_rt"] = np.log(trials.rt_ms)
trials["pid"] = trials.participant.astype("category").cat.codes
trials["sid"] = (trials.participant + "_" + trials.session.astype(str)).astype("category").cat.codes
trials["bid"] = (trials.participant + "_" + trials.session.astype(str) + "_" + trials.difficulty).astype("category").cat.codes
done = trials[trials.completed].copy()
P = trials.pid.nunique()
ids = sorted(trials.participant.unique())
R["design"] = dict(children=int(P), sessions_planned=int(trials.session.max()),
                   sessions_mean=round(float(trials.groupby("participant").session.nunique().mean()), 1),
                   sessions_min=int(trials.groupby("participant").session.nunique().min()),
                   trials=int(len(trials)), tilt_samples=int(rn.sum()),
                   age_min=float(people.age.min()), age_max=float(people.age.max()),
                   group_a=int((people.group == "A").sum()), group_b=int((people.group == "B").sum()))

def hessian(f, x, h=1e-4):
    x = np.asarray(x, float); k = len(x); H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            e_i, e_j = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = H[j, i] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h * h)
    return H

# -------------------------------------------- three-level model, closed form
def fit_nested(y, X, pid, sid, W=None):
    """Trials in sessions in children. Random intercept for child and for session.
    Optional W: predictors of the log of the trial-level (residual) variance.
    Maximum likelihood, with the likelihood worked out exactly."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n = len(y)
    W = np.ones((n, 1)) if W is None else np.asarray(W, float)
    pid = pd.factorize(pid)[0]; sid = pd.factorize(sid)[0]
    nP, nS = pid.max() + 1, sid.max() + 1
    Z = np.column_stack([X, y, np.ones(n)])
    def core(theta):
        tu, tv, d = np.exp(theta[0]), np.exp(theta[1]), np.exp(W @ theta[2:])
        w = 1 / d
        a_s = np.bincount(sid, w, minlength=nS)
        cs = tv / (1 + tv * a_s)
        wz = w[:, None] * Z
        ssum = np.column_stack([np.bincount(sid, wz[:, j], minlength=nS) for j in range(Z.shape[1])])
        az = wz - w[:, None] * (cs[sid][:, None] * ssum[sid])
        a1 = az[:, -1]
        b_p = np.bincount(pid, a1, minlength=nP)
        cp = tu / (1 + tu * b_p)
        psum = np.column_stack([np.bincount(pid, az[:, j], minlength=nP) for j in range(Z.shape[1] - 1)])
        sz = az[:, :-1] - a1[:, None] * (cp[pid][:, None] * psum[pid])
        logdet = np.log(d).sum() + np.log1p(tv * a_s).sum() + np.log1p(tu * b_p).sum()
        xsx, xsy = X.T @ sz[:, :-1], X.T @ sz[:, -1]
        beta = np.linalg.solve(xsx, xsy)
        quad = y @ sz[:, -1] - beta @ xsy
        return -0.5 * (n * np.log(2 * np.pi) + logdet + quad), beta, xsx
    nll = lambda th: -core(th)[0]
    v = np.var(y)
    th0 = np.concatenate([[np.log(v * 0.3), np.log(v * 0.1), np.log(v * 0.6)], np.zeros(W.shape[1] - 1)])
    # central-difference gradients: one-sided ones stop short of the optimum on a likelihood this flat
    res = optimize.minimize(nll, th0, method="L-BFGS-B", jac="3-point", options=dict(ftol=1e-15, gtol=1e-8, maxiter=5000))
    ll, beta, xsx = core(res.x)
    se_b = np.sqrt(np.diag(np.linalg.inv(xsx)))
    se_t = np.sqrt(np.diag(np.linalg.inv(hessian(nll, res.x))))
    return dict(ll=ll, beta=beta, se=se_b, theta=res.x, se_theta=se_t, k=len(beta) + len(res.x))

# ------------------------------------------- one random effect per child
GX, GW = hermgauss(15)
def integrate_out(g, state, key):
    """log of the integral of exp(g(u)) over u, separately for every child.
    g(u) takes one value of u per child and returns one log-density per child.
    Adaptive Gauss-Hermite: the nodes are centred on each child's own best value
    and scaled to how sharply the data pin it down. With hundreds of trials per
    child, quadrature that is not adaptive misses the peak and gives wrong answers."""
    u = state.get(key)
    h = 1e-3
    for _ in range(25):
        g0, gp, gm_ = g(u), g(u + h), g(u - h)
        d1, d2 = (gp - gm_) / (2 * h), np.minimum((gp - 2 * g0 + gm_) / h**2, -1e-6)
        step = np.clip(-d1 / d2, -0.5, 0.5)
        u = u + step
        if np.max(np.abs(step)) < 1e-8:
            break
    state[key] = u
    g0, gp, gm_ = g(u), g(u + h), g(u - h)
    sd = 1 / np.sqrt(-np.minimum((gp - 2 * g0 + gm_) / h**2, -1e-6))
    vals = np.column_stack([g(u + np.sqrt(2) * sd * x) + x * x for x in GX])
    m = vals.max(1)
    return m + np.log(np.exp(vals - m[:, None]) @ GW) + np.log(np.sqrt(2) * sd)

def fit_ri(obs_ll, start, pid):
    """Any outcome, with a random intercept per child, by maximum likelihood."""
    pid = pd.factorize(pid)[0]; nP = pid.max() + 1
    state = {"u": np.zeros(nP)}
    def nll(th):
        par, tau = th[:-1], np.exp(th[-1])
        g = lambda u: np.bincount(pid, obs_ll(par, u[pid]), minlength=nP) - 0.5 * (u / tau) ** 2 - np.log(tau) - 0.5 * np.log(2 * np.pi)
        return -integrate_out(g, state, "u").sum()
    res = optimize.minimize(nll, np.append(start, np.log(0.4)), method="BFGS", jac="3-point", options=dict(gtol=1e-4))
    se = np.sqrt(np.diag(np.linalg.inv(hessian(nll, res.x))))
    return dict(par=res.x, se=se, ll=-res.fun, k=len(res.x))

def fit_location_scale(y, X, pid, sid, W, beta0, theta0):
    """The full location-scale model: predictors of the average (location),
    predictors of the trial-to-trial wobble (scale), and each child's own extra
    wobble as a random effect (the random scale effect, after Hedeker)."""
    y, X, W = np.asarray(y, float), np.asarray(X, float), np.asarray(W, float)
    pid = pd.factorize(pid)[0]; sid = pd.factorize(sid)[0]
    nP, nS, kb, kw = pid.max() + 1, sid.max() + 1, X.shape[1], W.shape[1]
    s2p = np.zeros(nS, int); s2p[sid] = pid
    n_i = np.bincount(pid, minlength=nP)
    state = {"c": np.zeros(nP)}
    def nll(th):
        beta, tu, tv, alpha, sg = th[:kb], np.exp(th[kb]), np.exp(th[kb + 1]), th[kb + 2:kb + 2 + kw], np.exp(th[-1])
        r, ld0 = y - X @ beta, W @ alpha
        def g(c):
            d = np.exp(ld0 + c[pid]); w = 1 / d
            a_s = np.bincount(sid, w, minlength=nS); cs = tv / (1 + tv * a_s)
            wr = w * r
            ar = wr - w * (cs * np.bincount(sid, wr, minlength=nS))[sid]
            a1 = w - w * (cs * a_s)[sid]
            b_p = np.bincount(pid, a1, minlength=nP); cp = tu / (1 + tu * b_p)
            quad = np.bincount(pid, r * ar, minlength=nP) - cp * np.bincount(pid, ar, minlength=nP) ** 2
            logdet = np.bincount(pid, ld0, minlength=nP) + n_i * c + np.bincount(s2p, np.log1p(tv * a_s), minlength=nP) + np.log1p(tu * b_p)
            return -0.5 * (n_i * np.log(2 * np.pi) + logdet + quad) - 0.5 * (c / sg) ** 2 - np.log(sg) - 0.5 * np.log(2 * np.pi)
        return -integrate_out(g, state, "c").sum()
    th0 = np.concatenate([beta0, theta0, [np.log(0.3)]])
    res = optimize.minimize(nll, th0, method="L-BFGS-B", jac="3-point", options=dict(ftol=1e-13, gtol=1e-6, maxiter=5000))
    se = np.sqrt(np.diag(np.linalg.inv(hessian(nll, res.x, h=2e-4))))
    return dict(par=res.x, se=se, ll=-res.fun, k=len(res.x), kb=kb, kw=kw)

def coef_table(names, est, se, true=None):
    out = []
    for i, nm in enumerate(names):
        row = dict(name=nm, est=float(est[i]), lo=float(est[i] - 1.96 * se[i]), hi=float(est[i] + 1.96 * se[i]))
        if true is not None and true[i] is not None:
            row["true"] = float(true[i]); row["covered"] = bool(row["lo"] <= true[i] <= row["hi"])
        out.append(row)
    return out

learn_true = truth.learn_rate.reindex(ids).values
learn_mean, learn_sd = float(learn_true.mean()), float(learn_true.std(ddof=1))

# ============================================================ A. time scales
def rmssd(v):
    v = np.asarray(v, float)
    return np.sqrt(np.mean(np.diff(v) ** 2) / 2) if len(v) > 2 else np.nan   # /2 so it matches an SD when there is no trend
rowsA = []
for pid_, g in done.groupby("participant"):
    blocks = g.groupby(["session", "difficulty"])
    within_sd = np.sqrt(blocks.log_mt.var().mean())
    sess = g[g.difficulty == "easy"].groupby("session").log_mt.mean()
    rowsA.append(dict(participant=pid_, isd_within=within_sd, isd_between=sess.std(ddof=1), imssd_between=rmssd(sess.values),
                      icv_mt=(blocks.mt_ms.std() / blocks.mt_ms.mean()).mean(),
                      icv_err=(blocks.endpoint_error.std() / blocks.endpoint_error.mean()).mean()))
A = pd.DataFrame(rowsA).set_index("participant")
A["true_log_wobble"] = truth.log_wobble
ex_id = (1 - A.imssd_between**2 / A.isd_between**2).idxmax()      # the child whose spread is most made of practice trend
R["A"] = dict(
    isd_within_mean=float(A.isd_within.mean()), isd_between_mean=float(A.isd_between.mean()),
    imssd_between_mean=float(A.imssd_between.mean()),
    trend_share=float(1 - (A.imssd_between**2).mean() / (A.isd_between**2).mean()),
    icv_mt_mean=float(A.icv_mt.mean()), icv_err_mean=float(A.icv_err.mean()),
    r_wobble=float(np.corrcoef(np.log(A.isd_within), A.true_log_wobble)[0, 1]),
    points=[dict(id=i, est=float(np.log(r.isd_within)), true=float(r.true_log_wobble)) for i, r in A.iterrows()],
    example={k: [dict(session=int(s), v=float(v)) for s, v in
                 done[(done.participant == k) & (done.difficulty == "easy")].groupby("session").log_mt.mean().items()]
             for k in [ex_id]})
R["A"]["example_id"] = ex_id
R["A"]["example_isd"] = float(A.isd_between[ex_id]); R["A"]["example_imssd"] = float(A.imssd_between[ex_id])

# ================================================== B. where the variation is
labels = {"log_mt": "Movement time", "log_rt": "Reaction time", "endpoint_error": "Endpoint error", "ldlj": "Smoothness (LDLJ)"}
R["B"] = []
for col, lab in labels.items():
    d = done.dropna(subset=[col])
    f = fit_nested(d[col], np.column_stack([np.ones(len(d)), d.hard]), d.pid, d.sid)
    tu, tv, te = np.exp(f["theta"][:3]); tot = tu + tv + te
    R["B"].append(dict(measure=lab, child=float(tu / tot), session=float(tv / tot), trial=float(te / tot)))

# ========================================================== C. growth curves
blk = done.groupby(["participant", "session", "difficulty"]).agg(
    log_mt=("log_mt", "mean"), ldlj=("ldlj", "mean"), err=("endpoint_error", "mean"), lns=("lns", "first"),
    hard=("hard", "first"), age_c=("age_c", "first"), grp=("grp", "first")).reset_index()
gm = smf.mixedlm("log_mt ~ lns + hard + age_c + grp", blk, groups=blk.participant, re_formula="~lns").fit(reml=True)
re_slope = pd.Series({k: v["lns"] for k, v in gm.random_effects.items()})
est_slope = gm.fe_params["lns"] + re_slope.reindex(ids)
true_slope = -TRUE["mt_q"] * truth.learn_rate.reindex(ids)
names = ["lns", "hard", "age_c", "grp"]
true_fx = [-TRUE["mt_q"] * learn_mean, TRUE["mt_q"] * TRUE["q_hard"], TRUE["mt_q"] * TRUE["q_age"], TRUE["mt_q"] * TRUE["q_group"]]
R["C"] = dict(
    fixed=coef_table(["Practice (per unit of ln session)", "Hard level", "Age (per year)", "Group B"],
                     gm.fe_params[names].values, gm.bse_fe[names].values, true_fx),
    slope_sd_est=float(np.sqrt(gm.cov_re.loc["lns", "lns"])), slope_sd_true=float(TRUE["mt_q"] * learn_sd),
    r_slopes=float(np.corrcoef(est_slope, true_slope)[0, 1]),
    points=[dict(id=i, est=float(est_slope[i]), true=float(true_slope[i])) for i in ids],
    faster_pct=float(100 * (1 - np.exp(gm.fe_params["lns"] * np.log(16)))),
    curves=[dict(id=i, pts=[dict(session=int(s), v=float(np.exp(v))) for s, v in
                            blk[(blk.participant == i) & (blk.difficulty == "easy")].set_index("session").log_mt.items()])
            for i in ids],
    mean_curve=[dict(session=int(s), v=float(np.exp(v))) for s, v in
                blk[blk.difficulty == "easy"].groupby("session").log_mt.mean().items()])
gl = smf.mixedlm("ldlj ~ lns + hard + age_c + grp", blk, groups=blk.participant, re_formula="~lns").fit(reml=True)
R["C"]["ldlj_practice"] = dict(est=float(gl.fe_params["lns"]), lo=float(gl.fe_params["lns"] - 1.96 * gl.bse_fe["lns"]),
                               hi=float(gl.fe_params["lns"] + 1.96 * gl.bse_fe["lns"]))

# ================================================= D. hits as a yes/no outcome
Xd = np.column_stack([np.ones(len(trials)), trials.hard, trials.lns, trials.age_c, trials.grp])
yd = trials.hit.values.astype(float)
def ll_logit(bv, u):
    eta = Xd @ bv + u
    return yd * eta - np.logaddexp(0, eta)
fd = fit_ri(ll_logit, np.array([1.5, -1.5, 0.2, 0.1, -0.2]), trials.pid)
bd, sd_ = fd["par"], fd["se"]
R["D"] = dict(
    odds=[dict(name=nm, est=float(np.exp(bd[i])), lo=float(np.exp(bd[i] - 1.96 * sd_[i])), hi=float(np.exp(bd[i] + 1.96 * sd_[i])))
          for i, nm in [(1, "Hard level"), (2, "Practice (per unit of ln session)"), (3, "Age (per year)"), (4, "Group B")]],
    child_sd=float(np.exp(bd[-1])),
    typical_easy_first=float(expit(bd[0])), typical_easy_last=float(expit(bd[0] + bd[2] * np.log(16))),
    typical_hard_first=float(expit(bd[0] + bd[1])), typical_hard_last=float(expit(bd[0] + bd[1] + bd[2] * np.log(16))),
    observed=[dict(session=int(s), easy=float(g[g.difficulty == "easy"].hit.mean()), hard=float(g[g.difficulty == "hard"].hit.mean()))
              for s, g in trials.groupby("session")])

# =========================================== E. what predicts the wobble
Xe = np.column_stack([np.ones(len(done)), done.hard, done.lns, done.age_c, done.grp])
We = np.column_stack([np.ones(len(done)), done.age_c, done.grp, done.hard])
f0 = fit_nested(done.log_mt, Xe, done.pid, done.sid)
f1 = fit_nested(done.log_mt, Xe, done.pid, done.sid, We)
lr = 2 * (f1["ll"] - f0["ll"])
f2 = fit_location_scale(done.log_mt, Xe, done.pid, done.sid, We, f1["beta"], f1["theta"])
ia = f2["kb"] + 3                                   # first scale predictor after the scale intercept
# second route, in two steps: each child's own wobble first, then what predicts it
pw = done.groupby(["participant", "session", "difficulty"]).log_mt.var().groupby("participant").mean()
two = people.set_index("participant").assign(logvar=np.log(pw), age_c=lambda d: d.age - 9, grp=lambda d: (d.group == "B") * 1.0)
ols = smf.ols("logvar ~ age_c + grp", two).fit()
R["E"] = dict(
    scale=coef_table(["Age (per year)", "Group B", "Hard level"], f2["par"][ia:ia + 3], f2["se"][ia:ia + 3],
                     [2 * TRUE["scale_age"], 2 * TRUE["scale_group"], 0.0]),
    scale_no_random=coef_table(["Age (per year)", "Group B", "Hard level"], f1["theta"][3:], f1["se_theta"][3:],
                               [2 * TRUE["scale_age"], 2 * TRUE["scale_group"], 0.0]),
    child_scale_sd=dict(est=float(np.exp(f2["par"][-1])), lo=float(np.exp(f2["par"][-1] - 1.96 * f2["se"][-1])),
                        hi=float(np.exp(f2["par"][-1] + 1.96 * f2["se"][-1])), true=float(2 * TRUE["scale_person_sd"])),
    aic_full=float(-2 * f2["ll"] + 2 * f2["k"]),
    lr=float(lr), lr_df=3, lr_p=float(stats.chi2.sf(lr, 3)),
    aic_equal=float(-2 * f0["ll"] + 2 * f0["k"]), aic_unequal=float(-2 * f1["ll"] + 2 * f1["k"]),
    two_step=coef_table(["Age (per year)", "Group B"], ols.params[["age_c", "grp"]].values, ols.bse[["age_c", "grp"]].values,
                        [2 * TRUE["scale_age"], 2 * TRUE["scale_group"]]),
    person_sd_est=float(np.sqrt(ols.scale)), person_sd_true=float(2 * TRUE["scale_person_sd"]),
    sd_ratio_age=float(np.exp(f2["par"][ia] / 2)), sd_ratio_group=float(np.exp(f2["par"][ia + 1] / 2)),
    points=[dict(id=i, age=float(r.age), group=r.group, sd=float(np.sqrt(np.exp(r.logvar)))) for i, r in two.iterrows()])

# ======================================================= F. which distribution
def dist_aic(v):
    v = np.asarray(v, float); out = {}
    mu, sg = v.mean(), v.std()
    out["Normal"] = -2 * stats.norm.logpdf(v, mu, sg).sum() + 4
    s_, _, sc = stats.lognorm.fit(v, floc=0); out["Lognormal"] = -2 * stats.lognorm.logpdf(v, s_, 0, sc).sum() + 4
    a_, _, sc = stats.gamma.fit(v, floc=0); out["Gamma"] = -2 * stats.gamma.logpdf(v, a_, 0, sc).sum() + 4
    return out
R["F"] = []
for col, lab in (("mt_ms", "Movement time"), ("rt_ms", "Reaction time")):
    tot = {"Normal": 0.0, "Lognormal": 0.0, "Gamma": 0.0}; wins = dict(tot)
    for _, g in done[done.difficulty == "easy"].groupby(["participant", "session"]):
        a = dist_aic(g[col].values)
        for k in tot: tot[k] += a[k]
    for _, g in done[done.difficulty == "easy"].groupby("participant"):
        a = dist_aic((g[col] / g.groupby("session")[col].transform("mean")).values)
        wins[min(a, key=a.get)] += 1
    best = min(tot.values())
    R["F"].append(dict(measure=lab, delta={k: float(v - best) for k, v in tot.items()}, wins={k: int(v) for k, v in wins.items()}))
ex = done[(done.difficulty == "easy")]
ex = (ex.mt_ms / ex.groupby(["participant", "session"]).mt_ms.transform("mean")).values
hist, edges = np.histogram(ex, bins=40, range=(0.5, 1.8), density=True)
s_, _, sc = stats.lognorm.fit(ex, floc=0)
xs = np.linspace(0.5, 1.8, 80)
R["F_hist"] = dict(x=[float(v) for v in (edges[:-1] + edges[1:]) / 2], h=[float(v) for v in hist], xs=[float(v) for v in xs],
                   normal=[float(v) for v in stats.norm.pdf(xs, ex.mean(), ex.std())],
                   lognormal=[float(v) for v in stats.lognorm.pdf(xs, s_, 0, sc)], skew=float(stats.skew(ex)))

# ================================================================ G. carry-over
# G1. trial to trial: is a slow trial followed by another slow one?
done["dev"] = done.log_mt - done.groupby("bid").log_mt.transform("mean")
done["prev_trial"] = done.groupby("bid").trial.shift(1)
done["dev_prev"] = done.groupby("bid").dev.shift(1)
pairs = done[(done.trial - done.prev_trial) == 1]
Tn = 30
rowsG = []
for pid_, g in pairs.groupby("participant"):
    r = float((g.dev * g.dev_prev).sum() / (done[done.participant == pid_].dev ** 2).sum()
              * (len(done[done.participant == pid_]) / len(g)))
    rowsG.append(dict(participant=pid_, raw=r, corrected=r + (1 + 3 * r) / Tn))
G = pd.DataFrame(rowsG).set_index("participant"); G["true"] = truth.carry_over
share = TRUE["speed_sd"] ** 2 / (TRUE["speed_sd"] ** 2 + TRUE["mt_noise"] ** 2)       # part of the wobble that carries over
G["true_obs"] = G.true * share
# G2. after a miss: state (this trial) separated from trait (this child in general)
t2 = trials.copy()
t2["prev_miss"] = 1 - t2.groupby("bid").hit.shift(1).astype(float)
t2 = t2[t2.completed & t2.prev_miss.notna()].copy()
t2["miss_trait"] = t2.groupby("participant").prev_miss.transform("mean")      # this child in general
t2["miss_block"] = t2.groupby("bid").prev_miss.transform("mean")               # this block of trials
t2["miss_state"] = t2.prev_miss - t2.miss_block                                # this trial, against its own block
t2["miss_day"] = t2.miss_block - t2.miss_trait
t2["early"] = np.exp(-(t2.trial - 1) / 4)                                      # warm-up at the start of a block
Xg = np.column_stack([np.ones(len(t2)), t2.miss_state, t2.miss_trait, t2.hard, t2.lns, t2.miss_day, t2.early])
fg = fit_nested(t2.log_rt, Xg, t2.pid, t2.sid)
Xn = np.column_stack([np.ones(len(t2)), t2.prev_miss])
naive = np.linalg.lstsq(Xn, t2.log_rt.values, rcond=None)[0][1]
# G3. session to session. Each child's sessions are modelled as: their own learning curve,
# plus a good-day/bad-day state that carries over to the next session, plus the measurement
# error of a session average (known from the trials inside the session). Missed sessions
# are handled by the gap between session numbers.
dd = done.copy()
dd["adj"] = dd.log_mt - gm.fe_params["hard"] * dd.hard
ses = dd.groupby(["participant", "session"]).agg(y=("adj", "mean"), lns=("lns", "first"), age_c=("age_c", "first"), grp=("grp", "first")).reset_index()
bv = dd.groupby(["participant", "session", "difficulty"]).adj.agg(["var", "count"]).reset_index()
bv = bv.merge(G.corrected.rename("r1").reset_index(), on="participant")
bv["mv"] = bv["var"] / bv["count"] * (1 + bv.r1) / (1 - bv.r1)            # a block average is noisier when trials carry over
ses = ses.merge(bv.groupby(["participant", "session"]).mv.agg(lambda v: v.sum() / len(v) ** 2).rename("me").reset_index(), on=["participant", "session"])
per = [(g.y.values, np.column_stack([np.ones(len(g)), g.lns, g.age_c, g.grp]), np.column_stack([np.ones(len(g)), g.lns]),
        np.abs(np.subtract.outer(g.session.values, g.session.values)), g.me.values) for _, g in ses.groupby("participant")]
def nll_state(th, phi_fixed=None):
    Lc = np.array([[np.exp(th[0]), 0], [th[1], np.exp(th[2])]]); Gm = Lc @ Lc.T
    sd2 = np.exp(th[3]); ph = np.tanh(th[4]) if phi_fixed is None else phi_fixed
    xsx, xsy, parts = 0, 0, []
    for yv, Xv, Zv, gap, me in per:
        S_ = Zv @ Gm @ Zv.T + sd2 * ph ** gap + np.diag(me)
        ch = np.linalg.cholesky(S_); Xi = np.linalg.solve(ch, Xv); yi = np.linalg.solve(ch, yv)
        xsx = xsx + Xi.T @ Xi; xsy = xsy + Xi.T @ yi
        parts.append((Xi, yi, 2 * np.log(np.diag(ch)).sum()))
    beta = np.linalg.solve(xsx, xsy)
    return 0.5 * sum(ld + np.sum((yi - Xi @ beta) ** 2) + len(yi) * np.log(2 * np.pi) for Xi, yi, ld in parts)
st0 = np.array([np.log(0.08), 0.0, np.log(0.015), np.log(0.03**2), 0.2])
rs = optimize.minimize(nll_state, st0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-8))
phi_hat, best_nll = float(np.tanh(rs.x[4])), rs.fun
grid = np.round(np.arange(-0.40, 0.86, 0.02), 2); inside = []
for ph in grid:
    rr = optimize.minimize(lambda t: nll_state(np.append(t, 0.0), ph), rs.x[:4], method="Nelder-Mead", options=dict(maxiter=2000, xatol=1e-5, fatol=1e-7))
    if 2 * (rr.fun - best_nll) <= 3.84:
        inside.append(float(ph))
blk["res"] = gm.resid
sres = blk.groupby(["participant", "session"]).res.mean().reset_index()
sres["prev"] = sres.groupby("participant").res.shift(1); sres["gap"] = sres.session - sres.groupby("participant").session.shift(1)
sp = sres[sres.gap == 1]
r_simple = float(np.corrcoef(sp.res, sp.prev)[0, 1])
R["G"] = dict(
    trial_raw_mean=float(G.raw.mean()), trial_corrected_mean=float(G.corrected.mean()), trial_true_mean=float(G.true_obs.mean()),
    r_trial=float(np.corrcoef(G.corrected, G.true_obs)[0, 1]),
    points=[dict(id=i, est=float(r.corrected), true=float(r.true_obs)) for i, r in G.iterrows()],
    post_miss=coef_table(["After a miss, same child (state)"], [fg["beta"][1]], [fg["se"][1]], [TRUE["post_miss_log_rt"]])[0],
    post_miss_ms=float(TRUE["rt_median"] * (np.exp(fg["beta"][1]) - 1)), post_miss_naive=float(naive),
    post_miss_trait=dict(est=float(fg["beta"][2]), lo=float(fg["beta"][2] - 1.96 * fg["se"][2]), hi=float(fg["beta"][2] + 1.96 * fg["se"][2])),
    session_phi=phi_hat, session_lo=min(inside), session_hi=max(inside), session_simple_r=r_simple,
    session_state_sd=float(np.sqrt(np.exp(rs.x[3]))), session_state_sd_true=float(TRUE["mt_q"] * TRUE["session_sd"]),
    session_true=float(TRUE["session_phi"]))

# ============================================================== H. re-entries
y = done.reentries.values.astype(float)
Xh = np.column_stack([np.ones(len(done)), done.hard, done.lns, done.age_c, done.grp])
def ll_pois(bv, u=0.0):
    eta = Xh @ bv + u
    return y * eta - np.exp(eta) - gammaln(y + 1)
def ll_nb(par, u=0.0):
    mu, a = np.exp(Xh @ par[:-1] + u), np.exp(par[-1]); r_ = 1 / a
    return gammaln(y + r_) - gammaln(r_) - gammaln(y + 1) + r_ * np.log(r_ / (r_ + mu)) + y * np.log(mu / (r_ + mu))
def ll_zip(par, u=0.0):
    eta = Xh @ par[:-1] + u; lam = np.exp(eta); pz = expit(par[-1])
    return np.where(y == 0, np.log(pz + (1 - pz) * np.exp(-lam)), np.log1p(-pz) + y * eta - lam - gammaln(y + 1))
b0 = np.array([np.log(y.mean()), 0.3, 0, 0, 0])
single = {}
for nm, f, st in (("Poisson", ll_pois, b0), ("Negative binomial", ll_nb, np.append(b0, 0.0)), ("Zero-inflated Poisson", ll_zip, np.append(b0, 0.0))):
    res = optimize.minimize(lambda p: -f(p).sum(), st, method="BFGS")
    single[nm] = dict(aic=float(2 * res.fun + 2 * len(st)), par=res.x)
fz = fit_ri(ll_zip, single["Zero-inflated Poisson"]["par"], done.pid)
fp = fit_ri(ll_pois, single["Poisson"]["par"], done.pid)
best = min(v["aic"] for v in single.values())
pz_hat = expit(fz["par"][5]); pz_se = fz["se"][5] * pz_hat * (1 - pz_hat)
obs = np.bincount(y.astype(int), minlength=7)[:7] / len(y)
lam_p = np.exp(Xh @ single["Poisson"]["par"][:5]); lam_z = np.exp(Xh @ single["Zero-inflated Poisson"]["par"][:5])
pz1 = expit(single["Zero-inflated Poisson"]["par"][5])
pred_p = [float(stats.poisson.pmf(k, lam_p).mean()) for k in range(7)]
pred_z = [float(((k == 0) * pz1 + (1 - pz1) * stats.poisson.pmf(k, lam_z)).mean()) for k in range(7)]
R["H"] = dict(
    zero_share=float((y == 0).mean()), mean=float(y.mean()), max=int(y.max()),
    aic_delta={k: float(v["aic"] - best) for k, v in single.items()},
    multilevel_aic=dict(poisson=float(-2 * fp["ll"] + 2 * fp["k"]), zip=float(-2 * fz["ll"] + 2 * fz["k"])),
    coefs=coef_table(["Hard level", "Practice (per unit of ln session)", "Age (per year)", "Group B"], fz["par"][1:5], fz["se"][1:5],
                     [TRUE["reentry_hard"] + TRUE["reentry_q"] * TRUE["q_hard"], -TRUE["reentry_q"] * learn_mean, TRUE["reentry_q"] * TRUE["q_age"], TRUE["reentry_q"] * TRUE["q_group"]]),
    clean=dict(est=float(pz_hat), lo=float(pz_hat - 1.96 * pz_se), hi=float(pz_hat + 1.96 * pz_se), true=float(TRUE["reentry_zero"])),
    counts=[dict(k=k, observed=float(obs[k]), poisson=pred_p[k], zip=pred_z[k]) for k in range(7)])

# ========================================================= I. error in two parts
ang = np.radians(done.target_angle_deg.values)
done["radial"] = done.err_x * np.cos(ang) + done.err_y * np.sin(ang)        # minus = short of the target
done["tang"] = -done.err_x * np.sin(ang) + done.err_y * np.cos(ang)         # off to one side
dm = done.groupby(["participant", "session", "difficulty"])[["radial", "tang"]].transform("mean")
rowsI = [dict(level=lv, radial_mean=float(g.radial.mean()), radial_sd=float((g.radial - dm.loc[g.index, "radial"]).std()),
              tang_mean=float(g.tang.mean()), tang_sd=float((g.tang - dm.loc[g.index, "tang"]).std()),
              short_share=float((g.radial < 0).mean())) for lv, g in done.groupby("difficulty")]
samp = done[done.difficulty == "hard"].sample(1500, random_state=1)
Ip = done.groupby("participant").agg(undershoot=("radial", "mean"))
Ip["radial_sd"] = (done.radial - dm.radial).groupby(done.participant).std(); Ip["tang_sd"] = (done.tang - dm.tang).groupby(done.participant).std()
R["I"] = dict(levels=rowsI, ratio_est=float(Ip.radial_sd.mean() / Ip.tang_sd.mean()), ratio_true=float(TRUE["radial_sd"] / TRUE["tangential_sd"]),
              cloud=[dict(r=float(a), t=float(b)) for a, b in zip(samp.radial, samp.tang)], hard_radius=0.05)

# ============================================ J. within a child, between children
done["log_err"] = np.log(done.endpoint_error.clip(lower=1e-4))
cols = ["log_rt", "log_mt", "log_err", "ldlj", "reentries"]
clab = ["Reaction time", "Movement time", "Endpoint error", "Smoothness", "Re-entries"]
dev = done[cols] - done.groupby("bid")[cols].transform("mean")
within = np.mean([dev[done.participant == i].corr().values for i in ids], axis=0)
between = done.groupby("participant")[cols].mean().corr().values
wr = pd.Series({i: np.corrcoef(dev.loc[done.participant == i, "log_mt"], dev.loc[done.participant == i, "log_err"])[0, 1] for i in ids})
pm = done.groupby("participant")[["mt_ms", "endpoint_error"]].mean()
dv = done[["mt_ms", "endpoint_error"]] - done.groupby("bid")[["mt_ms", "endpoint_error"]].transform("mean")
wslope = pd.Series({i: float((dv.mt_ms[done.participant == i] * dv.endpoint_error[done.participant == i]).sum()
                             / (dv.mt_ms[done.participant == i] ** 2).sum()) for i in ids})
wspread = pd.Series({i: float(dv.mt_ms[done.participant == i].std()) for i in ids})
R["J"] = dict(labels=clab, within=[[float(v) for v in r] for r in within], between=[[float(v) for v in r] for r in between],
              within_mean=float(wr.mean()), within_negative=int((wr < 0).sum()), between_r=float(between[1, 2]),
              r_coupling=float(np.corrcoef(wr.reindex(ids), -truth.coupling.reindex(ids))[0, 1]),
              points=[dict(id=i, mt=float(pm.mt_ms[i]), err=float(pm.endpoint_error[i]), within=float(wr[i]),
                          slope=float(wslope[i]), spread=float(wspread[i])) for i in ids])

# ================================================================ K. tremor
b5, a5 = butter(4, 5 / (HZ / 2))
NF = 256
freqs = np.fft.rfftfreq(NF, 1 / HZ)
spec = {i: np.zeros(len(freqs)) for i in ids}; cnt = {i: 0 for i in ids}
for s0, n, r_, pid_, ok in zip(starts, rn, trials.rt_ms, trials.participant, trials.completed):
    if not ok or n < 40:
        continue
    k0 = int(r_ / 1000 * HZ)
    for sig in (rx[s0:s0 + n], ry[s0:s0 + n]):
        hp = (sig - filtfilt(b5, a5, sig))[k0:]                    # take the slow reach out, keep the fast part
        hp = (hp - hp.mean()) * np.hanning(len(hp))
        spec[pid_] += np.abs(np.fft.rfft(hp, NF)) ** 2 / np.sum(np.hanning(len(hp)) ** 2)
    cnt[pid_] += 2
band = (freqs >= 6) & (freqs <= 12); ref = (freqs >= 14) & (freqs <= 25)
rowsK = []
for i in ids:
    ps = spec[i] / cnt[i]
    rowsK.append(dict(participant=i, peak_hz=float(freqs[band][np.argmax(ps[band])]),
                      band_amp=float(np.sqrt(max(ps[band].mean() - ps[ref].mean(), 1e-12)))))
K = pd.DataFrame(rowsK).set_index("participant"); K["true_amp"] = truth.tremor_amp_deg; K["true_hz"] = truth.tremor_hz
ex_ids = [K.true_amp.idxmin(), K.true_amp.idxmax()]
R["K"] = dict(r_amp=float(np.corrcoef(np.log(K.band_amp), np.log(K.true_amp))[0, 1]),
              hz_mae=float((K.peak_hz - K.true_hz).abs().mean()), resolution=float(freqs[1]),
              points=[dict(id=i, est=float(r.band_amp), true=float(r.true_amp)) for i, r in K.iterrows()],
              spectra=[dict(id=i, true_hz=float(K.true_hz[i]), f=[float(v) for v in freqs[(freqs >= 3) & (freqs <= 20)]],
                            p=[float(v) for v in (spec[i] / cnt[i])[(freqs >= 3) & (freqs <= 20)]]) for i in ex_ids])

# ================================================= L. one row of features per child
feat = people.set_index("participant").join([
    done.groupby("participant").agg(sessions=("session", "nunique"), mean_mt_ms=("mt_ms", "mean"), mean_rt_ms=("rt_ms", "mean"),
                                    mean_error=("endpoint_error", "mean"), mean_smoothness=("ldlj", "mean"), mean_reentries=("reentries", "mean")),
    trials.groupby("participant").hit.mean().rename("hit_rate"),
    A[["isd_within", "isd_between", "imssd_between", "icv_mt"]].add_prefix("mt_"),
    est_slope.rename("practice_slope_log_mt"), G.corrected.rename("carry_over_trial"), wr.rename("speed_accuracy_within_r"),
    Ip, K[["band_amp", "peak_hz"]].add_prefix("tremor_")]).round(4)
with open(f"{OUT}/sync_longitudinal_person_features.csv", "w") as f:
    f.write("# SIMULATED DATA - not real participants. One row per simulated child, computed by analyze_longitudinal.py.\n")
    feat.to_csv(f)
R["L"] = dict(columns=list(feat.columns), n=len(feat))
R["true"] = TRUE
json.dump(R, open(f"{OUT}/longitudinal_results.json", "w"))

def show(tab):
    for r in tab:
        print(f"   {r['name']:<38} est {r['est']:+.4f}  [{r['lo']:+.4f}, {r['hi']:+.4f}]" + (f"  true {r['true']:+.4f} {'ok' if r['covered'] else 'MISSED'}" if "true" in r else ""))
print("A  iSD within %.3f  between %.3f  iMSSD between %.3f  trend share %.2f  r(wobble) %.2f" % (
    R["A"]["isd_within_mean"], R["A"]["isd_between_mean"], R["A"]["imssd_between_mean"], R["A"]["trend_share"], R["A"]["r_wobble"]))
print("B ", [(b["measure"], round(b["child"], 2), round(b["session"], 2), round(b["trial"], 2)) for b in R["B"]])
print("C  growth"); show(R["C"]["fixed"]); print("   slope sd est %.4f true %.4f  r %.2f" % (R["C"]["slope_sd_est"], R["C"]["slope_sd_true"], R["C"]["r_slopes"]))
print("D ", [(o["name"], round(o["est"], 2), round(o["lo"], 2), round(o["hi"], 2)) for o in R["D"]["odds"]], "child sd %.2f" % R["D"]["child_sd"])
print("E  scale (full model)"); show(R["E"]["scale"]); print("   without child-specific wobble"); show(R["E"]["scale_no_random"]); print("   two-step"); show(R["E"]["two_step"]); print("   child scale sd", R["E"]["child_scale_sd"])
print("   LR %.1f p %.2g  person sd est %.3f true %.3f" % (R["E"]["lr"], R["E"]["lr_p"], R["E"]["person_sd_est"], R["E"]["person_sd_true"]))
print("F ", R["F"], "skew %.2f" % R["F_hist"]["skew"])
print("G  trial raw %.3f corrected %.3f true %.3f r %.2f" % (R["G"]["trial_raw_mean"], R["G"]["trial_corrected_mean"], R["G"]["trial_true_mean"], R["G"]["r_trial"]))
show([R["G"]["post_miss"]]); print("   naive %.4f  session carry-over %.3f [%.2f, %.2f] true %.2f (simple r %.3f)  state sd %.4f true %.4f" % (
    R["G"]["post_miss_naive"], R["G"]["session_phi"], R["G"]["session_lo"], R["G"]["session_hi"], R["G"]["session_true"],
    R["G"]["session_simple_r"], R["G"]["session_state_sd"], R["G"]["session_state_sd_true"]))
print("H  zeros %.3f" % R["H"]["zero_share"], R["H"]["aic_delta"], R["H"]["multilevel_aic"]); show(R["H"]["coefs"]); print("  ", R["H"]["clean"])
print("I ", R["I"]["levels"], "ratio est %.2f true %.2f" % (R["I"]["ratio_est"], R["I"]["ratio_true"]))
print("J  within %.3f (%d of %d negative)  between %.3f  r(coupling) %.2f" % (R["J"]["within_mean"], R["J"]["within_negative"], P, R["J"]["between_r"], R["J"]["r_coupling"]))
print("K  r(amp) %.2f  hz mae %.2f  resolution %.2f" % (R["K"]["r_amp"], R["K"]["hz_mae"], R["K"]["resolution"]))
