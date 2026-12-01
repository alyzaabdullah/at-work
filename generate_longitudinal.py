"""Generate a larger SIMULATED SYNC dataset for the longitudinal analysis example.

Nothing here is real participant data. Every effect below is written in on
purpose, with a known true value, so the analysis can be checked by asking:
does it recover what was put in? (This is called parameter recovery.)

What is built in, and why:
  breadth   48 simulated children aged 6 to 12, in two made-up groups
  depth     up to 16 sessions each (twice a week, some missed), two difficulty
            levels per session, 30 trials per level
  location  how good each child is on average: depends on age, group and a
            personal skill level
  growth    each child improves with practice at their own rate
  scale     how much each child wobbles from trial to trial: depends on age and
            group, plus a personal amount
  dynamics  a child who was slower than usual on one trial tends to be slower
            on the next; reactions are slower straight after a miss; sessions
            have good and bad days
  coupling  within a child, slower movements are more accurate, with a strength
            that differs between children
  error     misses fall short of the target more than they go wide of it
  counts    re-entries are mostly zero, with a few trials having several
  tremor    each child's tilt trace carries a small tremor of its own size

Usage: python generate_longitudinal.py OUT_DIR [SEED]
"""
import sys, json
import numpy as np
import pandas as pd

OUT = sys.argv[1]
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2027      # a different seed gives a different made-up dataset
rng = np.random.default_rng(SEED)

N = 48                 # simulated children
SESSIONS = 16          # planned sessions, twice a week
TRIALS = 30            # per difficulty level per session
HZ = 60                # tilt sampling rate
MAX_TILT = 30.0        # degrees = 1.0 normalized
TARGET_DIST = 0.6      # normalized
DIFFICULTY = {
    "easy": dict(target_r=0.075, beat_ms=1000, hard=0),
    "hard": dict(target_r=0.050, beat_ms=770,  hard=1),
}

# ---- true values (the analysis is checked against these) --------------------
TRUE = dict(
    # location: movement quality q, lower is better. 1.0 is a 9-year-old in group A.
    q_age=-0.045, q_group=0.10, q_skill_sd=0.11, q_hard=0.20,
    # growth: improvement per unit of ln(session)
    learn_mean=0.075, learn_sd=0.030,
    # scale: log of the trial-to-trial wobble multiplier
    scale_age=-0.09, scale_group=0.22, scale_person_sd=0.18,
    # dynamics
    phi_mean=0.28, phi_sd=0.10,          # carry-over of tempo from one trial to the next
    session_sd=0.07, session_phi=0.30,   # good and bad days
    warmup=0.05, warmup_tau=4.0,         # first few trials of a block are worse
    post_miss_log_rt=0.07,               # slower reaction after a miss (about 7%)
    # speed-accuracy coupling within a child
    speed_sd=0.12, kappa_mean=1.0, kappa_sd=0.35, coupling=1.2,
    # error: radial (short or long of the target) and tangential (to one side)
    radial_sd=0.040, tangential_sd=0.026, undershoot=0.008, undershoot_hard=0.014,
    # re-entries: a share of trials are clean entries that can only be zero
    reentry_zero=0.45, reentry_int=-0.70, reentry_q=1.10, reentry_hard=0.45, reentry_person_sd=0.35,
    # tremor
    tremor_amp=0.0035, tremor_amp_logsd=0.45, tremor_hz=9.0, tremor_hz_sd=0.7,
    # movement and reaction time (medians at q = 1)
    mt_median=620, mt_q=0.50, mt_noise=0.04, rt_median=310, rt_q=0.25, rt_sd=0.15,
)
T = TRUE

age = np.round(rng.uniform(6, 12, N), 1)
group = rng.permutation(np.repeat([0, 1], N // 2))
skill = rng.normal(0, 1, N)
q0 = 1.0 + T["q_age"] * (age - 9) + T["q_group"] * group - T["q_skill_sd"] * skill
learn = np.clip(rng.normal(T["learn_mean"], T["learn_sd"], N), 0.01, None)
log_omega = T["scale_age"] * (age - 9) + T["scale_group"] * group + rng.normal(0, T["scale_person_sd"], N)
phi = np.clip(rng.normal(T["phi_mean"], T["phi_sd"], N), 0.0, 0.6)
kappa = np.clip(rng.normal(T["kappa_mean"], T["kappa_sd"], N), 0.2, None)
trem_amp = T["tremor_amp"] * np.exp(rng.normal(0, T["tremor_amp_logsd"], N))
trem_hz = rng.normal(T["tremor_hz"], T["tremor_hz_sd"], N)
re_u = rng.normal(0, T["reentry_person_sd"], N)

def min_jerk(t, dur):
    s = np.clip(t / dur, 0, 1)
    return 10 * s**3 - 15 * s**4 + 6 * s**5

rows = []
raw_x, raw_y, raw_n = [], [], []          # full tilt stream, kept compact
subset = []                               # readable sample of the stream (session 1, easy)

for i in range(N):
    pid = f"C{i + 1:02d}"
    omega = float(np.exp(log_omega[i]))
    d_state = rng.normal(0, T["session_sd"])
    day = 1
    for s in range(1, SESSIONS + 1):
        planned = 1 + round(3.5 * (s - 1))
        day = max(day + 1, planned + int(rng.integers(-1, 2))) if s > 1 else 1
        d_state = T["session_phi"] * d_state + rng.normal(0, T["session_sd"] * np.sqrt(1 - T["session_phi"] ** 2))
        if s > 1 and rng.random() < 0.08:
            continue                                          # missed session
        q_session = q0[i] - learn[i] * np.log(s) + d_state
        for block, (difficulty, level) in enumerate(DIFFICULTY.items(), start=1):
            hard = level["hard"]
            sd_speed = T["speed_sd"] * omega
            speed = rng.normal(0, sd_speed)
            prev_miss = 0
            for tr in range(1, TRIALS + 1):
                # this trial: a bit slower or faster than usual, and a little like the last one
                speed = phi[i] * speed + rng.normal(0, sd_speed * np.sqrt(1 - phi[i] ** 2))
                q = max(q_session + T["q_hard"] * hard + T["warmup"] * np.exp(-(tr - 1) / T["warmup_tau"]), 0.3)
                ang = rng.choice(np.arange(8)) * np.pi / 4
                ur = np.array([np.cos(ang), np.sin(ang)])       # toward the target
                ut = np.array([-np.sin(ang), np.cos(ang)])      # across it
                target = TARGET_DIST * ur
                completed = rng.random() > 0.02
                rt = float(np.exp(np.log(T["rt_median"]) + T["rt_q"] * (q - 1) + T["post_miss_log_rt"] * prev_miss
                                  + rng.normal(0, T["rt_sd"] * np.sqrt(omega))))
                mt = float(np.exp(np.log(T["mt_median"]) + T["mt_q"] * (q - 1) + speed + rng.normal(0, T["mt_noise"] * omega)))
                tighten = np.exp(-T["coupling"] * kappa[i] * speed)   # slower than usual -> tighter end point
                radial = rng.normal(-(T["undershoot"] + T["undershoot_hard"] * hard) * q, T["radial_sd"] * q * tighten)
                tang = rng.normal(0, T["tangential_sd"] * q * tighten)
                end = target + radial * ur + tang * ut
                ex, ey = end

                t = np.arange(0, (rt + mt + 400) / 1000, 1 / HZ)
                tm = t - rt / 1000
                prim = mt / 1000 * 0.8
                frac = min_jerk(tm, prim)
                over = 1 + rng.normal(0.0, 0.10 * q)
                x, y = frac * ex * over, frac * ey * over
                n_corr = rng.binomial(2, min(0.25 + 0.35 * q, 0.95) / 2)
                for c in range(n_corr):
                    cf = min_jerk(tm - (prim + c * 0.12), 0.18)
                    x += cf * (ex - ex * over) / n_corr
                    y += cf * (ey - ey * over) / n_corr
                if n_corr == 0:
                    cf = min_jerk(tm - prim, 0.2)
                    x += cf * (ex - ex * over)
                    y += cf * (ey - ey * over)
                x += trem_amp[i] * np.sin(2 * np.pi * trem_hz[i] * t + rng.uniform(0, 6)) + rng.normal(0, 0.0015, len(t))
                y += trem_amp[i] * np.cos(2 * np.pi * trem_hz[i] * t + rng.uniform(0, 6)) + rng.normal(0, 0.0015, len(t))
                still = tm < 0
                x[still] = rng.normal(0, 0.0015, still.sum())
                y[still] = rng.normal(0, 0.0015, still.sum())

                dx, dy = x[-1] - target[0], y[-1] - target[1]
                end_err = float(np.hypot(dx, dy))
                hit = bool(completed and end_err <= level["target_r"])
                if rng.random() < T["reentry_zero"]:
                    reentries = 0
                else:
                    reentries = int(rng.poisson(np.exp(T["reentry_int"] + T["reentry_q"] * (q - 1)
                                                       + T["reentry_hard"] * hard + re_u[i])))
                beat_off = float(rng.normal(0, 90 + 130 * q))
                rows.append(dict(
                    participant=pid, session=s, day=day, difficulty=difficulty, block=block,
                    target_radius=level["target_r"], beat_ms=level["beat_ms"], trial=tr,
                    target_angle_deg=int(round(np.degrees(ang))), completed=completed, hit=hit,
                    endpoint_error=round(end_err, 4) if completed else np.nan,
                    err_x=round(float(dx), 4) if completed else np.nan,
                    err_y=round(float(dy), 4) if completed else np.nan,
                    rt_ms=round(rt, 1) if completed else np.nan,
                    mt_ms=round(mt, 1) if completed else np.nan,
                    beat_offset_ms=round(beat_off, 1) if completed else np.nan,
                    reentries=reentries if completed else np.nan,
                ))
                xd = np.round(x * MAX_TILT * 100).astype(np.int16) if completed else np.zeros(0, np.int16)
                yd = np.round(y * MAX_TILT * 100).astype(np.int16) if completed else np.zeros(0, np.int16)
                raw_x.append(xd); raw_y.append(yd); raw_n.append(len(xd))
                if completed and s == 1 and difficulty == "easy":
                    for ti, xi, yi in zip(t, xd, yd):
                        subset.append((pid, s, difficulty, tr, round(ti * 1000, 1), xi / 100, yi / 100))
                prev_miss = 0 if hit else 1

trials = pd.DataFrame(rows)
people = pd.DataFrame(dict(participant=[f"C{i + 1:02d}" for i in range(N)], age=age,
                           group=np.where(group == 1, "B", "A")))
truth = people.assign(q0=q0.round(4), learn_rate=learn.round(4), log_wobble=log_omega.round(4),
                      carry_over=phi.round(4), coupling=kappa.round(4),
                      tremor_amp_deg=(trem_amp * MAX_TILT).round(4), tremor_hz=trem_hz.round(3))
note = "# SIMULATED DATA - not real participants. Generated for testing and demonstration only.\n"
def save(df, name):
    with open(f"{OUT}/{name}", "w") as f:
        f.write(note); df.to_csv(f, index=False)
save(trials, "sync_longitudinal_trials.csv")
save(people, "sync_longitudinal_people.csv")
save(truth, "sync_longitudinal_truth.csv")
save(pd.DataFrame(subset, columns=["participant", "session", "difficulty", "trial", "t_ms", "tilt_x_deg", "tilt_y_deg"]),
     "sync_longitudinal_raw_tilt_sample.csv")
json.dump(TRUE, open(f"{OUT}/sync_longitudinal_true_values.json", "w"), indent=1)
# The full tilt stream for every trial, in hundredths of a degree, one trial after another.
# It is too large to keep as text, so it is rebuilt by running this script.
np.savez_compressed(f"{OUT}/sync_longitudinal_raw_tilt_full.npz", x=np.concatenate(raw_x), y=np.concatenate(raw_y),
                    n=np.array(raw_n, np.int32))
print(len(trials), "trials;", int(np.sum(raw_n)), "tilt samples;", trials.groupby("participant").session.nunique().describe()[["min", "mean", "max"]].round(1).to_dict())
