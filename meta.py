"""Pool the collected study estimates into the human-response priors.

Reads data/human_response.jsonl (one study estimate per line, each with the page it was
read on), pools the comparable ones, and writes data/pooled.json for priors.py plus a
readable table in out/meta.md.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROWS = [json.loads(line) for line in (HERE / "data" / "human_response.jsonl").read_text().splitlines() if line.strip()]

# (study name starts with, estimate) for the rows that measure the same thing.
BELIEVE = [("Barari", 0.42, "video arm"), ("Vaccari", 0.16, ""), ("Hameleers", 0.385, ""), ("Hameleers", 0.696, "")]
PERSUADE = [("Coppock, Hill", 0.7, ""), ("Hewitt", 2.3, ""), ("Hewitt", 1.2, ""), ("Hewitt", 0.8, "")]
ELECTION_DAY = [("Kalla", 0.58, ""), ("Kalla", -0.02, ""), ("Kalla", -2.0, "")]
HALF_LIFE = [("Hill", 4, ""), ("Hill", 1.5, ""), ("Hill", 11, ""), ("Hill", 2, "")]
REMAINING = [("Hill", 0.2, 3), ("Hill", 0.075, 42), ("Lin", 0.34, 41), ("Lin", 0.25, 41), ("Hackenburg", 0.36, 30), ("Hackenburg", 0.42, 30), ("Coppock, Ekins", 0.5, 10)]
DAMP = [("Slaughter", 46.1, ""), ("Chuai et al.", 62.0, ""), ("Renault", 49.1, ""), ("Wojcik", 29.5, ""), ("Martel", 24.6, "")]
LABEL_BELIEF = [("Martel", 27.6, ""), ("Wojcik", 22, ""), ("Wojcik", 41, "")]
DELAY_MEDIAN = [("Renault", 14.3, ""), ("Institute", 15, ""), ("Razuvayevskaya", 15.3, ""), ("Chuai et al.", 18.1, ""), ("Slaughter", 23, "")]


def find(study, estimate, first=False):
    hits = [r for r in ROWS if r["study"].startswith(study) and r["estimate"] == estimate]
    assert hits and (first or len(hits) == 1), (study, estimate, len(hits))
    return hits[0]


def se_of(r, fallback_n):
    """Standard error from the row: reported, from its interval, or binomial from n."""
    if r["se"] is not None:
        return r["se"]
    if r["ci_low"] is not None:
        return (r["ci_high"] - r["ci_low"]) / 3.92
    p = r["estimate"]
    return np.sqrt(p * (1 - p) / (r["n"] or fallback_n))


def random_effects(est, se):
    """DerSimonian-Laird. Returns mean, its standard error, between-study sd, I-squared."""
    est, w = np.asarray(est, float), 1 / np.asarray(se, float) ** 2
    q = (w * (est - (w @ est) / w.sum()) ** 2).sum()
    df = len(est) - 1
    tau2 = max(0.0, (q - df) / (w.sum() - (w**2).sum() / w.sum()))
    ws = 1 / (1 / w + tau2)
    return (ws @ est) / ws.sum(), np.sqrt(1 / ws.sum()), np.sqrt(tau2), max(0.0, (q - df) / q) if q > 0 else 0.0


out = ["# Pooled study values\n", "Every row was read on the page linked in data/human_response.jsonl.\n"]


def listing(title, rows, note=""):
    out.append(f"\n## {title}\n")
    if note:
        out.append(note + "\n")
    out.append("| Study | Estimate | Unit | What was measured |\n|---|---|---|---|")
    for r in rows:
        out.append(f"| {r['study'][:70]} ({r['year']}) | {r['estimate']} | {r['unit'][:50]} | {r['context'][:160]} |")


pooled = {}

rows = [find(s, e, first=bool(tag)) for s, e, tag in BELIEVE]
n_min = min(r["n"] for r in rows if r["n"])
mean, se, tau, i2 = random_effects([r["estimate"] for r in rows], [se_of(r, n_min) for r in rows])
pooled["believe"] = [round(mean, 3), round(float(np.hypot(tau, se)), 3)]
listing("Share of viewers who take an unlabelled political deepfake as real", rows,
        f"Random-effects mean {mean:.2f}, standard error {se:.2f}, between-study sd {tau:.2f}, I² {i2:.0%}. "
        f"The prior uses mean {mean:.2f} and sd {np.hypot(tau, se):.2f} (what a new video in a new setting would do). "
        "The studies disagree mostly because the videos differ in how plausible they are.")

rows = [find(s, e) for s, e, _ in PERSUADE]
ses = [2 / np.sqrt(r["n"]) if r["study"].startswith("Coppock, Hill") else se_of(r, None) for r in rows]
mean, se, tau, i2 = random_effects([r["estimate"] for r in rows], ses)
spread = float(np.hypot(tau, se))
logsd = float(np.sqrt(np.log(1 + (spread / mean) ** 2)))
pooled["shift_pp"] = [round(mean / np.sqrt(1 + (spread / mean) ** 2), 3), round(logsd, 3)]
listing("Shift in vote choice from one political ad, measured right away (percentage points)", rows,
        f"Random-effects mean {mean:.2f} pp, standard error {se:.2f}, between-study sd {tau:.2f}, I² {i2:.0%}. "
        f"The prior is lognormal with median {pooled['shift_pp'][0]} pp and log-sd {pooled['shift_pp'][1]}. "
        "Coppock's standard error is its 2-point spread across 59 experiments divided by root 59. "
        "These are forced, full viewings; a counted view in a feed is weaker, which priors.py handles with a separate attention factor.")
listing("Same, measured at or near election day in the field (not pooled into the prior)", [find(s, e) for s, e, _ in ELECTION_DAY],
        "These sit near zero. They are why the model lets the shift fade and keeps only a small lasting share.")

rows = [find(s, e) for s, e, _ in HALF_LIFE]
logs = np.log([r["estimate"] for r in rows])
pooled["half_life_days"] = [round(float(np.exp(logs.mean())), 2), round(float(logs.std(ddof=1)), 2)]
listing("Half-life of a TV ad's effect (days)", rows,
        f"Geometric mean {pooled['half_life_days'][0]} days, log-sd {pooled['half_life_days'][1]}. "
        "Four fits to two elections from one paper, so the spread understates the real uncertainty.")
rows = [find(s, e) for s, e, _ in REMAINING]
listing("Share of an effect still there after X days", rows,
        "Implied half-life if the fading were a plain exponential: "
        + "; ".join(f"{r['study'].split(',')[0]} {x * np.log(2) / np.log(1 / r['estimate']):.0f} d" for r, (_, _, x) in zip(rows, REMAINING))
        + ". The TV-ad figure of 5 to 10 percent surviving six weeks is the basis for the lasting share (0.5% to 10%) in priors.py. "
        "AI conversations and op-eds last much longer than ads; they are a different treatment and are not pooled.")

rows = [find(s, e) for s, e, _ in DAMP]
vals = np.array([r["estimate"] for r in rows]) / 100
pooled["damp"] = [round(float(vals.mean()), 3), round(float(vals.std(ddof=1)), 3)]
listing("Cut in resharing once a correction is attached (percent)", rows,
        f"Mean {vals.mean():.0%}, sd {vals.std(ddof=1):.0%} across the five (no standard errors reported, so unweighted).")
listing("Cut in belief from a label or note (percent; listed, not used)", [find(s, e) for s, e, _ in LABEL_BELIEF],
        "The model treats a corrected viewer as fully protected, which is generous to corrections.")
rows = [find(s, e) for s, e, _ in DELAY_MEDIAN]
listing("Median hours from a post to its correction being shown", rows,
        f"Range {min(r['estimate'] for r in rows)} to {max(r['estimate'] for r in rows)} hours; priors.py draws the median from that range.")

(HERE / "data" / "pooled.json").write_text(json.dumps(pooled, indent=1))
(HERE / "out").mkdir(exist_ok=True)
(HERE / "out" / "meta.md").write_text("\n".join(out) + "\n")
print(json.dumps(pooled, indent=1))
