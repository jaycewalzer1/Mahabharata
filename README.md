# ugc-diffusion-clipping-rsi-takeover-sim

How far does a fake political AI video travel before a correction catches up, how many
people believe it, how many are moved toward one party, and how many clips would it take
to move a country? Answered with a simulation and math, no LLM agents, and scored
against real-world numbers it was not fitted to.

The prompts this project answers are in `CLAUDE.md`. The results are in `REPORT.md`.
The picture of both scenarios is `out/visualization.html`.

## Run it

```
uv sync
uv run python checks.py                      # simulator against exact math, about a minute
uv run python meta.py                        # pool the study estimates -> data/pooled.json
uv run python run.py --draws 2000 --workers 9   # the simulation, about 30 min on an M4 Max
uv run python analyze.py -q                  # tables -> out/tables.md
uv run python series.py                      # a year of repeated attacks -> out/series.md, 2 min
uv run python rsi.py                         # the RSI test -> out/rsi.md, 3 min (viz.py needs it)
uv run python -I geo.py                      # census tracts for the map (after downloading, see viz.py)
uv run python viz.py                         # the visualization -> out/visualization.html, out/reverse.md
uv run python feasible.py                    # when it could be done -> out/feasible.md (reads out/reverse.json)
uv run python short.py                       # the short video -> out/short.mp4, 3 min (reads out/page.json from viz.py)
```

`run.py` is plain numpy on CPU. No GPU and no machine-learning model is used anywhere.

Not in git, because they are big and can be made again: the saved draws and arrays
(`out/draws/`, `out/*.npz`, 836 MB together; `run.py`, `analyze.py`, `series.py` and
`rsi.py` make them) and the video (`out/short.mp4`; `short.py` makes it from
`out/page.json`, which is in git). The tables, the page and `out/draws.json` are in git.

## Files

| File | What it does |
|---|---|
| `engine.py` | The spread simulator |
| `priors.py` | Every assumed number, each marked PUBLIC, STUDY or ASSUMED |
| `checks.py` | Six comparisons of the simulator with results that can be worked out on paper |
| `meta.py` | Random-effects pooling of the collected study estimates |
| `run.py` | Draws the unknowns, keeps the draws that match public view counts, saves outcome pools |
| `analyze.py` | Campaign math on the saved pools, the tables, the scorecard, the predictions |
| `series.py` | A year of repeated attacks, from the same saved pools |
| `rsi.py`, `data/issue.jsonl` | The RSI test: the same pools with persuasion numbers for an issue opinion, and the polls and studies behind them |
| `geo.py`, `viz.py`, `viz/page.html` | The visualization. Its long-game and RSI tabs run backwards: pick the change, get the clips and views it takes (`out/reverse.md`). The page shows every equation with the run's numbers filled in |
| `feasible.py`, `data/feasible.jsonl` | When a campaign of the size `viz.py` works out could be carried out, and which limit decides it: viewers telling AI from real, labels, price, accounts, share of all uploads and viewing. `viz.py` imports it for the page's "When could this be done?" section |
| `short.py`, `viz/short.html`, `viz/capture.mjs` | The short video: the +5 point RSI case worked backwards, one equation at a time with the run's numbers plugged in, over the same map. `short.html` draws any moment of it from a time in seconds; `capture.mjs` films it frame by frame in headless Chrome and pipes the frames to ffmpeg. 1080 x 1920, 30 fps, 58 seconds, no sound. Needs Chrome, node and ffmpeg |
| `data/*.jsonl` | 557 collected estimates, each with its link, a quote and whether the page was read |

## The model

### One video

A video is a row of counts, not a list of people: for each of ten platforms, how many
people have seen it and how many onward showings are still pending. One row can stand
for an audience of any size, which is why 5.2 billion users fit on a laptop.

Each time step of length dt:

1. Pending showings are released. A showing queued in delay class j (2, 12, 72 or 336
   hours, all multiplied by `tempo`) is released with probability 1 − exp(−dt/τ_j).
   A share `leak` of released showings lands on another platform, in proportion to
   platform size.
2. Showings land at random in the video's pool on that platform (`cap`, the people who
   could ever be shown it). Only people who have not seen it count:
   new ~ Poisson(room × (1 − exp(−showings/cap))).
3. Each new viewer causes Gamma(k, R/k) onward showings. Small k means a few viewers do
   most of the spreading. The sum over a cohort is Gamma(new × k, R/k), so no viewer is
   ever simulated one at a time.
4. Correction. It starts at the later of two times: when total reach passes the
   video's notice level θ, and `lag` hours after posting. From then, a share
   c(t) = cmax × (1 − exp(−(t − onset)/τ_spread)) of new viewers see the correction
   with the video. They count as corrected, and share onward `damp` less.

Outputs at 1 h, 6 h, 24 h, 3 d, 7 d and 30 d: distinct people reached, distinct people
reached without a correction, and the second number with each exposure fading at the
persuasion half-life.

Time steps are 15 minutes to hour 12, 1 hour to day 7, 4 hours to day 30.

### Many videos

R, the first-wave audience and the pool size are lognormal across videos. Half the
videos in each batch are drawn from a distribution shifted toward large cascades and
weighted back down (importance sampling), which is what makes one-in-ten-million events
countable from 40,000 simulated videos. Videos that cannot reach 10,000 people are not
simulated; their reach is added in closed form, and `checks.py` confirms none of them
would have crossed.

### People

- Believing: `believe` × `attention` × people reached without a correction.
- Being moved. Each uncorrected exposure is worth `shift_pp` × `attention` points of
  vote choice to the person who gets it. A share 1 − `persist` of that fades with a
  half-life of days; the rest fades with a half-life of `slow_days`.
- Exposure is uneven. Exposures per person follow a gamma distribution with shape
  `conc`, and no person moves more than `sat_pp` points. With L the population-average
  linear shift, the net shift is `sat_pp` × (1 − (1 + L/(conc × sat_pp))^−conc). The same
  form gives distinct people reached by a campaign: P × (1 − (1 + x/conc)^−conc) for x
  exposures per person.

### Campaigns

A burst of V clips is a Poisson number of copies of each simulated outcome, summed.
Steady posting of r clips a day is the same thing integrated over the age of each clip.
Both are computed from the saved outcome pools, so any V or r costs milliseconds.

Three populations: the internet (5.2B users, ordinary clips), the US (250M, ordinary
clips), and the US with clips pushed by AI accounts, which add real people to each
clip's first wave and lift R.

The hijacked outlet is a separate arm: one post with a first wave of 1% to 10% of an
outlet's 1M to 20M followers, believed by 50% to 80%, denied within 9 to 60 minutes.

### When it could be done

`feasible.py` is arithmetic on the clips and views from `viz.py`, with every input a
row in `data/feasible.jsonl`:

- Today's size. A viewer who spots a clip, and every view of a clip the platform
  labels, counts as zero. So clips and views are divided by (1 − spotted) × (1 −
  labelled). Spotted is the middle of the viewer tests on 2025 and 2026 models, net of
  guessing; labelled is the middle platform in a 2026 audit. Together 2.1 times.
- Cost: clips × 8 seconds × the listed price of a second of video with sound, set
  against four years of the one covert operation with a published budget.
- Accounts: one post a day each (the average for AI-only accounts in one count), down
  to eleven a day (their busiest).
- Share of everything uploaded: against 10% of TikTok's and YouTube's worldwide
  uploads. Share of everything watched: against the short videos a US adult watches a
  day on TikTok and Instagram.
- The answer for each change. No amount, if the model's ceiling stops it. Not
  possible, if it is more than everything uploaded or watched. Out of reach, if more
  than a tenth. Otherwise "since" the first year the clips cost no more than the
  budget, or the years that would take at two speeds of falling prices.

Assumed, not measured: the 10% line, the US share of uploads, the two price paths.

## What "X% confidence" means here

Thirty-odd quantities are not known. Each run of the model starts by drawing all of
them from the ranges in `priors.py`. A draw is kept only if 40,000 simulated videos
then reproduce four public facts about ordinary videos (how many pass 10,000 and 1M
views; how much of a big video's reach arrives in 24 hours and in 7 days). About one
draw in ten survives.

"With 90% confidence it takes V clips" means: in 90% of (kept draw, random replicate)
pairs, V clips reach the target. It covers luck and the stated ranges. It does not
cover the model being wrong in form. That is what the scorecard is for.

## How it is checked

1. Against math (`checks.py`). Mean cascade size, the size tail at the tipping point,
   the chance of take-off, the final share of the pool, the growth rate with delays,
   and the skipped-video screen. All six agree with the exact values.
2. Against the world (section 8 of the report). Every output with a real counterpart
   is compared with it. Four rows were used to choose draws ("fitted"). The others were
   not looked at until the full model ran ("held out"), and count as a hit only if the
   observed value is inside the model's 5% to 95% range.
3. Against the future (section 9). Dated predictions, each with the data that would
   settle it.

### What the checks changed

Two held-out rows missed on the first run, and in each case the miss was a mistake in
the model, not in the world. Both were fixed, and both rows are marked "used for a fix"
and no longer counted as independent.

- IRA reach on Facebook: 22M modelled against 126M observed. A video's pool was being
  shrunk by the US share of the internet twice. Fixed: a market caps the pool, it does
  not rescale it.
- One-sided TV (Martin & Yurukoglu): 1.6 points modelled against 0.3 observed. The
  lasting share of each nudge never faded, so four years of viewing piled up without
  limit. Fixed: the lasting share has its own half-life, 30 to 1,500 days.

An earlier test run also spread far too slowly (5% of a large video's reach in the
first day). That is what the `tempo` multiplier and the two timing anchors fix.

The correction check was also wrong at first, in the check and not in the model: it
compared corrected and uncorrected runs on videos picked by how they turned out, which
biases it toward zero. It now picks videos on what was fixed before either run, and the
same sum over videos that can never be corrected comes out at zero, as it should.

Misses that remain are reported as misses.

## What is assumed, and what is left out

- No geography and no social graph. People mix at random inside a video's pool. A run
  with a real graph would need the graph, which only the platforms have.
- Platform overlap is independent: a person on two platforms is no more likely to be
  reached on both.
- A viewer who sees the correction is treated as unaffected. Studies find a label cuts
  belief by a quarter to a half, so this is generous to corrections.
- Views are compared with people. The public view counts are views.
- The anchors come from ordinary videos on YouTube and TikTok, not from fake political
  ones. Nobody publishes a random sample of those. Prediction 1 says what would.
- Lifetime view counts are compared with 30-day reach.
- The persuasion numbers come from experiments where people were made to watch a whole
  ad. `attention` (5% to 100%) stands for what a view in a feed is worth next to that.
  It is the single most influential unknown and has almost no direct evidence.
- `persist`, `slow_days`, `sat_pp` and `conc` decide the long game and rest on a few
  studies of TV and newspapers. The drift numbers are the least certain in the report.
- The AP and SEC hijacks moved markets, not votes. The hijacked-outlet arm borrows
  their timing, not their effect.
- One party gains, the other loses, and nothing pushes back. A real campaign faces a
  rival campaign.
