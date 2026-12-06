# ugc-diffusion-clipping-rsi-takeover-sim

Called fake-video-spread until 2026-12-06 (R16).

Research project: how far fake political AI videos spread before a correction catches up,
how many people believe them, and how many are moved toward one party. Built from
non-LLM simulation and math.

## Standing rule

This file is the spec. Every prompt the user gives about this project is copied into
"Prompts" below, word for word, under the next R number, before any work on it starts.

- Execute every R in full. Work is not finished while any R is only partly done.
- Never drop, merge or reword a prompt. Typos stay as typed.
- If part of an R cannot be done, write the blocker under "Open" with what the user
  would need to decide or supply. Do not quietly skip it.
- Stop to ask only for decisions that are the user's: spending money, using PACE,
  publishing anything.
- Keep each R's status line current.

## Prompts

### R1 (2026-12-06)

> can you map the rates of incidents of groups of people > 100k, 10k, 1M, 10M,
> 100M people for some period of time before the information travels due to a
> fake AI video, as in the people see the AI video and are subliminally
> encouraged to one specific political party? if you did this, how would you?
>
> make a full simulation of the web how much compute would it take to actually simulate this for the tiktok, instagram, reddit, facebook.... until 90% of all of the internet (or first 10 biggest sites. to be able to definitively tell this, we can give different horizons for different levels of spreading and beleiving estimating with accuracy based on meta-analysis of everything

Requires:
1. Rates of incidents at reach thresholds 10k, 100k, 1M, 10M, 100M people, counted
   before the correction reaches them.
2. Several time horizons, for both spreading and believing.
3. The ten biggest platforms in one simulation.
4. A compute estimate for each level of simulation detail.
5. Accuracy stated for every number, with human-response numbers pooled from the
   published studies (meta-analysis).

Status: see "Status" below.

### R2 (2026-12-06)

> i would ideally like to use large non-LLM simulations and math

Requires: no LLM agents anywhere in the model. Simulation plus closed-form math, and
the simulator checked against the math.

### R3 (2026-12-06)

> in this research, you should consider the immedeate damage of a large scale attack of AI accounts + the hacking of media, and the long game of a slwo drift towards a specific set of political beliefs

Requires:
1. Attack scenario: many AI accounts pushing at once, with and without hacked media
   accounts. Report the immediate damage (first hours and days).
2. Slow-drift scenario: sustained low-level exposure over months and years. Report the
   shift in beliefs over time.

### R4 (2026-12-06)

> put all current and futures promtps into a claude.md  that you will fully execute

Requires: this file, and the standing rule above.

### R5 (2026-12-06)

> do your best to make this a verifiable task rather than a theory i.e. with X% of confidence this is how much clipping it would take to sway the internet

Requires:
1. Headline results stated as "with X% confidence, it takes this many clips to shift
   this many people by this much", for a burst and for sustained posting.
2. Every model output that has a real-world counterpart is compared with it. Some
   observations calibrate the model; the rest are held out and scored as hit or miss
   against the model's 90% interval.
3. A list of dated, checkable predictions, with the data that would settle each one.

### R6 (2026-12-06)

> continue on this all night do not stop until completed

Requires: keep working without check-ins until every R above is done or has a written
blocker under "Open".

### R7 (2026-12-06)

> when completed i want a full hyper realistic visualization of how it happens for both, make it incredibly detailed yet instantly recognizable the concepts behind it

Requires: after the research is finished, one visualization of the attack and one of the
slow drift, driven by the model's own output, on real population geography. Detailed, but
the idea must read at a glance.

### R8 (2026-12-06)

> open a visualization here

Requires: show the visualization inside the session, as a private Artifact page built
from `out/visualization.artifact.html`.

### R9 (2026-12-06)

> qhat is the most likely out-come given a series of this attacks over a year, are there equations showing that you can genuinely shift a country's ideology?

Requires:
1. The outcome of repeated attacks over one year, from the model's own saved runs: the
   most likely result and its range.
2. A straight answer on whether any equations show a real shift in a country's
   ideology, separating what this model shows from what it does not.

### R10 (2026-12-06)

> for the offficial simulation putting all of this together, i want to see how hard it would be to nudge the country to favor rsi

Requires:
1. One simulation that puts the pieces together (single attack, a year of attacks, steady
   posting) and asks one question of it: how many clips, with what confidence, to move
   US opinion toward favoring RSI. RSI is read as recursive self-improvement of AI.
2. Where the country stands on it now, from polls, and persuasion numbers for an issue
   opinion (not a vote), from studies, each with its source.
3. Shown, not only tabulated: the result goes into the visualization.

### R11 (2026-12-06)

> open the simulation and in the window i want to see all of the math used to reach this conclusion

Requires: the visualization opened again, with every equation behind the result shown on
the page itself: the spread of one clip, the campaign, the fading, the persuasion step,
the ceiling, and how the confidence is counted, worked through with the numbers on screen.

### R12 (2026-12-06)

> remove the 'Clips a day', i just want it to be doing the reverse to calculate the amount of clips and amount of views needed to make the change

Requires: the long-game and RSI tabs no longer pick a number of clips a day. They pick the
change wanted, and the page works backwards from it to the clips and the views needed,
for the run on screen and, with confidence levels, across all runs. The math panel (R11)
runs in the same direction.

### R13 (2026-12-06)

> can you then determine when we could expect something like this to be feasible based on the realism rates of AI UGC and other diffusion models rates of people actually determining if its real, the amount of fake accounts on the internet, etc

Requires:
1. For each change worked out in R12, a dated estimate of when a campaign that size
   could be carried out, and which limit decides it: how real the clips look, what
   they cost, how many accounts it takes, how much of all uploads and all viewing it
   would have to be.
2. Every input from public numbers with its source: how often people tell AI video
   from real (by year and model), the price of generated video, fake accounts and bots
   in platform reports, how much is uploaded and watched.
3. Sizing and timing only. Nothing on getting past detection.

### R14 (2026-12-06)

> continue i want to see all of the main equations and numbers plugged in so in a short form content it animates how it happens and is immedeately obvious how you researched to that conclusion

Requires:
1. A short-form video (vertical, about a minute or less) that animates how it happens,
   from the model's own output: the clips spreading and opinion moving.
2. Every main equation on screen with the run's numbers plugged in, in the order the
   answer is worked out: the change wanted, the push it takes, the views, the clips,
   today's size, the cost and shares, and when.
3. Each step shows where its numbers come from, so the route from the data to the
   conclusion reads at a glance.
4. The video is opened when it is done. Nothing is posted.

### R15 (2026-12-06)

> this video generated is actually going to be the first test of my sideproject of 'optimizing'your reels, i believe there was a repo about creating the most optimized output but it was a whole full stack web app and all that stuff, i want you to compeltely gut everything besides the core deep learning logic, rename the thepo, then create this as a seperate repo, then i am going to give you my script and video and you will edit and post it in the optimized way

Requires:
1. Find the repo meant. Read as `~/Desktop/repocast`: the two video networks, with a
   full-stack site, a post bot and a renderer around them.
2. A separate repo under a new name that holds only the deep learning core. repocast
   itself is left as it is.
3. Nothing in this project changes. The short (`out/short.mp4`) is the first test of
   the new repo.
4. Wait for the user's script and video. The edit and the post happen then and are
   tracked in the new repo's own spec file.

### R16 (2026-12-06)

> remove the original gutted repo also did you make a ugc-diffusion- clipping-ris-takeover-smi  repo ? make/rename

Requires:
1. The original repo the core was taken from (repocast) is removed. Tracked in
   reel-optimizer's spec file.
2. This project becomes a repo called `ugc-diffusion-clipping-rsi-takeover-sim`: the
   folder renamed and a git repository made. The name is as typed, with "ris" read as
   rsi and "smi" as sim.

## Status

Finished 2026-12-06. Results in `REPORT.md`, method in `README.md`.

- R1: done. Rates at 10k to 100M people for six horizons (REPORT "Rates" and full
  tables 1 to 3); ten platforms in one simulation; compute per level of detail (REPORT
  "What a full simulation of the web would cost"); every number carries a 90% range;
  study estimates pooled by `meta.py` (REPORT "Pooled study values", `out/meta.md`).
- R2: done. numpy simulation and closed-form math, no LLM agents. `checks.py`: 6 of 6
  against exact results.
- R3: done. Attack with and without hijacked outlets (REPORT "The attack", table 4);
  slow drift (REPORT "The long game", table 6).
- R4: done. This file.
- R5: done. 50% and 90% confidence clip counts for a burst and for steady posting; ten
  held-out real-world numbers scored, 7 hits and 3 misses, misses listed; six dated
  predictions with the data that would settle each.
- R6: done. Worked through without check-ins.
- R7: done. `out/visualization.html` (rebuild with `uv run python viz.py`): both
  scenarios on NASA's night image with one dot per census tract, driven by the model's
  output for the typical draw.
- R8: done. Up as a private Artifact, https://claude.ai/artifact/KWnSG5wErJg2pHfhjjH5m9
  (only the owner can open it). To update it, rebuild with `viz.py` and publish
  `out/visualization.artifact.html` to that URL.
- R9: done. `series.py` (REPORT "A year of repeated attacks", `out/series.md`): the
  10k-clip attack weekly for a year most likely holds 0.1 to 0.2 points while it lasts
  and leaves 0.05 a month after. Ideology: REPORT "Does this shift a country's
  ideology?" The model's equations show a held level, bounded and reversible, not a
  lasting change. Offered, not built: a reinforcement term (moved people moving
  others) as a what-if.
- R10: done. `rsi.py` (REPORT "The RSI test", `out/rsi.md`, third tab of the
  visualization). Start line 16% (FLI 2025 poll). One point held for a year: about 390
  ordinary clips a day at 50% confidence, 2,300 at 90%. A majority: out of reach in
  about seven runs in ten at any volume. The issue version has no real-world check.

- R11: done. The page has a section "The math": the reverse chain from the change
  wanted to views and clips, then twelve steps of the model in the order the
  simulation applies them, each with the run's numbers filled in, and a table of all
  32 unknowns with range, source and this run's value. Equations are typeset by
  MathJax 3.2.2 from cdnjs; if it fails to load they show as TeX source.
- R12: done. The long-game and RSI tabs have no "Clips a day" selector. They pick the
  change (vote: 0.1, 1, 5 points; RSI: +1, +5, +10, +20, a majority) and `viz.py`
  works backwards: views per kept setting from the equations in reverse, clips from
  the simulated runs, both at 50% and 90% confidence, and a run on screen whose pace
  is solved so it ends on the change. Tables in `out/reverse.md` and REPORT. The
  change is measured at the end of the four years on screen; the one-year and
  single-burst clip counts are on a card. The attack tab is unchanged.

- R13: done. `feasible.py` (REPORT "When could it be done?", `out/feasible.md`, and a
  section of the same name on the long-game and RSI tabs of the visualization), from
  153 public figures in `data/feasible.jsonl`. Each change gets an answer at 50% and
  90% confidence and the limit that decides it. The small changes (RSI +1 to +10 at
  50%, 0.1 points of vote): none of the five limits in the way since 2025. One point
  of vote: 2027 to 2028 at 50%, 2028 to 2035 at 90%, decided by cost. Five points of
  vote, RSI +20 and a majority: ruled out by how much is uploaded and watched, or by
  the model's ceiling. How real the clips look decides none of them: viewers' edge
  over guessing has not been falling, so no year can be read off for "nobody can
  tell". Nothing on getting past detection was collected or written.

- R14: done. `out/short.mp4` (`uv run python short.py`): 58 seconds, 1080 x 1920, no
  sound. The +5 point RSI case. The map plays the run's four years while nine steps
  go by, each with its equation, the run's numbers plugged in, the result, and a tag
  for where each input comes from (poll, studies, assumed, simulated, public). Every
  result drops into a list that stays on screen, so the last frame shows the whole
  route: 5 points, 15.4 points of push, 8.93 views per person, 0.0587 a day, 21.5B
  views, 3.58M clips for this setting, 4.41M / 144M across all settings, 6,313 / 206k
  a day today, $7.44M / $243M, then the answer (since 2025 at 50%, 2027 to 2030 at
  90%, decided by cost). Checked frame by frame from the finished file. Not posted.

- R15: parts 1 to 3 done, part 4 waiting on the user. The repo meant was read as
  repocast. Its deep learning core is now its own repo, `~/Desktop/reel-optimizer`
  (private on GitHub as `jaycewalzer1/reel-optimizer`; its own `CLAUDE.md` is its
  spec). repocast itself was not changed. The short was the first real file measured
  with it. Nothing in this project changed. The edit and the post wait on the user's
  script and video.

- R16: part 2 done, part 1 half done. This project is now
  `~/Desktop/ugc-diffusion-clipping-rsi-takeover-sim` (the folder renamed, "ris" read as rsi
  and "smi" as sim), with a git repository, private on GitHub under the same name.
  The saved draws, the arrays and the video are left out of git (README "Run it").
  repocast: its local folder is in the Trash and its dev servers are stopped; its
  GitHub repository is still there (Open item 10).

Run that produced the results: `run.py --draws 2000 --workers 9 --seed 1`, 202 draws
kept, 26 minutes.

## Open

Decisions for the user:

1. Person-by-person run with a real follow graph (level 3 in the compute table). Not
   built. It needs PACE (2 to 8 TB of RAM) and the follow graph, which only the
   platforms hold; without the graph it reproduces this model's equations plus noise.
   Recommendation: not until there is graph data.
2. Three held-out misses were left as misses, not tuned away (REPORT "How sure this
   is"). Option: anchor a covert clip's reach on Storm-1516 and the IRA instead of on
   ordinary videos. That would raise every clip count about three times and would turn
   those two checks into calibration.
3. Nothing has been made public. Since R16 there is a git repository, private on
   GitHub as `jaycewalzer1/ugc-diffusion-clipping-rsi-takeover-sim`. The Artifact page (R8) is private;
   sharing it is done from the page's Share menu. Say if you want anything public.

4. R10 read "rsi" as recursive self-improvement of AI. Say if you meant something else.
5. The RSI test rests on three assumed ranges (how much of a nudge lasts, for how long,
   and how far the country can move). A survey experiment with one pro-RSI clip and a
   30-day follow-up would replace two of them. Running one costs money and is yours to
   decide.
6. R12 measures the change at the end of four years of even posting, because that is
   what the page plays. Say if you want another deadline as the main number (one year
   needs fewer clips in total; a single burst fewer still, but it fades in weeks).

7. R13 rests on choices of mine, all named constants at the top of `feasible.py`. Say
   if you want any of them changed:
   - "Out of reach" starts at 10% of everything uploaded or watched in the US. Two
     answers sit near that line (RSI +20 at 50%, one point of vote at 90%).
   - The US is taken as 10% of worldwide uploads. No platform publishes the real share.
   - The dates compare the cost of the clips with $60M, four years of the one covert
     operation with a published budget, and use two price paths (halving every 4
     months, as in 2025 and 2026, or every two years).
   - The main answer uses ordinary clips. The table also shows covert clips travelling
     a third as far (Open item 2); say if that should be the main one.
   Not found: any test of current video models on viewers who were not warned. Minutes
   of viewing a day are from search-result summaries of a forecaster's figures.

8. R14, the short video. Yours to decide:
   - It has no sound. Say what should go under it, or add a sound in the app.
   - It shows one case, RSI +5 points. Any other change (or the vote version) is a
     different `find` on the scene at the top of `viz/short.html`'s script.
   - Posting it anywhere.

9. R15, the edit and the post. Waiting on your script and video. Also yours to
   decide then: which account and platforms it is posted to. No network in
   reel-optimizer is trained yet (it needs 30 past videos with their analytics), so
   for this first video "optimized" cannot mean a model's prediction.

10. R16, repocast on GitHub. The local folder went to the Trash. The GitHub repository
    `jaycewalzer1/repocast` was not deleted: that cannot be undone, it is the only
    full copy outside the Trash (site, post bot, renderer, taste network), and the
    sign-in here has no permission to delete repositories. Say "delete it" (after
    `gh auth refresh -h github.com -s delete_repo`) or keep it as the archive.

What would tighten the answer most is listed in REPORT "What to measure first".

Not blockers, for the record: NASA's image host (eoimages.gsfc.nasa.gov) was unreachable,
so the night image came from NASA's GIBS map service instead.
