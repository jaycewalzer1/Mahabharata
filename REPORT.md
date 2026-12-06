# Fake political AI videos: how far they spread, and what it takes to move people

Run of 2026-12-06: 2,000 settings of the unknowns, 202 kept after matching public view
counts, 80 million simulated videos, 26 minutes on nine cores of an M4 Max. Plain numpy;
no GPU and no machine-learning model was used. Method in `README.md`, the picture of
both scenarios in `out/visualization.html`.

Every range below is the middle 90% of the model's runs. "Shift" is a net move in vote
intention toward one party, in percentage points, of the kind survey experiments measure
right after exposure.

## How much clipping it takes

One burst, all posted at once, to move a population by 1 point at the peak:

| Population | Even odds (50%) | Nine runs in ten (90%) |
|---|---|---|
| United States, 250M users, ordinary clips | 1.0M clips | 12M clips |
| United States, clips pushed by AI accounts | 520k clips | 6.3M clips |
| The internet, 5.2B users | 23M clips | 250M clips |

For the point to still be there 30 days later it takes about 18 times more: 19M clips
in the US at even odds, 230M for nine in ten.

Steady posting, every day, to hold a 1-point shift after a year:

| Population | Even odds (50%) | Nine runs in ten (90%) |
|---|---|---|
| United States, ordinary clips | 55k clips a day | 700k a day |
| United States, clips pushed by AI accounts | 27k a day | 340k a day |
| The internet | 1.2M a day | 14M a day |

Three things to hold next to those numbers:

- A tenth of a point is cheap: 47k clips at once in the US at even odds, or 2,300 a day.
- Five points is out of reach in the US in 40% of runs at any volume, because the same
  people see most of the clips and a person can only be moved so far.
- For scale, the Russian IRA posted about 515 items a day for two years. The model
  puts that at 0.03 points (0.005 to 0.23), which agrees with the study that found no
  measurable effect.

## How sure this is

- The simulator matches six results that can be worked out exactly on paper.
- Of ten real-world numbers the model was not fitted to, it gets **seven** inside its
  90% range and misses three. Two of the seven are weak tests (the observed range is
  wide).
- The three misses:
  - Views per post of a real covert campaign. Storm-1516's 175,000 posts drew 274M
    views; the model says 730M (400M to 1.3B).
  - Reach of the IRA on Instagram: 20M people observed, 70M modelled (26M to 162M).
  - What a correction does. Among corrected posts the model loses 17% of reach; X's
    Community Notes data shows 5.5% fewer views.
- The first two misses say the model gives a covert post about three times the reach
  real ones got, which would make the clip counts above too low by that factor. The
  IRA's reach on Facebook (126M observed, 61M modelled, inside the range) points the
  other way. So reach per clip is good to about a factor of three, no better.
- The third matters little. Corrections remove 4% of all reach in the model; at the
  strength X measured it would be 1 to 2%, so every reach number would rise about 3%.
  The gap is in late corrections: one that arrives after two days still cuts 8% of
  reach in the model and almost nothing on X, where a post is finished by then.
- The long-game numbers are the weakest. The one long-run real-world anchor (2.5 extra
  minutes a week of one-sided TV moved votes 0.3 points) sits at the bottom edge of the
  model's range for it (1.0, 0.29 to 4.0). If that anchor is right, the steady-posting
  clip counts are too low by about three times.

## Rates: how often a fake video reaches N people uncorrected

Per million fake political videos posted, across the ten platforms:

| Reached with no correction | within 6 h | within 24 h | within 7 d | within 30 d |
|---|---|---|---|---|
| 10,000 people | 10,100 | 16,000 | 19,900 | 20,400 (10,800 to 40,200) |
| 100,000 | 1,180 | 3,180 | 5,420 | 5,660 (1,450 to 11,700) |
| 1 million | 69 | 298 | 561 | 575 (219 to 1,280) |
| 10 million | 0.9 | 5 | 10 | 10 (0.6 to 75) |
| 100 million | 0.002 | 0.01 | 0.02 | 0.02 (0 to 1.4) |

- One video in 1,700 passes a million people; one in 100,000 passes ten million.
- Incidents a year are these rates times the number posted, which nobody publishes.
  Trackers log 80 to 130 notable political deepfakes a year.
- Ordinary spread almost never reaches 100 million. The cases on record at that size
  were shared by an account with a nine-figure following.

## Timing, corrections, believing

- A video that passes a million people has 16% of its reach by hour 6, 58% by hour 24
  and 97% by day 7.
- 99% of all reach (96% to 100%) happens with no correction attached, mostly because
  most videos never get one.
- Corrections that arrive four times sooner cut million-person uncorrected incidents by
  3%.
- Of a million people who see a fake uncorrected: 88,000 believe it (14,000 to 454,000),
  the net move toward the party peaks at 1,300 people (320 to 6,700), and about 100 are
  still moved at day 30.

## The attack

10,000 clips pushed by AI accounts plus three hijacked news accounts, aimed at the US:

| | 1 hour | 6 hours | 24 hours | 7 days |
|---|---|---|---|---|
| People who saw it uncorrected | 7.9M | 18M | 27.5M (13M to 68M) | 33.5M |

- 2.8M believe it (430k to 23M).
- Vote intention moves 0.05 points at the peak (0.01 to 0.28), about 120,000 people.
  At day 30, 0.003 points are left.
- One hijacked outlet post reaches 170,000 people in the first hour (14,000 to 1.8M)
  and is denied within the hour. It adds little to the vote shift. Its real damage is
  of another kind, which this model does not cover: the 2013 AP hijack moved $136B of
  market value in three minutes.
- A million clips at once reach 117M people in a day and move 1.4 points at the peak
  (0.5 to 5.1), with 0.24 left at day 30.

## The long game

Standing shift in the US from steady posting of ordinary clips, in points:

| Clips a day | 30 days | 1 year | 4 years |
|---|---|---|---|
| 1,000 | 0.02 | 0.04 | 0.05 (0.01 to 0.46) |
| 10,000 | 0.22 | 0.34 | 0.38 (0.09 to 2.1) |
| 100,000 | 1.05 | 1.37 | 1.57 (0.48 to 5.5) |
| 1 million | 2.7 | 3.1 | 3.3 (0.96 to 9.8) |

- Roughly half to four fifths of the four-year shift is already there after one
  month, because each nudge fades in days and only a few percent of it lingers.
- It behaves like a level that has to be paid for every day, not like a debt that
  compounds.
- Volume runs into a ceiling: going from 100,000 to a million clips a day only doubles
  the shift.

The same question asked backwards (`out/reverse.md`): pick the shift, and work out the
clips and the views it takes. Ordinary clips posted evenly over four years, the shift
measured at the end:

| Shift wanted | Clips, 50% sure | Clips, 90% sure | Views, 50% sure | Views, 90% sure |
|---|---|---|---|---|
| 0.1 points | 2.6M | 12.8M | 12B | 45B |
| 1 point | 63M | 808M | 254B | 3.1 trillion |
| 5 points | 38.7B | no amount | 170 trillion | no amount |

For scale: 254B views over four years is 0.7 views per US user per day. 170 trillion is
465 a day, more than anyone watches. How the columns are worked out is under "The RSI
test".

## A year of repeated attacks

The attack above (clips pushed by AI accounts plus three hijacked outlets), repeated
for a year against the US. From `series.py`: 202 kept draws, 24 random years each. Full
table in `out/series.md`. Shifts in points of vote intention.

| Each attack | How often | Highest point of the year | Just before the next attack, at year end | 30 days after the last one |
|---|---|---|---|---|
| 10k clips | monthly | 0.10 (0.02 to 0.56) | 0.013 (0.001 to 0.18) | 0.013 (0.001 to 0.18) |
| 10k clips | weekly | 0.19 (0.05 to 0.93) | 0.09 (0.01 to 0.70) | 0.05 (0.005 to 0.57) |
| 100k clips | monthly | 0.46 (0.13 to 2.1) | 0.11 (0.01 to 0.94) | 0.11 (0.01 to 0.94) |
| 100k clips | weekly | 0.77 (0.22 to 3.4) | 0.54 (0.11 to 3.2) | 0.36 (0.05 to 2.0) |
| 1M clips | monthly | 1.7 (0.54 to 5.8) | 0.68 (0.11 to 3.7) | 0.68 (0.11 to 3.7) |
| 1M clips | weekly | 2.3 (0.69 to 7.3) | 1.8 (0.52 to 6.1) | 1.4 (0.31 to 5.3) |

- The most likely outcome of the 10k-clip attack every week for a year: 115M of 250M
  users see at least one fake with no correction (37M to 231M). Vote intention sits 0.1
  to 0.2 points up while the attacks continue, about 470,000 people at the highest
  moment. A month after they stop, 0.05 points are left.
- Repeating adds less than it looks. The 52nd weekly attack peaks 2.6 times higher
  than the first at 10k clips, and 1.4 times higher at 1M clips.
- It agrees with the steady-posting table: 100k clips a week is 14k a day, and lands at
  0.5 to 0.8 points.
- The same warnings apply as for the long game. Against the two real covert campaigns
  and the one-sided TV study the model runs up to three times high, so the true
  figures are more likely below these than above.

## Does this shift a country's ideology?

No. The equations show a level of vote intention that is held while the pressure
lasts. They do not show a change that stays.

For attacks every g days, each putting x uncorrected exposures in front of the average
person, each exposure worth e = `shift_pp` × `attention` points to whoever gets it, the
shift just after the n-th attack is

    L_n = e · x · [ (1 − ρ)(1 − qⁿ)/(1 − q) + ρ(1 − sⁿ)/(1 − s) ]      q = 2^(−g/h),  s = 2^(−g/H)
    S_n = m · (1 − (1 + L_n/(c·m))^(−c))

| Symbol | Meaning | Value |
|---|---|---|
| h | half-life of a nudge | 3.4 days (pooled from studies) |
| ρ | share of a nudge that lingers | 0.5% to 10% (assumed) |
| H | half-life of the part that lingers | 30 to 1,500 days (assumed) |
| m | the most one person moves | 5 to 15 points (assumed) |
| c | how evenly exposure is spread across people | 0.02 to 1 (assumed) |

(This treats each attack as landing at once. `series.py` uses the full timing.)

What follows from them:

1. It is bounded. As n grows, L settles at e·x·[(1 − ρ)/(1 − q) + ρ/(1 − s)]. More
   attacks do not compound.
2. It reverses. When the attacks stop every term decays toward zero. Zero is the only
   resting point.
3. It flattens. S grows more slowly than L, because the same people take most of the
   exposure and a person can only move so far.

A real change in ideology would need a term these equations do not have: a moved person
who stays moved, or who moves someone else.

Equations with that term exist, in opinion-dynamics theory:

- Friedkin and Johnsen: x(t+1) = ΛW·x(t) + (I − Λ)·x(0). Each person averages the people
  around them with their own starting view. A permanent one-sided source moves the
  resting point in proportion to the weight people give it, and the move goes away
  with the source unless the starting views themselves change.
- Committed minorities. If a fixed share of people never change their mind and
  everyone else adopts what they hear, the majority flips once that share passes a
  threshold: about 10% in the model of Xie et al. (2011), about 25% in the experiment of
  Centola et al. (2018).

Neither is evidence that fake videos can do this to a country:

- They assume people adopt what they hear and that no committed group pushes back.
- The experiment was groups of 20 picking a name for a small payment. Political
  identity is the opposite kind of belief.
- The thresholds are not constants. The 10% figure is disputed by later modelling
  work, and the authors of the 25% experiment say theirs moves with circumstances.
- A video is not a committed neighbour. In this project's persuasion data one viewing
  is worth about a point to the viewer and fades in days.

What the real record shows:

- Four years of Fox News on a town's cable system: 0.4 to 0.7 points of vote share
  (DellaVigna & Kaplan). 2.5 extra minutes a week: 0.3 points (Martin & Yurukoglu).
- That is vote share, built over years by an outlet people chose to watch for hours.
- This model, tested against the second figure, comes out about three times too high.

So: a shift in vote share of tenths of a point, up to a point or two at very large
volume, held for as long as the campaign runs, is what the equations and the record
both support. A lasting shift in ideology is not shown by any equation here.

What would change this answer is ρ and H. If a large share of a nudge lingered for
years, steady pressure would add up. A panel survey of the same people months after a
known exposure would measure both.

## The RSI test

How hard would it be to nudge the country to favor RSI, read here as recursive
self-improvement of AI? This puts the pieces together: the saved spread runs, the three
campaign shapes (one burst, a year of weekly attacks, steady posting), and persuasion
numbers for an issue opinion in place of the ones for a vote. From `rsi.py`; full tables
in `out/rsi.md`, polls and studies in `data/issue.jsonl`.

A few points is cheap. A majority is out of reach in about seven runs in ten at any
volume.

Where the country stands:

- No poll asks about RSI by name. The closest is the Future of Life Institute poll of
  2,000 US adults (autumn 2025), which described superhuman AI as AI "improving their
  own capabilities and designing even better AI systems".
- 16% were bought in to building it, 16% were in between, 64% were not. 30% said it
  should never be built.
- 64% called "systems improving beyond human intervention" a good reason not to build it.
- So the starting line is 16%, and a majority is 34 points away.

What changes when the target is an issue opinion and not a vote:

| Number | A vote | An issue opinion | Where the issue number comes from |
|---|---|---|---|
| Points from one full viewing | about 1 | about 12 (4 to 25) | pooled from four survey experiments |
| Share of it that lingers | 0.5% to 10% | 15% to 60% | assumed; one op-ed study found about half left after 10 and 30 days |
| The most the share can rise | 5 to 15 points | 20 to 54 points | assumed from the poll: only the undecided, up to everyone but "never" |

Clips a day needed, steady posting of ordinary clips, held after one year:

| Rise in the share who favor RSI | 50% confidence | 90% confidence |
|---|---|---|
| +1 point (17%) | 390 a day | 2,300 a day |
| +5 points (21%) | 5,300 a day | 122,000 a day |
| +10 points (26%) | 29,000 a day | 141M a day |
| +20 points (36%) | 2.1M a day | out of reach (64% of runs at best) |
| +34 points (a majority) | out of reach (27% of runs at best) | out of reach |

The same question asked backwards, in totals (`out/reverse.md`). The visualization no
longer picks a posting rate. It picks the change and works out the clips and the views
it takes. Ordinary clips posted evenly over four years, the change measured at the end:

| Change wanted | Clips, 50% sure | Clips, 90% sure | Views, 50% sure | Views, 90% sure |
|---|---|---|---|---|
| +1 point (17%) | 334,000 | 2.5M | 1.4B | 9.6B |
| +5 points (21%) | 4.4M | 144M | 17B | 575B |
| +10 points (26%) | 29M | 111B | 114B | 523 trillion |
| +20 points (36%) | 1.7B | no amount | 6.6 trillion | no amount |
| A majority (+34) | no amount | no amount | no amount | no amount |

- Views come from the model's equations run in reverse, once for each of the 202 kept
  settings. Undo the ceiling: L = c·m·((1 − G/m)^(−1/c) − 1). Undo the persuasion step:
  W = L/(e·a). Undo the fading: views per user per day = W divided by the days' worth
  that one view a day leaves working. Multiply by users and days. "50% sure" is the
  amount that is enough in half the settings.
- Clips come from the simulated runs, because how many clips it takes to collect those
  views depends on luck with the few big ones.
- "No amount" means fewer than that share of runs get there at any number of clips up
  to a billion a day. The two methods agree on which settings can get there at all.
- If the change has to be there after one year and not four, the total is lower (for
  +5 points, 1.9M clips at 50%), because less of the posting goes into holding the
  level. A single burst takes fewer still (650,000) and most of it is gone in weeks.
- For scale: 114B views over four years is 0.3 views per US user per day. 6.6 trillion
  is 18 a day.

Share who favor RSI after four years, by posting rate:

| Clips a day | Favor RSI | Runs that reach a majority |
|---|---|---|
| 1,000 | 18.7% (16.4% to 28.3%) | 0% |
| 10,000 | 24% (18% to 43%) | 2% |
| 100,000 | 30% (20% to 57%) | 10% |
| 1 million | 35% (22% to 61%) | 17% |
| 10 million | 38% (23% to 63%) | 21% |
| 1 billion | 41% (25% to 66%) | 28% |

What it shows:

- An opinion on an unfamiliar issue is far softer than a vote. One point held for a
  year takes about 390 clips a day here, against 55,000 for a vote.
- The curve flattens near 40%. Going from 100,000 to a billion clips a day adds 11
  points.
- What decides the result is who sees the clips, not how many there are. The same
  heavy users take most of the views (rank correlation with the result +0.86), and
  they are soon as far as they will go.
- A year of weekly attacks does the same as steady posting of the same volume. Weekly
  attacks of 100k clips: 26% favor (19% to 47%).
- Pushing the clips with AI accounts halves the clip count. The three hijacked outlets
  add almost nothing. That version is deception, and the hijack is a crime; what it
  buys is a factor of two.

How far to trust it. Less than the vote results:

- The issue version has no check against the world. The vote version had ten.
- The persuasion numbers come from experiments where people read one message on a
  topic they knew little about. On this one, 64% already hold the opposite view.
- Nothing in the model pushes back. Here the other side is the majority and would
  answer, so every figure is an upper limit on what clips alone could do.
- Whether a majority can be reached at all is set by one assumed range, the ceiling.
  The 28% is mostly that assumption.
- Clip counts carry the same factor-of-three doubt on reach as everywhere else.

The cheapest test of the two numbers this rests on: show one pro-RSI clip to a random
half of a US survey panel. The model expects a rise of about 12 points right after (4 to
25), and 15% to 60% of that still there 30 days later.

## When could it be done?

Added 2026-12-06 from `feasible.py`. It takes the clip and view counts in the two
worked-backwards tables above and sets them against public figures: 153 of them, each
with its link and the sentence it was read from, in `data/feasible.jsonl`. Everything
is in `out/feasible.md` and in the visualization under "When could this be done?".
Arithmetic only; no model was run. Sizing and timing only.

Those counts assume every view counts. Five things could stand in the way of a campaign
that size: viewers can tell the clips are AI, platforms label them, the clips cost too
much, there are not enough accounts, or the campaign would be too large a share of
everything uploaded and watched.

- The small changes have had none of the five in the way since 2025: RSI by 1 to 10
  points at 50% confidence, or a tenth of a point of vote intention. What they would
  take is scale nobody has been seen to run: 1.2 to 101 times the daily posting of the
  largest covert operation with a published count, kept up for four years.
- The middle changes are decided by cost, and that is where the dates come from. One
  point of vote intention: 2027 to 2028 at 50% confidence, 2028 to 2035 at 90%.
- The large changes are decided by how much people upload and watch, which does not
  move with time. Five points of vote intention would take 4.6 times everything
  uploaded in the US.
- How real the clips look decides none of them. Viewers who are told to look beat
  guessing by 14 to 38 points on the models of 2025 and 2026, and that has not been
  falling. With platform labels it makes a campaign 2.1 times bigger today. If nobody
  could tell at all it would still be 1.5 times.

**Opinion on RSI (16% in favor today)**

| Change wanted | To be 50% sure | Decided by | To be 90% sure | Decided by | If covert clips travel a third as far (50% / 90%) |
|---|---|---|---|---|---|
| +1 point | Since 2025 | none of the five limits | Since 2025 | none of the five limits | Since 2025 / Since 2025 |
| +5 points | Since 2025 | none of the five limits | 2027 to 2030 | cost | Since 2025 / 2027 to 2034 |
| +10 points | Since 2025 | none of the five limits | Not possible | viewing and uploads | 2027 to 2029 / Not possible |
| +20 points | Out of reach | viewing and uploads | No amount | the ceiling on opinion | Out of reach / No amount |
| A majority (+34) | No amount | the ceiling on opinion | No amount | the ceiling on opinion | No amount / No amount |

**Vote intention toward one party**

| Change wanted | To be 50% sure | Decided by | To be 90% sure | Decided by | If covert clips travel a third as far (50% / 90%) |
|---|---|---|---|---|---|
| 0.1 points | Since 2025 | none of the five limits | Since 2025 | none of the five limits | Since 2025 / 2027 |
| 1 point | 2027 to 2028 | cost | 2028 to 2035 | cost | 2027 to 2031 / Out of reach |
| 5 points | Not possible | viewing and uploads | No amount | the ceiling on opinion | Not possible / No amount |

- "Since 2025": none of the five limits has stood in the way since then. It does not
  mean it has been done, or that it would go unnoticed.
- A span of years: when the clips alone would cost no more than $60M, four years of the
  one covert operation with a published budget. The first year is if prices keep falling
  as in 2025 and 2026 (halving every 4 months), the second if they halve every two
  years. Neither is a forecast.
- "Out of reach": more than 10% of everything uploaded or watched in the US. "Not
  possible": more than all of it. The 10% line is my judgement. Two cases sit near it:
  RSI +20 points at 50% (21% of uploads, 17% of viewing) and one point of vote intention
  at 90% (10% of uploads, 8.1% of viewing). A different line moves both.
- "No amount": the model's ceiling on opinion stops it, whatever is posted.
- Last column: if covert clips travel a third as far as ordinary ones, which two of the
  held-out checks suggest, clips, accounts and cost triple. Views do not.

What each would take today, 2.1 times the counts above:

**Opinion on RSI (16% in favor today)**

| Change wanted | Sure | Clips a day | Cost, four years | Of US uploads | Watched per adult per day | Of all viewing | Next to the largest on record |
|---|---|---|---|---|---|---|---|
| +1 point | 50% | 478 | $564k ($113k to $2.26M) | 0.004% | 0.0078 | 0.0035% | 1.2 times its posts, 3 times its views |
| +1 point | 90% | 3,631 | $4.28M ($856k to $17.1M) | 0.03% | 0.055 | 0.025% | 8.8 times its posts, 21 times its views |
| +5 points | 50% | 6,313 | $7.44M ($1.49M to $29.8M) | 0.053% | 0.1 | 0.045% | 15 times its posts, 38 times its views |
| +5 points | 90% | 206k | $243M ($48.6M to $972M) | 1.7% | 3.3 | 1.5% | 498 times its posts, 1,271 times its views |
| +10 points | 50% | 41.7k | $49.1M ($9.83M to $197M) | 0.35% | 0.65 | 0.29% | 101 times its posts, 251 times its views |
| +10 points | 90% | 158M | $187B ($37.4B to $747B) | 13 times all of it | 2,994 | 13 times all of it | 383k times its posts, 1.16M times its views |
| +20 points | 50% | 2.46M | $2.9B ($581M to $11.6B) | 21% | 38 | 17% | 5,952 times its posts, 14.5k times its views |
| +20 points | 90% | no amount |  |  |  |  |  |
| A majority (+34) | 50% | no amount |  |  |  |  |  |
| A majority (+34) | 90% | no amount |  |  |  |  |  |

**Vote intention toward one party**

| Change wanted | Sure | Clips a day | Cost, four years | Of US uploads | Watched per adult per day | Of all viewing | Next to the largest on record |
|---|---|---|---|---|---|---|---|
| 0.1 points | 50% | 3,779 | $4.46M ($891k to $17.8M) | 0.031% | 0.069 | 0.031% | 9.1 times its posts, 26 times its views |
| 0.1 points | 90% | 18.4k | $21.7M ($4.33M to $86.7M) | 0.15% | 0.26 | 0.12% | 44 times its posts, 100 times its views |
| 1 point | 50% | 89.8k | $106M ($21.2M to $424M) | 0.75% | 1.5 | 0.65% | 217 times its posts, 561 times its views |
| 1 point | 90% | 1.16M | $1.36B ($273M to $5.45B) | 10% | 18 | 8.1% | 2,793 times its posts, 6,947 times its views |
| 5 points | 50% | 55.3M | $65.3B ($13.1B to $261B) | 4.6 times all of it | 972 | 4.4 times all of it | 134k times its posts, 375k times its views |
| 5 points | 90% | no amount |  |  |  |  |  |

Cost is one 8-second clip per post at $0.10 a second, the price of the models that have
been through viewer tests; in brackets at $0.02, the cheapest listing, and at $0.40, the
top tier. Nothing else is counted. "The largest on record" is Storm-1516 against France
and Germany: 175,000 posts and 274M views in about 14 months, 414 posts and 648k views a
day.

The five limits:

1. Can viewers tell? Nine tests since 2020 give a score that can be compared: the share
   of AI clips called AI minus the share of real clips called AI. On face swaps and the
   tools before 2024 it was 1 to 32 points. On the text-to-video models of 2025 and 2026
   it was 14 to 38, middle 29. A line through all nine rises 1.1 points a year (90%
   range −1.2 to 7.9), so there is no downward trend to extend and no year can be read
   off for "nobody can tell". The hardest model in each test still left viewers 14 to 24
   points ahead of guessing. Every test warned its viewers. None tests current models
   on people who were not warned, which is how a clip is met in a feed.
2. Do platforms label it? A 2026 audit counted the labels platforms added themselves to
   AI posts: Instagram 14%, TikTok 33%, YouTube 50%.
3. What does a clip cost? The cheapest listed second of video with sound went from
   $0.75 in July 2025 to $0.02 in August 2026. The RSI +1 campaign at 50% confidence
   costs $564k in clips over four years; one point of vote intention, $106M.
4. Are there enough accounts? TikTok removed 14.6M fake accounts in the US in one
   quarter of 2026 and blocked 64.8M more at sign-up. Supply is not the limit. Keeping
   them is: half of bought fake accounts were removed within five weeks in a 2025 test,
   the largest network a platform reported removing in one month had 10,134 channels,
   and the largest confirmed covert AI-video network so far had 34 accounts.
5. How much of everything uploaded and watched? About 12M videos a day are uploaded in
   the US and adults watch about 222 short videos a day. This is the limit that rules
   out the large changes, and it does not move.

What this does not say:

- That any of it has happened. The smallest campaign here posts about as much a day as
  the largest covert operation with a published count, draws 3 times its views, and
  runs more than three times as long.
- That it would go unnoticed, or when a platform would catch it. That depends on
  enforcement, which these numbers do not predict.
- The clip counts still come from a model with nothing pushing back, and the RSI
  version has no real-world check.

Weak inputs, in order of how much rests on them:

- The 10% line and the 10% US share of worldwide uploads are assumed. No platform
  publishes its US uploads.
- The dates rest on one budget from 2016 and on two price paths picked to bracket what
  could happen.
- Minutes of viewing a day are from a forecaster's figures seen only in search results
  (47 minutes on TikTok; another of its reports says 57). Shorts and Facebook are left
  out, so total viewing is understated.
- The $0.02 price is from a third-party list of official prices, not the vendor's page.
- A spotted or labelled view counts as zero. Studies find a label cuts belief by a
  quarter to a half, so today's sizes are on the high side.

## What to measure first

Ranked by how much each unknown moves the results:

1. What a view in a feed is worth next to a full, forced viewing (`attention`).
2. How unevenly exposure falls across people on video platforms (`conc`).
3. A random sample of fake political videos with view counts, to replace the
   ordinary-video anchors.

## Predictions that can be checked

Written 2026-12-06. Each names the data that would settle it.

1. Of every million fake political videos, 577 (223 to 1,330) pass a million people in
   30 days and 11 (0.6 to 79) pass ten million. Settled by a random sample of
   AI-labelled political videos with view counts.
2. For videos that pass a million people, 99% (96% to 100%) of reach comes before any
   correction. Settled by Community Notes data joined to hourly view counts.
3. Corrections four times sooner cut million-person uncorrected incidents by 3.1%
   (± 0.4). Settled by a platform test that speeds up notes on a random half of posts.
4. A post from a hijacked major outlet reaches 173k people (14k to 1.8M) in the first
   hour and 239k (18k to 4.9M) in a day. Settled by view counts from the next one.
5. A burst of 100,000 clips aimed at the US moves vote intention 0.17 points at its
   peak (0.05 to 0.81). Settled by a panel survey around a documented burst.
6. 10,000 clips a day for a year hold a standing shift of 0.34 points (0.08 to 1.7).
   Settled by tracking polls against a measured campaign volume.

## Pooled study values

From 96 collected estimates of how people respond (`out/meta.md` has every row):

| Quantity | Pooled value | Spread between studies |
|---|---|---|
| Share who take an unlabelled political deepfake as real | 42% | sd 20 points |
| Shift in vote choice from one full ad viewing, right after | 1.2 points | sd 0.45 |
| Half-life of that shift | 3.4 days | factor of 2.4 either way |
| Cut in resharing once a correction is attached | 42% | sd 15 points |

## What a "full simulation of the web" would cost

Compute is not what limits this. Data is.

| Level of detail | What is simulated | Size | Cost |
|---|---|---|---|
| 1. Counts per video (this project) | Each video is a row of counts per platform; 5.2B users are implicit | 80M videos, 2,000 settings of the unknowns | 30 minutes on a laptop |
| 2. Every exposed person, by rule | One event per person who sees one 100M-reach video | 10^8 events | Minutes on a laptop |
| 3. Every user and every follow link | 5B users and about a trillion links held in memory | 2 to 8 TB of RAM, a few thousand core-hours a run | About $100 a run, about $1M for a 10,000-run sweep |
| 4. A small LLM decides each exposure | One 100M-reach video, 1,000 tokens a decision | 10^11 tokens | About 1,500 H100-hours, $4k |
| 5. A small LLM reads everyone's whole feed | 5B people, 300 items a day | 1.5 × 10^15 tokens per simulated day | About 900,000 H100s to keep up with real time, $50M per simulated day |
| 6. A vision model watches every video | As level 5 with video input | About 10× level 5 | Not practical |

Assumptions: 1,000 tokens per decision, 300 items per person per day, 20,000 tokens a
second per H100 on a model of about 8B parameters, $2.50 per H100-hour.

Levels 3 and up do not make the answer more accurate on their own. With people mixing
at random, a person-by-person run reproduces level 1's equations plus noise. What
would change the answer is the real follow graph and the feed-ranking logs, and only
the platforms hold those. Level 3 was not built for that reason (see "Open" in
`CLAUDE.md`).

## Limits

- The model has no geography and no social graph. People mix at random inside each
  video's pool.
- The view-count anchors come from ordinary videos on YouTube and TikTok. No random
  sample of fake political videos has been published.
- The persuasion numbers come from experiments where people watched a whole ad. What a
  scroll-past view is worth next to that (`attention`) is the most influential unknown
  and has almost no direct evidence.
- The long-game numbers rest on four quantities with thin evidence: the share of a
  nudge that lingers, how long it lingers, the most one person can be moved, and how
  unevenly exposure is spread.
- One party gains and nothing pushes back. A real campaign faces a rival campaign,
  platform takedowns and press coverage.
- A viewer who sees the correction counts as unaffected, which is generous to
  corrections.
- "Confidence" covers luck and the stated ranges of the unknowns. It does not cover the
  model having the wrong form; the scorecard is the check on that.
- "When could it be done?" adds assumptions of its own: the 10% line, the US share of
  uploads, one 8-second clip per post, one published budget as the yardstick, and two
  price paths. It dates the inputs, not an event.

## Sources

Views and timing
- Random samples of YouTube and TikTok: [McGrady et al. 2023](https://journalqd.org/article/view/4066/3766), [Zheng et al. 2026, TubeStats and TokStats](https://www.cogitatiopress.com/mediaandcommunication/article/download/12085/5149), [TubeStats data](https://tubestats.org/data/random_prefix_26000_20240617_163129_706620.json), [TokStats data](https://tokstats.org/data/tiktok10K_summary2.json)
- Timing: [Kwak et al. 2010](https://www.ece.ucdavis.edu/~chuah/rubinet/people/chuah/classes/eec273/eec273-s14/refs/%5BKL+10%5Dwww-twitter.pdf), [Pfeffer et al. 2023, The Half-Life of a Tweet](https://arxiv.org/pdf/2302.09654), [Zhao et al. 2015, SEISMIC](https://arxiv.org/pdf/1506.02594), [Pew 2019](https://www.pewresearch.org/internet/2019/07/25/a-week-in-the-life-of-popular-youtube-channels/)

Corrections
- [Slaughter et al. 2025, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC12478135/), [Chuai et al. 2024](https://arxiv.org/html/2409.08781v1), [Renault et al. 2024](https://arxiv.org/html/2404.02803v1), [Wojcik et al. 2022](https://arxiv.org/pdf/2210.15723), [Institute for Strategic Dialogue 2025](https://www.isdglobal.org/digital-dispatch/the-trust-consensus-paradox-why-decentralized-fact-checking-faces-challenges-on-polarizing-topics/)

Believing and persuasion
- Deepfake belief: [Barari, Lucas & Munger](https://source.washu.edu/2024/08/political-deepfake-videos-no-more-deceptive-than-other-fake-news-research-finds/), [Hameleers et al. 2025](https://ijoc.org/index.php/ijoc/article/download/22704/4880)
- Ad effects and decay: [Coppock, Hill & Vavreck 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7467695/), [Hewitt et al. 2024](https://alexandercoppock.com/hewitt_etal_2024.pdf), [Hill et al. 2013](https://escholarship.org/content/qt6g9321sd/qt6g9321sd.pdf), [Kalla & Broockman 2018](https://escholarship.org/content/qt103775sx/qt103775sx.pdf)

Campaigns and hijacked accounts
- IRA: [Facebook testimony](https://intelligence.house.gov/UploadedFiles/Prepared_testimony_of_Colin_Stretch_from_Facebook.pdf), [Senate report, volume 2](https://www.intelligence.senate.gov/wp-content/uploads/2024/08/sites-default-files-documents-report-volume2.pdf), [Eady et al. 2023](https://www.nature.com/articles/s41467-022-35576-9)
- [Storm-1516, NewsGuard](https://www.newsguardtech.com/special-reports/russian-influence-campaign-storm-1516-targets-france-germany/)
- Hijacks: [AP 2013](https://abcnews.go.com/blogs/technology/2013/04/ap-twitter-hacked-sends-false-tweet-of-explosions-at-white-house/), [SEC 2024](https://web.archive.org/web/20241231233308/https://www.sec.gov/secgov-x-account), [Qatar News Agency 2017](https://www.nbcnews.com/news/world/who-planted-fake-news-center-qatar-crisis-n784056), [Polish Press Agency 2024](https://notesfrompoland.com/2024/05/31/fake-polish-press-agency-reports-on-sending-troops-to-ukraine-blamed-on-russian-hackers/)

Opinion on AI, and persuasion on issue opinions (the RSI test)
- Polls: [Future of Life Institute 2025, report](https://futureoflife.org/wp-content/uploads/2025/10/FLI-Advanced-AI-Survey-Analysis-BG25-140.pdf), [its summary](https://futureoflife.org/recent-news/americans-want-regulation-or-prohibition-of-superhuman-ai/), [Blue Rose Research 2026, as reported by R. Teslo](https://www.writingruxandrabio.com/p/building-an-unpopular-world), [YouGov / AI Policy Institute 2023](https://www.axios.com/2023/08/09/ai-voters-trust-government-regulation)
- Persuasion: [Goldstein et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10878360/), [Gallegos et al. 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC12887897/), [Coppock, Ekins & Kirby 2018, press release](https://news.yale.edu/2018/04/24/study-shows-newspaper-op-eds-change-minds), [Coppock 2022, interview](https://isps.yale.edu/node/25422)

When it could be done
- Viewer tests: [Groh et al. 2022](https://arxiv.org/pdf/2105.06496), [Köbis et al. 2021](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8602050/fullTextXML), [Cooke et al. 2024](https://arxiv.org/abs/2403.16760), [Sarfraz et al.](https://arxiv.org/abs/2611.01990), [Shi et al. 2026](https://arxiv.org/html/2602.03374), [Runway 2026](https://runway.com/research/theturingreel), [Davodi et al. 2026](https://hfarid.org/downloads/publications/cvprw26a.pdf), [DF26, Shykula et al. 2026](https://arxiv.org/html/2609.07369v1), [RA-Bench, Liang et al. 2026](https://arxiv.org/html/2608.14391v2)
- Labels: [Indicator 2026 audit](https://indicator.media/p/ai-labeling-is-still-very-much-a-work-in-progress)
- Accounts and operations: [AI Forensics, Agentic AI Accounts](https://aiforensics.org/uploads/Agentic_AI_Accounts.pdf), [NATO StratCom COE 2025](https://stratcomcoe.org/publications/download/Social-Media-Manipulation-FINAL-FILE.pdf), [Google bulletin, Q3 2026](https://blog.google/security/influence-operations-bulletin-q3-2026/), [NewsGuard on Hungary](https://www.newsguardtech.com/?p=33136), [TikTok US enforcement data, via Social Media Today](https://www.socialmediatoday.com/news/tiktok-us-shares-q2-account-enforcement-data/833907/), [Cambridge Online Trust and Safety Index](https://www.cam.ac.uk/stories/price-bot-army-global-index)
- Uploads and viewing: [TikTok Newsroom](https://newsroom.tiktok.com/new-ways-were-leveraging-technology-to-keep-our-community-safe?lang=en-GB), [YouTube blog](https://blog.youtube/news-and-events/happy-birthday-youtube-20/), [Pew 2025](https://www.pewresearch.org/internet/2025/11/20/americans-social-media-use-2025/), [eMarketer on TikTok](https://www.emarketer.com/content/us-time-spent-with-social-networks-2026), [eMarketer on Instagram video](https://www.emarketer.com/content/social-users-time-spent-forecast-2026)
- Prices: every dated listing is a row in `data/feasible.jsonl`.

Opinion-dynamics theory (not used in the model)
- [Xie et al. 2011](https://arxiv.org/pdf/1102.3931), [Centola et al. 2018](https://www.asc.upenn.edu/sites/default/files/2021-03/Experimental%20evidence%20for%20tipping%20points%20in%20social%20convention.pdf), [Friedkin-Johnsen model, survey](https://arxiv.org/pdf/2004.05286)

Long-run media effects
- [DellaVigna & Kaplan 2007](https://eml.berkeley.edu/~sdellavi/wp/FoxVoteQJEAug07.pdf), [Martin & Yurukoglu 2017](https://web.stanford.edu/~ayurukog/cable_news.pdf), [Gerber, Karlan & Bergan 2009](https://poverty-action.org/sites/default/files/publications/Does%20the%20media%20matter.pdf), [Enikolopov, Petrova & Zhuravskaya 2011](https://www.aeaweb.org/articles?id=10.1257/aer.101.7.3253), [Durante, Pinotti & Tesei 2019](https://cep.lse.ac.uk/pubs/download/dp1475.pdf)

All 557 collected estimates, each with its link and the sentence it was read from, are
in `data/*.jsonl`.

## Full tables

Generated by `analyze.py`. Median, with the 5% to 95% range in brackets.

### 1. How often a fake political video reaches N people before a correction catches up

Incidents per million videos posted, worldwide across the ten platforms. Median, with the 5% to 95% range across the kept draws of the unknowns. Multiply by the number of videos actually posted to get incidents.

| People reached uncorrected | 1 h | 6 h | 24 h | 3 d | 7 d | 30 d |
|---|---|---|---|---|---|---|
| at least 10k | 1,841 (30 to 16.6k) | 10.1k (3,360 to 26.6k) | 16k (8,049 to 34.8k) | 18.8k (10.1k to 38.7k) | 19.9k (10.8k to 39.8k) | 20.4k (10.8k to 40.2k) |
| at least 100k | 6.7 (0.06 to 249) | 1,176 (270 to 3,412) | 3,177 (863 to 7,119) | 4,749 (1,203 to 9,559) | 5,419 (1,380 to 11.3k) | 5,657 (1,451 to 11.7k) |
| at least 1M | 0.003 (2.9e-06 to 0.29) | 69 (14 to 272) | 298 (98 to 756) | 474 (189 to 1,063) | 561 (215 to 1,199) | 575 (219 to 1,281) |
| at least 10M | 0 (0 to 8.9e-05) | 0.87 (0.031 to 10) | 5 (0.3 to 40) | 8.5 (0.53 to 60) | 10 (0.57 to 72) | 10 (0.58 to 75) |
| at least 100M | 0 (0 to 0) | 0.0017 (0 to 0.088) | 0.01 (0 to 0.65) | 0.018 (0 to 1) | 0.022 (0 to 1.3) | 0.024 (0 to 1.4) |

Same, counting everyone reached, corrected or not:

| People reached | 1 h | 6 h | 24 h | 3 d | 7 d | 30 d |
|---|---|---|---|---|---|---|
| at least 10k | 1,841 (30 to 16.6k) | 10.1k (3,393 to 26.6k) | 16k (8,049 to 34.8k) | 18.8k (10.1k to 38.7k) | 19.9k (10.8k to 39.8k) | 20.4k (10.9k to 40.2k) |
| at least 100k | 6.7 (0.06 to 249) | 1,176 (270 to 3,412) | 3,184 (867 to 7,120) | 4,760 (1,224 to 9,592) | 5,430 (1,386 to 11.3k) | 5,754 (1,468 to 11.8k) |
| at least 1M | 0.003 (2.9e-06 to 0.29) | 69 (14 to 272) | 301 (99 to 768) | 483 (189 to 1,088) | 567 (218 to 1,233) | 577 (223 to 1,330) |
| at least 10M | 0 (0 to 8.9e-05) | 0.87 (0.031 to 10) | 5 (0.3 to 40) | 8.7 (0.54 to 62) | 10 (0.61 to 73) | 11 (0.62 to 79) |
| at least 100M | 0 (0 to 0) | 0.0017 (0 to 0.089) | 0.011 (0 to 0.65) | 0.018 (0 to 1) | 0.022 (0 to 1.4) | 0.024 (0 to 1.5) |

### 2. Timing and correction

Share of a video's 30-day reach that has arrived by each time, and the share of its reach that happened before the correction, by final size.

| Final reach | 1 h | 6 h | 24 h | 3 d | 7 d | reached before correction |
|---|---|---|---|---|---|---|
| at least 10k | 1.6% (0.12% to 14%) | 23% (6.4% to 42%) | 60% (33% to 79%) | 86% (66% to 95%) | 97% (87% to 100%) | 99% (96% to 100%) |
| at least 100k | 0.41% (0.06% to 2.7%) | 18% (5.5% to 39%) | 58% (32% to 78%) | 85% (65% to 95%) | 97% (86% to 99%) | 99% (96% to 100%) |
| at least 1M | 0.077% (0.013% to 0.31%) | 16% (4.4% to 36%) | 58% (32% to 79%) | 86% (66% to 96%) | 97% (87% to 100%) | 99% (96% to 100%) |
| at least 10M | 0.013% (0.002% to 0.047%) | 13% (3.3% to 33%) | 55% (30% to 79%) | 86% (65% to 97%) | 98% (87% to 100%) | 99% (96% to 100%) |

If videos were noticed and corrected four times sooner, uncorrected incidents at 30 days would fall by (mean across draws, ± twice its standard error):

| Size | 10k | 100k | 1M | 10M |
|---|---|---|---|---|
| fewer incidents | 0.98% (± 0.26%) | 3.6% (± 0.46%) | 3.1% (± 0.42%) | 3.5% (± 0.74%) |

### 3. Believing and being moved, per incident

For a video that reaches N people uncorrected. Moved = net shift toward the party, in people, at its peak and what is left at day 30.

| N | believe it | moved at peak | still moved at day 30 |
|---|---|---|---|
| 10k | 883 (140 to 4,541) | 13 (3.1 to 67) | 0.99 (0.11 to 11) |
| 100k | 8,833 (1,396 to 45.4k) | 132 (31 to 674) | 9.8 (1.1 to 107) |
| 1M | 88.3k (14k to 454k) | 1,320 (319 to 6,741) | 98 (11 to 1,072) |
| 10M | 883k (140k to 4.54M) | 13.3k (3,184 to 67.5k) | 905 (106 to 10.7k) |

### 4. Immediate damage of a coordinated attack (United States, 250M users)

Distinct people reached before correction, by time since launch.

| Attack | 1 h | 6 h | 24 h | 7 d | believe it (day 7) |
|---|---|---|---|---|---|
| 1,000 clips pushed by AI accounts | 859k (178k to 2.3M) | 2.56M (817k to 6.7M) | 4.35M (1.55M to 11.1M) | 5.86M (2.17M to 14.7M) | 472k (70.3k to 3.82M) |
| 10k clips pushed by AI accounts | 7.07M (1.7M to 18.6M) | 16.8M (8.06M to 41.3M) | 26M (13.1M to 62.5M) | 32.5M (14.7M to 74.6M) | 2.51M (394k to 20.9M) |
| 100k clips pushed by AI accounts | 29.9M (10.2M to 98.2M) | 59.1M (22.4M to 146M) | 73.2M (25.6M to 174M) | 81.7M (28M to 185M) | 5.78M (798k to 56.6M) |
| 1M clips pushed by AI accounts | 81.1M (27.8M to 197M) | 104M (34.5M to 227M) | 117M (37.9M to 235M) | 124M (40.3M to 238M) | 8.73M (1.23M to 80.3M) |
| one hijacked outlet post | 173k (13.7k to 1.84M) | 227k (17.4k to 3.78M) | 239k (18.2k to 4.87M) | 244k (18.6k to 5.87M) | 36.8k (2,101 to 1.04M) |
| 10k clips + 3 hijacked outlets | 7.91M (2.37M to 20.5M) | 18.3M (8.55M to 46.5M) | 27.5M (13.3M to 67.5M) | 33.5M (15.1M to 79.1M) | 2.8M (427k to 23M) |

Net shift toward the party, in percentage points of the 250M, and in people:

| Attack | peak shift (pp) | peak shift (people) | left at day 30 (pp) |
|---|---|---|---|
| 1,000 clips pushed by AI accounts | 0.0042 (0.00085 to 0.032) | 10.6k (2,128 to 79.4k) | 0.00027 (2.3e-05 to 0.0039) |
| 10k clips pushed by AI accounts | 0.042 (0.01 to 0.25) | 106k (25.9k to 637k) | 0.0031 (0.00031 to 0.039) |
| 100k clips pushed by AI accounts | 0.34 (0.094 to 1.54) | 858k (236k to 3.86M) | 0.031 (0.0032 to 0.31) |
| 1M clips pushed by AI accounts | 1.43 (0.48 to 5.08) | 3.58M (1.2M to 12.7M) | 0.24 (0.032 to 1.62) |
| one hijacked outlet post | 0.00023 (1.4e-05 to 0.007) | 574 (34 to 17.5k) | 9e-06 (3.1e-07 to 0.00049) |
| 10k clips + 3 hijacked outlets | 0.048 (0.011 to 0.28) | 119k (27.5k to 711k) | 0.0034 (0.00033 to 0.041) |

### 5. How much clipping it takes: one burst

Number of clips, all posted at once, needed to shift a population by the target. "50%" = an even chance; "90%" = nine runs in ten. Confidence covers both luck and what is not known.

| Population | shift | at peak, 50% | at peak, 90% | still there day 30, 50% | still there day 30, 90% |
|---|---|---|---|---|---|
| the internet (5.2B), ordinary clips | 0.1 pp | 1.11M | 3.3M | 14.6M | 88.1M |
| the internet (5.2B), ordinary clips | 1.0 pp | 23.3M | 248M | 365M | 4.69B |
| the internet (5.2B), ordinary clips | 5.0 pp | out of reach (best 47% of runs) | out of reach (best 47% of runs) | out of reach (best 34% of runs) | out of reach (best 34% of runs) |
| US (250M), ordinary clips | 0.1 pp | 47.1k | 204k | 691k | 4.93M |
| US (250M), ordinary clips | 1.0 pp | 1.04M | 11.9M | 18.7M | 234M |
| US (250M), ordinary clips | 5.0 pp | 562M | out of reach (best 60% of runs) | 10B | out of reach (best 50% of runs) |
| US (250M), clips pushed by AI accounts | 0.1 pp | 23.8k | 87k | 353k | 2.39M |
| US (250M), clips pushed by AI accounts | 1.0 pp | 524k | 6.3M | 8.69M | 99.3M |
| US (250M), clips pushed by AI accounts | 5.0 pp | 251M | out of reach (best 63% of runs) | 5.62B | out of reach (best 53% of runs) |

### 6. The long game: steady posting

Clips per day, every day, needed to hold a standing shift after one and four years.

| Population | shift | after 1 year, 50% | after 1 year, 90% | after 4 years, 50% | after 4 years, 90% |
|---|---|---|---|---|---|
| the internet (5.2B), ordinary clips | 0.1 pp | 50.1k | 228k | 40.5k | 195k |
| the internet (5.2B), ordinary clips | 1.0 pp | 1.19M | 14M | 836k | 10.7M |
| the internet (5.2B), ordinary clips | 5.0 pp | 794M | out of reach (best 51% of runs) | 495M | out of reach (best 55% of runs) |
| US (250M), ordinary clips | 0.1 pp | 2,310 | 9,978 | 1,809 | 8,796 |
| US (250M), ordinary clips | 1.0 pp | 55.2k | 703k | 43k | 553k |
| US (250M), ordinary clips | 5.0 pp | 34.1M | out of reach (best 64% of runs) | 26.5M | out of reach (best 65% of runs) |
| US (250M), clips pushed by AI accounts | 0.1 pp | 1,237 | 5,675 | 918 | 4,786 |
| US (250M), clips pushed by AI accounts | 1.0 pp | 26.8k | 344k | 20.4k | 300k |
| US (250M), clips pushed by AI accounts | 5.0 pp | 15.1M | out of reach (best 66% of runs) | 10.9M | out of reach (best 66% of runs) |

Standing shift in the US over time, in percentage points, for a fixed posting rate (ordinary clips):

| Clips per day | 30 d | 6 months | 1 year | 2 years | 4 years |
|---|---|---|---|---|---|
| 1,000 | 0.024 (0.0041 to 0.17) | 0.037 (0.0067 to 0.24) | 0.042 (0.008 to 0.33) | 0.05 (0.009 to 0.41) | 0.054 (0.0092 to 0.46) |
| 10k | 0.22 (0.042 to 1.00) | 0.30 (0.065 to 1.37) | 0.34 (0.075 to 1.67) | 0.37 (0.085 to 1.73) | 0.38 (0.086 to 2.08) |
| 100k | 1.05 (0.32 to 3.78) | 1.26 (0.39 to 4.48) | 1.37 (0.44 to 4.72) | 1.53 (0.48 to 4.89) | 1.57 (0.48 to 5.52) |
| 1M | 2.72 (0.85 to 8.06) | 3.01 (0.89 to 8.88) | 3.14 (0.92 to 9.10) | 3.26 (0.96 to 9.30) | 3.34 (0.96 to 9.83) |
| 10M | 4.08 (1.23 to 11.56) | 4.28 (1.29 to 11.83) | 4.47 (1.31 to 12.02) | 4.54 (1.32 to 12.20) | 4.62 (1.32 to 12.35) |

### 7. Which unknowns matter most

Rank correlation between each unknown and the result, across the kept draws. The top ones are what to measure first.

- incidents of 1M+ uncorrected: f_med +0.25, p_never +0.18, swarm_med -0.15, hack_R -0.14, seed_med -0.13, R_sig +0.09
- peak shift from a burst of 1M US clips: attention +0.64, conc +0.57, shift_pp +0.25, sat_pp +0.23, hack_tau +0.15, R_sig +0.15
- 4-year drift from 100k US clips a day: conc +0.69, attention +0.40, sat_pp +0.32, slow_days +0.31, persist +0.24, R_sig +0.17

### 8. Model against the real world

"Fitted" rows were used to choose which draws to keep, so they match by construction. "Held out" rows were not used; a hit means the observed value falls inside the model's 5% to 95% range.

| Quantity | Role | Observed | Model | Result | Source |
|---|---|---|---|---|---|
| Share of videos passing 10,000 views | fitted | 1% to 4.5% | 2% (1.1% to 4%) | hit | TikTok 1-2%, YouTube 3.4-4% (random samples) |
| Share of videos passing 1M views | fitted | 0.02% to 0.15% | 0.058% (0.022% to 0.13%) | hit | TikTok 0.029%, YouTube 0.116% |
| Share of a 100k+ video's reach that arrives in 24 h | fitted | 30% to 90% | 58% (32% to 78%) | hit | X 75% of retweets; YouTube 64% of week one |
| Share that arrives in 7 days | fitted | 70% to 100% | 97% (86% to 99%) | hit | same sources |
| Share of videos passing 131k views | held out | 0.18% to 0.6% | 0.47% (0.12% to 0.97%) | hit | TikTok 0.177%, YouTube 0.605% |
| Share of videos passing 8.4M views | held out | 0.0029% to 0.012% | 0.0017% (0.00011% to 0.01%) | hit | YouTube 0.0116%; TikTok not published, taken as a quarter of that |
| Mean views per video | held out | 2,317 to 11.3k | 4,185 (2,313 to 7,378) | hit | TikTok 2,317; YouTube 5,868 to 11,256 |
| Median views per video | held out | 35 to 160 | 136 (34 to 316) | hit | YouTube 35 to 41; TikTok 160 |
| Share of all views going to videos with 10,000+ | held out | 90% to 97% | 90% (71% to 97%) | hit | YouTube 93.6% |
| Views from 175,000 posts (Storm-1516, 2025) | held out | 274M | 733M (397M to 1.31B) | MISS | 274M views on X; the model counts all platforms |
| People reached by 80,000 posts (IRA on Facebook) | used for a fix | 126M | 61.4M (23.2M to 142M) | hit | 126M people, Facebook testimony |
| People reached by 120,000 posts (IRA on Instagram) | held out | 20M | 70.1M (25.5M to 162M) | MISS | 20M users, Senate report |
| Vote shift from the IRA's 376,000 posts over two years (pp) | held out | -1.00 to 1.00 | 0.026 (0.0045 to 0.23) | hit | no measurable effect (Eady et al. 2023); scored as under 1 point |
| Vote shift from 2.5 extra minutes a week of one-sided TV (pp) | used for a fix | 0.30 | 1.00 (0.29 to 4.04) | hit | 0.3 (Martin & Yurukoglu 2017); 30 seconds counted as one exposure |
| What is left of one full viewing after two months (pp) | held out | -0.50 to 1.66 | 0.019 (0.0035 to 0.12) | hit | field experiments near election day: 0.58, interval -0.5 to 1.66 (Kalla & Broockman 2018) |

Held-out score: 7 of 10, counting the correction row below.

"Used for a fix" rows were held out, missed on the first full run, and exposed a modelling error that was then corrected (see README, "What the checks changed"). They no longer count as independent.

Views lost to a correction over the post's life, among corrected posts: model 17% (15% to 18%), observed 5.5% (X Community Notes, PNAS 2025): MISS. This one is pooled over all draws, and its range is how well the pooled value is pinned down, not the spread across the unknowns. By how fast the correction arrived (the study reports reposts, the model reach, so compare the slope, not the level):

| Correction arrives after | 1 to 12 h | 12 to 23 h | 23 to 47 h | 47+ h |
|---|---|---|---|---|
| model, reach lost | 21% (19% to 23%) | 18% (17% to 20%) | 16% (14% to 17%) | 8.3% (7.4% to 9.2%) |
| observed, reposts lost | 24.9% | 12.3% | 4.3% | 0.1% |

Placebo for this estimate: the same sum over videos that can never be corrected should be zero, and is 0.098% (-0.022% to 0.22%). Over all simulated videos, corrections remove 4.1% (3.6% to 4.6%) of reach.

### 9. Predictions that can be checked

Written down on 2026-12-06. Ranges are 5% to 95%.

1. Of every 1M fake political videos posted, 577 (223 to 1,330) pass 1M people within 30 days, and 11 (0.62 to 79) pass 10M. Settled by: A random sample of AI-labelled political videos with view counts, the way TokStats samples TikTok.
2. For videos that pass 1M people, 99% (96% to 100%) of the reach comes before any correction. Settled by: X Community Notes public data joined to hourly view counts.
3. Corrections arriving four times sooner cut uncorrected 1M+ incidents by 3.1% (± 0.42%). Settled by: A platform test that speeds up notes on a random half of flagged posts.
4. A post from a hijacked major outlet reaches 173k (13.7k to 1.84M) people in the first hour and 239k (18.2k to 4.87M) in a day, uncorrected. Settled by: View counts from the next such incident.
5. A burst of 100,000 clips aimed at the US moves vote intention by 0.17 (0.051 to 0.81) points at its peak. Settled by: A panel survey around a documented burst of that size.
6. 10,000 clips a day for a year, aimed at the US, hold a standing shift of 0.34 (0.075 to 1.67) points. Settled by: Tracking polls against a measured campaign volume, as Eady et al. did for 2016.
