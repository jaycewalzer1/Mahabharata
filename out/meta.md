# Pooled study values

Every row was read on the page linked in data/human_response.jsonl.


## Share of viewers who take an unlabelled political deepfake as real

Random-effects mean 0.42, standard error 0.09, between-study sd 0.18, I² 99%. The prior uses mean 0.42 and sd 0.20 (what a new video in a new setting would do). The studies disagree mostly because the videos differ in how plausible they are.

| Study | Estimate | Unit | What was measured |
|---|---|---|---|
| Barari, Lucas & Munger, Political Deepfakes Are as Credible as Other F (2025) | 0.42 | share 0-1 deceived | Unlabelled deepfake video of a fabricated Elizabeth Warren scandal shown in a Facebook-like newsfeed, belief measured immediately after exposure (fall 2020 surv |
| Vaccari & Chadwick, Deepfakes and Disinformation (Social Media + Socie (2020) | 0.16 | share 0-1 misled | Share misled by the Obama/Peele deepfake, measured right after viewing; read in Appel & Prietzel's literature review, the original paper could not be opened. |
| Hameleers, van der Meer & Dobber, How Far Can Political Deepfakes Cred (2025) | 0.385 | share 0-1 accepting the video as authentic | Implausible Nancy Pelosi deepfakes, US sample July 2022; share whose open-ended answer right after viewing accepted the video as authentic (N is the whole study |
| Hameleers, van der Meer & Dobber, How Far Can Political Deepfakes Cred (2025) | 0.696 | share 0-1 accepting the video as authentic | Plausible Nancy Pelosi deepfake, US sample July 2022; share whose open-ended answer right after viewing accepted the video as authentic (N is the whole study, a |

## Shift in vote choice from one political ad, measured right away (percentage points)

Random-effects mean 1.18 pp, standard error 0.25, between-study sd 0.45, I² 86%. The prior is lognormal with median 1.082 pp and log-sd 0.416. Coppock's standard error is its 2-point spread across 59 experiments divided by root 59. These are forced, full viewings; a counted view in a feed is weaker, which priors.py handles with a separate attention factor.

| Study | Estimate | Unit | What was measured |
|---|---|---|---|
| Coppock, Hill & Vavreck, The small effects of political advertising ar (2020) | 0.7 | percentage points of vote choice | One exposure to a 2016 presidential TV ad in a survey experiment, vote choice measured immediately after; SD of 2 points is the spread across experiments; n is  |
| Hewitt et al., How Experiments Help Campaigns Persuade Voters: Evidenc (2024) | 2.3 | percentage points of vote choice | Average effect of one campaign ad in the campaigns' own Swayable survey experiments, 2018 downballot races, measured immediately after exposure; interval is the |
| Hewitt et al., How Experiments Help Campaigns Persuade Voters: Evidenc (2024) | 1.2 | percentage points of vote choice | Average effect of one campaign ad in the campaigns' own Swayable survey experiments, 2020 downballot races, measured immediately after exposure; interval is the |
| Hewitt et al., How Experiments Help Campaigns Persuade Voters: Evidenc (2024) | 0.8 | percentage points of vote choice | Average effect of one campaign ad in the campaigns' own Swayable survey experiments, 2020 presidential race, measured immediately after exposure; interval is th |

## Same, measured at or near election day in the field (not pooled into the prior)

These sit near zero. They are why the model lets the shift fade and keeps only a small lasting share.

| Study | Estimate | Unit | What was measured |
|---|---|---|---|
| Kalla & Broockman, The Minimal Persuasive Effects of Campaign Contact  (2018) | 0.58 | percentage points of vote choice | Meta-analysis of personal campaign contact (canvassing, calls) delivered within two months of a US general election, measured at or near election day. |
| Kalla & Broockman, The Minimal Persuasive Effects of Campaign Contact  (2018) | -0.02 | percentage points of vote choice | General-election campaign contact within two months of election day in precinct-randomised experiments, measured in actual election returns. |
| Kalla & Broockman, The Minimal Persuasive Effects of Campaign Contact  (2018) | -2.0 | percentage points of vote choice | Eight earlier studies of personal contact within two months of a general election day, measured at or near election day. |

## Half-life of a TV ad's effect (days)

Geometric mean 3.39 days, log-sd 0.89. Four fits to two elections from one paper, so the spread understates the real uncertainty.

| Study | Estimate | Unit | What was measured |
|---|---|---|---|
| Hill, Lo, Vavreck & Zaller, How Quickly We Forget: The Duration of Per (2013) | 4 | days | Half-life of TV ad effects on vote preference in the 2000 US presidential election, from daily survey and ad-buy data over the last six weeks. |
| Hill, Lo, Vavreck & Zaller, How Quickly We Forget: The Duration of Per (2013) | 1.5 | days | Half-life of TV ad effects in 2006 House, Senate and governor races; computed: the paper gives a range of one to two days and the estimate is its midpoint. |
| Hill, Lo, Vavreck & Zaller, How Quickly We Forget: The Duration of Per (2013) | 11 | days | Half-life of 2000 presidential ad effects when decay is fitted with an exponential curve; the fitted half-life depends heavily on the curve chosen. |
| Hill, Lo, Vavreck & Zaller, How Quickly We Forget: The Duration of Per (2013) | 2 | days | Half-life of 2000 presidential ad effects when decay is fitted with a power curve; the fitted half-life depends heavily on the curve chosen. |

## Share of an effect still there after X days

Implied half-life if the fading were a plain exponential: Hill 1 d; Hill 11 d; Lin et al. 26 d; Lin et al. 20 d; Hackenburg et al. 20 d; Hackenburg et al. 24 d; Coppock 10 d. The TV-ad figure of 5 to 10 percent surviving six weeks is the basis for the lasting share (0.5% to 10%) in priors.py. AI conversations and op-eds last much longer than ads; they are a different treatment and are not pooled.

| Study | Estimate | Unit | What was measured |
|---|---|---|---|
| Hill, Lo, Vavreck & Zaller, How Quickly We Forget: The Duration of Per (2013) | 0.2 | share remaining after 3 days | X = 3 days: 2000 presidential ads under the exponential-power fit; computed: the paper says 80 percent is gone and the estimate is the complement. |
| Hill, Lo, Vavreck & Zaller, How Quickly We Forget: The Duration of Per (2013) | 0.075 | share remaining after 42 days | X = 42 days: share of a 2000 presidential ad's effect still present six weeks later; computed: the paper gives five to 10 percent and the estimate is the midpoi |
| Lin et al., Persuading voters using human-artificial intelligence dial (2025) | 0.34 | share remaining after 41 days | X = 41 days on average (range 30-63): fraction of the immediate AI-chat effect on Harris-vs-Trump preference still present at re-contact before the 2024 electio |
| Lin et al., Persuading voters using human-artificial intelligence dial (2025) | 0.25 | share remaining after 41 days | X = 41 days on average: same persistence estimate under the conservative assumption that the effect vanished completely for the 16.05% who did not return. |
| Hackenburg et al., The Levers of Political Persuasion with Conversatio (2025) | 0.36 | share remaining after one month | X = about 30 days: share of the immediate issue-attitude effect of a GPT-4o conversation still present at re-contact, first conversation topic. |
| Hackenburg et al., The Levers of Political Persuasion with Conversatio (2025) | 0.42 | share remaining after one month | X = about 30 days: share of the immediate issue-attitude effect of a GPT-4o conversation still present at re-contact, second conversation topic. |
| Coppock, Ekins & Kirby 2018 (newspaper op-eds), as summarised in Baum  (2018) | 0.5 | share remaining after 10 days | X = 10 days: persuasion from reading an op-ed, said to fall by about half over ten days and then hold for up to a month; read in a later paper's literature revi |

## Cut in resharing once a correction is attached (percent)

Mean 42%, sd 15% across the five (no standard errors reported, so unweighted).

| Study | Estimate | Unit | What was measured |
|---|---|---|---|
| Slaughter, Peytavin, Ugander & Saveski, Community notes reduce engagem (2025) | 46.1 | percent reduction in reposts after the note attach | (b) resharing: X Community Notes, posts from March-June 2023, reposts in the 48 hours after a note attaches versus a synthetic control; n is noted posts. |
| Chuai et al., Community-based fact-checking reduces the spread of misl (2024) | 62.0 | percent reduction in reposts after the note is dis | (b) resharing: X Community Notes, Oct 2022-June 2024, reposts in the 1-12 hours after a note is displayed versus matched posts; the paper gives a 99% CI on the  |
| Renault, Restrepo Amariles & Troussel, Collaboratively adding context  (2024) | 49.1 | percent reduction in retweets after the note is pu | (b) resharing: X Community Notes difference-in-differences, retweets in the hours after a note is published versus tweets whose proposed notes were still awaiti |
| Wojcik et al., Birdwatch: Crowd Wisdom and Bridging Algorithms can Inf (2022) | 29.5 | percent less likely to like or retweet | (b) resharing: randomised field test on Twitter of showing notes during normal use; computed: the paper gives a range of 25-34% and the estimate is its midpoint |
| Martel & Rand, fact-checker warning label experiments, as summarised i (2024) | 24.6 | percent reduction in willingness to share labelled | (b) resharing: 21 online experiments run in 2021-2022, fact-checker warning label versus no label, sharing intention asked while viewing; figure from the resear |

## Cut in belief from a label or note (percent; listed, not used)

The model treats a corrected viewer as fully protected, which is generous to corrections.

| Study | Estimate | Unit | What was measured |
|---|---|---|---|
| Martel & Rand, fact-checker warning label experiments, as summarised i (2024) | 27.6 | percent reduction in belief in labelled false head | (a) belief: 21 online experiments run in 2021-2022 with over 14,000 people, fact-checker warning label versus no label, accuracy rated while viewing; figure fro |
| Wojcik et al., Birdwatch: Crowd Wisdom and Bridging Algorithms can Inf (2022) | 22 | percent less likely to agree with the misleading t | (a) belief: survey respondents shown a misleading tweet with or without a Birdwatch note, agreement asked right after (first wave, any note-selection algorithm) |
| Wojcik et al., Birdwatch: Crowd Wisdom and Bridging Algorithms can Inf (2022) | 41 | percent less likely to agree with the misleading t | (a) belief: survey wave 2, notes chosen by the bridging (matrix-factorisation) algorithm, agreement asked right after. |

## Median hours from a post to its correction being shown

Range 14.3 to 23 hours; priors.py draws the median from that range.

| Study | Estimate | Unit | What was measured |
|---|---|---|---|
| Renault, Restrepo Amariles & Troussel, Collaboratively adding context  (2024) | 14.3 | hours from tweet to note publication (median) | (c) delay: median time between a misleading tweet and its Community Note being published on X. |
| Institute for Strategic Dialogue (de la Fuente, Doctor & Hohlfeld), Th (2025) | 15 | hours from post to helpful note (median, reported  | (c) delay: median lag between misleading content being posted on X and a helpful Community Note being added; a lower bound as worded; a think-tank report, not p |
| Razuvayevskaya et al., Timeliness, Consensus, and Composition of the C (2025) | 15.3 | hours from post to first helpful note (median) | (c) delay: median time from a post being published to its first helpful Community Note on X. |
| Chuai et al., Community-based fact-checking reduces the spread of misl (2024) | 18.1 | hours from post to note display (median) | (c) delay: median time from post creation to a helpful Community Note being shown, X, Oct 2022-June 2024; the page prints each number twice (18.118.1), read as  |
| Slaughter, Peytavin, Ugander & Saveski, Community notes reduce engagem (2025) | 23 | hours from post to note attaching (median) | (c) delay: quartile boundaries of time from post creation to a Community Note attaching, March-June 2023: 12 h (25th percentile), 23 h (median), 47 h (75th); n  |
