"""When could a campaign of the size viz.py works out be carried out?

Each change wanted has a number of clips and views (out/reverse.json). This sets them
against public numbers in data/feasible.jsonl: how often viewers spot AI video, how often
platforms label it, what a second of it costs, how many accounts it takes, and how much of
everything uploaded and watched it would be. Sizing and timing only: nothing here is about
getting past detection. Writes out/feasible.md and out/feasible.json. viz.py puts the same
numbers on the page.

    uv run python feasible.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np

from analyze import P_US, count, num, pct, table
from run import OUT

HERE = Path(__file__).parent
load = lambda name: [json.loads(line) for line in (HERE / "data" / name).read_text().splitlines() if line.strip()]
ROWS = load("feasible.jsonl")
KEY = {r["key"]: r for r in ROWS if "key" in r}
val = lambda key: KEY[key]["value"]
more = lambda key: KEY[key]["more"]
LAKHTA = next(r for r in load("attack_drift.jsonl") if r["metric"].startswith("monthly budget"))

T_DAYS = 1460            # the four years the change is measured over
READ = "2026-12-06"      # the day today's prices were read
BUDGET = LAKHTA["value"] * 48  # USD: four years of the one covert operation with a published budget
US_SHARE = 0.10          # ASSUMED: US share of worldwide uploads. No platform publishes one
TENTH = 0.10             # ASSUMED: more than a tenth of everything uploaded or watched is out of reach for one campaign
SLOW = 2.0               # ASSUMED: years for the price to halve from here if it only falls as hardware does
COVERT = 3.0             # two held-out checks suggest a covert clip travels a third as far as an ordinary one


def year(day):
    d = date.fromisoformat(day)
    return d.year + (d.timetuple().tm_yday - 0.5) / 365.25


def spotted():
    """How often warned viewers tell an AI clip from a real one, net of guessing: share of AI clips called AI minus share of real clips called AI (or 2 x accuracy - 1), in points. One value per study."""
    by = {}
    for r in ROWS:
        if r["quantity"] == "human_accuracy" and r["stat"]:
            by.setdefault((r["study"], r["year"], r["era"]), []).append(r)
    studies = [dict(study=s, year=y, era=era, net=float(np.mean([r["net"] for r in rows])), models=", ".join(dict.fromkeys(r["generator"] for r in rows)), url=rows[0]["url"])
               for (s, y, era), rows in by.items()]
    new = np.array([s["net"] for s in studies if s["era"] == "text to video"])
    old = np.array([s["net"] for s in studies if s["era"] == "before"])
    t, net = np.array([s["year"] for s in studies], float), np.array([s["net"] for s in studies])
    rng = np.random.default_rng(13)
    picks = [p for p in rng.integers(0, len(t), (4000, len(t))) if np.ptp(t[p]) > 0]
    boot = [np.polyfit(t[p], net[p], 1)[0] for p in picks]
    hardest = [dict(study=r["study"], model=r["generator"], net=r["net"]) for r in ROWS if r.get("hardest")]
    return dict(studies=studies, mid=float(np.median(new)) / 100, low=float(new.min()) / 100, high=float(new.max()) / 100, old=(float(old.min()), float(old.max())),
                slope=float(np.polyfit(t, net, 1)[0]), slope_range=[float(v) for v in np.percentile(boot, [5, 95])], first=min(s["year"] for s in studies if s["era"] == "text to video"), hardest=hardest)


def floor(rows):
    """A price series cut down to the dates the cheapest listing got cheaper: [(day, price per second, item)]."""
    out = []
    for r in sorted(rows, key=lambda r: (r["date"], r["per_second"])):
        if not out or r["per_second"] < out[-1][1]:
            out.append((r["date"], r["per_second"], r.get("model", r["item"])))
    return out


def prices():
    """Listed price of a second of generated video with sound: the cheapest at each date, the cheapest among model families that are in a viewer test, and how fast the cheapest fell."""
    rows = [r for r in ROWS if r["quantity"] == "video_price" and r.get("sound")]
    cheap, tested = floor(rows), floor([r for r in rows if r["tested"]])
    t, p = np.array([year(d) for d, _, _ in cheap] + [year(READ)]), np.array([p for _, p, _ in cheap] + [cheap[-1][1]])
    top = max(r["per_second"] for r in rows if r["tested"] and r["date"] == READ)
    return dict(cheap=cheap, tested=tested, now=(cheap[-1][1], tested[-1][1], top), halving=float(-1 / np.polyfit(t, np.log2(p), 1)[0]))


SPOT = spotted()
LABEL = sorted(val(k) / 100 for k in ("label_instagram", "label_tiktok", "label_youtube"))  # share of AI posts a platform labels on its own: low, middle, high
FACTOR = [1 / ((1 - s) * (1 - lab)) for s, lab in zip((SPOT["low"], SPOT["mid"], SPOT["high"]), LABEL)]  # clips and views needed today, next to a clip nobody spots or labels
PRICE = prices()
SECONDS = more("habit_videos")["minutes"] * 60 / val("habit_videos")  # how long a short video is watched, taken as the length of a clip
WATCHED = (val("pew_use") / 100 * val("tiktok_minutes") + more("pew_use")["instagram"] / 100 * val("instagram_minutes")) * 60 / SECONDS  # short videos per US adult per day, TikTok and Instagram only
UPLOADS = US_SHARE * (val("tiktok_uploads") + val("youtube_uploads"))  # videos uploaded per day in the US
STORM = {k: v / more("storm1516")["days"] for k, v in (("posts", more("storm1516")["posts"]), ("views", val("storm1516")))}  # per day, the largest covert operation with a published count
BUSIEST = more("ai_accounts")["busiest_per_day"]  # posts a day by the busiest AI-only accounts; their average is one
NETWORK = more("takedown")["largest_entry"]  # accounts in the largest network a platform reported removing in one month
REMADE = 1 - np.log(1 - val("removed_five_weeks") / 100) / 35 * T_DAYS  # accounts made per account kept running for four years

usd = lambda x: "$" + count(x)
times = lambda x: (num(x) if x >= 100 else f"{x:.2g}") + " times"
share = lambda x: f"{x:.2g} times all of it" if x > 1 else pct(x)
points = lambda x: f"{x:.0f} point{'' if round(x) == 1 else 's'}"
minus = lambda x: f"{x:.1f}".replace("-", "−")


def when(cost):
    """Year the clips first cost no more than BUDGET: a past year from the listed prices, else a pair of future years at the 2025-26 rate of price cuts and at the slow rate."""
    for day, price, _ in PRICE["tested"]:
        if cost * price / PRICE["now"][1] <= BUDGET:
            return max(int(year(day)), SPOT["first"])
    gap = np.log2(cost / BUDGET)
    return tuple(max(int(year(READ) + gap * h), int(year(READ)) + 1) for h in (PRICE["halving"], SLOW))  # not this year: today's prices are today's


def size(clips, views, covert=1.0):
    """What one campaign takes today, and what that is next to each public number."""
    clips_day, views_day = covert * FACTOR[1] * clips / T_DAYS, FACTOR[1] * views / T_DAYS
    return dict(clips_day=clips_day, views_day=views_day, per_adult=views_day / P_US, viewing=views_day / P_US / WATCHED, uploads=clips_day / UPLOADS,
                accounts=clips_day / more("ai_accounts")["posts_per_day"], cost=[clips_day * T_DAYS * SECONDS * p for p in PRICE["now"]],
                posts_x=clips_day / STORM["posts"], views_x=views_day / STORM["views"])


def verdict(s, best):
    """(short answer, the limit that decides it, one sentence why) for one size()."""
    if s is None:
        return "No amount", "the ceiling on opinion", f"Only {pct(best)} of the model's runs get there, however many clips are posted. Opinion reaches its ceiling first."
    over = [k for k in ("viewing", "uploads") if s[k] > TENTH]
    if over:
        short = "Not possible" if max(s[k] for k in over) > 1 else "Out of reach"
        if over == ["uploads"]:
            return short, "uploads", (f"It would take {num(s['clips_day'])} clips a day. About {num(UPLOADS)} videos a day are uploaded in the whole country." if s["uploads"] > 1
                                      else f"One in every {1 / s['uploads']:.0f} videos uploaded in the US would have to be the campaign's, every day for four years.")
        return short, " and ".join(over), (f"Every adult would have to watch {num(s['per_adult'])} of the campaign's clips a day. Adults watch about {WATCHED:.0f} short videos a day in all." if s["viewing"] > 1
                                           else f"One in every {1 / s['viewing']:.0f} short videos Americans watch would have to be the campaign's, every day for four years.")
    cost, y = s["cost"][1], when(s["cost"][1])
    scale = (f"{times(s['posts_x'])} the daily posting" if s["posts_x"] >= 1.5 else "about the daily posting") + " of the largest covert operation with a published count"
    worst = max(s["viewing"], s["uploads"])
    close = f" At {share(worst)} of everything {'watched' if worst == s['viewing'] else 'uploaded'} in the US, it is also close to the line past which this is treated as out of reach." if worst >= TENTH / 2.5 else ""
    if isinstance(y, int):
        return f"Since {y}", "none of the five limits", f"Realism, price and accounts have not stood in the way since {y}. What is left is scale: {scale}, kept up for four years.{close}"
    span = str(y[0]) if y[0] == y[1] else f"{y[0]} to {y[1]}"
    return span, "cost", (f"The clips alone would cost {usd(cost)} at today's price, {cost / BUDGET:.2g} times what the one covert operation with a published budget spent in four years. "
                          f"If prices keep falling as they did in 2025 and 2026 that gap closes in {y[0]}; if they halve every two years, in {y[1]}. It would also be {scale}.{close}")


def outlook(need):
    """One change wanted (a scene's `need` from viz.py), at 50% and 90% confidence: the verdicts and the rows of the page's table."""
    sizes = [None if c is None or v is None else size(c, v) for c, v in zip(need["clips"], need["views"])]
    covert = [None if c is None or v is None else size(c, v, COVERT) for c, v in zip(need["clips"], need["views"])]
    best = min(need["best"].values())
    cards = [dict(zip(("verdict", "limit", "why"), verdict(s, best)), sure=sure, covert=verdict(c, best)[0]) for s, c, sure in zip(sizes, covert, (50, 90))]
    cell = lambda f: [f(s) if s else "no amount" for s in sizes]
    rows = [
        ["Clips a day", *cell(lambda s: num(s["clips_day"])), f"{num(STORM['posts'])} posts a day: the largest covert operation with a published count"],
        ["Cost of the clips, four years", *cell(lambda s: usd(s["cost"][1])), f"{usd(BUDGET)}: four years of the one covert operation with a published budget"],
        ["Accounts kept running", *cell(lambda s: f"{num(s['accounts'] / BUSIEST)} to {num(s['accounts'])}"),
         f"at {BUSIEST} posts a day each, the busiest AI accounts counted, to 1, their average. {NETWORK:,}: the largest network a platform reported removing in one month"],
        ["Share of everything uploaded in the US", *cell(lambda s: share(s["uploads"])), f"about {num(UPLOADS)} videos a day"],
        ["The campaign's clips watched, per adult per day", *cell(lambda s: num(s["per_adult"]) if s["per_adult"] >= 100 else f"{s['per_adult']:.2g}"), f"adults watch about {WATCHED:.0f} short videos a day"],
        ["Share of everything watched", *cell(lambda s: share(s["viewing"])), f"past {pct(TENTH)} is treated as out of reach"],
        ["Views a day", *cell(lambda s: num(s["views_day"])), f"{num(STORM['views'])} a day: the same operation"],
    ]
    return dict(cards=cards, rows=rows, sizes=sizes)


def page():
    """What the page shows whichever change is picked: the factor for today, the two charts, the yardsticks and their sources."""
    src = lambda key, what: dict(what=what, name=KEY[key]["item"], url=KEY[key]["url"], read=KEY[key]["verified"])
    return dict(
        factor=FACTOR, spot=SPOT, label=LABEL, budget=BUDGET, seconds=SECONDS, watched=WATCHED, uploads=UPLOADS, tenth=TENTH,
        price=dict(cheap=[(year(d), p, name) for d, p, name in PRICE["cheap"]], now=PRICE["now"], read=year(READ), halving=PRICE["halving"], slow=SLOW),
        facts=[
            f"Viewers were never good at this. Told to look for fakes, they beat guessing by {SPOT['old'][0]:.0f} to {SPOT['old'][1]:.0f} points on the face swaps and AI tools of 2020 to 2023 "
            f"and by {100 * SPOT['low']:.0f} to {100 * SPOT['high']:.0f} points on the text-to-video models of 2025 and 2026. No test of unwarned viewers of current models exists.",
            f"Platforms put their own AI label on {pct(LABEL[0])} to {pct(LABEL[2])} of AI posts in a 2026 audit.",
            f"So today the campaign has to be about {FACTOR[1]:.1f} times the clips and views worked out above ({FACTOR[0]:.1f} to {FACTOR[2]:.1f}). Perfect realism would only take that back to {1 / (1 - LABEL[1]):.1f}.",
            f"A second of AI video with sound was first listed in July 2025 at ${PRICE['cheap'][0][1]:.2f}. The cheapest listing today is ${PRICE['now'][0]:.2f}; the models that have been through viewer tests cost ${PRICE['now'][1]:.2f}.",
            f"Fake accounts are not scarce. TikTok removed {num(val('tiktok_us_fake'))} in the US in one quarter of 2026 and blocked {num(more('tiktok_us_fake')['blocked_at_signup'])} more at sign-up. "
            f"Facebook acts on about {num(val('facebook_fake_2025'))} a year. The phone check for a new account is priced at ${val('account_price_low'):.2f} to ${val('account_price_us'):.2f} in a Cambridge index.",
        ],
        notes=[
            f"Cost counts one {SECONDS:.0f}-second clip per post at ${PRICE['now'][1]:.2f} a second and nothing else: no retries, no staff, no accounts.",
            f"A viewer who spots a clip, and every view of a labelled clip, is counted as worth nothing. Studies find a label cuts belief by a quarter to a half, so this is generous to the defence.",
            f"The US is taken as {pct(US_SHARE)} of worldwide uploads. No platform publishes its US uploads.",
            f"The {pct(TENTH)} line is a judgement, not a measurement.",
            f"Future years assume prices halve every {12 * PRICE['halving']:.0f} months, as the cheapest listing did from July 2025 to today, or every {SLOW:.0f} years. Neither is a forecast.",
            f"If covert clips travel a third as far as ordinary ones, as two of the report's held-out checks suggest, clips, accounts and cost all triple. Views do not.",
        ],
        sources=[
            src("ai_accounts", "One post a day per account; 354 AI-only accounts, 43,000 posts, 4.5B views"), src("storm1516", "Largest covert operation with a published count: 175,000 posts, 274M views in 14 months"),
            src("takedown", "Largest network removed in one month: 10,134 channels"), src("hungary", "Largest confirmed covert AI-video network: 34 accounts, about 10M views"),
            dict(what="The one published budget: over $1.25M a month", name=LAKHTA["item"], url=LAKHTA["url"], read=LAKHTA["verified"]),
            src("label_tiktok", "Share of AI posts each platform labelled"), src("tiktok_uploads", "TikTok uploads a day"), src("youtube_uploads", "YouTube uploads a day"),
            src("pew_use", "Share of US adults on TikTok and Instagram"), src("tiktok_minutes", "Minutes a day on TikTok"), src("instagram_minutes", "Minutes a day of Instagram video"),
            src("habit_videos", "260 videos in under 35 minutes: about 8 seconds a video"), src("tiktok_us_fake", "TikTok US fake accounts removed"), src("facebook_fake_2025", "Facebook fake accounts acted on"),
            src("removed_five_weeks", "Half of bought fake accounts removed within five weeks"), src("account_price_us", "Price of the phone check for a new account"),
        ],
    )


if __name__ == "__main__":
    reverse = json.loads((OUT / "reverse.json").read_text())
    kinds = (("rsi", "Opinion on RSI (16% in favor today)"), ("drift", "Vote intention toward one party"))
    looks = {kind: [(s["label"], outlook(s["need"])) for s in reverse[kind]] for kind, _ in kinds}
    every = sorted((s for kind, _ in kinds for _, o in looks[kind] for s in o["sizes"] if s), key=lambda s: s["clips_day"])
    small, second = every[0], every[1]
    near = [f"{label}, {card['sure']}% sure ({share(max(s['viewing'], s['uploads']))})" for kind, _ in kinds for label, o in looks[kind] for s, card in zip(o["sizes"], o["cards"])
            if s and TENTH / 2.5 <= max(s["viewing"], s["uploads"]) <= TENTH * 2.5]
    since = [s for kind, _ in kinds for _, o in looks[kind] for s, card in zip(o["sizes"], o["cards"]) if card["verdict"].startswith("Since")]
    gaps = sorted(o["sizes"][1]["clips_day"] / o["sizes"][0]["clips_day"] for kind, _ in kinds for _, o in looks[kind] if all(o["sizes"]))
    md = ["# When could it be done?\n",
          "Each change in `out/reverse.md` needs a number of clips and views. This sets those numbers against public figures, in `data/feasible.jsonl`, "
          "and asks two things: since when, or by when, could a campaign that size be carried out, and which limit decides it. "
          "Ordinary clips in the US, posted evenly over four years. Sizing and timing only.\n",
          "## The answer\n"]
    for kind, title in kinds:
        md += [f"### {title}\n", table(["Change wanted", "To be 50% sure", "Decided by", "To be 90% sure", "Decided by", "If covert clips travel a third as far (50% / 90%)"],
                                       [[label, o["cards"][0]["verdict"], o["cards"][0]["limit"], o["cards"][1]["verdict"], o["cards"][1]["limit"], f"{o['cards'][0]['covert']} / {o['cards'][1]['covert']}"]
                                        for label, o in looks[kind]])]
    md += ["- \"Since 2025\" means no limit below has stood in the way since then. It does not mean it has been done, or that it would go unnoticed.",
           "- A span of years is when the clips would cost no more than the one published budget: the first year if prices keep falling as in 2025 and 2026, the second if they halve every two years.",
           f"- \"Out of reach\": the campaign would be more than {pct(TENTH)} of everything uploaded or watched in the US. \"Not possible\": more than all of it. "
           f"That {pct(TENTH)} line is a judgement. The cases near it: {'; '.join(near)}.",
           "- \"No amount\": the model's ceiling on opinion stops it, whatever is posted.\n",
           "## What each campaign would take today\n",
           f"Today's sizes are {FACTOR[1]:.1f} times the clips and views in `out/reverse.md`, because some viewers spot a clip and some clips get labelled (below).\n"]
    head = ["Change wanted", "Sure", "Clips a day", "Cost, four years", "Of US uploads", "Watched per adult per day", "Of all viewing", "Next to the largest on record"]
    for kind, title in kinds:
        rows = []
        for label, o in looks[kind]:
            for s, card in zip(o["sizes"], o["cards"]):
                rows.append([label, f"{card['sure']}%"] + (["no amount"] + [""] * 5 if s is None else
                            [num(s["clips_day"]), f"{usd(s['cost'][1])} ({usd(s['cost'][0])} to {usd(s['cost'][2])})", share(s["uploads"]),
                             num(s["per_adult"]) if s["per_adult"] >= 100 else f"{s['per_adult']:.2g}", share(s["viewing"]), f"{times(s['posts_x'])} its posts, {times(s['views_x'])} its views"]))
        md += [f"### {title}\n", table(head, rows)]
    md += [f"- Cost: one {SECONDS:.0f}-second clip per post at ${PRICE['now'][1]:.2f} a second, the price of the models that have been through viewer tests. "
           f"In brackets: at ${PRICE['now'][0]:.2f}, the cheapest listing, and at ${PRICE['now'][2]:.2f}, the top tier. Nothing else is counted.",
           f"- Accounts: as many as clips a day if each posts once a day, the average for the {more('ai_accounts')['accounts']} AI-only accounts in the AI Forensics count. Their busiest averaged {BUSIEST} a day. "
           f"Platforms removed {val('removed_five_weeks'):.0f}% of bought fake accounts within five weeks in a 2025 test, so about {REMADE:.0f} accounts are made for each one kept running for four years.",
           f"- The largest on record: Storm-1516 against France and Germany, {num(more('storm1516')['posts'])} posts and articles and {num(val('storm1516'))} views on X in about 14 months, "
           f"which is {num(STORM['posts'])} posts and {num(STORM['views'])} views a day. It is the largest covert operation with a published count of both.\n",
           "## The limits, one at a time\n", "### 1. Can viewers tell?\n",
           table(["Test", "Year tested", "What was faked", "Viewers' edge over guessing"], [[f"[{s['study']}]({s['url']})", str(s["year"]), s["models"], points(s["net"])] for s in sorted(SPOT["studies"], key=lambda s: s["year"])]),
           "- The edge is the share of AI clips called AI minus the share of real clips called AI (twice the accuracy minus 100 where only accuracy is given). 0 means guessing, 100 means never fooled.",
           "- The year is when the test was run, not when it was published. For Köbis and Shi it is estimated from the paper's dates.",
           f"- Viewers in every one of these tests were told fakes were present. On the 2025 and 2026 models their edge was {100 * SPOT['low']:.0f} to {100 * SPOT['high']:.0f} points, middle {100 * SPOT['mid']:.0f}. "
           f"On face swaps and earlier tools it was {SPOT['old'][0]:.0f} to {SPOT['old'][1]:.0f}.",
           f"- There is no downward trend to extend. A line through the points rises {minus(SPOT['slope'])} points a year (90% range {minus(SPOT['slope_range'][0])} to {minus(SPOT['slope_range'][1])}), "
           "which is the differences between tests, not viewers getting better. So no year can be read off for \"nobody can tell\".",
           "- The hardest model to spot in each test that names its models: " + "; ".join(f"{h['model']} {h['net']:.0f} ({h['study']})" for h in SPOT["hardest"]) + ".",
           "- What changed in 2025 is what can be faked and by whom: a whole scene with sound from a line of text, not a face swapped onto real footage by a skilled editor. "
           "Two detection researchers date the point where short clips pass for real with ordinary viewers: Lyu to 2025, and Farid, in a talk published in April 2026, to \"the last six to nine months\".",
           "- Not found: any test of current models on viewers who were not warned, which is how clips are met in a feed.\n",
           "### 2. Do platforms label it?\n",
           f"- A 2026 audit posted AI images and videos and counted the labels the platforms added themselves: Instagram {pct(LABEL[0])}, TikTok {pct(LABEL[1])}, YouTube {pct(LABEL[2])}. A 2025 round across five platforms found {val('label_2025'):.0f}%.",
           f"- Taking the middle of both: (1 − {SPOT['mid']:.2f}) × (1 − {LABEL[1]:.2f}) of views count, so a campaign needs {FACTOR[1]:.1f} times the clips and views ({FACTOR[0]:.1f} to {FACTOR[2]:.1f} across the ranges).",
           f"- If nobody could tell at all and labels stayed as they are, the factor would be {1 / (1 - LABEL[1]):.1f}. Realism is worth less than a factor of two. "
           f"Going from 50% to 90% sure takes {gaps[0]:.0f} to {gaps[-2]:.0f} times the clips for {len(gaps) - 1} of the changes and {num(gaps[-1])} times for the other.\n",
           "### 3. What does a clip cost?\n",
           table(["Date", "Cheapest listed price of a second of video with sound", "Model"], [[d, f"${p:.2f}", name] for d, p, name in PRICE["cheap"]]),
           f"- The cheapest listing fell from ${PRICE['cheap'][0][1]:.2f} to ${PRICE['now'][0]:.2f} in {12 * (year(PRICE['cheap'][-1][0]) - year(PRICE['cheap'][0][0])):.0f} months and has not moved since: "
           f"a halving every {12 * PRICE['halving']:.0f} months over the whole stretch to today.",
           "- Today's cheapest listing is the same order as renting the hardware (a hardware vendor's worked examples: $0.06 to $0.48 for a clip of about five seconds on open models), so further falls should be slower. That is why the second year in each span uses a halving every two years.",
           f"- The yardstick is {usd(BUDGET)}: four years at over {usd(LAKHTA['value'])} a month, the budget of the operation behind the Internet Research Agency in 2016, the only covert operation with a published budget. It paid for staff and operations, not generated video.\n",
           "### 4. Are there enough fake accounts?\n",
           f"- TikTok removed {num(val('tiktok_us_fake'))} fake accounts in the US in the second quarter of 2026 and blocked {num(more('tiktok_us_fake')['blocked_at_signup'])} more at sign-up.",
           f"- Facebook acted on about {num(val('facebook_fake_2025'))} fake accounts in 2025. Meta estimates under {more('meta_fake_share')['share']}% of daily users across its apps are fake.",
           f"- Bad bots were {val('bad_bots_2019'):.0f}% of web traffic in 2019 and {val('bad_bots_2025'):.0f}% in 2025 (one security vendor's yearly report).",
           f"- The phone check for a new account is priced at ${val('account_price_low'):.2f} (world average) to ${val('account_price_us'):.2f} (US number) in a Cambridge price index.",
           f"- The campaigns marked \"Since\" above need {num(min(s['accounts'] for s in since) / BUSIEST)} to {num(max(s['accounts'] for s in since))} accounts kept running at once. "
           f"Supply is not the limit. Survival is: the largest network a platform reported removing in one month had {NETWORK:,} channels, "
           f"and the largest confirmed covert AI-video network so far had {val('hungary')} accounts.\n",
           "### 5. How much of everything uploaded and watched?\n",
           f"- Uploads: TikTok says over {num(val('tiktok_uploads'))} a day worldwide and YouTube over {num(val('youtube_uploads'))}. At {pct(US_SHARE)} for the US that is about {num(UPLOADS)} a day.",
           f"- Viewing: {val('pew_use')}% of US adults use TikTok for {val('tiktok_minutes')} minutes a day and {more('pew_use')['instagram']}% watch {val('instagram_minutes')} minutes of Instagram video. "
           f"At {SECONDS:.0f} seconds a video that is about {WATCHED:.0f} short videos per adult per day. Shorts and Facebook would add to it.",
           "- This limit does not move with time. It is the one that rules out the large changes.\n",
           "## What this does not say\n",
           f"- Not that any of it has happened. The smallest campaign here posts about as much a day as the largest covert operation with a published count, draws {times(small['views_x'])} its views, "
           f"and runs more than three times as long. The others are {times(second['posts_x'])} its posting or more.",
           f"- Not that it would go unnoticed. Platforms report removing networks of the size the middle rows need: {NETWORK:,} channels in one month's entry of one bulletin.",
           "- Not when platforms would catch it. That depends on enforcement, which these numbers do not predict.",
           "- The model behind the clip counts still has nothing pushing back, and its numbers for an opinion on RSI have no real-world check.\n",
           "## What is assumed\n"] + [f"- {n}" for n in page()["notes"]] + ["\nNo machine-learning model was run. The numbers are arithmetic on `out/reverse.json` and `data/feasible.jsonl`.\n"]
    (OUT / "feasible.md").write_text("\n".join(md))
    (OUT / "feasible.json").write_text(json.dumps(dict(shared={k: v for k, v in page().items() if k not in ("sources",)},
                                                       changes={kind: [dict(label=label, cards=o["cards"], sizes=o["sizes"]) for label, o in looks[kind]] for kind, _ in kinds}), indent=1))
    print((OUT / "feasible.md").read_text())
