"""The short video: the +5 point RSI case worked backwards, one equation at a time, over the run on the map.

Fills viz/short.html with the numbers viz.py saved (out/page.json), then films it frame by frame in headless Chrome
(viz/capture.mjs) and encodes with ffmpeg. Needs Chrome, node and ffmpeg, and the network for the fonts and MathJax.

  uv run python short.py                 -> out/short.mp4 (1080 x 1920, 30 fps, no sound)
  uv run python short.py --stills 2,8,30 -> out/short_stills/*.png, to check single moments
"""
import argparse
import base64
import json
import os
import pathlib
import subprocess
import tempfile

from run import OUT

HERE = pathlib.Path(__file__).parent
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
PORT = 9334
PER_DRAW = 40_000   # videos simulated for each setting of the unknowns (run.py)
SCORE = (7, 10)     # held-out checks hit, REPORT section 8


def build():
    data = json.loads((OUT / "page.json").read_text())
    facts = dict(videos=data["math"]["draws"] * PER_DRAW, per_draw=PER_DRAW,
                 figures=sum(len(p.read_text().splitlines()) for p in (HERE / "data").glob("*.jsonl")), hits=SCORE[0], checks=SCORE[1])
    page = (HERE / "viz" / "short.html").read_text()
    for mark, value in (("__DATA__", json.dumps(data, separators=(",", ":"))), ("__FACTS__", json.dumps(facts)),
                        ("__TRACTS__", base64.b64encode((HERE / "data" / "geo" / "tracts.bin").read_bytes()).decode()),
                        ("__MAP__", base64.b64encode((HERE / "data" / "geo" / "nasa" / "us_night.jpg").read_bytes()).decode())):
        assert page.count(mark) == 1, mark
        page = page.replace(mark, value)
    (OUT / "short.html").write_text(page)
    return OUT / "short.html"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", help="comma-separated times in seconds; writes PNGs and no video")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    url = build().as_uri()
    with tempfile.TemporaryDirectory() as profile:
        chrome = subprocess.Popen([CHROME, "--headless=new", f"--user-data-dir={profile}", f"--remote-debugging-port={PORT}", "--window-size=1080,1920",
                                   "--hide-scrollbars", "--force-device-scale-factor=1", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if args.stills:
                (OUT / "short_stills").mkdir(exist_ok=True)
                job = ["stills", str(OUT / "short_stills"), args.stills]
            else:
                job = ["video", str(OUT / "short.mp4"), str(args.fps)]
            subprocess.run(["node", str(HERE / "viz" / "capture.mjs"), url, str(PORT), *job], check=True)
        finally:
            chrome.terminate()
            chrome.wait()
