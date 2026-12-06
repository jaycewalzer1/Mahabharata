"""Pack the census tract centres into the small binary file the visualization embeds.

Input: the Census Bureau's 2020 centres of population by tract (one row per tract:
state, county, tract, residents, latitude, longitude). Output: data/geo/tracts.bin,
three little-endian uint16 per tract: x and y inside BOX (y down) and residents.

Run isolated, since it reads a downloaded file:  uv run python -I geo.py
"""
import csv
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOX = (-126.0, 23.5, -65.5, 50.5)  # west, south, east, north; the same box as the night image
SKIP = {"02", "15", "72"}          # Alaska, Hawaii, Puerto Rico: outside the image

src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "geo" / "census" / "CenPop2020_Mean_TR.txt"
west, south, east, north = BOX
out, people, everyone = bytearray(), 0, 0
with open(src, encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        pop, lat, lon = int(row["POPULATION"]), float(row["LATITUDE"]), float(row["LONGITUDE"])
        everyone += pop
        if row["STATEFP"] in SKIP or pop == 0 or not (west < lon < east and south < lat < north):
            continue
        out += struct.pack("<HHH", round((lon - west) / (east - west) * 65535), round((north - lat) / (north - south) * 65535), min(pop, 65535))
        people += pop
(HERE / "data" / "geo" / "tracts.bin").write_bytes(out)
print(f"{len(out) // 6:,} tracts, {people:,} residents of {everyone:,} in the file")
