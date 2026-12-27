"""Fetch NASA POWER daily weather for a Thar-desert point ONCE and commit the CSV (PLAN 4.1 R).

The app never calls the network at run time. When data/power_thar.csv exists,
sentinel_world.config derives the climate parameters (diurnal temperature range,
humidity mean and range) from it; otherwise the defaults in params.yaml are used.
Real weather sets climate parameters only. Worms are fictional: no real data labels them.

Check the NASA POWER terms of use before committing the file (see data/README.md).
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAT, LON = 26.92, 70.90          # near Jaisalmer, Thar desert
START, END = "20230101", "20231231"
URL = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters=T2M_MAX,T2M_MIN,RH2M,WS2M"
       f"&community=RE&longitude={LON}&latitude={LAT}&start={START}&end={END}&format=JSON")


def main() -> None:
    try:
        with urllib.request.urlopen(URL, timeout=60) as r:
            d = json.load(r)
    except Exception as e:  # pragma: no cover - network
        print(f"fetch failed ({e}); params.yaml defaults stay in use")
        sys.exit(1)
    p = d["properties"]["parameter"]
    days = sorted(p["T2M_MAX"])
    out = ROOT / "data" / "power_thar.csv"
    lines = [f"# Source: NASA POWER daily point API, lat {LAT} lon {LON}, {START}-{END}. See data/README.md for licence.",
             "date,T2M_MAX,T2M_MIN,RH2M,WS2M"]
    lines += [f"{k},{p['T2M_MAX'][k]},{p['T2M_MIN'][k]},{p['RH2M'][k]},{p['WS2M'][k]}" for k in days]
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(days)} days)")


if __name__ == "__main__":
    main()
