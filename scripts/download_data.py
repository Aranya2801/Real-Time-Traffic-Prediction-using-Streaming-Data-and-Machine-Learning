"""Fetch PEMS04 / PEMS08 from the ASTGCN repository (Guo et al., AAAI 2019).

    python scripts/download_data.py            # both, ~50 MB
    python scripts/download_data.py PEMS08
"""
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/Davidham3/ASTGCN/master/data"


def fetch(name: str, root: Path = Path("data/raw")) -> None:
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    for fname in (f"{name.lower()}.npz", "distance.csv"):
        dest = out / fname
        if dest.exists():
            print(f"  {dest} already there")
            continue
        print(f"  downloading {name}/{fname}")
        urllib.request.urlretrieve(f"{BASE}/{name}/{fname}", dest)


if __name__ == "__main__":
    for n in sys.argv[1:] or ["PEMS08", "PEMS04"]:
        fetch(n.upper())
