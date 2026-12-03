"""Download CC0 Western paintings from the Cleveland Museum of Art Open Access API.

Used only as an outside test set (never for training): does a model trained on The
Met's photographs still date paintings photographed by another museum?

Same filters as the Met selection: painting, CC0 with an image, created 1400-1930,
date range of 50 years or less. Writes data/cleveland.csv and images_cleveland/<id>.png
(short side 256 px, PNG). Polite: one request at a time, honest User-Agent, resume.
"""
import csv
import io
import json
import time
import urllib.parse
from pathlib import Path

from PIL import Image

import download  # reuses fetch(), fetch_with_backoff() and resize_short_side()

ROOT = Path(__file__).resolve().parent
API = "https://openaccess-api.clevelandart.org/api/artworks/"
DEPARTMENTS = ["European Painting and Sculpture", "Modern European Painting and Sculpture",
               "American Painting and Sculpture"]


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


def list_records(department, sleep):
    records, skip = [], 0
    while True:
        params = {"type": "Painting", "cc0": 1, "has_image": 1, "created_after": 1399, "created_before": 1931,
                  "department": department, "limit": 100, "skip": skip}
        query = urllib.parse.urlencode(params, quote_via=urllib.parse.quote)  # spaces as %20, kept by fetch()
        status, ctype, body = download.fetch_with_backoff(API + "?" + query, sleep, log)
        if status != 200:
            raise RuntimeError(f"listing failed with status {status}")
        page = json.loads(body)["data"]
        records += page
        if len(page) < 100:
            return records
        skip += 100


def main(sleep=0.7):
    out_dir = ROOT / "images_cleveland"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for dep in DEPARTMENTS:
        recs = list_records(dep, sleep)
        log(f"{dep}: {len(recs)} records")
        for r in recs:
            b, e = r.get("creation_date_earliest"), r.get("creation_date_latest")
            web = (r.get("images") or {}).get("web") or {}
            if b is None or e is None or not web.get("url") or r.get("share_license_status") != "CC0":
                continue
            if e < b or e - b > 50 or b < 1400 or e > 1930:
                continue
            creators = r.get("creators") or []
            rows.append({"cma_id": r["id"], "department": dep, "title": r.get("title", ""),
                         "artist": creators[0].get("description", "") if creators else "",
                         "begin": b, "end": e, "year": (b + e) / 2, "span": e - b,
                         "technique": r.get("technique", ""), "url": web["url"]})
    log(f"{len(rows)} paintings pass the filters")
    with open(ROOT / "data" / "cleveland.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k, row in enumerate(rows, 1):
        path = out_dir / f"{row['cma_id']}.png"
        if path.exists():
            continue
        status, ctype, body = download.fetch_with_backoff(row["url"], sleep, log)
        if status != 200 or not ctype.startswith("image"):
            log(f"  failed {row['cma_id']}: status {status}")
            continue
        img = Image.open(io.BytesIO(body)).convert("RGB")
        tmp = out_dir / f"{row['cma_id']}.png.part"
        download.resize_short_side(img).save(tmp, format="PNG")
        tmp.rename(path)
        if k % 100 == 0:
            log(f"{k}/{len(rows)} images")
    log("finished")


if __name__ == "__main__":
    main()
