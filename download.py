"""Download Met Open Access images for the painting-dating project.

Reads data/selected.csv (column object_id), fetches each object's record from the
Met Collection API, downloads primaryImageSmall, resizes it so the short side is
256 px and stores it as lossless PNG in images/<object_id>.png.

Polite by design: one request at a time, a pause between requests, an honest
User-Agent, automatic resume (existing files are skipped), and a long back-off
when the server answers 403/429. Never tries to get around the bot protection.

Usage:  python download.py [--sleep 0.6]
"""
import argparse
import csv
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
API = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{}"
UA = {"User-Agent": "mgsc673-student-project/1.0 (academic, non-commercial; python-urllib)"}
SHORT_SIDE = 256


def fetch(url, sleep):
    """Return (status, content_type, body). Sleeps before every request."""
    time.sleep(sleep)
    url = urllib.parse.quote(url, safe=":/?=&%")  # some image file names contain spaces
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", "") if e.headers else "", b""
    except Exception as e:  # network error: report as status 0
        return 0, str(e), b""


def fetch_with_backoff(url, sleep, log):
    """Retry on 403/429/5xx/network errors with growing pauses (2, 5, 10, 20 min)."""
    for wait_min in [0, 2, 5, 10, 20]:
        if wait_min:
            log(f"  back-off {wait_min} min before retrying {url}")
            time.sleep(wait_min * 60)
        status, ctype, body = fetch(url, sleep)
        if status == 200 or status == 404 or (status and 400 <= status < 500 and status not in (403, 429)):
            return status, ctype, body
        log(f"  status {status} ({ctype[:80]}) for {url}")
    return status, ctype, body


def resize_short_side(img, short=SHORT_SIDE):
    w, h = img.size
    scale = short / min(w, h)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep", type=float, default=0.6)
    ap.add_argument("--list", default=str(ROOT / "data" / "selected.csv"))
    args = ap.parse_args()

    out_dir = ROOT / "images"
    out_dir.mkdir(exist_ok=True)
    meta_path = ROOT / "data" / "image_meta.jsonl"
    fail_path = ROOT / "data" / "download_failures.jsonl"
    log_path = ROOT / "data" / "download.log"

    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    with open(args.list) as f:
        ids = [int(r["object_id"]) for r in csv.DictReader(f)]
    todo = [i for i in ids if not (out_dir / f"{i}.png").exists()]
    log(f"{len(ids)} selected, {len(ids) - len(todo)} already downloaded, {len(todo)} to do")

    t0 = time.time()
    for k, oid in enumerate(todo, 1):
        status, ctype, body = fetch_with_backoff(API.format(oid), args.sleep, log)
        if status != 200 or not ctype.startswith("application/json"):
            with open(fail_path, "a") as f:
                f.write(json.dumps({"object_id": oid, "stage": "api", "status": status}) + "\n")
            continue
        rec = json.loads(body)
        url = rec.get("primaryImageSmall") or ""
        if not url:
            with open(fail_path, "a") as f:
                f.write(json.dumps({"object_id": oid, "stage": "no_image", "status": status}) + "\n")
            continue
        status, ctype, body = fetch_with_backoff(url, args.sleep, log)
        if status != 200 or not ctype.startswith("image"):
            with open(fail_path, "a") as f:
                f.write(json.dumps({"object_id": oid, "stage": "image", "status": status, "ctype": ctype}) + "\n")
            continue
        try:
            img = Image.open(io.BytesIO(body)).convert("RGB")
        except Exception as e:
            with open(fail_path, "a") as f:
                f.write(json.dumps({"object_id": oid, "stage": "decode", "error": str(e)}) + "\n")
            continue
        orig_w, orig_h = img.size
        tmp = out_dir / f"{oid}.png.part"
        resize_short_side(img).save(tmp, format="PNG")
        tmp.rename(out_dir / f"{oid}.png")
        with open(meta_path, "a") as f:
            f.write(json.dumps({"object_id": oid, "url": url, "orig_w": orig_w, "orig_h": orig_h,
                                "artistULAN_URL": rec.get("artistULAN_URL", ""),
                                "constituents": [c.get("name") for c in (rec.get("constituents") or [])]}) + "\n")
        if k % 50 == 0:
            rate = k / (time.time() - t0)
            log(f"{k}/{len(todo)} done, {rate:.2f} obj/s, ETA {(len(todo) - k) / rate / 60:.0f} min")
    log("finished")


if __name__ == "__main__":
    main()
