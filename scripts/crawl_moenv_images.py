"""Download MOENV air-quality station camera frames (public site airtw.moenv.gov.tw).

MOENV keeps roughly the last 13-14 months online (2024 frames return 404 as of 2026-11-22), so this
fetches what is still available for an out-of-year test set. Idempotent and resumable: existing files
are skipped, every request is appended to a log CSV, one request at a time with a pause.

URL pattern (the one used for the 2024 frames):
  https://airtw.moenv.gov.tw/AirSitePic/{YYYYMMDD}/{station}-{YYYYMMDD}{HH}00.jpg
Saved as <out>/<station>/<station>_<YYYYMMDD>_<HH>00.jpg (the naming used in the 2024 dataset).

Usage:
  python scripts/crawl_moenv_images.py --out <dir> --start 2025-10-01 --end 2026-11-21 \
      --stations 037 041 049 052 075 --hours 7-17
"""
import argparse
import csv
import datetime as dt
import os
import time
import urllib.error
import urllib.request

URL = "https://airtw.moenv.gov.tw/AirSitePic/{d}/{s}-{d}{h:02d}00.jpg"
UA = "Mozilla/5.0 (research crawler; low rate)"


def fetch(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, "", b""
    except Exception as e:  # network error: report, caller retries later
        return -1, type(e).__name__, b""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--stations", nargs="+", default=["037", "041", "049", "052", "075"])
    ap.add_argument("--hours", default="7-17")
    ap.add_argument("--pause", type=float, default=0.3)
    a = ap.parse_args()

    h0, h1 = (int(x) for x in a.hours.split("-"))
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "crawl_log.csv")
    new_log = not os.path.exists(log_path)
    n_ok = n_skip = n_miss = n_err = 0
    with open(log_path, "a", newline="") as lf:
        log = csv.writer(lf)
        if new_log:
            log.writerow(["utc_time", "station", "date", "hour", "status", "bytes", "url"])
        day = start
        while day <= end:
            d = day.strftime("%Y%m%d")
            for s in a.stations:
                sdir = os.path.join(a.out, s)
                os.makedirs(sdir, exist_ok=True)
                for h in range(h0, h1 + 1):
                    path = os.path.join(sdir, f"{s}_{d}_{h:02d}00.jpg")
                    if os.path.exists(path) and os.path.getsize(path) > 0:
                        n_skip += 1
                        continue
                    url = URL.format(d=d, s=s, h=h)
                    status, ctype, body = fetch(url)
                    ok = status == 200 and ctype.startswith("image") and len(body) > 0
                    if ok:
                        tmp = path + ".part"
                        with open(tmp, "wb") as f:
                            f.write(body)
                        os.replace(tmp, path)  # atomic: no half-written jpg on a crash
                        n_ok += 1
                    elif status == 404:
                        n_miss += 1
                    else:
                        n_err += 1
                    log.writerow([dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                  s, d, h, status, len(body), url])
                    lf.flush()
                    time.sleep(a.pause)
            print(f"{d} done | ok {n_ok} skip {n_skip} 404 {n_miss} err {n_err}", flush=True)
            day += dt.timedelta(days=1)
    print(f"FINISHED ok {n_ok} skip {n_skip} 404 {n_miss} err {n_err}", flush=True)


if __name__ == "__main__":
    main()
