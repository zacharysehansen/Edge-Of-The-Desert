"""Download PAG 2015 LiDAR tiles under the screen, compress them to LAZ, and copy them to Box.

The tiles come from the UA Libraries Geospatial Data Repository, which is restricted to
UA affiliates: log in there in a browser and save its cookies (name=value per line) to a file.

    python scripts/fetch_pag_lidar.py COOKIE_FILE [--dest box:PAG_LiDAR_2015]

Tiles are kept as LAZ in data/raw/lidar/pag2015/. Re-running skips tiles already done, so
an expired session can be fixed with a new cookie and a second run.
"""
import argparse
import http.client
import json
import subprocess
import sys
import time
import tomllib
import urllib.request
from http.cookiejar import Cookie, CookieJar
from pathlib import Path

import laspy

ROOT = Path(__file__).resolve().parent.parent
INDEX_URL = "https://ual-geodata-files.s3.us-west-2.amazonaws.com/PAG/2015/Lidar_2015.geojson"
HOST = "geodata.lib.arizona.edu"


def screen_box():
    layout = tomllib.loads((ROOT / "config/layouts/tucson_basin.toml").read_text())
    v = layout["valley"]
    return v["west"], v["east"], v["south"], v["north"]


def tiles_under(box):
    west, east, south, north = box
    with urllib.request.urlopen(INDEX_URL) as r:
        index = json.load(r)
    urls = []
    for f in index["features"]:
        pts = [p for ring in f["geometry"]["coordinates"] for p in ring]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if min(xs) < east and max(xs) > west and min(ys) < north and max(ys) > south:
            urls.append(f["properties"]["downloadUrl"])
    return sorted(urls)


def opener_with(cookie_text):
    """cookie_text: one name=value per line, or a bare _app_session value."""
    jar = CookieJar()
    for line in cookie_text.splitlines():
        line = line.strip()
        if not line:
            continue
        name, value = line.split("=", 1) if "=" in line.split("%")[0] else ("_app_session", line)
        jar.set_cookie(Cookie(0, name, value, None, False, HOST, False, False,
                              "/", True, True, None, False, None, None, {}))
    # The site renews the session cookie on each response; the jar keeps the newest one.
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def download(opener, url, path, attempts=5):
    """Retry dropped or timed-out connections; give up after `attempts` tries."""
    for attempt in range(1, attempts + 1):
        try:
            return download_once(opener, url, path)
        except (OSError, http.client.HTTPException) as e:  # URLError and timeouts are OSErrors
            path.with_suffix(".part").unlink(missing_ok=True)
            if attempt == attempts:
                raise
            print(f"  retry {attempt} for {path.name}: {e}", flush=True)
            time.sleep(15 * attempt)


def download_once(opener, url, path):
    part = path.with_suffix(".part")
    with opener.open(url, timeout=600) as r, open(part, "wb") as out:
        if r.read(4) != b"LASF":  # a login page instead of LAS data: the session has run out
            part.unlink(missing_ok=True)
            return False
        out.write(b"LASF")
        while chunk := r.read(1 << 22):
            out.write(chunk)
    part.rename(path)
    return True


def compress(las_path, laz_path):
    las = laspy.read(las_path)
    las.write(laz_path, laz_backend=laspy.LazBackend.LazrsParallel)
    with laspy.open(laz_path) as check:
        if check.header.point_count != las.header.point_count:
            raise RuntimeError(f"{laz_path.name}: point count changed in compression")
    las_path.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cookie_file", type=Path)
    ap.add_argument("--dest", default="box:PAG_LiDAR_2015")
    ap.add_argument("--out", type=Path, default=ROOT / "data/raw/lidar/pag2015")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    opener = opener_with(args.cookie_file.read_text().strip())
    urls = tiles_under(screen_box())
    print(f"{len(urls)} tiles under the screen", flush=True)

    failures = 0
    for i, url in enumerate(urls, 1):
        name = url.rsplit("/", 1)[1]
        laz = args.out / name.replace(".las", ".laz")
        if not laz.exists():
            las = args.out / name
            try:
                fetched = download(opener, url, las)
            except (OSError, http.client.HTTPException) as e:  # retries exhausted; a re-run tries again
                print(f"FAIL {name}: {e}", flush=True)
                failures += 1
                continue
            if not fetched:
                print(f"Session cookie was not accepted at {name}; log in again, save a new cookie, re-run.")
                sys.exit(1)
            try:
                compress(las, laz)
            except Exception as e:  # keep going; a re-run retries this tile
                print(f"FAIL {name}: {e}", flush=True)
                laz.unlink(missing_ok=True)
                failures += 1
                continue
        print(f"[{i}/{len(urls)}] {laz.name} {laz.stat().st_size / 1e6:.0f} MB", flush=True)

    print("Uploading to", args.dest, flush=True)
    subprocess.run(["rclone", "copy", str(args.out), args.dest, "--include", "*.laz",
                    "--transfers", "4", "--stats-one-line", "--stats", "60s", "-v"], check=True)
    subprocess.run(["rclone", "check", str(args.out), args.dest, "--include", "*.laz",
                    "--one-way"], check=True)
    print(f"done; {failures} tiles failed, re-run to retry them" if failures else "done; all tiles on Box")


if __name__ == "__main__":
    main()
