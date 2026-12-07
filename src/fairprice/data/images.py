"""Download each listing's main photo (CarGurus CDN) for the image subset.

* Tries the 1024x768 variant of the 2020 thumbnail URL first, then the original.
* Saves a resized JPEG per listing: data/images/<listing_id>.jpg
* Probes ~300 URLs first; if almost none work (dead links), it stops early and
  records that, so the rest of the pipeline runs without photos instead of
  waiting through tens of thousands of timeouts.
* Flags stock "photo coming soon" placeholders: identical bytes shared by many listings.
"""
from __future__ import annotations

import hashlib
import io
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import LOG, P, save_df, save_json

_SIZE_RE = re.compile(r"-(\d+)x(\d+)(\.(?:jpe?g|png|webp))$", re.I)
_local = threading.local()


def _session(workers: int):
    s = getattr(_local, "s", None)
    if s is None:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        s = requests.Session()
        retry = Retry(total=2, backoff_factor=0.4, status_forcelist=[429, 500, 502, 503, 504])
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=workers))
        s.mount("http://", HTTPAdapter(max_retries=retry, pool_maxsize=workers))
        s.headers["User-Agent"] = "Mozilla/5.0 (university ML course project; used-car price research)"
        _local.s = s
    return s


def url_variants(url: str, cfg: dict) -> list[str]:
    out = []
    if cfg["image"]["try_high_res"] and _SIZE_RE.search(url):
        out.append(_SIZE_RE.sub(f"-{cfg['image']['high_res_size']}\\3", url))
    out.append(url)
    return list(dict.fromkeys(out))


def _fetch(url: str, cfg: dict) -> tuple[bytes | None, str]:
    if url.startswith("file://"):
        p = Path(url[7:])
        return (p.read_bytes(), "200") if p.exists() else (None, "404")
    try:
        r = _session(cfg["image"]["download_workers"]).get(url, timeout=cfg["image"]["timeout_s"])
        if r.status_code == 200 and r.content and len(r.content) > 500:
            return r.content, "200"
        return None, str(r.status_code)
    except Exception as e:  # noqa: BLE001
        return None, type(e).__name__


def _download_one(listing_id: str, url: str, out_dir: Path, cfg: dict) -> dict:
    from PIL import Image
    dst = out_dir / f"{listing_id}.jpg"
    rec = {"listing_id": listing_id, "url": url, "status": "", "url_used": "", "md5": "", "w": 0, "h": 0}
    if dst.exists() and dst.stat().st_size > 0:
        b = dst.read_bytes()
        rec.update(status="ok", url_used="cached", md5=hashlib.md5(b).hexdigest())
        try:
            with Image.open(io.BytesIO(b)) as im:
                rec["w"], rec["h"] = im.size
        except Exception:  # noqa: BLE001
            pass
        return rec
    last = ""
    for u in url_variants(url, cfg):
        data, code = _fetch(u, cfg)
        last = code
        if data is None:
            continue
        try:
            with Image.open(io.BytesIO(data)) as im:
                im = im.convert("RGB")
                w, h = im.size
                if min(w, h) < 40:
                    last = "too_small"
                    continue
                im.thumbnail((cfg["image"]["max_side"], cfg["image"]["max_side"]))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=90)
            b = buf.getvalue()
            dst.write_bytes(b)
            rec.update(status="ok", url_used=u, md5=hashlib.md5(b).hexdigest(), w=w, h=h)
            return rec
        except Exception as e:  # noqa: BLE001
            last = f"decode:{type(e).__name__}"
    rec["status"] = f"fail:{last}"
    return rec


def select_image_subset(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    has = df[df["main_picture_url"].notna()]
    n = min(cfg["image"]["n_image_listings"], len(has))
    return has.sample(n=n, random_state=cfg["data"]["seed"])[["listing_id", "main_picture_url", "split"]]


def _run(jobs: list[tuple[str, str]], out_dir: Path, cfg: dict) -> list[dict]:
    recs = []
    workers = cfg["image"]["download_workers"]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_one, lid, url, out_dir, cfg) for lid, url in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            recs.append(f.result())
            if i % 1000 == 0 or i == len(futs):
                ok = sum(r["status"] == "ok" for r in recs)
                LOG.info("  photos: %d/%d processed, %d ok (%.1f%%)", i, len(futs), ok, 100 * ok / i)
    return recs


def download_images(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    out_dir = P(cfg, "image_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = select_image_subset(df, cfg)
    jobs = list(zip(sub["listing_id"].astype(str), sub["main_picture_url"].astype(str)))
    LOG.info("Image subset: %d listings with a photo URL (of %d).", len(jobs), len(df))

    probe_n = min(300, len(jobs))
    recs = _run(jobs[:probe_n], out_dir, cfg)
    probe_ok = np.mean([r["status"] == "ok" for r in recs]) if recs else 0.0
    LOG.info("Probe: %.1f%% of the first %d photo URLs downloaded.", 100 * probe_ok, probe_n)
    aborted = False
    if probe_ok < 0.02:
        LOG.warning("Photo URLs look dead (<2%% success). Skipping the rest; image experiments will be "
                    "reported as unavailable. The web app still scores uploaded photos zero-shot.")
        aborted = True
        recs += [{"listing_id": lid, "url": url, "status": "skipped_dead_urls", "url_used": "", "md5": "",
                  "w": 0, "h": 0} for lid, url in jobs[probe_n:]]
    else:
        recs += _run(jobs[probe_n:], out_dir, cfg)

    man = pd.DataFrame(recs)
    ok = man["status"] == "ok"
    counts = man.loc[ok, "md5"].value_counts()
    dupes = set(counts[counts >= cfg["image"]["placeholder_min_dupes"]].index)
    man["placeholder"] = man["md5"].isin(dupes) & ok
    man["usable"] = ok & ~man["placeholder"]
    man = man.merge(sub[["listing_id", "split"]].astype({"listing_id": str}), on="listing_id", how="left")
    save_df(man, P(cfg, "processed_dir", "image_manifest"))

    fail_codes = man.loc[~ok, "status"].value_counts().head(8).to_dict()
    hi_res = float((man.loc[ok, "url_used"] != man.loc[ok, "url"]).mean()) if ok.any() else 0.0
    stats = {"attempted": int(len(man)), "downloaded": int(ok.sum()), "placeholders": int(man["placeholder"].sum()),
             "usable": int(man["usable"].sum()), "usable_rate": float(man["usable"].mean()) if len(man) else 0.0,
             "probe_success": float(probe_ok), "aborted_dead_urls": aborted, "top_failure_codes": fail_codes,
             "share_high_res": hi_res,
             "median_original_width": float(man.loc[ok, "w"].median()) if ok.any() else None,
             "usable_by_split": man[man["usable"]]["split"].value_counts().to_dict()}
    save_json(stats, P(cfg, "processed_dir", "image_stats.json"))
    LOG.info("Photos usable: %d / %d (placeholders removed: %d)", stats["usable"], stats["attempted"], stats["placeholders"])
    return man
