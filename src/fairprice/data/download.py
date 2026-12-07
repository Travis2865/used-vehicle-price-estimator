"""Get the Kaggle 'US Used cars dataset' (3M CarGurus listings, Sept 2020) into data/raw.

Order of attempts:
  1. CSV or zip already in data/raw  -> nothing to do
  2. kagglehub (pip install kagglehub; needs a Kaggle account token for some datasets)
  3. kaggle CLI   (kaggle datasets download -d ananaymital/us-used-cars-dataset)
  4. print manual instructions
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..config import LOG, P


def _already(cfg) -> bool:
    raw = P(cfg, "raw_dir")
    return any(raw.rglob(cfg["data"]["csv_name"])) or any(raw.glob("*.zip"))


def download(cfg: dict) -> None:
    raw = P(cfg, "raw_dir")
    if _already(cfg):
        LOG.info("Dataset already present in %s", raw)
        return
    ds = cfg["data"]["kaggle_dataset"]
    try:
        import kagglehub
        LOG.info("Downloading %s with kagglehub (≈2.3 GB zip, ≈10 GB CSV) ...", ds)
        path = Path(kagglehub.dataset_download(ds))
        hits = list(path.rglob(cfg["data"]["csv_name"]))
        if hits:
            dst = raw / cfg["data"]["csv_name"]
            LOG.info("Copying %s -> %s", hits[0], dst)
            shutil.copy2(hits[0], dst)
            return
    except Exception as e:  # noqa: BLE001
        LOG.warning("kagglehub download failed (%s). Trying the kaggle CLI ...", e)
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d", ds, "-p", str(raw)], check=True)
        return
    except Exception as e:  # noqa: BLE001
        LOG.warning("kaggle CLI failed (%s).", e)
    msg = f"""
    ------------------------------------------------------------------
    Could not download automatically. Do this once by hand:
      1. Sign in at https://www.kaggle.com
      2. Open https://www.kaggle.com/datasets/{ds}
      3. Click Download (≈2.3 GB zip)
      4. Move the zip (or the extracted used_cars_data.csv) into:
         {raw}
    Then re-run:  python run_all.py
    ------------------------------------------------------------------"""
    LOG.error(msg)
    raise SystemExit(1)
