"""Configuration loading and small shared utilities (paths, IO, logging, device)."""
from __future__ import annotations

import copy
import json
import logging
import os
import sys
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("fairprice")


def setup_logging(level: int = logging.INFO) -> None:
    if LOG.handlers:
        return
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
    LOG.addHandler(h)
    LOG.setLevel(level)


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, smoke: bool = False) -> dict:
    """Read config.toml. With smoke=True, apply the [smoke] overrides."""
    path = Path(path) if path else ROOT / "config.toml"
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    smoke_over = cfg.pop("smoke", {})
    cfg["synthetic"] = False
    if smoke:
        cfg = _deep_merge(cfg, smoke_over)
        cfg["synthetic"] = bool(smoke_over.get("synthetic", True))
    cfg["smoke"] = smoke
    # resolve paths
    cfg["paths"] = {k: str((ROOT / v).resolve()) for k, v in cfg["paths"].items()}
    for p in cfg["paths"].values():
        Path(p).mkdir(parents=True, exist_ok=True)
    return cfg


def P(cfg: dict, key: str, *parts: str) -> Path:
    """Path helper: P(cfg, 'processed_dir', 'listings.parquet')."""
    return Path(cfg["paths"][key]).joinpath(*parts)


# ----------------------------------------------------------------- IO helpers
def has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False


def save_df(df: pd.DataFrame, path: Path) -> Path:
    """Save as parquet if pyarrow is installed, otherwise pickle (same stem)."""
    path = Path(path)
    if has_pyarrow():
        out = path.with_suffix(".parquet")
        df.to_parquet(out, index=False)
    else:
        out = path.with_suffix(".pkl")
        df.to_pickle(out)
    return out


def load_df(path: Path) -> pd.DataFrame:
    path = Path(path)
    for suf in (".parquet", ".pkl"):
        cand = path.with_suffix(suf)
        if cand.exists():
            return pd.read_parquet(cand) if suf == ".parquet" else pd.read_pickle(cand)
    raise FileNotFoundError(f"No parquet/pickle found for {path}")


def df_exists(path: Path) -> bool:
    path = Path(path)
    return path.with_suffix(".parquet").exists() or path.with_suffix(".pkl").exists()


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return str(o)
        return super().default(o)


def save_json(obj, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=NpEncoder)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# -------------------------------------------------------------- misc helpers
def torch_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@contextmanager
def timer(name: str, store: dict | None = None):
    t0 = time.perf_counter()
    LOG.info("▶ %s ...", name)
    yield
    dt = time.perf_counter() - t0
    LOG.info("✔ %s done in %.1fs", name, dt)
    if store is not None:
        store[name] = round(dt, 2)


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": sys.platform,
            "pandas": pd.__version__, "numpy": np.__version__, "device": torch_device()}
    for mod in ("sklearn", "lightgbm", "torch", "transformers", "sentence_transformers"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    info["cpu_count"] = os.cpu_count()
    return info
