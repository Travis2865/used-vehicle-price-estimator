#!/usr/bin/env python
"""One command for the whole project.

    python run_all.py                 # full real run: download -> ... -> report PDF
    python run_all.py --smoke         # 3-minute synthetic end-to-end test (fake numbers!)
    python run_all.py --stage figures # run a single stage
    python run_all.py --from features # resume from a stage

Stages: download, prepare, images, features, experiments, figures, report
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fairprice.config import LOG, P, df_exists, load_config, load_df, save_json, setup_logging, timer  # noqa: E402

STAGES = ["download", "prepare", "images", "features", "experiments", "figures", "report"]


def stage_download(cfg, force):
    if cfg["synthetic"]:
        from fairprice.data.synthetic import make_synthetic
        make_synthetic(cfg)
    else:
        from fairprice.data.download import download
        download(cfg)


def stage_prepare(cfg, force):
    if df_exists(P(cfg, "processed_dir", "listings")) and not force:
        LOG.info("listings already prepared (use --force to redo)")
        return
    from fairprice.data.prepare import prepare
    prepare(cfg)


def stage_images(cfg, force):
    from fairprice.data.images import download_images
    if df_exists(P(cfg, "processed_dir", "image_manifest")) and not force:
        LOG.info("image manifest exists (use --force to redo; downloaded photos are cached either way)")
        return
    download_images(load_df(P(cfg, "processed_dir", "listings")), cfg)


def stage_features(cfg, force):
    from fairprice.features.image_embed import compute_image_features
    from fairprice.features.text_embed import compute_text_embeddings
    if force:
        for f in P(cfg, "processed_dir").glob("text_emb__*.npy"):
            f.unlink()
    df = load_df(P(cfg, "processed_dir", "listings"))
    stats = {"text": compute_text_embeddings(df, cfg)}
    stats["image"] = compute_image_features(cfg)
    save_json(stats, P(cfg, "results_dir", "feature_stats.json"))


def stage_experiments(cfg, force):
    from fairprice.experiments.run_experiments import run
    run(cfg)


def stage_figures(cfg, force):
    from fairprice.experiments.figures import make_all
    make_all(cfg)


def stage_report(cfg, force):
    from fairprice.report_builder import build
    build(cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="synthetic end-to-end test in ./smoke (fake numbers)")
    ap.add_argument("--stage", choices=STAGES, help="run only this stage")
    ap.add_argument("--from", dest="from_", choices=STAGES, help="start from this stage")
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config, smoke=a.smoke)
    if a.smoke:
        LOG.warning("SMOKE MODE: synthetic data, outputs in ./smoke. These numbers are NOT results.")
    todo = [a.stage] if a.stage else STAGES[STAGES.index(a.from_):] if a.from_ else STAGES
    timing = {}
    for s in todo:
        with timer(f"stage {s}", timing):
            globals()[f"stage_{s}"](cfg, a.force)
    LOG.info("Finished: %s", timing)


if __name__ == "__main__":
    main()
