# CLAUDE.md: runbook for Claude Code on the team's Windows PC

You are finishing a graduate ML course project (final report due **Dec 11, 2026, 11:59 pm**).
The code, the web app and the LaTeX report are already written and pass a synthetic end-to-end
smoke test. They were written in an environment **without internet, PyTorch or LightGBM**, so the
real-data run and the GPU code paths have **never been executed**. Your job: run everything for
real on this machine, fix what breaks, finish the report honestly, and publish the repo.

Ground rules
* **Never invent or hand-edit numbers.** Every number in the report must come from
  `results/results.json` through `src/fairprice/report_builder.py`. If a result is disappointing,
  report it and explain it. That is worth more in the grading rubric than a fake win.
* Keep the existing structure; fix bugs in place. Run `python -m pytest -q` after code changes.
* Ask the user before anything irreversible or public (creating the GitHub repo, pushing).
* Long stages: run them in the background and check progress; don't let a 30-minute step block you silently.

## 1. Environment
1. `python --version` should be 3.11 or 3.12. Create and activate the venv: `py -3.11 -m venv .venv`, then `.\.venv\Scripts\Activate.ps1`.
2. `nvidia-smi` shows the driver's CUDA version. Install the matching PyTorch CUDA wheel (pytorch.org command),
   then verify `python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.
3. `python -m pip install -r requirements.txt`
4. Make sure LaTeX is available (`pdflatex --version`). If not, ask the user to install MiKTeX (or fall back to Overleaf
   with `report/report_overleaf.zip`).

## 2. Smoke test, then fix what breaks
* `python run_all.py --smoke` then `python -m pytest -q`.
* With torch installed, the smoke test now runs the real CLIP and sentence-transformers code paths. These are the
  likely failure points:
  * `features/image_embed.py` → `_to_tensor`/`get_image_features`: transformers v5 may return a ModelOutput instead of
    a tensor. The image embedding dimension must equal `model.config.projection_dim` (768 for ViT-L/14).
  * `models/gbm.py`: LightGBM parameter names/warnings; categorical columns are float codes with NaN for unknown.
  * The smoke log must say `Image encoder: openai/clip-vit-large-patch14 on cuda`, **not** the colour-histogram fallback.
* Start the app on the smoke model: `python app.py --smoke`. Open http://127.0.0.1:8000, click
  "Load an example listing", and confirm the photo panel shows zero-shot scores.

## 3. Real data
1. `python run_all.py --stage download`. If kagglehub needs credentials, ask the user to create a Kaggle API token
   (kaggle.com → Settings → API → Create New Token → save to `%USERPROFILE%\.kaggle\kaggle.json`) or to download the zip
   into `data\raw\` by hand.
2. `python run_all.py --from prepare` (about 1.5–2.5 h total). Watch for:
   * **prepare:** the funnel in `data/processed/prepare_stats.json` (expect around 300 k final listings). Check that
     `leakage.share_with_dollar_amount` is reported.
   * **images:** the probe line `Probe: X% of the first 300 photo URLs downloaded`. If X < 2% the stage stops early by
     design; that is a valid outcome and the report handles it. If downloads are slow but working, let it finish. If the
     usable-photo count is small (< 3,000), you may raise `image.n_image_listings` in `config.toml` and re-run
     `--stage images --force`, then continue `--from features`.
   * **features:** confirm the MiniLM, MPNet and TF-IDF embeddings exist (`data/processed/text_emb__*.npy`) and that the
     CLIP model is ViT-L/14 on CUDA.
3. Sanity checks on `results/results.json` before writing anything:
   * `ladder`: the full model's MAE should be below the `median_mmy` MAE, and R² on log price should be high (≈0.9+).
   * `conformal`: coverage close to nominal (0.80/0.90/0.95) for absolute, normalized, CQR and Mondrian.
   * **Leakage check:** if the `text_only` or `tabular+text` model is suspiciously good (text-only median APE far below
     the tabular model), inspect `description_clean` for surviving price numbers and fix `data/text_clean.py`.
   * `photos.image_encoder` must be the CLIP model, not `color-hist-fallback`.

## 4. Market factor for the app's "Today" view
Download the Manheim Used Vehicle Value Index history (Cox Automotive publishes a data file with each monthly MUVVI
report). From that **one** file, compute `latest month / September 2020`. Put it in `config.toml` as
`app.market_factor`, and record the file name and date in `app.market_factor_source`. If you cannot get the official
file, leave 1.0 and tell the user. Don't mix index levels from different press releases: the index was rebased in Jan 2023.

## 5. Finish the report (`report/`)
1. `python run_all.py --stage report` builds `report/FairPrice_Final_Report.pdf` from the real results.
2. Open every paragraph marked `% REVIEW-AFTER-REAL-RUN` in `report/sections/*.tex`. They were written before any real
   results existed and contain qualitative claims (e.g. "the largest single step comes from…", "TF-IDF is a strong
   competitor", "the raw quantile GBM undercovered"). **Rewrite each claim so it matches the generated numbers and the
   bootstrap CIs.** Delete claims the data don't support. Rewrite *What did not work as expected* in
   `discussion.tex` to describe what actually happened in this run (photo link survival, encoder comparison, anything
   you had to fix).
3. Ask the user for the author contributions and replace the TODO in `sections/appendix.tex`.
4. Screenshot the running app (`python app.py`, load an example listing) and save it as
   `report/figures/app_screenshot.png` (about 1600 px wide). The appendix includes it automatically.
5. Target: main text about 15 pages (ending at the Conclusion), with references and appendix after.
   Check the page count and that no figure says "not generated in this run".
6. Rebuild and read the whole PDF once, start to finish.

## 6. GitHub
1. Ask the user for their GitHub username and whether the repo should be public. Then
   `gh repo create used-vehicle-price-estimator --public --source . --remote origin` (or private + add the instructor).
2. Set `project.github_url` in `config.toml`, rebuild the report (the URL appears in the title block, conclusion
   and appendix), then commit and push. `data/`, `artifacts/` and `smoke/` are git-ignored on purpose (too large);
   `results/` and the final PDF are committed.
3. The README explains how anyone can reproduce the results.

## 7. Done checklist
- [ ] `pytest` passes; smoke test passes with the CLIP model on CUDA
- [ ] real run finished; `results/results.json` passes the sanity checks
- [ ] app works on the real model (example listing + an uploaded photo)
- [ ] every `REVIEW-AFTER-REAL-RUN` paragraph checked against the numbers; contributions filled in; screenshot added
- [ ] `report/FairPrice_Final_Report.pdf` has no watermark, about 15 pages of main text, and the correct GitHub URL
- [ ] repo pushed; user reminded to submit **one** PDF per team to Gradescope
