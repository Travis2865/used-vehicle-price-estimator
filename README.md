# FairPrice: multimodal used-vehicle fair-price estimator

Upload a car's photos, paste the listing description, fill in the basics, and get:

* a **fair price**, an **80% and 90% price range** (conformal prediction intervals), and
* a verdict, **underpriced / fair / overpriced**, for the asking price,
* with an explanation: what moved the price, what the photos show (damage, rust, lift kit, aftermarket wheels) and what the description says.

The model is a gradient-boosted tree ensemble (LightGBM) over structured listing fields, a
leakage-scrubbed **Sentence-BERT** description embedding and **CLIP** photo features with zero-shot
condition scores. It is trained on the Kaggle *US Used Cars* dataset (3 M CarGurus listings, Sept 2020).
The repo also produces the course report (`report/FairPrice_Final_Report.pdf`), with every number filled in automatically.

Team: Travis Cain, Tyler Cain, Michael Ramming. Instructor: Dr. Houlong Zhuang.

---

## Quick start (Windows + NVIDIA GPU, PowerShell)

> The easiest path is **Claude Code in VS Code**: open this folder and tell it
> *"Follow CLAUDE.md"*. It does steps 1–6 for you and fixes anything that breaks.

1. **Python 3.11 or 3.12** (64-bit) from python.org. Then in this folder:
   ```powershell
   py -3.12 -m venv .venv          # or py -3.11
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```
2. **PyTorch with CUDA.** Run `nvidia-smi` to see your CUDA version, then copy the install command from
   <https://pytorch.org/get-started/locally/> (Stable → Windows → Pip → Python → your CUDA). It looks like
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX`.
   Check it: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.
3. **Everything else:** `python -m pip install -r requirements.txt`
4. **Smoke test (synthetic data):** `python run_all.py --smoke`, then `python -m pytest -q`. A few minutes once the
   pretrained models are cached; the first run also downloads them (about 2 GB, mostly CLIP ViT-L/14).
   This checks the whole pipeline, including the app and the report, on fake listings. Its numbers are fake.
5. **Real run:**
   ```powershell
   python run_all.py
   ```
   The first stage downloads the dataset with `kagglehub`. If it asks for credentials, either create a Kaggle API
   token (kaggle.com → Settings → API → *Create New Token*) and either save `kaggle.json` to `%USERPROFILE%\.kaggle\`
   or, for the newer `KGAT_...` tokens, set it for the session: `$env:KAGGLE_API_TOKEN = "<your token>"`. Or
   download the zip by hand from <https://www.kaggle.com/datasets/ananaymital/us-used-cars-dataset> into `data\raw\`.
   kagglehub unpacks the ~10 GB CSV into its cache before copying it, so if `C:` is short on space set
   `$env:KAGGLEHUB_CACHE = "D:\somewhere\kagglehub_cache"` first.
6. **Web app:** `python app.py` → open <http://127.0.0.1:8000>. Press **Load an example listing** to see a test-set car.

Measured in our run (December 2026, RTX 3060 12 GB, `--from prepare`, 2 h 7 min in total): parse the 10 GB CSV 12 min ·
photo stage seconds (nearly all 2020 photo links are now dead, so it stops after the 300-link probe) · text embeddings
89 min (MiniLM 7, TF-IDF 11, MPNet 71) · experiments 26 min · figures + report under 1 min. The dataset download itself
took 48 min on a ~2 MB/s connection.

## What `run_all.py` does

| Stage | What happens | Output |
|---|---|---|
| `download` | Kaggle dataset → `data/raw` (synthetic CSV in `--smoke`) | `used_cars_data.csv` |
| `prepare` | Streams the CSV, parses messy columns, filters to used cars, removes duplicate VINs, removes prices from descriptions, 70/10/10/10 split | `data/processed/listings.parquet`, `prepare_stats.json` |
| `images` | Downloads main photos for a 40 k subset (tries the 1024×768 version first), stops early if links are dead, removes stock placeholders | `data/images/*.jpg`, `image_manifest`, `image_stats.json` |
| `features` | Sentence embeddings (MiniLM, MPNet, TF-IDF) and CLIP ViT-L/14 photo embeddings + zero-shot scores | `data/processed/*.npy` |
| `experiments` | Baselines, ablation ladder, text-encoder comparison, photo-subset ablation, 4 conformal methods, verdicts + mispricing power, importance, learning curves, error analysis, case studies | `results/*.csv`, `results/results.json`, `artifacts/model_bundle.joblib` |
| `figures` | Report figures | `report/figures/*.pdf/png` |
| `report` | Writes LaTeX macros/tables from `results.json`, compiles the PDF, makes an Overleaf zip | `report/FairPrice_Final_Report.pdf`, `report/report_overleaf.zip` |

Run one stage: `python run_all.py --stage figures`. Resume: `python run_all.py --from experiments`. Redo: add `--force`.
Everything tunable (sample sizes, encoders, hyperparameters, interval levels) is in **`config.toml`**.

## Project layout

```
config.toml                  all settings
run_all.py                   pipeline entry point
app.py                       web app entry point
src/fairprice/
  data/        prepare.py (parse/filter/split), text_clean.py (leakage scrub + keyword flags),
               images.py (photo download), download.py, synthetic.py (smoke-test data)
  features/    tabular.py (feature groups, ablation sets, encoder), text_embed.py (SBERT/TF-IDF),
               image_embed.py (CLIP + zero-shot prompts)
  models/      gbm.py (LightGBM / sklearn fallback), baseline.py (median MMY, hedonic ridge),
               conformal.py (split, normalized, CQR, Mondrian), metrics.py, explain.py
  experiments/ run_experiments.py (all experiments), figures.py
  app/         server.py (Starlette API), predictor.py, static/ (HTML/CSS/JS front end)
  report_builder.py          results.json → LaTeX macros/tables → PDF
report/        main.tex, sections/*.tex, references.bib, fairprice.sty (NeurIPS-style layout)
tests/         unit tests (leakage scrub, parsers, conformal guarantees, feature builder)
.vscode/       recommended extensions, launch configs (F5), tasks
```

## The report

`python run_all.py --stage report` rebuilds `report/FairPrice_Final_Report.pdf`. LaTeX options:
* **MiKTeX** (miktex.org) + the VS Code **LaTeX Workshop** extension (recipes are preconfigured, no Perl needed), or
* **Overleaf:** upload `report/report_overleaf.zip` (New Project → Upload Project) and compile.

Every number in the PDF comes from `report/generated/macros.tex` and the `tab_*.tex` tables, which are written from
`results/results.json`. The paragraphs that interpret results were checked against the numbers of the committed run.
If you re-run the pipeline and your numbers differ, re-read `report/sections/results.tex` and `discussion.tex`: the
generated sentences update themselves, but the hand-written interpretation does not. A smoke-test PDF carries a large
"SYNTHETIC" watermark on purpose.

## "Today's market" in the app

The model learned **September 2020** prices. The app's *Today* toggle values the car at its current age and multiplies
by `app.market_factor` in `config.toml`. It is currently **1.1763** = October 2026 / September 2020 from Cox Automotive's
`Oct-2026-Manheim-Used-Vehicle-Value-Index.xlsx` ("Download the Data" on the October 2026 Manheim Used Vehicle Value Index
report page); `app.market_factor_source` records the file and values. To update it, download the latest monthly file
and use `latest value / September 2020 value` **from that one file**. The index was rebased in January 2023, so don't
mix numbers from old and new press releases. Set it to 1.0 for 2020 price levels. This is a single national factor;
segments have not all moved together, so treat the "Today" price as rough. Enter the car's **current** mileage.

## Troubleshooting

* **`torch.cuda.is_available()` is False:** you installed the CPU wheel. Uninstall torch and use the CUDA command from pytorch.org.
* **Photo stage says links look dead:** expected. In December 2026 only 3 of the first 300 links still worked; CarGurus
  answers the rest with S3 "Access Denied" (deleted files). The pipeline continues without photo features and the report explains it.
  Uploaded photos in the app still get CLIP condition scores, shown for information only.
* **LaTeX build hangs (MiKTeX):** MiKTeX is waiting on a hidden "install missing package?" dialog. Turn on automatic
  installs once: `initexmf --set-config-value=[MPM]AutoInstall=1`, then rebuild.
* **App prices look off with no state chosen:** the app assumes a typical U.S. location and says so; pick the state.
* **Out of memory while preparing:** lower `data.n_listings` or `data.chunksize` in `config.toml`.
* **Report fails to compile:** run `python run_all.py --stage report` and read the last lines it prints, or upload the Overleaf zip.
* **App says "No trained model yet":** run the pipeline (or `--smoke` for a demo) and restart `python app.py`.

## Data and license notes

The data come from Kaggle's *US Used Cars dataset* (A. Mital, 2020, crawled from CarGurus). They are not redistributed here;
`data/` is git-ignored. Listing photos are downloaded only for model training and course analysis.
