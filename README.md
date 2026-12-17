# defector-api

Automated visual quality control for machine parts using unsupervised anomaly
detection (PatchCore, MVTec AD).

Backend for a bachelor's thesis project at the Faculty of Information
Technologies, University "Džemal Bijedić" in Mostar.

> **Status:** complete for the thesis. See [Roadmap](#roadmap).

## What it does

You upload a photograph of a machine part. The service returns:

- the **part category**, recognised automatically; when the classifier is not
  confident enough, the API answers 409 and the caller picks the category,
- a **verdict** (pass / fail),
- a **numeric anomaly score** and the decision threshold it was compared against,
- a **heatmap** showing where the defect is, over the central part of the photo
  the model actually sees (the outer 6.25% on each side is not analysed),
- the **defect area** in photo pixels and the **processing time** for that
  image, from decoding to the saved files.

Every analysis is stored, so past results can be listed, filtered by category
and outcome, and reopened. The evaluation results are served for the frontend's
metrics page.

## Why unsupervised

In real manufacturing, defective parts are rare and the set of possible defects
cannot be enumerated in advance. Training a supervised pass/fail classifier
would need a balanced, exhaustively labelled defect set that does not exist.

**PatchCore** sidesteps this: it is trained on defect-free images only. It
extracts patch features with an ImageNet-pretrained CNN, keeps a coreset of them
in a memory bank, and flags anything whose nearest-neighbour distance is too
large. No network weights are trained.

Three part categories from MVTec AD are supported, each with its own model:
`screw`, `metal_nut`, `cable`.

## Requirements

| | |
|---|---|
| Python | 3.12 or newer |
| Hardware | CPU only. No CUDA needed |
| Disk | ~7.2 GiB: dataset 4.9, virtual environment 1.8, trained models 0.5 |

Note on Python versions: `anomalib` 2.7.0 declares support for 3.10 to 3.12.
This project runs on the system **3.14** (3.14.10 at the time of writing),
outside that range. Every dependency installs from a prebuilt wheel (`cp314` or
pure Python) except `FrEIA`, which is published only as a source distribution
and builds cleanly. The test suite and a full re-evaluation of the committed
results pass on this setup.

torch 2.14.0 printed `FutureWarning: torch.jit.script is not supported in Python
3.14+` on import; 2.14.1 no longer does. If something fails in an unexplained
way later, the interpreter version is still the first thing to rule out.

`requirements.lock.txt` pins the exact working set, so the environment is
reproducible regardless of what upstream claims to support.

## Setup

```bash
# 1. Virtual environment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 2. CPU-only PyTorch FIRST.
#    Skipping this step pulls the CUDA build and several GB of unused
#    nvidia-* packages: on Linux the default PyPI wheel for torch is the
#    CUDA one, and pyproject.toml pins torch, so it would resolve from there.
pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.14.1 torchvision==0.29.1

# 3. Everything else (torch is already satisfied and will not be refetched)
pip install -e ".[dev]"
```

Verify:

```bash
python -c "import anomalib, torch; print(anomalib.__version__, torch.__version__, torch.cuda.is_available())"
# expected: 2.7.0 2.14.1+cpu False
```

## Dataset

MVTec AD is **not** included in this repository and is not redistributable here.
Download it yourself from
[mvtec.com](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
(a short form is required). The download is a single archive,
`mvtec_anomaly_detection.tar.xz`, of about 4.9 GiB.

The archive has no top-level folder: its root holds `readme.txt`, `license.txt`
and one folder per category. Create `datasets/MVTecAD` first and extract into
it, from the project root:

```bash
mkdir -p datasets/MVTecAD
tar -xf /path/to/mvtec_anomaly_detection.tar.xz -C datasets/MVTecAD
```

Decompressing takes a few minutes. All 15 categories are unpacked, of which
only `screw`, `metal_nut` and `cable` are used. `datasets/` is git-ignored, so
neither the archive nor the images are committed, and the archive can be
deleted once the check below passes. The resulting layout is:

```
datasets/MVTecAD/<category>/train/good/*.png
datasets/MVTecAD/<category>/test/good/*.png
datasets/MVTecAD/<category>/test/<defect>/*.png
datasets/MVTecAD/<category>/ground_truth/<defect>/*_mask.png
```

The folder must be named exactly `MVTecAD`; that is the path the scripts and
the API read (`mvtec_dir` in `src/defector/settings.py`). If you extracted it
under another name, rename it:

```bash
mv datasets/mvtec_anomaly_detection datasets/MVTecAD
```

Then confirm it is intact:

```bash
python scripts/01_check_data.py
```

Expected counts:

| category | train/good | test/good | test defective | defect types | resolution |
|---|---|---|---|---|---|
| screw | 320 | 41 | 119 | 5 | 1024×1024 |
| metal_nut | 220 | 22 | 93 | 4 | 700×700 |
| cable | 224 | 58 | 92 | 8 | 1024×1024 |

## Usage

Training and evaluation run as standalone scripts, deliberately outside the web
application. The API only loads finished models at startup. The trained models
are not in the repository (`results/` and `artifacts/category_classifier.joblib`
are ignored), so run scripts 01 to 03 once before starting the API. Every script
except 01 also rewrites its results in `artifacts/`, which are committed.

```bash
python scripts/01_check_data.py         # validate the dataset
python scripts/02_train_detectors.py    # train one PatchCore model per category (or name a subset)
python scripts/03_train_classifier.py   # train the category classifier
python scripts/04_evaluate.py           # threshold analysis, false positives vs negatives
python scripts/05_benchmark_latency.py  # per-image processing time
python scripts/06_ablation_routing.py   # category-routing ablation
```

Run the API:

```bash
uvicorn defector.api.app:app --reload
# interactive docs at http://localhost:8000/docs
```

The port opens only after the models have loaded, which takes several seconds,
so wait for `Uvicorn running on http://127.0.0.1:8000`. Requests sent before
that are refused. Run a single worker: each worker would hold its own copy of
all three models.

Run the tests. They use a throwaway database and storage directory, so they
never touch analyses made by hand. `tests/test_api.py` starts the real
application, so it needs the trained models and the dataset; the other tests
need neither:

```bash
pytest
```

## Configuration

Every path, hyperparameter and limit lives in `src/defector/settings.py` and can
be overridden with `DEFECTOR_`-prefixed environment variables or a `.env` file:

```bash
DEFECTOR_BACKBONE=resnet18             # default wide_resnet50_2 is what the committed results use
DEFECTOR_CORESET_SAMPLING_RATIO=0.01
DEFECTOR_TORCH_NUM_THREADS=12
```

## Results

Image-level AUROC with `wide_resnet50_2` and a 1% coreset, on CPU, against the
figures anomalib publishes for the same backbone:

| category | measured | published | delta |
|---|---|---|---|
| screw | 0.9738 | 0.960 | +0.0138 |
| metal_nut | 0.9990 | 0.994 | +0.0050 |
| cable | 0.9908 | 0.990 | +0.0008 |

`artifacts/` also carries the results for `resnet18` under `*_resnet18.json`,
so the backbone comparison is reproducible without retraining.

A separability metric is not an operating point. At the threshold anomalib
calibrates, on the test set it was also calibrated on, screw rejects 7 of 41
good screws and misses 5 of 119 defects; catching all of them takes a
threshold of 0.45 and 18 false alarms. See `artifacts/evaluation.json` and the
reasoning in `scripts/04_evaluate.py`.

Inference must use the same pre-processing as fitting. Calling the model
directly applies anomalib's exportable transform, which turns antialiasing
off; with it the app scored screw at AUROC 0.9621 and rejected 37 of 41 good
screws. `Detector.load` now restores the training transform
(`use_training_transform` in `ml/detector.py`), and a test guards it.

## Project structure

```
src/defector/
├── settings.py        configuration (paths, categories, hyperparameters, limits)
├── threads.py         PyTorch thread caps; must be imported before torch work
├── ml/                preprocessing, model registry, detector, classifier, overlay
├── data/              SQLite engine, tables, repository
├── api/               FastAPI app, response contracts, routes
└── security/          upload validation
scripts/               training, evaluation and benchmarking entry points
tests/                 upload validation, repository and API tests
artifacts/             committed evaluation results (JSON, CSV)
```

## Roadmap

- [x] Project skeleton and configuration
- [x] Environment and dependency lock
- [x] Dataset validation
- [x] PatchCore training and evaluation
- [x] Category classifier
- [x] Routing ablation
- [x] Inference layer and heatmap rendering
- [x] FastAPI endpoints and analysis history
- [x] Threshold analysis
- [x] Latency benchmark

## Licensing

The **code** in this repository is licensed under the MIT License; see
[LICENSE](LICENSE). Copyright (c) 2026 Faris Skopak.

The **MVTec AD dataset** is a separate work under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and is
**not** distributed here. It permits non-commercial use only. This project uses
it for academic research. The MIT License covers this code only and grants no
rights to the dataset, nor to models trained on it.

If you use the dataset, cite:

> Bergmann, P., Fauser, M., Sattlegger, D., Steger, C. (2019).
> *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly
> Detection.* CVPR, pp. 9584–9592. doi:10.1109/CVPR.2019.00982

The method implemented here is:

> Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., Gehler, P. (2022).
> *Towards Total Recall in Industrial Anomaly Detection.* CVPR, pp. 14298–14308.
> doi:10.1109/CVPR52688.2022.01392
