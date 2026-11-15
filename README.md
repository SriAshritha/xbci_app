# XBCI — Explainable Brain-Computer Interface (Streamlit app)

Explains **why** two motor-imagery decoders — **EEGNet** and **CSP + LDA** — predict what they predict, on the
BCI Competition IV-2a data (`BNCI2014_001`). Everything the app shows is read from the **artifact folder** produced by
the Colab notebook (`XBCI_BNCI2014_001/`). **Nothing is fetched from Colab, the internet or Google Drive at run time.**

---

## 1 · What you need

| Item | Notes |
|---|---|
| Python 3.10 – 3.12 | 3.11 recommended |
| The artifact folder | Unzip the zip you downloaded from Colab. It must contain `models/`, `reference/`, `experiments/`, `data_processed/`, `code/` |
| ≈ 2 GB RAM, CPU is enough | A GPU is used automatically if PyTorch sees one |

Folder layout the app expects (this is exactly what the notebook wrote):

```
XBCI_BNCI2014_001/
├── code/xbci_core.py              ← the exact training code (the app imports it)
├── data_processed/subject_01.npz, subject_01_meta.csv, subject_01_info.json …
├── reference/reference.json, channels.json, baseline_stats_subject_XX.npz …
├── models/eegnet/subject_01/…     model_weights.pth, layer_weights.npz, layer_summary.json, normalization.npz, history.csv …
├── models/csp_lda/subject_01/…    csp_lda_params.npz, config.json, status.json …
├── experiments/subject_01/…       predictions_*.csv, explanations_*.npz, comparison.csv, baseline_pool.npz, split_indices.npz, metrics.json …
├── env/versions.json, experiment_config.json
├── registry.json, manifest.json
└── raw_mne_data/                  (not needed by the app — you may delete it to save space)
```

## 2 · Install and run (5 minutes)

### Windows (PowerShell / cmd)
```bat
cd xbci_app
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
set XBCI_ARTIFACT_ROOT=C:\Users\YOU\Downloads\XBCI_BNCI2014_001
streamlit run app.py
```
(or edit the path inside `run_app.bat` and double-click it)

### macOS / Linux
```bash
cd xbci_app
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export XBCI_ARTIFACT_ROOT=~/Downloads/XBCI_BNCI2014_001
streamlit run app.py
```

The browser opens at **http://localhost:8501**. If you did not set `XBCI_ARTIFACT_ROOT`, the app searches the usual places
(next to the app, `Downloads`, `Documents`, `Desktop`) and otherwise shows a box in the sidebar where you can **paste the folder path**
(the folder that contains `models/`; if you extracted the zip into a parent folder, the parent also works).

### Docker (optional, untested starting point)
```bash
docker build -t xbci .
docker run -p 8501:8501 -v C:\path\to\XBCI_BNCI2014_001:/data/XBCI_BNCI2014_001 xbci
```

### Try the UI without the real artifacts
```bash
pip install mne            # only needed for this helper
python tools/make_demo_artifacts.py --out demo_artifacts
# then point the app at demo_artifacts/XBCI_BNCI2014_001   (numbers are SYNTHETIC - for UI testing only)
```

## 3 · Tour of the app

| Tab | What it does | Answers your question |
|---|---|---|
| 🏠 **Start here** | BCI in 5 steps · animated tour of a real trial · real ERD maps from your data · map of the app | onboarding |
| 🧪 **Playground** | **One model**, any input → prediction → a 6-step "why" story (signal → recipe → inside the model → evidence → neuro-plausibility → trust) | **Q1** |
| ⚖️ **Compare models** | **One signal → both models**: agreement, decisive weights/features, evidence maps side by side, similarity gauges, dataset-level evidence "same answer ⇒ same reasons?" | **Q2** |
| 🔬 **Under the hood** | Real learned weights: temporal kernels, spatial patterns, mixing weights, dense weights, CSP patterns, LDA coefficients, training curves, weight browser | weights & layers |
| 📊 **Performance** | Accuracy per subject, confusion matrices, calibration, agreement matrix | honesty |
| ❓ **Science Q&A** | 11 scientific questions answered from the saved explanations + live ablation/noise/mirror experiments | extra questions |
| 📚 **Notes & Blog** | 8 articles (BCI, ERD, dataset, EEGNet, CSP+LDA, explainability, plot guide, limitations), 4 videos, glossary, references | learning |
| ℹ️ **About** | Versions, hyper-parameters, checkpoint IDs, SHA-256 integrity check | reproducibility |

**Sidebar:** artifact folder · subject (both models are per subject) · **explanation level** (Beginner / Intermediate / Expert).

### Q1 — "Give any parameter (time / frequency / TF domain), pick a model, get a prediction and the reason"
*Playground → Step B* offers:
1. **Recorded trial** (train / validation / test; pick class or random)
2. **Upload your own EEG** (`.npy/.npz/.csv`, 22 channels in the displayed order; optional automatic 4–38 Hz band-pass + resampling to 128 Hz)
3. **Synthetic generator** — build a signal from **parameters**: frequency, amplitude, time window and electrodes of up to 3 rhythms on top of noise
4. **Modify any of them** in the **time domain** (gain, shift, noise SNR, window, silence electrodes, mirror hemispheres), the **frequency domain** (dB gain per band + custom band, phase preserved) or the **time–frequency domain** (band × time-window gain table)
5. **CSP feature values** (CSP+LDA only): type the 8 band-power features directly and watch the LDA weights turn them into a decision

The answer shows: probabilities → the exact weights/layers → topographic maps → electrodes → time → rhythm → neuro-plausibility check → confidence/limitations, in plain language scaled by the *explanation level*.

### Q2 — "One EEG signal into both models: same prediction? same reasons?"
*Compare models* runs both models on the identical signal. You can align the explanation target (each model's own prediction / the true class / one chosen class for both). Section 5 gives five similarity gauges; section 6 backs it with statistics over all saved test trials (agree vs disagree).

## 4 · How the numbers are produced (short)
* **Predictions** – the saved weights are loaded with the same `xbci_core.py` that trained them (`code/xbci_core.py`).
* **CSP+LDA and EEGNet's last layer** – exact additive decomposition (recomputed by hand and checked against the model; the max error is shown).
* **Attribution** – Integrated Gradients with 3 baselines drawn from real training trials (`baseline_pool.npz`), 32 steps; completeness error shown.
* **Band / time-frequency importance** – drop of the explained class score when a band is removed (optionally within a time window).
* **Patterns vs filters** – spatial *patterns* (Haufe et al., 2014) are drawn by default because raw filter weights are not directly interpretable.
Details + references: **Notes & Blog**.

## 5 · Honest limitations
* Per-subject models trained on ≈230 trials; test accuracy has a ±5–6-point 95 % CI. Mean accuracy in your run: EEGNet ≈ 62 %, CSP+LDA ≈ 57 % (chance 25 %); subjects 5 and 6 are near chance.
* Attribution shows what the *model* used, not necessarily what the brain did. Edited/synthetic signals are out-of-distribution.
* Research / teaching tool — **not a medical device**.

## 6 · Troubleshooting
| Symptom | Fix |
|---|---|
| "Welcome to XBCI" screen | The path is wrong. It must contain `reference/reference.json` and `models/`. Paste the folder path in the sidebar or set `XBCI_ARTIFACT_ROOT`. |
| `No module named torch` | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| Only some subjects listed | The app lists subjects for which **both** models have `status.json: complete`. |
| First click on *Run* is slow | Explanations take 2–10 s on CPU; results are cached afterwards. |
| Science Q&A questions 6–9 are slow the first time | They run live experiments on 288 test trials; cached afterwards. |
| Font / layout differs | The theme loads *Inter* from Google Fonts; offline it falls back to system fonts. |
| Windows path with spaces | Paste it in the sidebar box (quotes are stripped automatically). |

## 7 · Files in this package
```
xbci_app/
├── app.py                       entry point (navigation, sidebar, routing)
├── xbci_core.py                 fallback copy of the training library (the app prefers <artifacts>/code/xbci_core.py)
├── requirements.txt · run_app.bat · run_app.sh · Dockerfile · .streamlit/config.toml
├── xbci_ui/
│   ├── store.py                 finds artifacts, cached loaders
│   ├── analysis.py              cached predictions, explanations, ablations, breakdowns
│   ├── explain_ui.py            the 6-step "why" story
│   ├── inputs_ui.py · signals.py   signal builder + time/freq/TF editors
│   ├── viz.py · theme.py        plots (own topomap, no MNE) and CSS/components
│   ├── content.py               articles, glossary, references
│   └── pages/ home · playground · compare · inspector · performance · science · notes · about
├── assets/videos/*.mp4          4 explainer videos (re-render: python tools/make_videos.py)
├── tools/make_demo_artifacts.py · tools/make_videos.py
└── tests/test_smoke.py · tests/test_interactive.py     (Streamlit AppTest)
```
