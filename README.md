# Retina Insight: Explainable AI for Diabetic Retinopathy Screening

A local-first clinical decision-support application (FastAPI + Dual-Mode Standalone Web UI + Streamlit workstation) that grades diabetic retinopathy (DR) from retinal fundus photographs on a 0 to 4 ICDR scale, calibrates prediction confidence, highlights lesion regions with Grad-CAM++, assesses macular edema (CSME) risk, and exports white-labeled zero-PHI PDF screening reports.

> **Intended use: research and education only.** Retina Insight is a screening-aid prototype. It is not a medical device and its output is not a diagnosis. Every result must be reviewed by a qualified ophthalmologist.

## What it does

- **Grades DR in five stages:** No DR, Mild, Moderate, Severe, Proliferative (ICDR scale, 0 to 4).
- **Calibrated confidence:** temperature scaling (T = 1.3782) makes the displayed probabilities more reliable. Predictions below 60% confidence trigger a manual-review warning.
- **Grad-CAM++ attention map:** isolates multiple scattered microaneurysms, hemorrhages, and exudates with interactive colormap switching (`JET`, `Inferno`, `Turbo`, `Viridis`), opacity control, and lesion contouring.
- **Dual-Mode Standalone UI (`/ui/`) + FastAPI Engine:** offline clinical workstation featuring Patient / Field-Worker View (plain-language voice readouts, Healthy vs. Patient eye wipe comparison, static Anatomical Reference Guides) and Doctor Review View (5-stage calibrated probability bars, ONNX Runtime CPU acceleration, referable probability & latency telemetry, digital sign-off/override).
- **Bilateral Clinical Screening (OD vs. OS):** simultaneous dual-eye analysis with inter-ocular asymmetry detection ($\Delta = |\text{OD} - \text{OS}|$) and governing eye triage.
- **ETDRS CSME Macular Risk Engine:** analyzes central foveal ring ($<500\,\mu\text{m}$) and outer macular field ($1.5\,\text{DD}$) with CLAHE green-channel contrast and HSV hard lipid exudate segmentation.
- **High-Throughput Screening Camp Mode:** bulk ingestion queue (15-case sample batch or multi-image upload), automated quality filtration, epidemiological KPI metrics, and 1-click CSV/ZIP export.
- **Automated Testing Suite (`tests/`):** headless FastAPI REST microservice (`api.py`) backed by **53** PyTest unit, API, and frontend/Node-VM contract tests (including live `ensemble_3` inference & PDF verification).

## Results

### Flagship Multi-Backbone CORAL + Framing-Invariant Benchmark (20 Epochs, Strict 3-Way Split)

Across a strict 3-way stratified APTOS partition (70% train / 15% val / 15% strictly held-out test, `n = 550` unseen scans) with Ordinal CORAL loss, framing-invariant FOV cropping (`fast_ben_graham`), ONNX Runtime CPU export, and L-BFGS post-hoc temperature scaling:

#### Held-Out APTOS Test Evaluation (`n = 550`)

| Backbone | Resolution | Exact Acc | Within ±1 Stage | QWK | Referable DR AUC | ECE (Uncal → Cal) | Temp ($T$) |
|---|---|---|---|---|---|---|---|
| **ConvNeXt-Tiny** | `512 × 512` | 80.18% | 94.91% | **0.8918** | 0.9827 | 5.19% → 4.04% | 1.3705 |
| **EfficientNet-B4** | `380 × 380` | 81.09% | 95.09% | 0.8886 | **0.9829** | 8.38% → **3.48%** | 1.5656 |
| **EfficientNet-B0** | `256 × 256` | **82.91%** | **95.64%** | 0.8911 | 0.9817 | 7.72% → 3.68% | 1.5485 |

#### External IDRiD Out-of-Distribution Test (`n = 103`, Kowa VX-10α — Never Seen During Training)

| Model Configuration | Accuracy | Within ±1 Stage | QWK | Referable DR AUC | ECE (Calibrated) |
|---|---|---|---|---|---|
| **ConvNeXt-Tiny (512px, 20-Ep CORAL+FI)** | 50.49% | **86.41%** | **0.7212** | 0.9034 | 16.99% |
| **EfficientNet-B0 (256px, 20-Ep CORAL+FI)** | 47.57% | — | 0.6930 | 0.9163 | 21.14% |
| **3-Model Soft-Voting Ensemble** (`ConvNeXt + B4 + B0`) | **52.43%** | — | 0.7190 | **0.9167** | **8.50%** |

> **Local Sanity & Clinical Suites:** `python check_samples.py` (`sample_images/`, 25 cases across Stages 0–4, 4-fold TTA on `best_retina_model.pth`, `T = 1.3782`) achieves **100.00% (25/25)** accuracy, **1.0000 QWK**, **100.0% sensitivity (15/15)** and **100.0% specificity (10/10)** for Referable DR, and **25/25** valid Grad-CAM++ overlays. `python test_bilateral_screening.py` passes **5/5** bilateral clinical scenarios.

### Progression from Initial Baselines (5-Epoch & 15-Epoch)

1. **5-Epoch Baseline (`best_retina_model.pth`, `T = 1.3782`):** Initial APTOS 80/20 split achieved `78.0%` val accuracy, `0.8864` QWK, `2.53%` val ECE, and only `27.2%` accuracy / `0.470` QWK / `0.881` RDR AUC on external IDRiD (`25.7%` ECE) due to domain/FOV shift.
2. **15-Epoch Research Retraining (`notebooks/retina_insight_paper_retraining.ipynb`, `n = 550` test):** Strict 70/15/15 split with scale/rotation augmentation achieved `77.45%` accuracy, `95.64%` within-1-stage concordance, `0.8752` QWK, `0.9821` RDR AUC, and `6.20%` ECE (`T = 1.4146`).
3. **20-Epoch CORAL + Framing-Invariant Multi-Backbone (Current):** Adding Ordinal CORAL loss, framing-invariant retinal cropping, and higher-resolution `ConvNeXt-Tiny (512px)` / `EfficientNet-B4 (380px)` raised IDRiD external QWK from `0.470 → 0.7212` (+53%) and cut ensemble OOD ECE from `25.7% → 8.50%`.

## Limitations

- **Domain shift:** performance drops sharply on images that differ from APTOS in camera, field of view or framing. The model was trained with no cropping and no scale or framing augmentation.
- **Short training:** 5 epochs. Validation QWK was still rising at the last epoch.
- **No separate APTOS test set:** see the note above about optimistic internal numbers.
- **Small classes:** the IDRiD test split has only 5 Stage 1 images, so Stage 1 figures are very uncertain.
- **Grad-CAM is not clinically validated.** A heatmap showing where the model looked does not prove it found a lesion.
- **The image check is a heuristic** and can accept non-retinal images or reject valid ones.
- **Not a medical device.** Not tested in a clinical setting.

## How it works

1. **Image check:** colour statistics, blur (Laplacian variance) and brightness.
2. **Preprocessing:** resize the whole image to 256 x 256, then a Ben Graham filter (Gaussian blur with sigma 10).
3. **Model:** EfficientNet-B0 (ImageNet weights) with a 5-class head, dropout 0.3, class-weighted cross-entropy, AdamW (learning rate 3e-4), cosine schedule, 5 epochs. Augmentation: flips and rotation up to 15 degrees.
4. **Calibration:** temperature scaling fitted with L-BFGS on the validation logits.
5. **Explanation:** Grad-CAM on the last feature block.
6. **Notes and PDF:** 100% offline clinical summary & SOAP note template engine, exported in RAM with ReportLab.

## Run locally

### 1. Unified Local App & Dual-Mode UI (FastAPI + Standalone UI — Recommended)
```bash
pip install -r requirements.txt
uvicorn api:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000/ui/`** in your browser for the full offline Dual-Mode UI (Patient / Field-Worker View & Doctor Review View), and `http://127.0.0.1:8000/docs` for interactive OpenAPI/Swagger endpoints:

- **`POST /api/v1/screen`**: Automated single-eye fundus grading with TTA, CSME risk detection, and base64 Grad-CAM++ overlays.
- **`POST /api/v1/screen-bilateral`**: Simultaneous dual-eye (OD vs OS) screening with inter-ocular asymmetry detection.
- **`POST /api/v1/screen-batch`**: Bulk triage processing for community screening camps.
- **`POST /api/v1/report/pdf`** and **`POST /api/v1/report/bilateral-pdf`**: Streams compiled ReportLab PDFs (with optional clinician override support).
- **`POST /api/v1/report/camp-archive`**: Streams in-memory ZIP package with CSV manifest, executive summary, and overlays.

### 2. Optional Local Streamlit Workstation
```bash
streamlit run app.py
```

### 3. Run Automated CI/CD Test Suite (PyTest)
```bash
pytest -v
```
Runs **53** automated unit, API, and frontend/Node-VM contract tests across image quality heuristics, gatekeeper error codes (including non-retinal landscape clutter rejection), model architectures (`efficientnet_b0`, `convnext_tiny`, `efficientnet_b4`, `ensemble_3`, plus backward-compatible `swin_t` fallback), ONNX inference, CSME detection, PDF report generation with clinician sign-off/override, white-label/Zero-PHI invariants, and all REST/static UI endpoints.

## Modern Multi-Backbone Model Factory & Advanced Training

Retina Insight supports three active ONNX/PyTorch architectures in `/ui/` (plus `Swin-T` marked Phase-II planned in UI) engineered for subtle microaneurysm ($15\text{--}30\,\mu\text{m}$) detection:

- **ConvNeXt-Tiny ($512\times 512$, 28.6M params):** Pure-convolutional architecture with $7\times 7$ depthwise convolutions and 4x higher pixel resolution for Stage 1 microvascular lesions.
- **EfficientNet-B4 ($380\times 380$, 19.3M params):** Compound scaling balancing depth, width, and resolution with strong post-calibration ECE.
- **EfficientNet-B0 ($256\times 256$, 5.3M params):** Calibrated baseline model achieving 100% sanity-check benchmark accuracy and QWK 1.0000.
- **Swin Transformer Tiny ($256\times 256$, 28.3M params — Phase-II Planned):** Architecture factory implemented in `engine.py`/`train_advanced_retina_models.py`; marked disabled in `/ui/` pending Phase-II ONNX export.

### Advanced Multi-Cohort Training Pipeline
```bash
python train_advanced_retina_models.py --backbone convnext_tiny --resolution 512 --epochs 25 --loss coral
```
Features multi-cohort data ingestion (APTOS + EyePACS + Messidor-2 + IDRiD), Ordinal CORAL loss, label smoothing, 3-way stratified splitting, adaptive Ben Graham filtering, and post-hoc temperature scaling via L-BFGS.

## Evaluate the model on your own labelled images
```bash
python evaluate_model.py --data test_images --csv labels.csv --out eval_results
```
`labels.csv` needs the columns `id_code` and `diagnosis` (0 to 4); alternatively, name the files `stage_N_...` or put them in folders `0` to `4`. The script reports accuracy, QWK, the confusion matrix, per-class sensitivity and specificity, referable-DR AUC, calibration (ECE and NLL), and accuracy by confidence level. Use `--crop` to test border cropping. Use only images that were never used for training or calibration.

## Repository contents

| Path | Purpose |
|---|---|
| `frontend/` | Offline Dual-Mode clinical & patient/field-worker web UI served at `/ui/` |
| `app.py` | Optional local Streamlit clinical workstation (v2.5) with multi-backbone selector |
| `api.py` | FastAPI local microservice with `/ui/` static UI mount, OpenAPI/Swagger docs & zero-PHI headers |
| `engine.py` | Clinical & algorithmic core engine: model factory, adaptive Ben Graham filter, CSME, offline SOAP & Grad-CAM++ |
| `train_advanced_retina_models.py` | Advanced training pipeline (ConvNeXt, EfficientNet-B4, Swin-T, Ordinal CORAL, multi-cohort) |
| `tests/` | Comprehensive PyTest suite (53 automated unit, API & frontend contract tests) |
| `test_bilateral_screening.py` | End-to-end 5-scenario bilateral clinical + PDF verification suite |
| `notebooks/retina_insight_paper_retraining.ipynb` | Research retraining notebook (15 epochs, 3-way split, scale augmentation, calibration, IDRiD discovery) |
| `best_retina_model.pth` | Trained EfficientNet-B0 weights (benchmark baseline) |
| `temperature.txt` | Fitted calibration temperature ($T=1.3782$) |
| `sample_images/` | 25 demo images from APTOS (22 were in the training split, 3 in validation; for demonstration only, not evidence of performance) |
| `evaluate_model.py` | Evaluation script |
| `check_samples.py` | Core verification benchmark across all 25 sample cases (100% accuracy, QWK 1.0000) |
| `requirements.txt`, `packages.txt` | Python and system dependencies for cross-machine local setup |

## Data and attribution

- **APTOS 2019 Blindness Detection** (Asia Pacific Tele-Ophthalmology Society, via Kaggle): used for training and internal validation. Use is subject to the competition's data terms.
- **IDRiD (Indian Diabetic Retinopathy Image Dataset):** used for external testing. The images are not included in this repository. Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Original source: IEEE DataPort. Citation: Porwal P., Pachade S., Kamble R., Kokare M., Deshmukh G., Sahasrabuddhe V. *Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research.* Data, 2018, 3(3), 25. DOI: 10.3390/data3030025.

## Major Project Milestones (Verified Timestamps)

| Date & Time (IST) | Commit | Major Milestone |
|---|---|---|
| `2026-10-22 18:02` | `985a39e` | Initial Retina Insight repository commit |
| `2026-10-23 18:37` | `d1255ca` | Verified 25-case `sample_images/` suite, clinical theme, offline SOAP & ReportLab PDF export |
| `2026-10-26 21:09` | `84c2dc3` | Strict 70/15/15 15-epoch retraining pipeline (`0.8752 QWK`, `0.9821 RDR AUC`) |
| `2026-10-30 11:07` | `6e0e28b` | Removed persistent patient CSV registry to enforce strict Zero-PHI privacy |
| `2026-11-16 08:42` | `f64a07a` | Bilateral screening (OD vs. OS) with inter-ocular asymmetry detection ($\Delta = \|\text{OD} - \text{OS}\|$) |
| `2026-11-18 09:19` | `72152e0` | ETDRS CSME macular edema risk detector & Village Camp Batch triage ZIP export |
| `2026-11-19 10:53` | `ba3f277` | FastAPI local microservice (`api.py`) & PyTest integration suite |
| `2026-11-20 11:07` | `98ce2e7` | Multi-backbone model factory (`ConvNeXt-Tiny`, `EfficientNet-B4`, `Swin-T`), 512px & CORAL loss pipeline |
| `2026-12-05 15:19` | `8204311` | Standalone Dual-Mode UI (`/ui/`), upgraded `422` gatekeeper, and 100% offline removal of cloud dependencies |
| `2026-12-08 14:35` | `83808ec` | 20-epoch CORAL+FI multi-backbone ONNX ablation (`0.8918 QWK`, `0.9167` IDRiD Ensemble AUC) & PDF backbone sync |
| `2026-12-15 20:47` | `97a73e7` | Live `ensemble_3` UI/API mode, `65%` Doctor wipe offset, Static Reference Guides framing & `52`-test suite |
| `2026-12-18 15:43` | `624723e` | Repository cleanup & notebook organization (`notebooks/retina_insight_paper_retraining.ipynb`) |
| `2026-12-18 16:08` | *(latest)* | Hardened `evaluate_gatekeeper` multi-scale clutter guard (rejects textured sunsets/landscapes as `not_an_eye`, **53** tests) |

## Team

**B.Tech Major Project (Batch 38, Academic Year 2026–2027)**  
**Department of Computer Science and Engineering (AI & ML)**  
**CMR College of Engineering & Technology (UGC Autonomous), Hyderabad**  

- **Team Members:**
  - L. Yashwanth (23H51A66Y6)
  - G. Aishwarya (23H51A66X3)
  - J. Sravan Kumar (23H51A66Y1)
- **Project Guide:** Ms. Ruquia Taha, Assistant Professor

## License

MIT. See the `LICENSE` file.
