# Retina Insight — Shared Project Memory & Multi-Branch Protocol

This workspace memory file applies to all conversations working in `D:/Yashwanth/Major project/retina_insight`.

## 1. Project Identity & Academic Context
- **Application Name:** Retina Insight (Explainable AI for Diabetic Retinopathy Screening)
- **Formal Academic Thesis Title:** *Calibrated Deep Learning with Grad-CAM Visual Attribution for Diabetic Retinopathy Grading*
- **Institution & Batch:** CMR College of Engineering & Technology (UGC Autonomous), Dept. of CSE (AI & ML), Hyderabad — Major Project Phase-1 (2026–2027), Batch No. 38
- **Team & Guide:** L. Yashwanth (`23H51A66Y6`), G. Aishwarya (`23H51A66X3`), J. Sravan Kumar (`23H51A66Y1`); Project Guide: Ms. Ruquia Taha
- **Remote Repository:** `https://github.com/Yashwanth1120/Retina-Insight.git` (`main`)
- **Runtime Mode:** 100% Local & Offline-First (`uvicorn api:app --host 127.0.0.1 --port 8000` -> `/ui/`, plus optional local Streamlit `app.py`).
- **Local Hardware Note:** User laptop has NVIDIA GeForce MX330 (2 GB VRAM) — heavy training runs on Kaggle/Colab cloud GPUs; local inference runs CPU/low-VRAM safely under 1s.

## 2. Core Architecture, Datasets & Verified Benchmarks
- **Datasets:**
  - **APTOS 2019** (3,662 scans across 5 ICDR stages: 0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative).
  - **IDRiD** (103 scans, Kowa VX-10α 50° camera) used strictly as an external out-of-distribution test cohort.
  - **Local Verification Set:** `sample_images/` (25 cases, 5 per stage) checked via `check_samples.py`.
- **Production Artifacts & Recent Performance:**
  - `best_retina_model.pth` (`16,357,883` bytes): EfficientNet-B0 with 5-class dropout+linear head; `temperature.txt` = `1.378163456916809` (`T = 1.3782`).
  - `check_samples.py` (4-fold TTA): `100.00%` (25/25), QWK `1.0000`, Referable DR sensitivity `100.0%` (15/15) and specificity `100.0%` (10/10), `25/25` Grad-CAM++ overlays.
  - **15-Epoch Research Retraining (`notebooks/retina_insight_paper_retraining.ipynb`):** Held-out 550-scan APTOS test split achieved QWK `0.8752`, Referable DR AUC `0.9821`, Within-1-Stage Concordance `95.64%`, ECE `6.20%` (`T = 1.4146`).
- **Workspace File Map:**
  - `frontend/` — Standalone Dual-Mode HTML/CSS/JS UI served cleanly at `/ui/` by `api.py` (Patient / Field-Worker View + Doctor Review View, voice guidance, Camp Batch UI).
  - `app.py` — Optional local Streamlit clinical UI (Single Fundus Scan, Bilateral OD vs. OS, Screening Camp Batch, `@st.fragment` explorers, location-based hospital finder, PDF export).
  - `engine.py` — Core ML, upgraded Fundus vs. Non-Fundus/FOV/glare/blur gatekeeper (`evaluate_gatekeeper`), Ben Graham filter (`fast_ben_graham`), `GradCAM` & `GradCAMPlusPlus`, `generate_cam_overlay`, CSME/macular exudate risk, Temperature Scaling + `<60%` uncertainty flag, ICO care pathways, 100% offline SOAP notes, ReportLab PDF & camp ZIP exporters.
  - `api.py` — FastAPI v2.5.0 local service exposing `/`, `/ui/`, `/sample_images/`, `/health`, `/api/v1/benchmarks`, `/api/v1/screen`, `/api/v1/screen-bilateral`, `/api/v1/screen-batch`, `/api/v1/report/pdf`, `/api/v1/report/bilateral-pdf`, `/api/v1/report/camp-archive`.
  - `train_advanced_retina_models.py` — Multi-backbone (`efficientnet_b0`, `efficientnet_b4`, `convnext_small`/`convnext_tiny`, `swin_t`), 512px, CORAL/CE training pipeline.
  - `evaluate_model.py`, `check_samples.py`, `test_bilateral_screening.py`, `tests/` (`52` unit/API/contract tests).
  - `Major project documents/` — Uncommitted local backup (`.gitignored`) holding the 37-page `.docx`/`.pdf` reports, handbooks, and diagrams from the B.Tech guidance session.

## 3. Strict Non-Negotiable Project Rules (From B.Tech Guidance History)
1. **White-Labeled Clinical Look:** Do NOT show Streamlit branding, top GitHub/menu icons, bottom "Created by / Hosted with Streamlit" footers, or CMR College lines inside the web app UI or PDF screening reports.
2. **Strict Patient Privacy (Zero Public PHI):** NEVER create or expose a persistent patient table, CSV registry (`screening_records.csv`), or cross-session history of patient names/diagnoses. Keep patient info strictly ephemeral in RAM per active session, and operate strictly offline with zero external LLM/cloud calls.
3. **Linked Sample Patient Profiles:** Switching preset sample patient cases must consistently update linked metadata (Name, Age, Diabetes Duration, HbA1c, SOAP notes, and PDF filename).
4. **Unified Simple Layout & Disclaimers:** Keep the UI clean, unified (not fragmented into confusing standalone links), simple for B.Tech viva explanation, accessible even to non-technical/illiterate patients when requested, with ICO triage timelines, Google Maps location specialist finder, and the non-diagnostic screening disclaimer.
5. **Academic Docs & Citations:** Preserve borders/logos/tables/colors in formal templates, **avoid italics** in reports, and cite recent (**2023–2026**) reputable venues (e.g., **IEEE**) with verified links.

## 4. Multi-Conversation Governance & Anti-Deadlock Protocol
- **Superior Reviewer & QA Conversation (`55f3e1ee-a102-4414-aa20-21677344fb37`):** Acts as project lead, integration reviewer, full-system tester (`py_compile`, `pytest`, `check_samples.py`, `test_bilateral_screening.py`, Streamlit `AppTest`), and real-world readiness advisor.
- **Frontend / UI Developer Conversation:** Acts as UI/UX & frontend engineer. Owns visual design, layout, CSS, HTML/JS/React prototypes, and Streamlit presentation layers in `app.py`. Must NOT alter ML math, loss functions, calibration, or backend schemas in `engine.py`/`api.py`/`train_advanced_retina_models.py` without explicit additive contracts.
- **Backend / Systems Developer Conversation:** Acts as ML & systems engineer. Owns `engine.py`, `api.py`, model weights/calibration, training/evaluation scripts, and `tests/`. Must preserve backwards-compatible function signatures and return payload keys used by `app.py` (additive extensions only) so simultaneous UI work never breaks.
- **Zero-Deadlock & Port Isolation Rules:**
  - Never perform blocking cross-edits on the same file region concurrently; keep changes scoped cleanly by role.
  - **Ports:** Streamlit previews use `8501` (or next free `8502+`); FastAPI servers use `8000` (or next free `8001+`). Always clean up temporary test servers after verification.
  - Never overwrite `best_retina_model.pth` or `temperature.txt` with untested/broken outputs.
  - Always run targeted verification (`python -m py_compile`, relevant `pytest` tests) after edits and report exact observed outputs.
