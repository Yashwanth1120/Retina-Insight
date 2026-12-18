"""
tests/test_engine.py: Unit tests for core clinical algorithmic engine.
"""
import io
import zipfile
import pytest
import numpy as np
import cv2
from engine import (
    assess_image_quality,
    detect_macular_edema_risk,
    generate_cam_overlay,
    run_inference_engine,
    generate_clinical_notes,
    generate_bilateral_clinical_notes,
    generate_pdf_report,
    generate_bilateral_pdf_report,
    generate_camp_batch_archive,
    COLORMAP_OPTIONS,
    SUPPORTED_BACKBONES,
    build_retina_model,
    load_inference_system
)

def test_quality_heuristic_valid(sample_stage_images):
    """Verifies that clear clinical fundus images pass automated quality checks."""
    img_bgr = sample_stage_images[0]["bgr"]
    is_valid, msg, blur_val, bright_val = assess_image_quality(img_bgr)
    assert is_valid is True
    assert "Passed" in msg
    assert blur_val > 5.0
    assert 20.0 <= bright_val <= 240.0

def test_quality_heuristic_rejects_noise():
    """Verifies that non-retinal images or blanks are safely rejected."""
    blank_black = np.zeros((512, 512, 3), dtype=np.uint8)
    is_valid, msg, _, _ = assess_image_quality(blank_black)
    assert is_valid is False

    random_noise = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    is_valid_noise, msg_noise, _, _ = assess_image_quality(random_noise)
    assert is_valid_noise is False

def test_inference_and_tta(loaded_system, sample_stage_images):
    """Verifies inference with and without TTA across sample stages."""
    model = loaded_system["model"]
    grad_cam = loaded_system["grad_cam"]
    device = loaded_system["device"]
    temp = loaded_system["temperature"]

    # Test Stage 2
    img_bgr = sample_stage_images[2]["bgr"]
    proc_rgb, probs, pred_class, heatmap = run_inference_engine(
        model, grad_cam, device, img_bgr, temp=temp, use_tta=True
    )
    assert pred_class == 2
    assert heatmap.shape == (256, 256)
    assert np.all(heatmap >= 0.0) and np.all(heatmap <= 1.0)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-3)

def test_csme_detection(sample_stage_images):
    """Verifies ETDRS CSME risk evaluation logic."""
    img_bgr = sample_stage_images[2]["bgr"]
    csme_res = detect_macular_edema_risk(img_bgr, dr_stage=2)
    assert "status" in csme_res
    assert "score" in csme_res
    assert 0.0 <= csme_res["score"] <= 100.0
    assert csme_res["annotated_rgb"].shape == (512, 512, 3)
    assert csme_res["key"] in ["Low", "Moderate", "High"]

def test_gradcam_overlay_colormaps():
    """Verifies Grad-CAM++ colormap generation with alpha blending and contours."""
    base_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
    heatmap = np.zeros((256, 256), dtype=np.float32)
    heatmap[100:150, 100:150] = 0.9

    for cmap_name in COLORMAP_OPTIONS.keys():
        overlay = generate_cam_overlay(base_rgb, heatmap, colormap_name=cmap_name, alpha=0.5, show_contours=True)
        assert overlay.shape == (256, 256, 3)
        assert overlay.dtype == np.uint8

def test_clinical_notes_generation(mock_patient_info):
    """Verifies offline clinical notes and SOAP generation."""
    notes_text, is_gemini, error_msg = generate_clinical_notes(
        stage_idx=2,
        stage_name="Stage 2: Moderate DR",
        confidence=75.0,
        patient_info=mock_patient_info
    )
    assert is_gemini is False
    assert "Summary for the Patient" in notes_text
    assert "Clinical Note (SOAP format)" in notes_text

def test_bilateral_notes_generation(mock_patient_info):
    """Verifies bilateral notes and inter-ocular discrepancy handling."""
    notes_text, is_gemini, _ = generate_bilateral_clinical_notes(
        patient_info=mock_patient_info,
        od_stage=3,
        od_conf=85.0,
        os_stage=1,
        os_conf=70.0
    )
    assert "Bilateral Patient Summary" in notes_text
    assert "Clinical SOAP Note (Bilateral)" in notes_text
    assert "Marked inter-ocular asymmetry" in notes_text

def test_pdf_report_compilation(mock_patient_info):
    """Verifies single-eye ReportLab PDF document compilation."""
    orig_rgb = np.full((300, 300, 3), 128, dtype=np.uint8)
    cam_rgb = np.full((300, 300, 3), 160, dtype=np.uint8)
    notes = "### Summary\nTest summary\n### SOAP\nSubjective test."

    pdf_buffer = generate_pdf_report(
        patient_info=mock_patient_info,
        stage_name="Stage 2: Moderate DR",
        confidence=75.0,
        original_rgb=orig_rgb,
        gradcam_rgb=cam_rgb,
        clinical_notes_text=notes,
        stage_idx=2
    )
    pdf_bytes = pdf_buffer.getvalue()
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000

def test_bilateral_pdf_compilation(mock_patient_info):
    """Verifies bilateral ReportLab PDF document compilation."""
    orig_rgb = np.full((300, 300, 3), 128, dtype=np.uint8)
    cam_rgb = np.full((300, 300, 3), 160, dtype=np.uint8)
    notes = "### Bilateral Summary\nBilateral notes."

    pdf_buffer = generate_bilateral_pdf_report(
        patient_info=mock_patient_info,
        od_stage_idx=2,
        od_confidence=75.0,
        od_orig_rgb=orig_rgb,
        od_cam_rgb=cam_rgb,
        od_blur=80.0,
        os_stage_idx=1,
        os_confidence=82.0,
        os_orig_rgb=orig_rgb,
        os_cam_rgb=cam_rgb,
        os_blur=85.0,
        clinical_notes_text=notes
    )
    pdf_bytes = pdf_buffer.getvalue()
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000

def test_pdf_report_with_clinician_signoff(mock_patient_info):
    """Verifies single and bilateral PDF compilation with attending clinician digital accreditation seal."""
    orig_rgb = np.full((300, 300, 3), 128, dtype=np.uint8)
    cam_rgb = np.full((300, 300, 3), 160, dtype=np.uint8)
    notes = "### Summary\nTest notes."
    clinician_meta = {
        "name": "Dr. A. Sharma, MD (Retina)",
        "reg_no": "MCI-RET-2018-9844",
        "is_signed": True,
        "timestamp": "20 Nov 2026, 10:15 AM",
        "notes": notes,
        "cert_hash": "CERT-84729103"
    }

    # Test single PDF with clinician seal
    buf_single = generate_pdf_report(
        patient_info=mock_patient_info,
        stage_name="Stage 3: Severe NPDR",
        confidence=92.5,
        original_rgb=orig_rgb,
        gradcam_rgb=cam_rgb,
        clinical_notes_text=notes,
        stage_idx=3,
        clinician_info=clinician_meta
    )
    bytes_single = buf_single.getvalue()
    assert bytes_single.startswith(b"%PDF")
    assert len(bytes_single) > 5000

    # Test bilateral PDF with clinician seal
    buf_bi = generate_bilateral_pdf_report(
        patient_info=mock_patient_info,
        od_stage_idx=3,
        od_confidence=92.5,
        od_orig_rgb=orig_rgb,
        od_cam_rgb=cam_rgb,
        od_blur=82.0,
        os_stage_idx=2,
        os_confidence=78.0,
        os_orig_rgb=orig_rgb,
        os_cam_rgb=cam_rgb,
        os_blur=80.0,
        clinical_notes_text=notes,
        clinician_info=clinician_meta
    )
    bytes_bi = buf_bi.getvalue()
    assert bytes_bi.startswith(b"%PDF")
    assert len(bytes_bi) > 5000

def test_camp_batch_archive():
    """Verifies batch CSV and ZIP package generation."""
    records = [
        {
            "Scan_ID": "CAMP-001",
            "Filename": "scan1.png",
            "Quality_Status": "Passed",
            "DR_Stage": "Stage 2: Moderate DR",
            "Confidence_%": 75.0,
            "Referable_DR": "Yes",
            "CSME_Risk": "Moderate",
            "_overlay_buf": b"fake_jpeg_bytes"
        }
    ]
    camp_info = {"camp_name": "Test Camp", "screener_id": "Officer 1", "location": "Hyderabad"}
    csv_bytes, zip_bytes = generate_camp_batch_archive(records, camp_info)

    assert b"Scan_ID,Filename" in csv_bytes
    assert zip_bytes.startswith(b"PK")

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        names = z.namelist()
        assert "camp_triage_manifest.csv" in names
        assert "camp_executive_summary.txt" in names
        assert "gradcam_overlays/CAMP-001_gradcam.jpg" in names

def test_build_retina_model_architectures():
    """Verifies model factory instantiates all supported modern backbones."""
    for b_key in ["efficientnet_b0", "convnext_tiny", "efficientnet_b4", "swin_t"]:
        assert b_key in SUPPORTED_BACKBONES
        model, target_layer = build_retina_model(backbone=b_key, num_classes=5)
        assert model is not None
        assert target_layer is not None


def test_multibackbone_gradcam_and_overlay_resolutions():
    """Verifies Grad-CAM++ and overlay blending succeed at each backbone's native resolution."""
    import torch
    dummy_bgr = np.full((300, 300, 3), 128, dtype=np.uint8)
    for b_key, meta in SUPPORTED_BACKBONES.items():
        res = meta["default_resolution"]
        model, target_layer = build_retina_model(backbone=b_key, num_classes=5)
        from engine import GradCAMPlusPlus
        cam = GradCAMPlusPlus(model, target_layer)
        proc_rgb, probs, pred_class, heatmap = run_inference_engine(
            model, cam, torch.device("cpu"), dummy_bgr, use_tta=False, target_size=res
        )
        assert proc_rgb.shape == (res, res, 3)
        assert heatmap.shape == (res, res)
        assert np.isfinite(heatmap).all()
        assert 0.0 <= heatmap.min() <= heatmap.max() <= 1.0
        overlay = generate_cam_overlay(proc_rgb, heatmap, show_contours=True)
        assert overlay.shape == (res, res, 3)
        assert overlay.dtype == np.uint8

def test_load_inference_system_fallback():
    """Verifies load_inference_system gracefully falls back to baseline weights when dedicated weights are absent."""
    model, cam, temp, temp_from_file, dev = load_inference_system(backbone="swin_t")
    assert model is not None
    assert cam is not None
    assert temp > 0


def test_ablation_multibackbone_temperature_and_onnx():
    """Verifies downloaded ablation backbones load checkpoint fitted_temperature and ONNX session without root temperature.txt overwrite."""
    import os
    from engine import get_model_runtime_meta

    convnext_pth = "ablation_results/ablation_convnext_512/best_convnext_tiny_512.pth"
    if not os.path.exists(convnext_pth):
        pytest.skip("Downloaded ConvNeXt ablation checkpoint not present locally")

    model, cam, temp, temp_from_file, dev = load_inference_system(backbone="convnext_tiny", use_onnx=True)
    meta = get_model_runtime_meta(model)
    assert meta["backbone"] == "convnext_tiny"
    assert meta["use_ordinal"] is True
    assert meta["framing_invariant"] is True
    assert abs(temp - 1.3705) < 0.01
    assert abs(meta["fitted_temperature"] - temp) < 1e-6
    assert temp_from_file is False
    if dev.type == "cpu":
        assert meta["ort_session"] is not None


def test_gatekeeper_structured_error_codes(sample_stage_images):
    """Verifies upgraded Input Gatekeeper returns canonical error codes (ok, blur, dark, glare, not_an_eye)."""
    from engine import evaluate_gatekeeper, GATEKEEPER_ERROR_CODES

    valid_bgr = sample_stage_images[0]["bgr"]
    gk_ok = evaluate_gatekeeper(valid_bgr)
    assert gk_ok["is_valid"] is True
    assert gk_ok["error_code"] == "ok"
    assert gk_ok["fov_coverage"] > 0.4
    assert gk_ok["fundus_score"] > 0.5

    base_sq = cv2.resize(sample_stage_images[2]["bgr"], (512, 512))

    # 1. Blur
    blur_img = cv2.GaussianBlur(base_sq, (45, 45), 18)
    gk_blur = evaluate_gatekeeper(blur_img)
    assert gk_blur["is_valid"] is False
    assert gk_blur["error_code"] == "blur"
    assert gk_blur["recapture_guidance"]

    # 2. Dark
    dark_img = (base_sq * 0.12).astype(np.uint8)
    gk_dark = evaluate_gatekeeper(dark_img)
    assert gk_dark["is_valid"] is False
    assert gk_dark["error_code"] == "dark"

    # 3. Glare
    glare_img = base_sq.copy()
    cv2.circle(glare_img, (256, 256), 160, (255, 255, 255), -1)
    gk_glare = evaluate_gatekeeper(glare_img)
    assert gk_glare["is_valid"] is False
    assert gk_glare["error_code"] == "glare"

    # 4. Non-eye (blank, noise, orange wall, white doc, blue sky, clipped FOV)
    rng = np.random.default_rng(7)
    clipped = np.zeros((512, 512, 3), dtype=np.uint8)
    clipped[:, :85] = base_sq[:, 200:285]
    non_eyes = [
        np.zeros((512, 512, 3), dtype=np.uint8),
        rng.integers(0, 255, (512, 512, 3), dtype=np.uint8),
        np.full((512, 512, 3), (30, 110, 210), dtype=np.uint8),
        np.full((512, 512, 3), (220, 150, 70), dtype=np.uint8),
        np.full((512, 512, 3), 245, dtype=np.uint8),
        clipped,
    ]
    for bad_img in non_eyes:
        gk_bad = evaluate_gatekeeper(bad_img)
        assert gk_bad["is_valid"] is False
        assert gk_bad["error_code"] == "not_an_eye"
        assert gk_bad["error_code"] in GATEKEEPER_ERROR_CODES


def test_framing_invariant_crop_and_ben_graham(sample_stage_images):
    """Verifies framing-invariant FOV cropping normalizes wide letterboxed camera frames."""
    from engine import crop_fundus_fov, fast_ben_graham

    base = cv2.resize(sample_stage_images[1]["bgr"], (400, 400))
    wide_letterbox = np.zeros((400, 900, 3), dtype=np.uint8)
    wide_letterbox[:, 250:650] = base

    cropped = crop_fundus_fov(wide_letterbox, mask_exterior=True)
    assert cropped.shape[0] == cropped.shape[1]
    assert cropped.shape[0] <= 405

    enhanced = fast_ben_graham(wide_letterbox, target_size=256, framing_invariant=True)
    assert enhanced.shape == (256, 256, 3)


def test_coral_ordinal_probs_and_referable_threshold():
    """Verifies CORAL ordinal probability conversion and sensitivity-calibrated RDR threshold."""
    from engine import ordinal_logits_to_probs_np, compute_referable_dr

    logits = np.array([[4.0, 2.0, -1.0, -4.0]], dtype=np.float32)
    probs = ordinal_logits_to_probs_np(logits, temp=1.0)
    assert probs.shape == (1, 5)
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)

    # Borderline Stage 1 argmax where P(stage>=2) = 0.35 triggers calibrated threshold 0.30
    borderline = np.array([0.20, 0.45, 0.25, 0.08, 0.02], dtype=np.float32)
    assert compute_referable_dr(borderline, pred_class=1, referable_threshold=None) is False
    assert compute_referable_dr(borderline, pred_class=1, referable_threshold=0.30) is True


def test_fast_no_cam_and_ort_path(loaded_system, sample_stage_images):
    """Verifies compute_cam=False skips Grad-CAM++ and ORT session wrapper executes cleanly."""
    from engine import ORT_AVAILABLE, load_onnx_session

    assert ORT_AVAILABLE is True
    assert load_onnx_session("nonexistent_model.onnx") is None

    model = loaded_system["model"]
    grad_cam = loaded_system["grad_cam"]
    device = loaded_system["device"]
    temp = loaded_system["temperature"]
    img_bgr = sample_stage_images[2]["bgr"]

    _, probs_cam, pred_cam, hm_cam = run_inference_engine(
        model, grad_cam, device, img_bgr, temp=temp, use_tta=True, compute_cam=True
    )
    _, probs_fast, pred_fast, hm_fast = run_inference_engine(
        model, grad_cam, device, img_bgr, temp=temp, use_tta=True, compute_cam=False
    )
    assert pred_fast == pred_cam == 2
    assert np.allclose(probs_fast, probs_cam, atol=1e-4)
    assert np.all(hm_fast == 0.0) and hm_cam.max() > 0.0

    class _DummyInput:
        name = "input"

    class _DummyOrtSession:
        def get_inputs(self):
            return [_DummyInput()]

        def run(self, _, feed):
            batch = feed["input"]
            logits = np.zeros((batch.shape[0], 5), dtype=np.float32)
            logits[:, 3] = 5.0
            return [logits]

    _, probs_ort, pred_ort, _ = run_inference_engine(
        model, grad_cam, device, img_bgr, temp=temp, use_tta=True,
        compute_cam=False, ort_session=_DummyOrtSession()
    )
    assert pred_ort == 3
    assert probs_ort[3] > 0.8


def test_zero_phi_scrubbing():
    """Verifies patient name and location are stripped before any external LLM prompt."""
    from engine import _scrub_phi_for_llm

    scrubbed = _scrub_phi_for_llm({
        "name": "Sensitive Patient Name",
        "location": "Private Clinic Address",
        "age": 54,
        "duration": 9,
        "hba1c": 8.4,
    })
    assert "name" not in scrubbed
    assert "location" not in scrubbed
    assert scrubbed == {"age": 54, "duration": 9, "hba1c": 8.4}


def test_stage0_non_referable_and_stage1_alignment(loaded_system, sample_stage_images):
    """Verifies healthy Stage 0 scans are not false-flagged as Referable DR and Stage 1 matches TTA."""
    from engine import compute_referable_dr

    model = loaded_system["model"]
    grad_cam = loaded_system["grad_cam"]
    device = loaded_system["device"]
    temp = loaded_system["temperature"]

    _, probs0, pred0, hm0 = run_inference_engine(
        model, grad_cam, device, sample_stage_images[0]["bgr"], temp=temp, use_tta=True
    )
    csme0 = detect_macular_edema_risk(sample_stage_images[0]["bgr"], heatmap=hm0, dr_stage=pred0)
    assert pred0 == 0
    assert compute_referable_dr(probs0, pred0, csme_key=csme0["key"]) is False

    _, probs1, pred1, _ = run_inference_engine(
        model, grad_cam, device, sample_stage_images[1]["bgr"], temp=temp, use_tta=True
    )
    assert pred1 == 1
    assert probs1[1] > 0.5


def test_evaluate_model_temperature_precedence(tmp_path):
    """Verifies evaluate_model prefers checkpoint fitted_temperature over root temperature.txt."""
    from evaluate_model import resolve_eval_temperature

    # Checkpoint fitted_temperature overrides root temperature.txt when --temp is omitted
    t_ckpt = resolve_eval_temperature({"fitted_temperature": 1.425}, temp_path=None)
    assert abs(t_ckpt - 1.425) < 1e-6

    # Falls back to root temperature.txt when checkpoint has no fitted_temperature
    t_root = resolve_eval_temperature({"fitted_temperature": None}, temp_path=None)
    assert abs(t_root - 1.3782) < 0.01

    # Explicit --temp file overrides checkpoint fitted_temperature
    custom_temp = tmp_path / "custom_t.txt"
    custom_temp.write_text("1.65\n", encoding="utf-8")
    t_explicit = resolve_eval_temperature({"fitted_temperature": 1.425}, temp_path=str(custom_temp))
    assert abs(t_explicit - 1.65) < 1e-6


def test_run_ensemble_inference_engine_and_fallback(loaded_system, sample_stage_images):
    """Verifies ensemble_3 soft voting, Grad-CAM++ attribution, and fallback when members are absent."""
    from engine import ENSEMBLE_BACKBONES, run_ensemble_inference_engine

    assert ENSEMBLE_BACKBONES == ("convnext_tiny", "efficientnet_b4", "efficientnet_b0")
    img_bgr = sample_stage_images[2]["bgr"]

    # Fallback case: only efficientnet_b0 provided in members -> skips absent members cleanly
    fallback_members = {
        "efficientnet_b0": (loaded_system["model"], loaded_system["grad_cam"]),
    }
    proc_fb, probs_fb, pred_fb, hm_fb, meta_fb = run_ensemble_inference_engine(
        img_bgr,
        members=fallback_members,
        use_tta=False,
        compute_cam=True,
        use_onnx=True,
        return_meta=True,
    )
    assert np.isclose(np.sum(probs_fb), 1.0, atol=1e-4)
    assert 0 <= pred_fb <= 4
    assert hm_fb.max() > 0.0
    assert proc_fb.shape[:2] == hm_fb.shape[:2]
    assert meta_fb["members"] == ["efficientnet_b0"]

    # Full available ensemble execution
    proc_rgb, probs, pred_class, heatmap, ens_meta = run_ensemble_inference_engine(
        img_bgr,
        use_tta=False,
        compute_cam=True,
        use_onnx=True,
        return_meta=True,
    )
    assert np.isclose(np.sum(probs), 1.0, atol=1e-4)
    assert pred_class == int(np.argmax(probs))
    assert heatmap.max() > 0.0
    assert proc_rgb.shape[:2] == heatmap.shape[:2]
    assert ens_meta["num_members"] >= 1
    assert ens_meta["primary_backbone"] in ENSEMBLE_BACKBONES


def test_gatekeeper_rejects_warm_landscape_sunset_clutter(sample_stage_images):
    """Verifies textured red/orange sunset landscapes fail as not_an_eye while cropped retinas still pass."""
    from engine import evaluate_gatekeeper

    # Synthetic warm red-orange sunset with sharp dark branches/horizon clutter
    h, w = 512, 512
    sunset = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / (h - 1)
        sunset[y, :] = [int(20 + 40 * t), int(50 + 120 * t), int(185 + 65 * (1 - abs(t - 0.5)))]
    cv2.circle(sunset, (200, 320), 40, (190, 240, 255), -1)
    for k in range(24):
        y0 = 100 + k * 15
        cv2.line(sunset, (20, y0), (490, y0 + (8 if k % 2 == 0 else -8)), (15, 22, 75), 3)
    cv2.line(sunset, (260, 500), (190, 120), (12, 16, 40), 6)

    gk_sunset = evaluate_gatekeeper(sunset)
    assert gk_sunset["is_valid"] is False
    assert gk_sunset["error_code"] == "not_an_eye"

    # Borderless tight center-cropped retina must still pass
    base = sample_stage_images[0]["bgr"]
    bh, bw = base.shape[:2]
    tight_crop = base[int(bh * 0.18):int(bh * 0.82), int(bw * 0.18):int(bw * 0.82)]
    gk_crop = evaluate_gatekeeper(tight_crop)
    assert gk_crop["is_valid"] is True
    assert gk_crop["error_code"] == "ok"
