"""
tests/test_api.py: Integration tests for FastAPI endpoints.
"""
import io
import base64
import zipfile
import pytest

def test_api_root(client):
    """Verifies that root returns service info and endpoints."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "Retina Insight" in data["service"]
    assert "/health" in data["endpoints"]

def test_api_health(client):
    """Verifies that /health returns healthy status, model details, and calibration temp."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "EfficientNet" in data["model"]
    assert data["calibration_temperature"] > 0

def test_api_benchmarks(client):
    """Verifies /api/v1/benchmarks returns validated metrics."""
    response = client.get("/api/v1/benchmarks")
    assert response.status_code == 200
    data = response.json()
    assert "qwk" in data["aptos_validation_split"]
    assert "auc_referable" in data["idrid_external_test"]

def test_screen_single_endpoint(client, sample_stage_images):
    """Verifies POST /api/v1/screen on verified clinical sample."""
    sample = sample_stage_images[2]
    files = {"file": (sample["filename"], sample["bytes"], "image/png")}
    response = client.post(
        "/api/v1/screen?use_tta=true&include_overlay=true&include_csme=true",
        files=files
    )
    assert response.status_code == 200
    data = response.json()

    assert data["quality"]["is_valid"] is True
    assert data["predicted_stage"] == 2
    assert "Stage 2" in data["stage_name"]
    assert data["referable_dr"] is True
    assert len(data["stage_probabilities"]) == 5
    assert "csme" in data
    assert data["csme"]["risk_level"] in ["Low", "Moderate", "High"]

    # Verify base64 overlays
    assert data["cam_overlay_base64"] is not None
    overlay_bytes = base64.b64decode(data["cam_overlay_base64"])
    assert len(overlay_bytes) > 500

    assert data["csme_annotated_base64"] is not None
    csme_bytes = base64.b64decode(data["csme_annotated_base64"])
    assert len(csme_bytes) > 500

def test_screen_corrupted_file(client):
    """Verifies that non-image file uploads return HTTP 400 Bad Request."""
    files = {"file": ("corrupt.png", b"this is not an image", "image/png")}
    response = client.post("/api/v1/screen", files=files)
    assert response.status_code == 400
    assert "not a valid or readable image" in response.json()["detail"]

def test_screen_bilateral_endpoint(client, sample_stage_images):
    """Verifies POST /api/v1/screen-bilateral with Right Eye (OD) and Left Eye (OS)."""
    sample_od = sample_stage_images[2]  # Stage 2
    sample_os = sample_stage_images[0]  # Stage 0

    files = {
        "file_od": (sample_od["filename"], sample_od["bytes"], "image/png"),
        "file_os": (sample_os["filename"], sample_os["bytes"], "image/png")
    }
    response = client.post("/api/v1/screen-bilateral?use_tta=true&include_overlay=true", files=files)
    assert response.status_code == 200
    data = response.json()

    assert data["od"]["predicted_stage"] == 2
    assert data["os"]["predicted_stage"] == 0
    assert data["overall_stage"] == 2
    assert "Right Eye (OD)" in data["governing_eye"]
    assert data["asymmetry_stage_delta"] == 2
    assert data["clinical_red_flag"] is True

def test_screen_batch_endpoint(client, sample_stage_images):
    """Verifies POST /api/v1/screen-batch triage on multiple images."""
    files = [
        ("files", (sample_stage_images[0]["filename"], sample_stage_images[0]["bytes"], "image/png")),
        ("files", (sample_stage_images[1]["filename"], sample_stage_images[1]["bytes"], "image/png")),
        ("files", (sample_stage_images[2]["filename"], sample_stage_images[2]["bytes"], "image/png"))
    ]
    response = client.post("/api/v1/screen-batch", files=files)
    assert response.status_code == 200
    data = response.json()

    assert data["total_scanned"] == 3
    assert data["quality_passed"] == 3
    assert len(data["manifest"]) == 3
    assert "RETINA INSIGHT CAMP SUMMARY" in data["executive_summary"]

def test_export_single_pdf_endpoint(client, sample_stage_images):
    """Verifies POST /api/v1/report/pdf streams valid PDF."""
    sample = sample_stage_images[2]
    files = {"file": (sample["filename"], sample["bytes"], "image/png")}
    data = {
        "patient_name": "Suresh Patel",
        "age": 58,
        "gender": "Male",
        "duration_years": 11,
        "hba1c": 8.7,
        "location": "Secunderabad"
    }
    response = client.post("/api/v1/report/pdf", files=files, data=data)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")
    assert len(response.content) > 5000

def test_export_bilateral_pdf_endpoint(client, sample_stage_images):
    """Verifies POST /api/v1/report/bilateral-pdf streams valid bilateral PDF."""
    files = {
        "file_od": (sample_stage_images[2]["filename"], sample_stage_images[2]["bytes"], "image/png"),
        "file_os": (sample_stage_images[1]["filename"], sample_stage_images[1]["bytes"], "image/png")
    }
    data = {
        "patient_name": "Anita Sharma",
        "age": 52,
        "gender": "Female",
        "duration_years": 6,
        "hba1c": 7.4,
        "location": "Hyderabad"
    }
    response = client.post("/api/v1/report/bilateral-pdf", files=files, data=data)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")
    assert len(response.content) > 5000

def test_export_camp_archive_zip_endpoint(client, sample_stage_images):
    """Verifies POST /api/v1/report/camp-archive streams valid ZIP package."""
    files = [
        ("files", (sample_stage_images[0]["filename"], sample_stage_images[0]["bytes"], "image/png")),
        ("files", (sample_stage_images[2]["filename"], sample_stage_images[2]["bytes"], "image/png"))
    ]
    response = client.post("/api/v1/report/camp-archive", files=files)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert response.content.startswith(b"PK")

    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        names = z.namelist()
        assert "camp_triage_manifest.csv" in names
        assert "camp_executive_summary.txt" in names

def test_export_pdf_with_clinician_signoff_endpoint(client, sample_stage_images):
    """Verifies POST /api/v1/report/pdf with clinician accreditation form fields."""
    sample = sample_stage_images[1]
    files = {"file": (sample["filename"], sample["bytes"], "image/png")}
    data = {
        "patient_name": "Dr. Verified Patient",
        "age": 60,
        "gender": "Male",
        "duration_years": 10,
        "hba1c": 7.9,
        "location": "Hyderabad",
        "clinician_name": "Dr. A. Sharma, MD (Retina)",
        "clinician_reg_no": "MCI-RET-2018-9844"
    }
    response = client.post("/api/v1/report/pdf", files=files, data=data)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")
    assert len(response.content) > 5000


def test_api_zero_phi_headers_and_health_onnx(client):
    """Verifies zero-PHI cache/security headers and ONNX Runtime status on /health."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "no-store" in resp.headers.get("cache-control", "")
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-phi-persistence") == "zero-persistence"
    data = resp.json()
    assert data["zero_phi_mode"] is True
    assert data["onnx_runtime_available"] is True


def test_screen_gatekeeper_422_structured_codes(client, sample_stage_images):
    """Verifies /api/v1/screen returns HTTP 422 with structured recapture error_code for blur/dark/glare/not_an_eye."""
    import cv2
    import numpy as np

    base_sq = cv2.resize(sample_stage_images[2]["bgr"], (512, 512))

    def _to_png(arr):
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        return buf.tobytes()

    glare_img = base_sq.copy()
    cv2.circle(glare_img, (256, 256), 160, (255, 255, 255), -1)

    cases = [
        ("blur", cv2.GaussianBlur(base_sq, (45, 45), 18)),
        ("dark", (base_sq * 0.12).astype(np.uint8)),
        ("glare", glare_img),
        ("not_an_eye", np.full((512, 512, 3), (30, 110, 210), dtype=np.uint8)),
    ]
    for expected_code, img_arr in cases:
        resp = client.post(
            "/api/v1/screen",
            files={"file": (f"{expected_code}.png", _to_png(img_arr), "image/png")},
        )
        assert resp.status_code == 422
        assert resp.headers.get("x-gatekeeper-error-code") == expected_code
        body = resp.json()
        assert body["error_code"] == expected_code
        assert isinstance(body["detail"], str) and expected_code in body["detail"]
        assert body["recapture_guidance"]


def test_screen_fast_no_overlay_mode(client, sample_stage_images):
    """Verifies fast inference path when include_overlay=false & include_csme=false."""
    sample = sample_stage_images[0]
    resp = client.post(
        "/api/v1/screen?include_overlay=false&include_csme=false&use_tta=true",
        files={"file": (sample["filename"], sample["bytes"], "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["cam_overlay_base64"] is None
    assert body["csme_annotated_base64"] is None
    assert body["quality"]["error_code"] == "ok"
    assert body["inference_ms"] > 0
    assert 0.0 <= body["referable_probability_pct"] <= 100.0


def test_screen_batch_mixed_valid_and_rejected(client, sample_stage_images):
    """Verifies batch triage captures structured error_code on rejected scans alongside valid ones."""
    import cv2
    import numpy as np

    base_sq = cv2.resize(sample_stage_images[2]["bgr"], (512, 512))
    _, blur_buf = cv2.imencode(".png", cv2.GaussianBlur(base_sq, (45, 45), 18))
    _, wall_buf = cv2.imencode(".png", np.full((512, 512, 3), (30, 110, 210), dtype=np.uint8))

    files = [
        ("files", (sample_stage_images[0]["filename"], sample_stage_images[0]["bytes"], "image/png")),
        ("files", ("blurry.png", blur_buf.tobytes(), "image/png")),
        ("files", ("wall.png", wall_buf.tobytes(), "image/png")),
    ]
    resp = client.post("/api/v1/screen-batch", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_scanned"] == 3
    assert data["quality_passed"] == 1
    assert data["quality_rejected"] == 2
    codes = [rec["error_code"] for rec in data["manifest"]]
    assert codes == ["ok", "blur", "not_an_eye"]


def test_screen_empty_upload_400(client):
    """Verifies empty 0-byte upload returns HTTP 400."""
    resp = client.post("/api/v1/screen", files={"file": ("empty.png", b"", "image/png")})
    assert resp.status_code == 400


def test_stage0_non_referable_override_pdf_and_ui_mount(client, sample_stage_images):
    """Verifies healthy Stage 0 screening is non-referable, override PDF fields work, and /ui mounts cleanly."""
    s0 = sample_stage_images[0]
    r_screen = client.post(
        "/api/v1/screen?include_overlay=true&include_csme=true",
        files={"file": (s0["filename"], s0["bytes"], "image/png")},
    )
    assert r_screen.status_code == 200
    body = r_screen.json()
    assert body["predicted_stage"] == 0
    assert body["referable_dr"] is False

    r_pdf = client.post(
        "/api/v1/report/pdf",
        files={"file": (s0["filename"], s0["bytes"], "image/png")},
        data={
            "patient_name": "Lakshmi Devi",
            "age": 46,
            "gender": "Female",
            "duration_years": 3,
            "hba1c": 6.5,
            "location": "Hyderabad",
            "clinician_name": "Dr. Priya Nair [Override: Stage 1: Mild DR]",
            "clinician_reg_no": "MCI-RET-2018-9844",
            "override_stage": 1,
            "override_reason": "Subtle dot hemorrhage noted on slit-lamp exam",
        },
    )
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")

    r_ui = client.get("/ui/")
    assert r_ui.status_code == 200
    assert "Retina Insight" in r_ui.text

    r_js = client.get("/ui/app.js")
    assert r_js.status_code == 200
    assert "javascript" in r_js.headers.get("content-type", "")


def test_screen_multibackbone_convnext_onnx(client, sample_stage_images):
    """Verifies /api/v1/screen serves convnext_tiny via ONNX Runtime when local ablation checkpoint is present."""
    import os
    convnext_pth = "ablation_results/ablation_convnext_512/best_convnext_tiny_512.pth"
    if not os.path.exists(convnext_pth):
        pytest.skip("Downloaded ConvNeXt ablation checkpoint not present locally")

    s2 = sample_stage_images[2]
    resp = client.post(
        "/api/v1/screen?backbone=convnext_tiny&include_overlay=false&include_csme=false&use_tta=false&use_onnx=true",
        files={"file": (s2["filename"], s2["bytes"], "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0 <= body["predicted_stage"] <= 4
    assert body["runtime_backend"].startswith("onnxruntime-cpu")

    pdf_resp = client.post(
        "/api/v1/report/pdf",
        files={"file": (s2["filename"], s2["bytes"], "image/png")},
        data={"backbone": "convnext_tiny", "patient_name": "ConvNeXt Verify"},
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF")


def test_api_helpers_clinician_whitespace_and_filename():
    """Verifies clinician registration whitespace fallback, backend label, and safe PDF filename sanitization."""
    from api import _build_clinician_info, _resolve_backend_label, _safe_pdf_filename

    c_info = _build_clinician_info("Dr. Rao", "   ", override_stage=2, override_stage_name="Stage 2: Moderate DR")
    assert c_info is not None
    assert c_info["name"] == "Dr. Rao"
    assert c_info["reg_no"] == "MCI-RET-VALIDATED"
    assert c_info["override_stage_idx"] == 2

    assert _build_clinician_info("   ", "REG-1") is None
    assert _resolve_backend_label(object(), True, True, "cpu") == "onnxruntime-cpu+gradcam"
    assert _resolve_backend_label(object(), False, True, "cpu") == "onnxruntime-cpu"
    assert _resolve_backend_label(None, True, True, "cpu") == "pytorch-cpu"
    assert _safe_pdf_filename("Retina_Report", "!!!").startswith("Retina_Report_Patient_")


def test_screen_bilateral_and_pdf_ensemble_3(client, sample_stage_images):
    """Verifies /screen, /screen-bilateral, and /report/pdf support backbone=ensemble_3 with cached models."""
    s0 = sample_stage_images[0]
    s2 = sample_stage_images[2]

    resp = client.post(
        "/api/v1/screen?backbone=ensemble_3&include_overlay=true&include_csme=false&use_tta=false&use_onnx=true",
        files={"file": (s2["filename"], s2["bytes"], "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    prob_sum = sum(p["probability_pct"] for p in body["stage_probabilities"])
    assert 99.5 <= prob_sum <= 100.5
    assert body["cam_overlay_base64"]
    assert body["runtime_backend"].startswith("ensemble-")
    assert "gradcam" in body["runtime_backend"]

    resp_pt = client.post(
        "/api/v1/screen?backbone=ensemble_3&include_overlay=false&include_csme=false&use_tta=false&use_onnx=false",
        files={"file": (s0["filename"], s0["bytes"], "image/png")},
    )
    assert resp_pt.status_code == 200
    body_pt = resp_pt.json()
    assert body_pt["runtime_backend"].startswith("ensemble-")
    assert "pytorch" in body_pt["runtime_backend"]
    assert isinstance(body_pt["referable_dr"], bool)

    bi_resp = client.post(
        "/api/v1/screen-bilateral?backbone=ensemble_3&include_overlay=false&use_tta=false&use_onnx=true",
        files={
            "file_od": (s2["filename"], s2["bytes"], "image/png"),
            "file_os": (s0["filename"], s0["bytes"], "image/png"),
        },
    )
    assert bi_resp.status_code == 200
    bi_body = bi_resp.json()
    assert bi_body["od"]["runtime_backend"].startswith("ensemble-")
    assert 99.5 <= sum(p["probability_pct"] for p in bi_body["os"]["stage_probabilities"]) <= 100.5

    pdf_resp = client.post(
        "/api/v1/report/pdf",
        files={"file": (s2["filename"], s2["bytes"], "image/png")},
        data={"backbone": "ensemble_3", "patient_name": "Ensemble Verify"},
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF")
