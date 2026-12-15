"""
api.py: Retina Insight Production-Ready FastAPI Microservice
Provides headless RESTful endpoints for automated diabetic retinopathy grading,
Grad-CAM++ lesion localization, ETDRS CSME risk detection, bilateral (OD vs OS) triage,
optional ONNX Runtime CPU acceleration, structured Input Gatekeeper recapture codes,
and strict zero-PHI ReportLab PDF report exports.
"""
import asyncio
import time
import base64
import mimetypes
import os
import re
import cv2
import numpy as np
from contextlib import asynccontextmanager
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, Form, Query, HTTPException, Request, status
from fastapi.responses import JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import (
    NUM_CLASSES,
    DEFAULT_TEMPERATURE,
    LOW_CONFIDENCE_THRESHOLD,
    BENCHMARKS,
    EXTERNAL,
    SUPPORTED_BACKBONES,
    ENSEMBLE_BACKBONE_ID,
    ENSEMBLE_BACKBONES,
    CLINICAL_PROTOCOLS,
    DIAGNOSIS_INFO,
    CSME_INFO,
    COLORMAP_OPTIONS,
    ORT_AVAILABLE,
    assess_image_quality,
    evaluate_gatekeeper,
    compute_referable_dr,
    get_model_runtime_meta,
    load_inference_system,
    run_inference_engine,
    run_ensemble_inference_engine,
    generate_cam_overlay,
    detect_macular_edema_risk,
    generate_camp_batch_archive,
    generate_clinical_notes,
    generate_bilateral_clinical_notes,
    generate_pdf_report,
    generate_bilateral_pdf_report
)

START_TIME = time.time()
SYSTEM_STATE = {}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024   # 20 MB per image guard
MAX_IMAGE_DIM = 12000
MAX_BATCH_FILES = 100

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load PyTorch model weights, Grad-CAM++, temperature, and optional ONNX session
    model, grad_cam, temp, temp_from_file, device = load_inference_system(
        model_path="best_retina_model.pth",
        temp_path="temperature.txt",
        backbone="efficientnet_b0",
        use_onnx=True,
    )
    SYSTEM_STATE["model"] = model
    SYSTEM_STATE["grad_cam"] = grad_cam
    SYSTEM_STATE["temperature"] = temp
    SYSTEM_STATE["device"] = device
    SYSTEM_STATE["temp_from_file"] = temp_from_file
    SYSTEM_STATE["models_cache"] = {
        "efficientnet_b0": (model, grad_cam)
    }
    yield
    # Shutdown
    SYSTEM_STATE.clear()

def get_backbone_model(backbone_name: str = "efficientnet_b0"):
    key = backbone_name if backbone_name in SUPPORTED_BACKBONES else "efficientnet_b0"
    if "models_cache" not in SYSTEM_STATE:
        SYSTEM_STATE["models_cache"] = {}
    if key not in SYSTEM_STATE["models_cache"]:
        m, c, _, _, _ = load_inference_system(backbone=key, use_onnx=True)
        SYSTEM_STATE["models_cache"][key] = (m, c)
    cur_model, cur_cam = SYSTEM_STATE["models_cache"][key]
    b_info = SUPPORTED_BACKBONES[key]
    target_size = b_info.get("default_resolution", 256)
    return cur_model, cur_cam, target_size, key


def _get_ensemble_members() -> dict:
    """Returns cached member models for ENSEMBLE_BACKBONES without reloading from disk per request."""
    members = {}
    device = SYSTEM_STATE.get("device")
    default_temp = float(SYSTEM_STATE.get("temperature", DEFAULT_TEMPERATURE))
    for b_key in ENSEMBLE_BACKBONES:
        try:
            m, c, res, _ = get_backbone_model(b_key)
            meta = get_model_runtime_meta(m)
            if meta.get("backbone") != b_key:
                continue
            members[b_key] = {
                "model": m,
                "grad_cam": c,
                "target_size": res,
                "device": device,
                "temp": float(meta.get("fitted_temperature", default_temp)),
            }
        except Exception:
            continue
    if not members:
        m, c, res, resolved_key = get_backbone_model("efficientnet_b0")
        meta = get_model_runtime_meta(m)
        members[resolved_key] = {
            "model": m,
            "grad_cam": c,
            "target_size": res,
            "device": device,
            "temp": float(meta.get("fitted_temperature", default_temp)),
        }
    return members


def _resolve_ensemble_backend_label(ens_meta: dict) -> str:
    """Formats runtime backend label for multi-backbone ensemble inference."""
    n = int(ens_meta.get("num_members", 1))
    engine_mode = "onnx" if ens_meta.get("used_onnx") else "pytorch"
    cam_suffix = "+gradcam" if ens_meta.get("compute_cam") else ""
    return f"ensemble-{n} ({engine_mode}{cam_suffix})"


def _prepare_backbone_runner(backbone: str, use_onnx: bool):
    """Builds a closure executing either ensemble_3 or single-backbone inference using cached models."""
    if str(backbone or "").strip().lower() == ENSEMBLE_BACKBONE_ID:
        members = _get_ensemble_members()

        def _infer_ensemble(img_bgr, use_tta=True, multi_scale=False, compute_cam=True, framing_invariant=None):
            proc_rgb, probs, pred_class, heatmap, ens_meta = run_ensemble_inference_engine(
                img_bgr,
                members=members,
                use_tta=use_tta,
                multi_scale=multi_scale,
                compute_cam=compute_cam,
                use_onnx=use_onnx,
                framing_invariant=framing_invariant,
                return_meta=True,
            )
            return proc_rgb, probs, pred_class, heatmap, _resolve_ensemble_backend_label(ens_meta), ens_meta.get("referable_threshold")

        return _infer_ensemble

    model, grad_cam, target_size, _ = get_backbone_model(backbone)
    meta = get_model_runtime_meta(model)
    device = SYSTEM_STATE["device"]
    temp = float(meta.get("fitted_temperature", SYSTEM_STATE["temperature"]))
    active_ort = meta.get("ort_session") if use_onnx else None
    ref_thr = meta.get("referable_threshold")

    def _infer_single(img_bgr, use_tta=True, multi_scale=False, compute_cam=True, framing_invariant=None):
        proc_rgb, probs, pred_class, heatmap = run_inference_engine(
            model,
            grad_cam,
            device,
            img_bgr,
            temp=temp,
            use_tta=use_tta,
            multi_scale=multi_scale,
            target_size=target_size,
            compute_cam=compute_cam,
            ort_session=active_ort if use_onnx else None,
            framing_invariant=framing_invariant,
        )
        return proc_rgb, probs, pred_class, heatmap, _resolve_backend_label(active_ort, compute_cam, use_tta, device), ref_thr

    return _infer_single

app = FastAPI(
    title="Retina Insight — Clinical Decision Support API",
    description=(
        "Production-grade ophthalmic AI microservice providing automated 5-stage Diabetic Retinopathy "
        "grading, Grad-CAM++ lesion localization, ETDRS Clinically Significant Macular Edema (CSME) "
        "risk detection, bilateral OD/OS triage, ONNX Runtime CPU acceleration, and zero-PHI PDF export."
    ),
    version="2.5.0",
    lifespan=lifespan
)

# Strict Zero-PHI No-Store & Security Headers Middleware
@app.middleware("http")
async def add_zero_phi_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-PHI-Persistence"] = "zero-persistence"
    return response

# CORS Middleware for integration with HIS, PACS, and web applications
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ----------------- PYDANTIC SCHEMAS -----------------
class HealthCheckResponse(BaseModel):
    status: str = Field(..., examples=["healthy"])
    model: str = Field(..., examples=["EfficientNet-B0 + 5-Class Head"])
    device: str = Field(..., examples=["cpu"])
    calibration_temperature: float = Field(..., examples=[1.3782])
    uptime_seconds: float = Field(..., examples=[120.4])
    version: str = Field(..., examples=["2.5.0"])
    supported_architectures: Optional[List[str]] = None
    onnx_runtime_available: bool = False
    onnx_loaded_backbones: List[str] = Field(default_factory=list)
    zero_phi_mode: bool = True

class SystemBenchmarksResponse(BaseModel):
    aptos_validation_split: dict
    idrid_external_test: dict
    calibration_temperature: float
    confidence_alert_threshold: float
    supported_backbones: Optional[dict] = None

class QualityReport(BaseModel):
    is_valid: bool = Field(..., examples=[True])
    message: str = Field(..., examples=["Passed: image quality acceptable"])
    blur_score: float = Field(..., examples=[79.7])
    brightness: float = Field(..., examples=[125.4])
    error_code: str = Field("ok", examples=["ok"])
    recapture_guidance: Optional[str] = None
    glare_ratio: Optional[float] = None
    fov_coverage: Optional[float] = None
    fov_circularity: Optional[float] = None
    fundus_score: Optional[float] = None

class StageProbability(BaseModel):
    stage: int = Field(..., examples=[2])
    name: str = Field(..., examples=["Stage 2: Moderate DR"])
    probability_pct: float = Field(..., examples=[73.0])

class CSMEReport(BaseModel):
    risk_level: str = Field(..., examples=["Moderate"])
    status: str = Field(..., examples=["CSME Equivocal / Moderate Risk"])
    score: float = Field(..., examples=[35.3])
    badge_color: str = Field(..., examples=["orange"])
    foveal_exudates_px: int = Field(..., examples=[0])
    macular_exudates_px: int = Field(..., examples=[1413])
    foveal_attention_intensity: float = Field(..., examples=[0.15])
    etdrs_finding: str = Field(..., examples=["Hard exudates in macular periphery"])
    clinical_directive: str = Field(..., examples=["OCT Macula recommended within 4-6 weeks"])

class ClinicalCarePlan(BaseModel):
    triage_urgency: str = Field(..., examples=["Referable Diabetic Retinopathy (Moderate Risk)"])
    timeline: str = Field(..., examples=["Specialist referral within 2 to 3 months"])
    referral_level: str = Field(..., examples=["Comprehensive Ophthalmologist / Retina Clinic"])
    diagnostic_workup: str = Field(..., examples=["OCT Macula + Dilated Fundus Examination"])
    target_goals: List[str]

class ScreenResult(BaseModel):
    scan_id: str = Field(..., examples=["SCAN-001"])
    quality: QualityReport
    predicted_stage: int = Field(..., examples=[2])
    stage_name: str = Field(..., examples=["Stage 2: Moderate DR"])
    calibrated_confidence_pct: float = Field(..., examples=[73.0])
    low_confidence_flag: bool = Field(..., examples=[False])
    referable_dr: bool = Field(..., examples=[True])
    stage_probabilities: List[StageProbability]
    csme: CSMEReport
    care_plan: ClinicalCarePlan
    cam_overlay_base64: Optional[str] = None
    csme_annotated_base64: Optional[str] = None
    referable_probability_pct: Optional[float] = None
    inference_ms: Optional[float] = None
    runtime_backend: Optional[str] = None

class BilateralScreenResult(BaseModel):
    od: ScreenResult
    os: ScreenResult
    overall_stage: int = Field(..., examples=[2])
    overall_stage_name: str = Field(..., examples=["Stage 2: Moderate DR"])
    governing_eye: str = Field(..., examples=["Right Eye (OD)"])
    asymmetry_stage_delta: int = Field(..., examples=[1])
    asymmetry_classification: str = Field(..., examples=["Mild Inter-Ocular Asymmetry"])
    clinical_red_flag: bool = Field(..., examples=[False])
    overall_urgency: str = Field(..., examples=["Referable Diabetic Retinopathy (Moderate Risk)"])
    overall_timeline: str = Field(..., examples=["Specialist referral within 2 to 3 months"])
    recommended_action: str

class BatchManifestRecord(BaseModel):
    scan_id: str
    filename: str
    quality_status: str
    dr_stage: str
    confidence_pct: float
    referable: str
    csme_risk: str
    csme_score: float
    triage_urgency: str
    follow_up: str
    action: str
    error_code: str = "ok"
    recapture_guidance: Optional[str] = None

class BatchScreenResult(BaseModel):
    total_scanned: int
    quality_passed: int
    quality_rejected: int
    referable_dr_count: int
    sight_threatening_count: int
    csme_alert_count: int
    manifest: List[BatchManifestRecord]
    executive_summary: str

# ----------------- HELPER FUNCTIONS -----------------
def _validate_upload_size(file_bytes: bytes):
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty."
        )
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."
        )

def _decode_image_bytes(file_bytes: bytes) -> np.ndarray:
    _validate_upload_size(file_bytes)
    nparr = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid or readable image."
        )
    h, w = img_bgr.shape[:2]
    if h > MAX_IMAGE_DIM or w > MAX_IMAGE_DIM:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image dimensions ({w}x{h}) exceed safety limit ({MAX_IMAGE_DIM}px)."
        )
    return img_bgr

def _encode_b64(rgb_array: np.ndarray, ext: str = ".jpg") -> str:
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    is_ok, buffer = cv2.imencode(ext, bgr)
    if not is_ok:
        return ""
    return base64.b64encode(buffer).decode("utf-8")

def _quality_report_from_gk(gk: dict) -> QualityReport:
    return QualityReport(
        is_valid=bool(gk["is_valid"]),
        message=str(gk["message"]),
        blur_score=round(float(gk["blur_score"]), 1),
        brightness=round(float(gk["brightness"]), 1),
        error_code=str(gk.get("error_code", "ok")),
        recapture_guidance=gk.get("recapture_guidance"),
        glare_ratio=gk.get("glare_ratio"),
        fov_coverage=gk.get("fov_coverage"),
        fov_circularity=gk.get("fov_circularity"),
        fundus_score=gk.get("fundus_score"),
    )

def _gatekeeper_422_response(gk: dict, prefix: str = "Image failed automated quality check") -> JSONResponse:
    code = str(gk.get("error_code", "not_an_eye"))
    detail = (
        f"{prefix} [{code}]: {gk['message']} "
        f"(Blur: {gk['blur_score']:.1f}, Brightness: {gk['brightness']:.1f})"
    )
    return JSONResponse(
        status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
        content={
            "detail": detail,
            "error_code": code,
            "recapture_guidance": gk.get("recapture_guidance"),
            "quality": _quality_report_from_gk(gk).model_dump(),
        },
        headers={"X-Gatekeeper-Error-Code": code},
    )

def _resolve_backend_label(active_ort, compute_cam: bool, use_tta: bool, device) -> str:
    """Returns canonical runtime backend label matching actual ONNX/PyTorch execution."""
    if active_ort is not None and compute_cam and use_tta:
        return "onnxruntime-cpu+gradcam"
    if active_ort is not None and not compute_cam:
        return "onnxruntime-cpu"
    return f"pytorch-{device}"


def _build_clinician_info(
    clinician_name: Optional[str],
    clinician_reg_no: Optional[str],
    override_stage: Optional[int] = None,
    override_stage_name: Optional[str] = None,
    override_reason: Optional[str] = None,
    bilateral: bool = False,
) -> Optional[dict]:
    """Builds digital clinician sign-off metadata with whitespace-safe registration fallback."""
    if not clinician_name or not clinician_name.strip():
        return None
    c_info = {
        "name": clinician_name.strip(),
        "reg_no": (clinician_reg_no or "").strip() or "MCI-RET-VALIDATED",
        "is_signed": True,
        "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    }
    if override_stage is not None:
        if bilateral:
            c_info["override_overall_stage"] = int(override_stage)
        else:
            c_info["override_stage_idx"] = int(override_stage)
            if override_stage_name:
                c_info["override_stage_name"] = override_stage_name
            if override_reason and override_reason.strip():
                c_info["override_reason"] = override_reason.strip()
    return c_info


def _safe_pdf_filename(prefix: str, patient_name: str) -> str:
    """Generates a sanitized attachment filename for ephemeral PDF responses."""
    safe_name = re.sub(r'[^A-Za-z0-9_-]+', '_', patient_name or "").strip("_ ") or "Patient"
    return f"{prefix}_{safe_name}_{datetime.now().strftime('%Y%m%d')}.pdf"


# ----------------- CORE API ENDPOINTS -----------------
@app.get("/", summary="API Root & Status", tags=["General"])
async def root():
    """Returns microservice identity and link to interactive OpenAPI Swagger docs."""
    return {
        "service": "Retina Insight — Clinical Decision Support API",
        "version": "2.5.0",
        "ui": "/ui",
        "documentation": "/docs",
        "endpoints": [
            "/health",
            "/api/v1/benchmarks",
            "/api/v1/screen",
            "/api/v1/screen-bilateral",
            "/api/v1/screen-batch",
            "/api/v1/report/pdf",
            "/api/v1/report/bilateral-pdf",
            "/api/v1/report/camp-archive"
        ]
    }

def _build_screen_result(
    scan_id: str,
    gk: dict,
    probs: np.ndarray,
    pred_class: int,
    csme_res: dict,
    referable_threshold: Optional[float] = None,
    cam_b64: Optional[str] = None,
    csme_b64: Optional[str] = None,
    inference_ms: Optional[float] = None,
    runtime_backend: Optional[str] = None,
) -> ScreenResult:
    conf = float(probs[pred_class] * 100.0)
    proto = CLINICAL_PROTOCOLS[pred_class]
    p_ref = float(np.sum(probs[2:]) * 100.0)
    is_referable = compute_referable_dr(
        probs, pred_class, csme_key=csme_res["key"], referable_threshold=referable_threshold
    )
    stage_probs = [
        StageProbability(
            stage=i,
            name=DIAGNOSIS_INFO[i]["name"],
            probability_pct=round(float(probs[i] * 100.0), 2),
        )
        for i in range(NUM_CLASSES)
    ]
    return ScreenResult(
        scan_id=scan_id,
        quality=_quality_report_from_gk(gk),
        predicted_stage=pred_class,
        stage_name=DIAGNOSIS_INFO[pred_class]["name"],
        calibrated_confidence_pct=round(conf, 2),
        low_confidence_flag=bool(conf < LOW_CONFIDENCE_THRESHOLD),
        referable_dr=is_referable,
        stage_probabilities=stage_probs,
        csme=CSMEReport(
            risk_level=csme_res["key"],
            status=csme_res["status"],
            score=round(float(csme_res["score"]), 1),
            badge_color=csme_res["badge_color"],
            foveal_exudates_px=csme_res["foveal_exudates"],
            macular_exudates_px=csme_res["macular_exudates"],
            foveal_attention_intensity=round(float(csme_res["foveal_cam_intensity"]), 3),
            etdrs_finding=csme_res["desc"],
            clinical_directive=csme_res["action"],
        ),
        care_plan=ClinicalCarePlan(
            triage_urgency=proto["urgency"],
            timeline=proto["timeline"],
            referral_level=proto["referral_level"],
            diagnostic_workup=proto["workup"],
            target_goals=proto["target_goals"],
        ),
        cam_overlay_base64=cam_b64,
        csme_annotated_base64=csme_b64,
        referable_probability_pct=round(p_ref, 2),
        inference_ms=round(float(inference_ms), 2) if inference_ms is not None else None,
        runtime_backend=runtime_backend,
    )


@app.get("/health", response_model=HealthCheckResponse, summary="Readiness & Liveness Probe", tags=["General"])
async def health_check():
    """Checks whether model weights, calibration factors, ONNX Runtime status, and device are ready."""
    model = SYSTEM_STATE.get("model")
    device = SYSTEM_STATE.get("device", "cpu")
    temp = SYSTEM_STATE.get("temperature", DEFAULT_TEMPERATURE)

    if model is None:
        raise HTTPException(status_code=503, detail="Model weights are not loaded.")

    cache = SYSTEM_STATE.get("models_cache", {})
    onnx_loaded = [
        k for k, (m, _) in cache.items()
        if get_model_runtime_meta(m).get("ort_session") is not None
    ]

    return HealthCheckResponse(
        status="healthy",
        model="EfficientNet-B0 + 5-Class Head",
        device=str(device),
        calibration_temperature=float(temp),
        uptime_seconds=round(time.time() - START_TIME, 2),
        version="2.5.0",
        supported_architectures=list(SUPPORTED_BACKBONES.keys()),
        onnx_runtime_available=bool(ORT_AVAILABLE),
        onnx_loaded_backbones=onnx_loaded,
        zero_phi_mode=True,
    )

@app.get("/api/v1/benchmarks", response_model=SystemBenchmarksResponse, summary="Model Benchmarks & Calibration", tags=["Clinical"])
async def get_benchmarks():
    """Returns validated internal APTOS and external IDRiD diagnostic benchmarks."""
    return SystemBenchmarksResponse(
        aptos_validation_split=BENCHMARKS,
        idrid_external_test=EXTERNAL,
        calibration_temperature=SYSTEM_STATE.get("temperature", DEFAULT_TEMPERATURE),
        confidence_alert_threshold=LOW_CONFIDENCE_THRESHOLD,
        supported_backbones=SUPPORTED_BACKBONES
    )

@app.post("/api/v1/screen", response_model=ScreenResult, summary="Single Retinal Fundus Screening", tags=["Clinical"])
async def screen_single_fundus(
    file: UploadFile = File(..., description="Fundus photograph image (.png, .jpg, .jpeg)"),
    scan_id: str = Query("SCAN-001", description="Unique clinic / study accession ID"),
    backbone: str = Query("efficientnet_b0", description="Backbone architecture (efficientnet_b0, convnext_tiny, efficientnet_b4, swin_t, ensemble_3)"),
    use_tta: bool = Query(True, description="Enable 4-fold rotational/flip Test-Time Augmentation"),
    multi_scale: bool = Query(False, description="Enable multi-scale center zoom crop ensemble"),
    include_overlay: bool = Query(False, description="Return base64-encoded Grad-CAM++ JPEG overlay"),
    include_csme: bool = Query(False, description="Return base64-encoded CSME annotated macular image"),
    blur_threshold: float = Query(5.0, description="Minimum standardized blur threshold"),
    use_onnx: bool = Query(True, description="Use ONNX Runtime CPU acceleration when an .onnx artifact is loaded"),
    framing_invariant: Optional[bool] = Query(None, description="Override framing-invariant FOV cropping"),
):
    """
    Automated diabetic retinopathy grading on a single fundus photograph:
    - Lightweight Fundus vs. Non-Fundus + FOV gatekeeper with structured recapture codes
    - Fast temperature-calibrated inference (ONNX Runtime CPU when available; skips Grad-CAM++ backward pass if not needed)
    - ETDRS-standard Clinically Significant Macular Edema (CSME) risk detection
    """
    contents = await file.read()
    img_bgr = _decode_image_bytes(contents)

    gk = await asyncio.to_thread(evaluate_gatekeeper, img_bgr, blur_threshold=blur_threshold)
    if not gk["is_valid"]:
        return _gatekeeper_422_response(gk)

    infer_fn = _prepare_backbone_runner(backbone, use_onnx=use_onnx)
    compute_cam = bool(include_overlay or include_csme)

    def _run_pipeline():
        t_start = time.perf_counter()
        proc_rgb, probs, pred_class, heatmap, backend_label, ref_thr = infer_fn(
            img_bgr,
            use_tta=use_tta,
            multi_scale=multi_scale,
            compute_cam=compute_cam,
            framing_invariant=framing_invariant,
        )
        csme_res = detect_macular_edema_risk(
            img_bgr, heatmap=(heatmap if compute_cam else None), dr_stage=pred_class
        )
        cam_b64 = (
            _encode_b64(generate_cam_overlay(proc_rgb, heatmap, colormap_name="JET (Classic Ophthalmology)", alpha=0.45))
            if include_overlay else None
        )
        csme_b64 = _encode_b64(csme_res["annotated_rgb"]) if include_csme else None
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return probs, pred_class, csme_res, cam_b64, csme_b64, elapsed_ms, backend_label, ref_thr

    probs, pred_class, csme_res, cam_b64, csme_b64, elapsed_ms, backend_label, ref_thr = await asyncio.to_thread(_run_pipeline)

    return _build_screen_result(
        scan_id=scan_id,
        gk=gk,
        probs=probs,
        pred_class=pred_class,
        csme_res=csme_res,
        referable_threshold=ref_thr,
        cam_b64=cam_b64,
        csme_b64=csme_b64,
        inference_ms=elapsed_ms,
        runtime_backend=backend_label,
    )

@app.post("/api/v1/screen-bilateral", response_model=BilateralScreenResult, summary="Bilateral (OD vs OS) Screening", tags=["Clinical"])
async def screen_bilateral(
    file_od: UploadFile = File(..., description="Right Eye (OD — Oculus Dexter) fundus photograph"),
    file_os: UploadFile = File(..., description="Left Eye (OS — Oculus Sinister) fundus photograph"),
    backbone: str = Query("efficientnet_b0", description="Backbone architecture (efficientnet_b0, convnext_tiny, efficientnet_b4, swin_t, ensemble_3)"),
    use_tta: bool = Query(True, description="Enable 4-fold Test-Time Augmentation"),
    multi_scale: bool = Query(False, description="Enable multi-scale center crop ensemble"),
    include_overlay: bool = Query(False, description="Return base64-encoded Grad-CAM++ JPEG overlays"),
    use_onnx: bool = Query(True, description="Use ONNX Runtime CPU acceleration when an .onnx artifact is loaded"),
):
    """
    Simultaneous bilateral multi-eye examination:
    - Evaluates Right Eye (OD) and Left Eye (OS)
    - Detects inter-ocular stage asymmetry (Δ = |OD - OS|)
    - Flags marked discrepancy (Δ >= 2) for carotid Doppler ultrasonography
    - Overall patient triage urgency is governed strictly by the higher-severity eye
    """
    contents_od = await file_od.read()
    contents_os = await file_os.read()

    img_bgr_od = _decode_image_bytes(contents_od)
    img_bgr_os = _decode_image_bytes(contents_os)

    gk_od = await asyncio.to_thread(evaluate_gatekeeper, img_bgr_od)
    gk_os = await asyncio.to_thread(evaluate_gatekeeper, img_bgr_os)

    if not gk_od["is_valid"] or not gk_os["is_valid"]:
        failed_code = gk_od["error_code"] if not gk_od["is_valid"] else gk_os["error_code"]
        detail = f"Bilateral quality failure. OD [{gk_od['error_code']}]: {gk_od['message']} | OS [{gk_os['error_code']}]: {gk_os['message']}"
        return JSONResponse(
            status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
            content={
                "detail": detail,
                "error_code": failed_code,
                "od_quality": _quality_report_from_gk(gk_od).model_dump(),
                "os_quality": _quality_report_from_gk(gk_os).model_dump(),
            },
            headers={"X-Gatekeeper-Error-Code": str(failed_code)},
        )

    infer_fn = _prepare_backbone_runner(backbone, use_onnx=use_onnx)

    def _run_bilateral():
        t0 = time.perf_counter()
        proc_od, probs_od, pred_od, cam_od, backend_label, ref_thr = infer_fn(
            img_bgr_od, use_tta=use_tta, multi_scale=multi_scale, compute_cam=include_overlay,
        )
        t_od_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        proc_os, probs_os, pred_os, cam_os, backend_label, ref_thr = infer_fn(
            img_bgr_os, use_tta=use_tta, multi_scale=multi_scale, compute_cam=include_overlay,
        )
        t_os_ms = (time.perf_counter() - t1) * 1000.0

        csme_od = detect_macular_edema_risk(img_bgr_od, heatmap=(cam_od if include_overlay else None), dr_stage=pred_od)
        csme_os = detect_macular_edema_risk(img_bgr_os, heatmap=(cam_os if include_overlay else None), dr_stage=pred_os)
        cam_od_b64 = _encode_b64(generate_cam_overlay(proc_od, cam_od)) if include_overlay else None
        cam_os_b64 = _encode_b64(generate_cam_overlay(proc_os, cam_os)) if include_overlay else None
        return probs_od, pred_od, csme_od, cam_od_b64, t_od_ms, probs_os, pred_os, csme_os, cam_os_b64, t_os_ms, backend_label, ref_thr

    (
        probs_od, pred_od, csme_od, cam_od_b64, t_od_ms,
        probs_os, pred_os, csme_os, cam_os_b64, t_os_ms,
        backend_label, ref_thr,
    ) = await asyncio.to_thread(_run_bilateral)

    overall_stage = max(pred_od, pred_os)
    diff = abs(pred_od - pred_os)
    proto_overall = CLINICAL_PROTOCOLS[overall_stage]
    higher_eye = "Right Eye (OD)" if pred_od > pred_os else "Left Eye (OS)" if pred_os > pred_od else "Bilateral Concordant (OD & OS)"

    if diff == 0:
        asym_class = "Bilateral Concordant (Symmetric Involvement)"
        red_flag = False
        action = "Routine bilateral monitoring per standard protocol."
    elif diff == 1:
        asym_class = "Mild Inter-Ocular Asymmetry (Δ = 1 Stage)"
        red_flag = False
        action = f"Triage urgency governed by {higher_eye}. Monitor contralateral eye closely."
    else:
        asym_class = f"CLINICAL RED FLAG: Marked Inter-Ocular Asymmetry (Δ = {diff} Stages)"
        red_flag = True
        action = "Urgent vitreo-retinal consultation. Recommend carotid duplex Doppler ultrasonography to rule out ocular ischemic syndrome."

    res_od = _build_screen_result(
        scan_id="OD-RightEye", gk=gk_od, probs=probs_od, pred_class=pred_od, csme_res=csme_od,
        referable_threshold=ref_thr, cam_b64=cam_od_b64, inference_ms=t_od_ms, runtime_backend=backend_label,
    )
    res_os = _build_screen_result(
        scan_id="OS-LeftEye", gk=gk_os, probs=probs_os, pred_class=pred_os, csme_res=csme_os,
        referable_threshold=ref_thr, cam_b64=cam_os_b64, inference_ms=t_os_ms, runtime_backend=backend_label,
    )

    return BilateralScreenResult(
        od=res_od,
        os=res_os,
        overall_stage=overall_stage,
        overall_stage_name=DIAGNOSIS_INFO[overall_stage]["name"],
        governing_eye=higher_eye,
        asymmetry_stage_delta=diff,
        asymmetry_classification=asym_class,
        clinical_red_flag=red_flag,
        overall_urgency=proto_overall["urgency"],
        overall_timeline=proto_overall["timeline"],
        recommended_action=action
    )

@app.post("/api/v1/screen-batch", response_model=BatchScreenResult, summary="Screening Camp Batch Triage", tags=["Clinical"])
async def screen_batch(
    files: List[UploadFile] = File(..., description="Batch of retinal fundus photographs"),
    camp_name: str = Query("Community Vision Screening Camp", description="Screening facility or camp name"),
    screener_id: str = Query("Dr. Field Officer", description="Screening officer or clinician identifier"),
    location: str = Query("Rural Outreach Camp", description="Camp district or location"),
    use_tta: bool = Query(True, description="Enable 4-fold Test-Time Augmentation"),
    use_onnx: bool = Query(True, description="Use ONNX Runtime CPU acceleration when an .onnx artifact is loaded"),
):
    """
    High-throughput batch triage for community screening camps & mobile health vans:
    - Filters unassessable blurred/dark/glare/non-eye images with structured error codes
    - Grades all valid fundus scans (skips Grad-CAM++ backward pass for fast CPU throughput)
    - Compiles epidemiological statistics and filterable EHR triage manifest
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded in batch.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Batch size exceeds maximum limit ({MAX_BATCH_FILES} files).")

    raw_items = []
    for idx, f in enumerate(files):
        raw_items.append((f"CAMP-{idx+1:03d}", f.filename or f"CAMP-{idx+1:03d}", await f.read()))

    model = SYSTEM_STATE.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model weights are not loaded.")
    grad_cam = SYSTEM_STATE["grad_cam"]
    meta = get_model_runtime_meta(model)
    device = SYSTEM_STATE["device"]
    temp = SYSTEM_STATE["temperature"]
    active_ort = meta.get("ort_session") if use_onnx else None
    ref_thr = meta.get("referable_threshold")

    def _run_batch():
        manifest = []
        quality_passed = 0
        referable_count = 0
        sight_threatening_count = 0
        csme_alert_count = 0

        for scan_id, fname, contents in raw_items:
            try:
                im_bgr = _decode_image_bytes(contents)
                gk = evaluate_gatekeeper(im_bgr)
                is_valid = bool(gk["is_valid"])
                err_code = str(gk["error_code"])
                guidance = gk.get("recapture_guidance")
            except Exception:
                im_bgr = None
                is_valid = False
                err_code = "not_an_eye"
                guidance = "Uploaded file is corrupted or unreadable. Please recapture."

            if not is_valid:
                manifest.append(BatchManifestRecord(
                    scan_id=scan_id,
                    filename=fname,
                    quality_status="Rejected",
                    dr_stage="Unusable (Quality Failed)",
                    confidence_pct=0.0,
                    referable="Re-scan Required",
                    csme_risk="Not Evaluated",
                    csme_score=0.0,
                    triage_urgency="Immediate Re-scan Required",
                    follow_up="Same Day (Re-take)",
                    action=guidance or "Immediate camera re-acquisition required on site",
                    error_code=err_code,
                    recapture_guidance=guidance,
                ))
            else:
                quality_passed += 1
                _, probs, pred_c, _ = run_inference_engine(
                    model, grad_cam, device, im_bgr, temp=temp, use_tta=use_tta,
                    compute_cam=False, ort_session=active_ort if use_onnx else None,
                )
                conf = float(probs[pred_c] * 100)
                csme_res = detect_macular_edema_risk(im_bgr, heatmap=None, dr_stage=pred_c)
                proto = CLINICAL_PROTOCOLS[pred_c]
                is_ref = compute_referable_dr(probs, pred_c, csme_key=csme_res["key"], referable_threshold=ref_thr)

                if is_ref:
                    referable_count += 1
                if pred_c in [3, 4]:
                    sight_threatening_count += 1
                if csme_res["key"] in ["Moderate", "High"]:
                    csme_alert_count += 1

                manifest.append(BatchManifestRecord(
                    scan_id=scan_id,
                    filename=fname,
                    quality_status="Passed",
                    dr_stage=DIAGNOSIS_INFO[pred_c]["name"],
                    confidence_pct=round(conf, 1),
                    referable="Yes (Referable)" if is_ref else "No (Routine)",
                    csme_risk=csme_res["name"],
                    csme_score=round(float(csme_res["score"]), 1),
                    triage_urgency=proto["urgency"],
                    follow_up=proto["timeline"],
                    action=f"{proto['urgency']} — {proto['referral_level']}",
                    error_code="ok",
                    recapture_guidance=None,
                ))
        return manifest, quality_passed, referable_count, sight_threatening_count, csme_alert_count

    manifest, quality_passed, referable_count, sight_threatening_count, csme_alert_count = await asyncio.to_thread(_run_batch)
    total_scanned = len(raw_items)

    summary_text = (
        f"RETINA INSIGHT CAMP SUMMARY: {camp_name} ({location})\n"
        f"Total Ingested: {total_scanned} | Passed: {quality_passed} | Rejects: {total_scanned - quality_passed}\n"
        f"Referable DR Cases: {referable_count} | Sight-Threatening: {sight_threatening_count} | CSME Alerts: {csme_alert_count}"
    )

    return BatchScreenResult(
        total_scanned=total_scanned,
        quality_passed=quality_passed,
        quality_rejected=total_scanned - quality_passed,
        referable_dr_count=referable_count,
        sight_threatening_count=sight_threatening_count,
        csme_alert_count=csme_alert_count,
        manifest=manifest,
        executive_summary=summary_text
    )

# ----------------- PDF & ARCHIVE EXPORT ENDPOINTS -----------------
@app.post("/api/v1/report/pdf", summary="Compile Single-Eye PDF Report", tags=["Reports"])
async def export_single_pdf(
    file: UploadFile = File(..., description="Fundus photograph"),
    patient_name: str = Form("Ramesh Kumar"),
    age: int = Form(54),
    gender: str = Form("Male"),
    duration_years: int = Form(9),
    hba1c: float = Form(8.4),
    location: str = Form("Hyderabad"),
    clinician_name: Optional[str] = Form(None),
    clinician_reg_no: Optional[str] = Form(None),
    override_stage: Optional[int] = Form(None, ge=0, le=4),
    override_reason: Optional[str] = Form(None),
    backbone: str = Form("efficientnet_b0"),
):
    """Compiles and streams a zero-PHI ephemeral clinical ReportLab PDF report for single fundus screening."""
    contents = await file.read()
    img_bgr = _decode_image_bytes(contents)

    infer_fn = _prepare_backbone_runner(backbone, use_onnx=True)

    def _build_pdf():
        proc_rgb, probs, pred_class, heatmap, _, _ = infer_fn(
            img_bgr, use_tta=True, compute_cam=True,
        )
        conf = float(probs[pred_class] * 100)
        csme_res = detect_macular_edema_risk(img_bgr, heatmap=heatmap, dr_stage=pred_class)
        overlay = generate_cam_overlay(proc_rgb, heatmap, colormap_name="JET (Classic Ophthalmology)", alpha=0.45)

        final_stage = int(override_stage) if override_stage is not None else int(pred_class)
        final_stage_name = DIAGNOSIS_INFO[final_stage]["name"]

        pt_info = {
            "name": patient_name,
            "age": age,
            "gender": gender,
            "duration": duration_years,
            "hba1c": hba1c,
            "location": location
        }
        notes_text, _, _ = generate_clinical_notes(
            stage_idx=final_stage,
            stage_name=final_stage_name,
            confidence=conf,
            patient_info=pt_info,
            csme_info=csme_res
        )
        if override_stage is not None and int(override_stage) != int(pred_class):
            reason_suffix = f" (Reason: {override_reason.strip()})" if override_reason and override_reason.strip() else ""
            notes_text += (
                f"\n\n**Clinician Override Audit:** Initial AI output was {DIAGNOSIS_INFO[pred_class]['name']} "
                f"({conf:.1f}% calibrated); attending clinician finalized stage as {final_stage_name}{reason_suffix}."
            )
        c_info = _build_clinician_info(
            clinician_name=clinician_name,
            clinician_reg_no=clinician_reg_no,
            override_stage=final_stage if override_stage is not None else None,
            override_stage_name=final_stage_name,
            override_reason=override_reason,
            bilateral=False,
        )
        pdf_buffer = generate_pdf_report(
            patient_info=pt_info,
            stage_name=DIAGNOSIS_INFO[pred_class]["name"],
            confidence=conf,
            original_rgb=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
            gradcam_rgb=overlay,
            clinical_notes_text=notes_text,
            stage_idx=pred_class,
            csme_info=csme_res,
            clinician_info=c_info
        )
        return pdf_buffer.getvalue()

    pdf_bytes = await asyncio.to_thread(_build_pdf)
    filename = _safe_pdf_filename("Retina_Report", patient_name)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

@app.post("/api/v1/report/bilateral-pdf", summary="Compile Bilateral PDF Report", tags=["Reports"])
async def export_bilateral_pdf(
    file_od: UploadFile = File(..., description="Right Eye (OD) fundus photograph"),
    file_os: UploadFile = File(..., description="Left Eye (OS) fundus photograph"),
    patient_name: str = Form("Ramesh Kumar"),
    age: int = Form(54),
    gender: str = Form("Male"),
    duration_years: int = Form(9),
    hba1c: float = Form(8.4),
    location: str = Form("Hyderabad"),
    clinician_name: Optional[str] = Form(None),
    clinician_reg_no: Optional[str] = Form(None),
    override_stage: Optional[int] = Form(None, ge=0, le=4),
    override_reason: Optional[str] = Form(None),
    backbone: str = Form("efficientnet_b0"),
):
    """Compiles and streams a zero-PHI ephemeral bilateral (OD vs OS) ReportLab PDF report."""
    contents_od = await file_od.read()
    contents_os = await file_os.read()

    img_od = _decode_image_bytes(contents_od)
    img_os = _decode_image_bytes(contents_os)

    model, grad_cam, target_size, _ = get_backbone_model(backbone)
    meta = get_model_runtime_meta(model)
    device = SYSTEM_STATE["device"]
    temp = float(meta.get("fitted_temperature", SYSTEM_STATE["temperature"]))
    active_ort = meta.get("ort_session")

    def _build_bi_pdf():
        _, _, blur_od, _ = assess_image_quality(img_od)
        _, _, blur_os, _ = assess_image_quality(img_os)

        proc_od, probs_od, pred_od, cam_od = run_inference_engine(
            model, grad_cam, device, img_od, temp=temp, use_tta=True, target_size=target_size, ort_session=active_ort
        )
        proc_os, probs_os, pred_os, cam_os = run_inference_engine(
            model, grad_cam, device, img_os, temp=temp, use_tta=True, target_size=target_size, ort_session=active_ort
        )

        conf_od = float(probs_od[pred_od] * 100)
        conf_os = float(probs_os[pred_os] * 100)

        csme_od = detect_macular_edema_risk(img_od, heatmap=cam_od, dr_stage=pred_od)
        csme_os = detect_macular_edema_risk(img_os, heatmap=cam_os, dr_stage=pred_os)

        overlay_od = generate_cam_overlay(proc_od, cam_od)
        overlay_os = generate_cam_overlay(proc_os, cam_os)

        pt_info = {
            "name": patient_name,
            "age": age,
            "gender": gender,
            "duration": duration_years,
            "hba1c": hba1c,
            "location": location
        }
        notes_text, _, _ = generate_bilateral_clinical_notes(
            patient_info=pt_info,
            od_stage=pred_od,
            od_conf=conf_od,
            os_stage=pred_os,
            os_conf=conf_os,
            od_csme=csme_od,
            os_csme=csme_os
        )
        if override_stage is not None and int(override_stage) != int(max(pred_od, pred_os)):
            reason_suffix = f" (Reason: {override_reason.strip()})" if override_reason and override_reason.strip() else ""
            notes_text += (
                f"\n\n**Clinician Override Audit:** Overall AI stage was {DIAGNOSIS_INFO[max(pred_od, pred_os)]['name']}; "
                f"attending clinician finalized overall stage as {DIAGNOSIS_INFO[int(override_stage)]['name']}{reason_suffix}."
            )
        c_info = _build_clinician_info(
            clinician_name=clinician_name,
            clinician_reg_no=clinician_reg_no,
            override_stage=override_stage,
            bilateral=True,
        )
        pdf_buffer = generate_bilateral_pdf_report(
            patient_info=pt_info,
            od_stage_idx=pred_od,
            od_confidence=conf_od,
            od_orig_rgb=cv2.cvtColor(img_od, cv2.COLOR_BGR2RGB),
            od_cam_rgb=overlay_od,
            od_blur=blur_od,
            os_stage_idx=pred_os,
            os_confidence=conf_os,
            os_orig_rgb=cv2.cvtColor(img_os, cv2.COLOR_BGR2RGB),
            os_cam_rgb=overlay_os,
            os_blur=blur_os,
            clinical_notes_text=notes_text,
            od_csme=csme_od,
            os_csme=csme_os,
            clinician_info=c_info
        )
        return pdf_buffer.getvalue()

    pdf_bytes = await asyncio.to_thread(_build_bi_pdf)
    filename = _safe_pdf_filename("Retina_Bilateral_Report", patient_name)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

@app.post("/api/v1/report/camp-archive", summary="Generate Complete Camp ZIP Archive", tags=["Reports"])
async def export_camp_archive(
    files: List[UploadFile] = File(..., description="Batch of retinal fundus photographs"),
    camp_name: str = Query("Community Vision Screening Camp", description="Screening camp name"),
    screener_id: str = Query("Dr. Field Officer", description="Screening clinician identifier"),
    location: str = Query("Rural Outreach Camp", description="Camp district or location")
):
    """
    Processes screening camp batch and streams a complete in-memory ZIP archive
    containing CSV manifest, executive summary, and Grad-CAM++ overlays.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded in batch.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Batch size exceeds maximum limit ({MAX_BATCH_FILES} files).")

    raw_items = [(f"CAMP-{idx+1:03d}", f.filename or f"CAMP-{idx+1:03d}", await f.read()) for idx, f in enumerate(files)]

    model = SYSTEM_STATE.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model weights are not loaded.")
    grad_cam = SYSTEM_STATE["grad_cam"]
    meta = get_model_runtime_meta(model)
    device = SYSTEM_STATE["device"]
    temp = SYSTEM_STATE["temperature"]
    ref_thr = meta.get("referable_threshold")
    camp_info = {"camp_name": camp_name, "screener_id": screener_id, "location": location}

    def _build_archive():
        batch_records = []
        for scan_id, fname, contents in raw_items:
            try:
                im_bgr = _decode_image_bytes(contents)
                gk = evaluate_gatekeeper(im_bgr)
                is_valid, q_msg, blur_v, bright_v, err_code = (
                    gk["is_valid"], gk["message"], gk["blur_score"], gk["brightness"], gk["error_code"]
                )
            except Exception:
                im_bgr = None
                is_valid, q_msg, blur_v, bright_v, err_code = False, "Corrupted image", 0.0, 0.0, "not_an_eye"

            if not is_valid:
                batch_records.append({
                    "Scan_ID": scan_id,
                    "Filename": fname,
                    "Quality_Status": "Rejected",
                    "Error_Code": err_code,
                    "Quality_Notes": q_msg,
                    "Blur_Score": round(float(blur_v), 1),
                    "Brightness": round(float(bright_v), 1),
                    "DR_Stage": "Unusable",
                    "Confidence_%": 0.0,
                    "Referable_DR": "Re-scan Required",
                    "CSME_Risk": "Not Evaluated",
                    "CSME_Score": 0.0,
                    "Triage_Urgency": "Immediate Re-scan Required",
                    "Follow_up_Timeline": "Immediate",
                    "Recommended_Action": "Immediate camera re-acquisition required on site"
                })
            else:
                proc_rgb, probs, pred_c, heatmap = run_inference_engine(model, grad_cam, device, im_bgr, temp=temp, use_tta=True)
                conf = float(probs[pred_c] * 100)
                csme_res = detect_macular_edema_risk(im_bgr, heatmap=heatmap, dr_stage=pred_c)
                proto = CLINICAL_PROTOCOLS[pred_c]
                is_ref = "Yes (Referable)" if compute_referable_dr(probs, pred_c, csme_key=csme_res["key"], referable_threshold=ref_thr) else "No (Routine)"

                overlay = generate_cam_overlay(proc_rgb, heatmap)
                is_ok, buf = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                overlay_bytes = buf.tobytes() if is_ok else None

                batch_records.append({
                    "Scan_ID": scan_id,
                    "Filename": fname,
                    "Quality_Status": "Passed",
                    "Error_Code": "ok",
                    "Quality_Notes": q_msg,
                    "Blur_Score": round(float(blur_v), 1),
                    "Brightness": round(float(bright_v), 1),
                    "DR_Stage": DIAGNOSIS_INFO[pred_c]["name"],
                    "Confidence_%": round(conf, 1),
                    "Referable_DR": is_ref,
                    "CSME_Risk": csme_res["name"],
                    "CSME_Score": round(float(csme_res["score"]), 1),
                    "Triage_Urgency": proto["urgency"],
                    "Follow_up_Timeline": proto["timeline"],
                    "Recommended_Action": f"{proto['urgency']} — {proto['referral_level']}",
                    "_overlay_buf": overlay_bytes
                })

        _, zip_bytes = generate_camp_batch_archive(batch_records, camp_info)
        return zip_bytes

    zip_bytes = await asyncio.to_thread(_build_archive)
    camp_slug = re.sub(r'[^A-Za-z0-9_-]+', '_', camp_name).strip() or "Camp"
    zip_filename = f"Retina_Camp_Archive_{camp_slug}_{datetime.now().strftime('%Y%m%d_%H%M')}.zip"

    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={zip_filename}"}
    )


# ----------------- STATIC UI & SAMPLE ASSETS (SINGLE-COMMAND LAUNCH) -----------------
# Ensure Windows Registry does not misclassify .js/.css under Starlette StaticFiles
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
if os.path.isdir("sample_images"):
    app.mount("/sample_images", StaticFiles(directory="sample_images"), name="sample_images")
if os.path.isdir("frontend"):
    app.mount("/ui", StaticFiles(directory="frontend", html=True), name="frontend_ui")
