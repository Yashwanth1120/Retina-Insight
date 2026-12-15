(() => {
  "use strict";

  const DEFAULT_API_BASE = (typeof window !== "undefined" && window.location && window.location.pathname.startsWith("/ui"))
    ? window.location.origin
    : "http://127.0.0.1:8000";

  // ----------------- IN-MEMORY SESSION STATE (ZERO PHI PERSISTENCE) -----------------
  const state = {
    apiBase: DEFAULT_API_BASE,
    apiOnline: false,
    activeTab: "single",
    audienceMode: "doctor", // "patient" | "doctor"
    singleLayer: "cam", // "cam" | "csme"
    patientScanView: "spots", // "raw" | "spots"
    singleDecision: "accept", // "accept" | "override"
    biDecision: "accept", // "accept" | "override"
    singleReqSeq: 0,
    biReqSeq: 0,
    singleBlob: null,
    singleFilename: "scan.png",
    singlePreviewUrl: "",
    singlePreviewIsBlob: false,
    singleResult: null,
    biOdBlob: null,
    biOdName: "od.png",
    biOdPreviewIsBlob: false,
    biOdPreviewUrl: "",
    biOsBlob: null,
    biOsName: "os.png",
    biOsPreviewIsBlob: false,
    biOsPreviewUrl: "",
    biResult: null,
    campFiles: [],
    campResult: null,
    campFilter: "all",
    campSearch: "",
    campSelectedIdx: 0,
    c4Stage: 3,
    lastSpokenText: "Run a retinal scan to hear the screening summary."
  };

  const STAGE_NAMES = [
    "Stage 0: No Diabetic Retinopathy",
    "Stage 1: Mild DR",
    "Stage 2: Moderate DR",
    "Stage 3: Severe DR",
    "Stage 4: Proliferative DR"
  ];

  const SINGLE_PRESETS = {
    "0": { path: "../sample_images/stage_0_case_1_ef5155990874.png", filename: "stage_0_case_1_ef5155990874.png", name: "Lakshmi Devi", age: 46, gender: "Female", duration: 3, hba1c: 6.5, location: "Hyderabad" },
    "1": { path: "../sample_images/stage_1_case_1_d801c0a66738.png", filename: "stage_1_case_1_d801c0a66738.png", name: "Karthik Reddy", age: 49, gender: "Male", duration: 5, hba1c: 7.1, location: "Secunderabad" },
    "2": { path: "../sample_images/stage_2_case_1_6f0463c1ff18.png", filename: "stage_2_case_1_6f0463c1ff18.png", name: "Anita Sharma", age: 52, gender: "Female", duration: 6, hba1c: 7.6, location: "Hyderabad" },
    "3": { path: "../sample_images/stage_3_case_1_3e3a3955b9c5.png", filename: "stage_3_case_1_3e3a3955b9c5.png", name: "Ramesh Kumar", age: 54, gender: "Male", duration: 9, hba1c: 8.4, location: "Hyderabad" },
    "4": { path: "../sample_images/stage_4_case_1_ed3a0fc5b546.png", filename: "stage_4_case_1_ed3a0fc5b546.png", name: "Suresh Patel", age: 61, gender: "Male", duration: 14, hba1c: 9.2, location: "Warangal" }
  };

  const BILATERAL_PRESETS = {
    p1: { odPath: "../sample_images/stage_2_case_1_6f0463c1ff18.png", odName: "OD_stage_2_case_1.png", osPath: "../sample_images/stage_2_case_2_000c1434d8d7.png", osName: "OS_stage_2_case_2.png", name: "Anita Sharma", age: 52, gender: "Female", duration: 6, hba1c: 7.6, location: "Hyderabad" },
    p2: { odPath: "../sample_images/stage_3_case_1_3e3a3955b9c5.png", odName: "OD_stage_3_case_1.png", osPath: "../sample_images/stage_1_case_1_d801c0a66738.png", osName: "OS_stage_1_case_1.png", name: "Ramesh Kumar", age: 54, gender: "Male", duration: 9, hba1c: 8.4, location: "Hyderabad" },
    p3: { odPath: "../sample_images/stage_4_case_1_ed3a0fc5b546.png", odName: "OD_stage_4_case_1.png", osPath: "../sample_images/stage_2_case_1_6f0463c1ff18.png", osName: "OS_stage_2_case_1.png", name: "Suresh Patel", age: 61, gender: "Male", duration: 14, hba1c: 9.2, location: "Warangal" },
    p4: { odPath: "../sample_images/stage_1_case_1_d801c0a66738.png", odName: "OD_stage_1_case_1.png", osPath: "../sample_images/stage_0_case_1_ef5155990874.png", osName: "OS_stage_0_case_1.png", name: "Karthik Reddy", age: 49, gender: "Male", duration: 5, hba1c: 7.1, location: "Secunderabad" },
    p5: { odPath: "../sample_images/stage_0_case_1_ef5155990874.png", odName: "OD_stage_0_case_1.png", osPath: "../sample_images/stage_0_case_2_0a85a1e8f9e9.png", osName: "OS_stage_0_case_2.png", name: "Lakshmi Devi", age: 46, gender: "Female", duration: 3, hba1c: 6.5, location: "Hyderabad" }
  };

  const CAMP_SAMPLE_PATHS = [
    "../sample_images/stage_0_case_1_ef5155990874.png",
    "../sample_images/stage_0_case_2_0a85a1e8f9e9.png",
    "../sample_images/stage_0_case_3_6a2642131e4a.png",
    "../sample_images/stage_1_case_1_d801c0a66738.png",
    "../sample_images/stage_1_case_2_172df1330a60.png",
    "../sample_images/stage_1_case_3_0a3202889f4d.png",
    "../sample_images/stage_2_case_1_6f0463c1ff18.png",
    "../sample_images/stage_2_case_2_000c1434d8d7.png",
    "../sample_images/stage_2_case_3_310c27067ac0.png",
    "../sample_images/stage_3_case_1_3e3a3955b9c5.png",
    "../sample_images/stage_3_case_2_b191ba0a2b12.png",
    "../sample_images/stage_3_case_3_697538183db5.png",
    "../sample_images/stage_4_case_1_ed3a0fc5b546.png",
    "../sample_images/stage_4_case_2_838c87c63422.png",
    "../sample_images/stage_4_case_3_4a7dc013e802.png"
  ];

  const STAGE_VISUALS = {
    0: {
      tl: "green", badgeText: "🟢 SAFE — Eye Looks Clean & Healthy",
      actionIcon: "📅", actionTitle: "Return in 1 Year", actionTime: "Routine 12-month check",
      bleed: "No Bleeding", visLabel: "Clear Sight", blur: 0, spots: [],
      patFace: "😊", patWhat: "Eye Looks Clean & Safe",
      patWhatDesc: "No blood spots or leakage were seen inside the back of your eye.",
      patGo: "📅", patWhen: "Check Again in 1 Year",
      patWhenDesc: "Keep blood sugar controlled and return for your yearly eye exam.",
      rawCap: "Clean vessels and clear center vision", visCap: "Clear, sharp everyday sight",
      summaryLine: "🟢 Stage 0 (Healthy): Eye looks clean. Re-check every 12 months.",
      voice: "Good news! Your eye looks clean and healthy with no bleeding spots. Keep your blood sugar controlled and check your eyes again in twelve months."
    },
    1: {
      tl: "yellow", badgeText: "🟡 CAUTION — Tiny Early Dots Found",
      actionIcon: "💊", actionTitle: "Watch Sugar & Check", actionTime: "Doctor visit in 6–9 months",
      bleed: "Tiny Dots", visLabel: "Still Clear (Silent)", blur: 0.3, spots: [{ x: 255, y: 50, r: 8, o: 0.35 }],
      patFace: "🙂", patWhat: "Tiny Early Spots Seen",
      patWhatDesc: "Very small early dots are starting, even though your vision may still feel normal.",
      patGo: "👨‍⚕️", patWhen: "Visit Doctor in 6–9 Months",
      patWhenDesc: "Keep blood sugar steady and visit an eye clinic within six to nine months.",
      rawCap: "Tiny early dots starting", visCap: "Looks normal (silent early warning)",
      summaryLine: "🟡 Stage 1 (Mild): Tiny early dots appear without blur yet. Check again in 6–9 months.",
      voice: "Your eye shows tiny early red dots. Even though you may see clearly right now, keep your blood sugar controlled and visit an eye doctor in six to nine months."
    },
    2: {
      tl: "yellow", badgeText: "🟡 REFER — Spots & Leakage Found",
      actionIcon: "👨‍⚕️", actionTitle: "Visit Eye Clinic Soon", actionTime: "Within 2–3 months",
      bleed: "Medium Spots", visLabel: "Hazy / Small Spots", blur: 1.0, spots: [{ x: 115, y: 72, r: 16, o: 0.65 }, { x: 210, y: 105, r: 18, o: 0.6 }],
      patFace: "😐", patWhat: "Spots Inside the Eye",
      patWhatDesc: "Weakened vessels are leaking small blood spots or yellow deposits.",
      patGo: "👨‍⚕️", patWhen: "Visit Eye Clinic (2–3 Months)",
      patWhenDesc: "Schedule a dilated eye checkup with an eye specialist within two to three months.",
      rawCap: "Red spots and yellow deposits", visCap: "Small blurry and dark spots",
      summaryLine: "🟡 Stage 2 (Moderate): Referable diabetic spots found. Visit an eye doctor within 2–3 months.",
      voice: "Caution. The screening found leaking spots inside your eye. Please visit an eye clinic within two to three months for a complete dilated eye test."
    },
    3: {
      tl: "red", badgeText: "🔴 DANGER — Heavy Blood Spots in Eye",
      actionIcon: "🏥", actionTitle: "See Eye Specialist Soon", actionTime: "URGENT: 2–4 weeks",
      bleed: "High Bleeding", visLabel: "Dark Patches", blur: 1.8, spots: [{ x: 95, y: 82, r: 28, o: 0.88 }, { x: 162, y: 105, r: 34, o: 0.9 }, { x: 228, y: 76, r: 24, o: 0.8 }],
      patFace: "😟", patWhat: "Heavy Eye Bleeding Found",
      patWhatDesc: "Many blood spots are present inside the eye and can threaten sight if ignored.",
      patGo: "🏥", patWhen: "Urgent Visit (2–4 Weeks)",
      patWhenDesc: "Visit a retina eye specialist within two to four weeks so treatment can protect your vision.",
      rawCap: "Heavy blood spots and stressed vessels", visCap: "Dark patches begin blocking sight",
      summaryLine: "🔴 Stage 3 (Severe): Heavy retinal bleeding detected. Urgent specialist review within 2–4 weeks.",
      voice: "Important warning. Your eye has heavy bleeding spots. Please see a retina specialist within two to four weeks so early treatment can protect your sight."
    },
    4: {
      tl: "red", badgeText: "🔴 EMERGENCY — Fragile Bleeding Vessels",
      actionIcon: "🚑", actionTitle: "Go to Eye Hospital NOW", actionTime: "IMMEDIATE: 24–48 hours",
      bleed: "Severe Bleeding", visLabel: "Heavy Vision Block", blur: 2.8, spots: [{ x: 75, y: 68, r: 38, o: 0.95 }, { x: 165, y: 95, r: 46, o: 0.95 }, { x: 248, y: 82, r: 36, o: 0.92 }],
      patFace: "🚨", patWhat: "Emergency Eye Bleeding",
      patWhatDesc: "Fragile new vessels are bleeding inside the eye with high risk of sudden blindness.",
      patGo: "🚑", patWhen: "Hospital Within 24–48 Hours",
      patWhenDesc: "Go immediately to a tertiary eye hospital or emergency retina center.",
      rawCap: "Bleeding and fragile abnormal vessels", visCap: "Large dark clouds block central vision",
      summaryLine: "🔴 Stage 4 (Emergency): Go to an eye hospital within 24–48 hours to protect remaining sight.",
      voice: "Emergency alert! Fragile new blood vessels are bleeding inside your eye and need urgent care. Please go to an eye hospital within twenty-four to forty-eight hours."
    }
  };

  const PLAIN_PINS = {
    "1": { emoji: "🩸", title: "Anatomical Reference Guide 1: Leaking Red Blood Spots", desc: "Fixed guide for retinal vessels; the AI color map highlights patient-specific spots." },
    "2": { emoji: "💧", title: "Anatomical Reference Guide 2: Center Vision Zone", desc: "Fixed guide for the central macula; swelling here makes reading and faces blurry." },
    "3": { emoji: "🧠", title: "Anatomical Reference Guide 3: Eye Nerve", desc: "Fixed guide for the optic nerve connecting your eye to your brain." }
  };

  const DOCTOR_PINS = {
    "1": { emoji: "🩸", title: "Anatomical Reference Guide 1: Microvascular Hemorrhages", desc: "Fixed anatomical guide; Grad-CAM++ provides pixel-specific localization of microaneurysms and hemorrhages." },
    "2": { emoji: "💧", title: "Anatomical Reference Guide 2: Macula / ETDRS Foveal Ring (<500µm)", desc: "Fixed central reference; ETDRS exudate mask and Grad-CAM++ localize foveal involvement." },
    "3": { emoji: "🧠", title: "Anatomical Reference Guide 3: Optic Disc & Peripapillary Arcades", desc: "Fixed landmark guide for disc diameters (DD) and NVD neovascular screening." }
  };

  const RECAPTURE_VOICE =
    "The photo is too blurry or dark to check safely. Please wipe the camera lens gently, dim bright room lights, ask the patient to look straight at the target, hold steady, and take the photo again.";

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function speakText(text) {
    state.lastSpokenText = text;
    $("voice-text").textContent = text;
    $("voice-banner").classList.remove("hidden");
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 0.92;
      window.speechSynthesis.speak(utter);
    }
  }

  function stopVoice() {
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    $("voice-banner").classList.add("hidden");
  }

  function buildMapsUrl(location, isUrgent) {
    const city = (location || "Hyderabad").trim() || "Hyderabad";
    const query = isUrgent
      ? `vitreo retinal eye specialist hospital near ${city}`
      : `ophthalmologist eye clinic near ${city}`;
    return `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(query)}`;
  }

  function setTrafficLights(prefix, level) {
    $(`${prefix}-tl-green`).className = "tl-dot" + (level === "green" ? " on-green" : "");
    $(`${prefix}-tl-yellow`).className = "tl-dot" + (level === "yellow" ? " on-yellow" : "");
    $(`${prefix}-tl-red`).className = "tl-dot" + (level === "red" ? " on-red" : "");
  }

  function renderScotomas(groupEl, spots, gradRef, scaleX = 1, scaleY = 1, scaleR = 1) {
    groupEl.innerHTML = spots.map((sp) => {
      const fill = gradRef ? `url(#${gradRef})` : "#09090b";
      return `<circle cx="${Math.round(sp.x * scaleX)}" cy="${Math.round(sp.y * scaleY)}" r="${Math.round(sp.r * scaleR)}" fill="${fill}" opacity="${sp.o}" />`;
    }).join("");
  }

  async function fetchSampleAsBlob(path) {
    const resp = await fetch(path);
    if (!resp.ok) throw new Error(`Could not load sample image (${path})`);
    return await resp.blob();
  }

  function bindWipeSlider(sliderId, pctId, topId, divId) {
    const slider = $(sliderId);
    const update = () => {
      const v = Number(slider.value);
      $(pctId).textContent = `${v}%`;
      $(topId).style.clipPath = `inset(0 ${100 - v}% 0 0)`;
      $(divId).style.left = `${v}%`;
    };
    slider.addEventListener("input", update);
    update();
  }

  function revokeBlobPreview(url) {
    if (url && typeof url === "string" && url.startsWith("blob:")) {
      URL.revokeObjectURL(url);
    }
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ----------------- API HEALTH & BENCHMARKS -----------------
  async function checkApiHealth() {
    const pill = $("api-status-pill");
    pill.className = "status-pill status-checking";
    pill.innerHTML = `<span class="status-dot"></span> Checking API…`;
    try {
      const res = await fetch(`${state.apiBase}/health`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.apiOnline = true;
      const temp = Number(data.calibration_temperature || 1.3782).toFixed(4);
      pill.className = "status-pill status-online";
      pill.innerHTML = `<span class="status-dot"></span> API Online (T=${temp})`;
      loadBenchmarks();
      return true;
    } catch (_) {
      state.apiOnline = false;
      pill.className = "status-pill status-offline";
      pill.innerHTML = `<span class="status-dot"></span> API Offline (:8000)`;
      return false;
    }
  }

  async function loadBenchmarks() {
    try {
      const res = await fetch(`${state.apiBase}/api/v1/benchmarks`);
      if (!res.ok) return;
      const data = await res.json();
      if (data.idrid_external_test && data.idrid_external_test.auc_referable) {
        $("bm-idrid-auc").textContent = `${data.idrid_external_test.auc_referable} AUC`;
      }
      if (data.calibration_temperature) {
        $("bm-temp").textContent = Number(data.calibration_temperature).toFixed(4);
      }
      if (data.confidence_alert_threshold) {
        $("bm-thresh").textContent = `${Number(data.confidence_alert_threshold).toFixed(1)}%`;
      }
    } catch (_) {}
  }

  // ----------------- DUAL-MODE SWITCHING -----------------
  function applyAudienceModeVisibility() {
    const isPatient = state.audienceMode === "patient";
    $("mode-patient-btn").classList.toggle("active", isPatient);
    $("mode-doctor-btn").classList.toggle("active", !isPatient);
    $("active-mode-badge").textContent = isPatient ? "Mode: Patient / Field-Worker" : "Mode: Doctor Review";
    $("single-adv-opts").classList.toggle("hidden", isPatient);

    if (state.singleResult) {
      $("s-patient-root").classList.toggle("hidden", !isPatient);
      $("s-doctor-root").classList.toggle("hidden", isPatient);
    }
    if (state.biResult) {
      $("b-od-wipe-bar").classList.toggle("hidden", isPatient);
      $("b-os-wipe-bar").classList.toggle("hidden", isPatient);
      $("bi-doctor-badges").classList.toggle("hidden", isPatient);
      $("b-patient-cards").classList.toggle("hidden", !isPatient);
      $("b-doctor-bottom").classList.toggle("hidden", isPatient);
      renderBilateralSummaryText();
    }
  }

  function setAudienceMode(mode) {
    state.audienceMode = mode;
    applyAudienceModeVisibility();
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const isAct = btn.getAttribute("data-tab") === tabName;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-selected", isAct ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("hidden", panel.id !== `tab-${tabName}`);
    });
  }

  // ----------------- TAB 1: SINGLE EYE SCREENING -----------------
  function applySinglePresetProfile(presetKey) {
    const p = SINGLE_PRESETS[presetKey];
    if (!p) return;
    $("pt-name").value = p.name;
    $("pt-age").value = p.age;
    $("pt-gender").value = p.gender;
    $("pt-duration").value = p.duration;
    $("pt-hba1c").value = p.hba1c;
    $("pt-location").value = p.location;
    $("single-profile-badge").textContent = `Linked: Case ${Number(presetKey) + 1}`;
  }

  const DEFAULT_SINGLE_LOADING_MSG =
    "Checking photo clarity, running AI screening, Grad-CAM++, and macular risk…";
  const ENSEMBLE_LOADING_MSG =
    "Running 3-model ensemble (ConvNeXt-512 + EffNet-B4 + EffNet-B0)… (~3x slower on CPU)";

  async function runSingleScreening(blob, filename, previewUrl) {
    const seq = ++state.singleReqSeq;
    const selectedBackbone = $("single-backbone").value;
    const loadingTextEl = $("single-loading-text");
    if (loadingTextEl) {
      loadingTextEl.textContent = selectedBackbone === "ensemble_3"
        ? ENSEMBLE_LOADING_MSG
        : DEFAULT_SINGLE_LOADING_MSG;
    }
    $("single-quality-alert").classList.add("hidden");
    $("single-results").classList.add("hidden");
    $("single-loading").classList.remove("hidden");

    if (state.singlePreviewIsBlob && state.singlePreviewUrl !== previewUrl) {
      revokeBlobPreview(state.singlePreviewUrl);
    }
    state.singleBlob = blob;
    state.singleFilename = filename;
    state.singlePreviewUrl = previewUrl;
    state.singlePreviewIsBlob = typeof previewUrl === "string" && previewUrl.startsWith("blob:");
    $("sd-raw-img").src = previewUrl;

    const params = new URLSearchParams({
      scan_id: filename,
      backbone: selectedBackbone,
      use_tta: $("single-tta").checked ? "true" : "false",
      multi_scale: $("single-multiscale").checked ? "true" : "false",
      include_overlay: "true",
      include_csme: "true",
      blur_threshold: $("single-blur-thresh").value
    });
    const fd = new FormData();
    fd.append("file", blob, filename);

    try {
      const resp = await fetch(`${state.apiBase}/api/v1/screen?${params.toString()}`, { method: "POST", body: fd });
      if (seq !== state.singleReqSeq) return; // Superseded by newer action

      if (resp.status === 422) {
        const errData = await resp.json();
        const guidance = errData.recapture_guidance ? `${errData.recapture_guidance} — ` : "";
        $("single-quality-msg").textContent = `${guidance}${errData.detail || "Image failed blur or retinal color heuristics."}`;
        $("single-quality-alert").classList.remove("hidden");
        state.singleResult = null;
        return;
      }
      if (!resp.ok) throw new Error(`API returned HTTP ${resp.status}`);

      const data = await resp.json();
      if (seq !== state.singleReqSeq) return;
      state.singleResult = data;
      state.singleDecision = "accept";
      $("sd-override-stage").value = String(data.predicted_stage || 0);
      $("sd-override-note").value = "";
      updateSingleDecisionUI();
      renderSingleResult(data);
    } catch (err) {
      if (seq !== state.singleReqSeq) return;
      $("single-quality-msg").textContent = `Could not reach FastAPI (${err.message}). Start backend with: uvicorn api:app --host 127.0.0.1 --port 8000 and open http://127.0.0.1:8000/ui/`;
      $("single-quality-alert").classList.remove("hidden");
    } finally {
      if (seq === state.singleReqSeq) {
        $("single-loading").classList.add("hidden");
        if (loadingTextEl) loadingTextEl.textContent = DEFAULT_SINGLE_LOADING_MSG;
      }
    }
  }

  function renderSingleResult(data) {
    const stage = Number(data.predicted_stage || 0);
    const vis = STAGE_VISUALS[stage] || STAGE_VISUALS[0];
    const conf = Number(data.calibrated_confidence_pct || 0);
    const csme = data.csme || {};
    const care = data.care_plan || {};
    const q = data.quality || {};

    // --- 1. Populate Patient / Field-Worker View ---
    $("sp-traffic-bar").className = `traffic-banner state-${vis.tl}`;
    setTrafficLights("sp", vis.tl);
    $("sp-banner-title").textContent = vis.badgeText;
    $("sp-banner-sub").textContent = `${vis.patWhat} • ${vis.actionTime}`;
    $("sp-action-icon").textContent = vis.actionIcon;
    $("sp-action-title").textContent = vis.actionTitle;
    $("sp-action-time").textContent = vis.actionTime;
    updatePatientEyeImage();

    $("sp-vis-label").textContent = vis.visLabel;
    $("sp-vis-label").className = `badge badge-${vis.tl === "green" ? "success" : vis.tl === "yellow" ? "warning" : "danger"}`;
    $("sp-vis-blur-std").setAttribute("stdDeviation", String(vis.blur));
    renderScotomas($("sp-scotomas"), vis.spots, "sp-scotoma-grad", 1, 1, 1);

    $("sp-tile-bleed").textContent = vis.bleed;
    $("sp-tile-swell").textContent = csme.risk_level === "High" ? "Center Swelling" : csme.risk_level === "Moderate" ? "Mild Swelling" : "No Swelling";
    $("sp-tile-time").textContent = vis.actionTime;

    $("sp-pat-face").textContent = vis.patFace;
    $("sp-pat-what").textContent = vis.patWhat;
    $("sp-pat-what-desc").textContent = vis.patWhatDesc;
    $("sp-pat-go").textContent = vis.patGo;
    $("sp-pat-when").textContent = vis.patWhen;
    $("sp-pat-when-desc").textContent = vis.patWhenDesc;

    // --- 2. Populate Doctor Review View ---
    const isValidNum = (v) => v != null && v !== "" && typeof v !== "boolean" && Number.isFinite(Number(v));
    const refProbTxt = isValidNum(data.referable_probability_pct)
      ? ` • Referable Prob: ${Number(data.referable_probability_pct).toFixed(1)}%`
      : "";
    const runtimeParts = [];
    if (data.runtime_backend) runtimeParts.push(String(data.runtime_backend));
    if (isValidNum(data.inference_ms)) {
      runtimeParts.push(`${Math.round(Number(data.inference_ms))} ms`);
    }
    const runtimeTxt = runtimeParts.length ? ` • ${runtimeParts.join(" • ")}` : "";

    $("sd-traffic-bar").className = `traffic-banner state-${vis.tl}`;
    setTrafficLights("sd", vis.tl);
    $("sd-banner-title").textContent = `${data.stage_name} (${data.referable_dr ? "Referable DR" : "Non-Referable"})`;
    $("sd-banner-sub").textContent = `${care.triage_urgency || data.stage_name || ""}${refProbTxt} • Blur ${q.blur_score ?? "—"} • Illum ${q.brightness ?? "—"}`;
    $("sd-conf-pill").textContent = `Calibrated Conf: ${conf.toFixed(1)}%`;
    $("sd-thresh-pill").textContent = data.low_confidence_flag ? "⚠️ <60% Flagged" : "✓ >=60% Cleared";
    $("sd-thresh-pill").className = `conf-pill ${data.low_confidence_flag ? "badge-warning" : "badge-success"}`;
    $("sd-csme-pill").textContent = `CSME: ${csme.risk_level || "Low"} (${csme.score ?? 0}/100)`;

    $("sd-action-icon").textContent = vis.actionIcon;
    $("sd-action-title").textContent = care.referral_level || vis.actionTitle;
    $("sd-action-time").textContent = care.timeline || vis.actionTime;
    $("sd-low-conf-banner").classList.toggle("hidden", !data.low_confidence_flag);

    updateDoctorOverlayLayer();

    $("sd-quality-chip").textContent = `Blur ${q.blur_score ?? "—"} • Illum ${q.brightness ?? "—"}${runtimeTxt}`;
    $("sd-prob-bars").innerHTML = (data.stage_probabilities || []).map((p) => {
      const isTop = p.stage === stage;
      return `
        <div class="prob-row">
          <span>${escapeHtml(p.name)}</span>
          <div class="prob-track"><div class="prob-fill ${isTop ? "top" : ""}" style="width: ${Math.min(100, p.probability_pct)}%"></div></div>
          <strong>${p.probability_pct.toFixed(1)}%</strong>
        </div>
      `;
    }).join("");

    $("sd-csme-score-badge").textContent = `CSME Score: ${csme.score ?? 0}/100`;
    $("sd-csme-score-badge").className = `badge badge-${csme.risk_level === "High" ? "danger" : csme.risk_level === "Moderate" ? "warning" : "success"}`;
    const goalsHtml = (care.target_goals || []).map((g) => `<li>${escapeHtml(g)}</li>`).join("");
    $("sd-clinical-details").innerHTML = `
      <div><strong>Macular Status:</strong> ${escapeHtml(csme.status)}</div>
      <div><strong>Exudates:</strong> Fovea (&lt;500µm) ${csme.foveal_exudates_px ?? 0} px &bull; Macular Ring ${csme.macular_exudates_px ?? 0} px &bull; CAM ${csme.foveal_attention_intensity ?? 0}</div>
      <div><strong>Diagnostic Workup:</strong> ${escapeHtml(care.diagnostic_workup)}</div>
      <div><strong>Target Goals:</strong><ul>${goalsHtml}</ul></div>
    `;

    updateSingleMaps();
    applyAudienceModeVisibility();
    $("single-results").classList.remove("hidden");
  }

  function updatePatientEyeImage() {
    if (!state.singleResult) return;
    const showSpots = state.patientScanView === "spots";
    $("sp-show-raw-btn").classList.toggle("active", !showSpots);
    $("sp-show-spots-btn").classList.toggle("active", showSpots);
    $("sp-patient-img").src = showSpots && state.singleResult.cam_overlay_base64
      ? `data:image/jpeg;base64,${state.singleResult.cam_overlay_base64}`
      : state.singlePreviewUrl;
  }

  function updateDoctorOverlayLayer() {
    if (!state.singleResult) return;
    const isCam = state.singleLayer === "cam";
    $("sd-layer-cam-btn").classList.toggle("active", isCam);
    $("sd-layer-csme-btn").classList.toggle("active", !isCam);
    const b64 = isCam ? state.singleResult.cam_overlay_base64 : state.singleResult.csme_annotated_base64;
    $("sd-overlay-img").src = b64 ? `data:image/jpeg;base64,${b64}` : state.singlePreviewUrl;
    $("sd-right-tag").textContent = isCam ? "Grad-CAM++" : "ETDRS Macula Zones";
  }

  function updateSingleDecisionUI() {
    const isAccept = state.singleDecision === "accept";
    const isCert = $("sd-certify-chk").checked;
    $("sd-accept-btn").className = "decision-btn" + (isAccept ? " active-accept" : "");
    $("sd-override-btn").className = "decision-btn" + (!isAccept ? " active-override" : "");
    $("sd-override-fields").classList.toggle("hidden", isAccept);

    const pill = $("sd-signoff-pill");
    if (!isCert) {
      pill.textContent = "⏳ Pending Sign-Off";
      pill.className = "badge badge-warning";
    } else if (isAccept) {
      pill.textContent = "✓ Certified: AI Accepted";
      pill.className = "badge badge-success";
    } else {
      const ovStage = Number($("sd-override-stage").value || 0);
      pill.textContent = `✏️ Certified Override: Stage ${ovStage}`;
      pill.className = "badge badge-warning";
    }
  }

  function updateSingleMaps() {
    const loc = $("pt-location").value;
    const isUrgent = state.singleResult
      ? (state.singleResult.predicted_stage >= 3 || (state.singleResult.csme && state.singleResult.csme.risk_level === "High"))
      : false;
    const url = buildMapsUrl(loc, isUrgent);
    $("sp-maps-link").href = url;
    $("sd-maps-link").href = url;
    $("sd-maps-summary").textContent = isUrgent
      ? `Urgent vitreo-retinal specialist search near "${loc || "Hyderabad"}".`
      : `Ophthalmology clinic search near "${loc || "Hyderabad"}".`;
  }

  async function runSinglePreset() {
    const key = $("single-preset-select").value;
    applySinglePresetProfile(key);
    const p = SINGLE_PRESETS[key];
    try {
      const blob = await fetchSampleAsBlob(p.path);
      await runSingleScreening(blob, p.filename, p.path);
    } catch (err) {
      $("single-quality-msg").textContent = `Start backend with: uvicorn api:app --host 127.0.0.1 --port 8000 and open http://127.0.0.1:8000/ui/ (${err.message})`;
      $("single-quality-alert").classList.remove("hidden");
    }
  }

  async function downloadSinglePdf() {
    if (!state.singleBlob) return;
    $("sd-pdf-status").textContent = "Generating white-labeled PDF…";
    const isCert = $("sd-certify-chk").checked;
    let clinicianStr = "";
    if (isCert) {
      const docBase = ($("sd-doc-name").value || "Attending Ophthalmologist").trim();
      if (state.singleDecision === "accept") {
        clinicianStr = `${docBase} [AI Stage Accepted]`;
      } else {
        const ovStage = Number($("sd-override-stage").value || 0);
        const note = ($("sd-override-note").value || "").trim();
        clinicianStr = `${docBase} [Override: ${STAGE_NAMES[ovStage]}${note ? " — " + note : ""}]`;
      }
    }

    const fd = new FormData();
    fd.append("file", state.singleBlob, state.singleFilename);
    fd.append("patient_name", $("pt-name").value || "Patient");
    fd.append("age", $("pt-age").value || "50");
    fd.append("gender", $("pt-gender").value || "Male");
    fd.append("duration_years", $("pt-duration").value || "5");
    fd.append("hba1c", $("pt-hba1c").value || "7.5");
    fd.append("location", $("pt-location").value || "Hyderabad");
    fd.append("clinician_name", clinicianStr);
    fd.append("clinician_reg_no", isCert ? ($("sd-doc-reg").value || "MCI-RET-2018-9844") : "");
    fd.append("backbone", $("single-backbone").value || "efficientnet_b0");
    if (isCert && state.singleDecision === "override") {
      fd.append("override_stage", String(Number($("sd-override-stage").value || 0)));
      const note = ($("sd-override-note").value || "").trim();
      if (note) fd.append("override_reason", note);
    }

    try {
      const resp = await fetch(`${state.apiBase}/api/v1/report/pdf`, { method: "POST", body: fd });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const pdfBlob = await resp.blob();
      const safeName = ($("pt-name").value || "Patient").replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "") || "Patient";
      const today = new Date().toISOString().slice(0, 10).replace(/-/g, "");
      triggerBlobDownload(pdfBlob, `Retina_Report_${safeName}_${today}.pdf`);
      $("sd-pdf-status").textContent = isCert ? "✅ Certified PDF downloaded" : "✅ Unsigned draft PDF downloaded";
    } catch (err) {
      $("sd-pdf-status").textContent = `❌ Failed: ${err.message}`;
    }
  }

  // ----------------- TAB 2: BILATERAL (OD & OS) -----------------
  function applyBilateralPresetProfile(key) {
    const p = BILATERAL_PRESETS[key];
    if (!p) return;
    $("bi-pt-name").value = p.name;
    $("bi-pt-age").value = p.age;
    $("bi-pt-gender").value = p.gender;
    $("bi-pt-dur").value = p.duration;
    $("bi-pt-hba1c").value = p.hba1c;
    $("bi-pt-loc").value = p.location;
  }

  async function runBilateralScreening(odBlob, odName, odPreview, osBlob, osName, osPreview) {
    const seq = ++state.biReqSeq;
    $("bi-error").classList.add("hidden");
    $("bi-results").classList.add("hidden");
    $("bi-loading").classList.remove("hidden");

    if (state.biOdPreviewIsBlob && state.biOdPreviewUrl !== odPreview) {
      revokeBlobPreview(state.biOdPreviewUrl);
    }
    if (state.biOsPreviewIsBlob && state.biOsPreviewUrl !== osPreview) {
      revokeBlobPreview(state.biOsPreviewUrl);
    }
    state.biOdBlob = odBlob;
    state.biOdName = odName;
    state.biOdPreviewUrl = odPreview;
    state.biOdPreviewIsBlob = typeof odPreview === "string" && odPreview.startsWith("blob:");
    state.biOsBlob = osBlob;
    state.biOsName = osName;
    state.biOsPreviewUrl = osPreview;
    state.biOsPreviewIsBlob = typeof osPreview === "string" && osPreview.startsWith("blob:");
    $("b-od-raw").src = odPreview;
    $("b-os-raw").src = osPreview;

    const params = new URLSearchParams({ include_overlay: "true", use_tta: "true" });
    const fd = new FormData();
    fd.append("file_od", odBlob, odName);
    fd.append("file_os", osBlob, osName);

    try {
      const resp = await fetch(`${state.apiBase}/api/v1/screen-bilateral?${params.toString()}`, { method: "POST", body: fd });
      if (seq !== state.biReqSeq) return;
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        const guidance = err.recapture_guidance ? `${err.recapture_guidance} — ` : "";
        throw new Error(`${guidance}${err.detail || `HTTP ${resp.status}`}`);
      }
      const data = await resp.json();
      if (seq !== state.biReqSeq) return;
      state.biResult = data;
      state.biDecision = "accept";
      $("b-override-stage").value = String(data.overall_stage || 0);
      $("b-override-note").value = "";
      updateBilateralDecisionUI();
      renderBilateralResult(data);
    } catch (err) {
      if (seq !== state.biReqSeq) return;
      $("bi-error-msg").textContent = err.message;
      $("bi-error").classList.remove("hidden");
    } finally {
      if (seq === state.biReqSeq) $("bi-loading").classList.add("hidden");
    }
  }

  function renderBilateralResult(data) {
    const overall = Number(data.overall_stage || 0);
    const vis = STAGE_VISUALS[overall] || STAGE_VISUALS[0];
    $("bi-triage-bar").className = `traffic-banner state-${vis.tl}`;
    setTrafficLights("b", vis.tl);

    $("b-banner-title").textContent = `${vis.badgeText} (${data.governing_eye})`;
    $("b-banner-sub").textContent = `${data.overall_stage_name} • ${data.overall_timeline}`;
    $("b-asym-pill").textContent = `Asymmetry Δ = ${data.asymmetry_stage_delta}`;

    const od = data.od;
    const os = data.os;
    const hasLowConf = od.low_confidence_flag || os.low_confidence_flag;
    $("b-conf-alert-pill").textContent = hasLowConf ? "⚠️ <60% Confidence Flag" : "✓ Conf >=60%";
    $("b-conf-alert-pill").className = `conf-pill ${hasLowConf ? "badge-warning" : "badge-success"}`;

    $("b-action-icon").textContent = vis.actionIcon;
    $("b-action-title").textContent = vis.actionTitle;
    $("b-action-time").textContent = data.overall_timeline;

    const rfBox = $("bi-redflag-box");
    if (data.clinical_red_flag) {
      rfBox.textContent = `🚨 ${data.asymmetry_classification}: ${data.recommended_action}`;
      rfBox.classList.remove("hidden");
    } else {
      rfBox.classList.add("hidden");
    }

    $("b-od-badge").textContent = `Stage ${od.predicted_stage} (${od.calibrated_confidence_pct.toFixed(1)}%)`;
    $("b-od-badge").className = `badge badge-${od.predicted_stage >= 3 ? "danger" : od.predicted_stage >= 1 ? "warning" : "success"}`;
    $("b-os-badge").textContent = `Stage ${os.predicted_stage} (${os.calibrated_confidence_pct.toFixed(1)}%)`;
    $("b-os-badge").className = `badge badge-${os.predicted_stage >= 3 ? "danger" : os.predicted_stage >= 1 ? "warning" : "success"}`;

    $("b-od-cam").src = od.cam_overlay_base64 ? `data:image/jpeg;base64,${od.cam_overlay_base64}` : $("b-od-raw").src;
    $("b-os-cam").src = os.cam_overlay_base64 ? `data:image/jpeg;base64,${os.cam_overlay_base64}` : $("b-os-raw").src;

    // Patient cards
    $("b-pat-face").textContent = vis.patFace;
    $("b-pat-what").textContent = vis.patWhat;
    $("b-pat-what-desc").textContent = `Right Eye: ${STAGE_VISUALS[od.predicted_stage].patWhat}. Left Eye: ${STAGE_VISUALS[os.predicted_stage].patWhat}.`;
    $("b-pat-go").textContent = vis.patGo;
    $("b-pat-when").textContent = vis.patWhen;
    $("b-pat-when-desc").textContent = vis.patWhenDesc;

    const loc = $("bi-pt-loc").value;
    const mapUrl = buildMapsUrl(loc, overall >= 3);
    $("b-maps-link").href = mapUrl;
    $("bp-maps-link").href = mapUrl;
    $("b-maps-summary").textContent = `Specialist search near "${loc || "Hyderabad"}" for ${data.overall_timeline}.`;

    applyAudienceModeVisibility();
    $("bi-results").classList.remove("hidden");
  }

  function renderBilateralSummaryText() {
    const data = state.biResult;
    if (!data) return;
    const od = data.od;
    const os = data.os;
    if (state.audienceMode === "patient") {
      $("b-od-summary").textContent = (STAGE_VISUALS[od.predicted_stage] || STAGE_VISUALS[0]).patWhatDesc;
      $("b-os-summary").textContent = (STAGE_VISUALS[os.predicted_stage] || STAGE_VISUALS[0]).patWhatDesc;
    } else {
      $("b-od-summary").textContent = `${od.stage_name} (${od.calibrated_confidence_pct.toFixed(1)}%) • CSME: ${od.csme.status} (${od.csme.score}/100)`;
      $("b-os-summary").textContent = `${os.stage_name} (${os.calibrated_confidence_pct.toFixed(1)}%) • CSME: ${os.csme.status} (${os.csme.score}/100)`;
      $("b-soap-summary").textContent =
        `${data.asymmetry_classification}. Governing Eye: ${data.governing_eye}. Timeline: ${data.overall_timeline}. ${data.recommended_action}`;
    }
  }

  function updateBilateralDecisionUI() {
    const isAccept = state.biDecision === "accept";
    const isCert = $("b-certify-chk").checked;
    $("b-accept-btn").className = "decision-btn" + (isAccept ? " active-accept" : "");
    $("b-override-btn").className = "decision-btn" + (!isAccept ? " active-override" : "");
    $("b-override-fields").classList.toggle("hidden", isAccept);

    const pill = $("b-signoff-pill");
    if (!isCert) {
      pill.textContent = "⏳ Pending Sign-Off";
      pill.className = "badge badge-warning";
    } else if (isAccept) {
      pill.textContent = "✓ Certified: AI Accepted";
      pill.className = "badge badge-success";
    } else {
      const ovStage = Number($("b-override-stage").value || 0);
      pill.textContent = `✏️ Certified Override: Stage ${ovStage}`;
      pill.className = "badge badge-warning";
    }
  }

  async function runBilateralPreset() {
    const key = $("bi-preset-select").value;
    applyBilateralPresetProfile(key);
    const p = BILATERAL_PRESETS[key];
    try {
      const [odBlob, osBlob] = await Promise.all([fetchSampleAsBlob(p.odPath), fetchSampleAsBlob(p.osPath)]);
      await runBilateralScreening(odBlob, p.odName, p.odPath, osBlob, p.osName, p.osPath);
    } catch (err) {
      $("bi-error-msg").textContent = `Could not load sample images (${err.message}).`;
      $("bi-error").classList.remove("hidden");
    }
  }

  async function downloadBilateralPdf() {
    if (!state.biOdBlob || !state.biOsBlob) return;
    $("b-pdf-status").textContent = "Generating Bilateral PDF…";
    const isCert = $("b-certify-chk").checked;
    let clinicianStr = "";
    if (isCert) {
      const docBase = ($("b-doc-name").value || "Attending Ophthalmologist").trim();
      if (state.biDecision === "accept") {
        clinicianStr = `${docBase} [Bilateral AI Accepted]`;
      } else {
        const ovStage = Number($("b-override-stage").value || 0);
        const note = ($("b-override-note").value || "").trim();
        clinicianStr = `${docBase} [Override: ${STAGE_NAMES[ovStage]}${note ? " — " + note : ""}]`;
      }
    }

    const fd = new FormData();
    fd.append("file_od", state.biOdBlob, state.biOdName);
    fd.append("file_os", state.biOsBlob, state.biOsName);
    fd.append("patient_name", $("bi-pt-name").value || "Patient");
    fd.append("age", $("bi-pt-age").value || "50");
    fd.append("gender", $("bi-pt-gender").value || "Male");
    fd.append("duration_years", $("bi-pt-dur").value || "5");
    fd.append("hba1c", $("bi-pt-hba1c").value || "7.5");
    fd.append("location", $("bi-pt-loc").value || "Hyderabad");
    fd.append("clinician_name", clinicianStr);
    fd.append("clinician_reg_no", isCert ? ($("b-doc-reg").value || "MCI-RET-2018-9844") : "");
    if (isCert && state.biDecision === "override") {
      fd.append("override_stage", String(Number($("b-override-stage").value || 0)));
      const note = ($("b-override-note").value || "").trim();
      if (note) fd.append("override_reason", note);
    }

    try {
      const resp = await fetch(`${state.apiBase}/api/v1/report/bilateral-pdf`, { method: "POST", body: fd });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const pdfBlob = await resp.blob();
      const safeName = ($("bi-pt-name").value || "Patient").replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "") || "Patient";
      const today = new Date().toISOString().slice(0, 10).replace(/-/g, "");
      triggerBlobDownload(pdfBlob, `Retina_Bilateral_Report_${safeName}_${today}.pdf`);
      $("b-pdf-status").textContent = isCert ? "✅ Certified Bilateral PDF downloaded" : "✅ Unsigned draft downloaded";
    } catch (err) {
      $("b-pdf-status").textContent = `❌ Failed: ${err.message}`;
    }
  }

  // ----------------- TAB 3: CAMP BATCH TRIAGE -----------------
  async function runCampBatch(filesWithUrls) {
    $("camp-results").classList.add("hidden");
    $("camp-loading").classList.remove("hidden");
    (state.campFiles || []).forEach((item) => revokeBlobPreview(item && item.previewUrl));
    state.campFiles = filesWithUrls;

    const params = new URLSearchParams({
      camp_name: $("camp-name").value || "Community Camp",
      screener_id: $("camp-officer").value || "Field Officer",
      location: $("camp-loc").value || "Rural Camp"
    });
    const fd = new FormData();
    filesWithUrls.forEach((item) => fd.append("files", item.blob, item.name));

    try {
      const resp = await fetch(`${state.apiBase}/api/v1/screen-batch?${params.toString()}`, { method: "POST", body: fd });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.campResult = data;
      state.campSelectedIdx = 0;
      renderCampDashboard();
    } catch (err) {
      alert(`Camp batch failed: ${err.message}`);
    } finally {
      $("camp-loading").classList.add("hidden");
    }
  }

  function renderCampDashboard() {
    const data = state.campResult;
    if (!data) return;
    $("camp-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Total Screened</div><div class="kpi-val">${data.total_scanned}</div></div>
      <div class="kpi-card"><div class="kpi-label">Quality Passed</div><div class="kpi-val">${data.quality_passed}</div></div>
      <div class="kpi-card"><div class="kpi-label">Re-Scan Rejects</div><div class="kpi-val">${data.quality_rejected}</div></div>
      <div class="kpi-card"><div class="kpi-label">Referable DR</div><div class="kpi-val">${data.referable_dr_count}</div></div>
      <div class="kpi-card"><div class="kpi-label">Sight-Threatening</div><div class="kpi-val">${data.sight_threatening_count}</div></div>
      <div class="kpi-card"><div class="kpi-label">CSME Alerts</div><div class="kpi-val">${data.csme_alert_count}</div></div>
    `;
    renderCampTable();
    $("camp-results").classList.remove("hidden");
  }

  function renderCampTable() {
    const manifest = (state.campResult && state.campResult.manifest) || [];
    const q = state.campSearch.trim().toLowerCase();

    const filtered = manifest.map((rec, originalIdx) => ({ rec, originalIdx })).filter(({ rec }) => {
      if (state.campFilter === "referable" && !String(rec.referable).includes("Yes")) return false;
      if (state.campFilter === "urgent" && !String(rec.dr_stage).includes("Stage 3") && !String(rec.dr_stage).includes("Stage 4")) return false;
      if (state.campFilter === "rejected" && rec.quality_status !== "Rejected") return false;
      if (q) {
        const hay = `${rec.scan_id} ${rec.filename} ${rec.dr_stage} ${rec.csme_risk}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const tbody = $("camp-table-body");
    tbody.innerHTML = filtered.map(({ rec, originalIdx }) => {
      const sel = originalIdx === state.campSelectedIdx ? "selected-row" : "";
      return `
        <tr class="${sel}" data-cidx="${originalIdx}">
          <td><strong>${escapeHtml(rec.scan_id)}</strong></td>
          <td>${escapeHtml(rec.filename)}</td>
          <td>${escapeHtml(rec.quality_status)}</td>
          <td>${escapeHtml(rec.dr_stage)}</td>
          <td>${rec.confidence_pct.toFixed(1)}%</td>
          <td>${escapeHtml(rec.csme_risk)}</td>
          <td>${escapeHtml(rec.follow_up)}</td>
        </tr>
      `;
    }).join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        state.campSelectedIdx = Number(tr.getAttribute("data-cidx"));
        renderCampTable();
      });
    });

    updateCampPhonePreview(manifest[state.campSelectedIdx], state.campSelectedIdx);
  }

  function updateCampPhonePreview(rec, idx) {
    if (!rec) return;
    const fObj = state.campFiles[idx];
    if (fObj) $("c3-cur-img").src = fObj.previewUrl;

    if (rec.quality_status === "Rejected") {
      const rejectMap = {
        blur: { step: "2. Blurry", lbl: "✗ Blurry — Retake", icon: "📷" },
        dark: { step: "2. Too Dark", lbl: "✗ Too Dark — Retake", icon: "💡" },
        glare: { step: "2. Glare", lbl: "✗ Bright Glare — Retake", icon: "🔆" },
        not_an_eye: { step: "2. Not Eye", lbl: "✗ Non-Eye Image", icon: "👁️" }
      };
      const meta = rejectMap[rec.error_code] || rejectMap.blur;
      $("c3-step-q").innerHTML = `❌<br/>${meta.step}`;
      $("c3-step-r").innerHTML = "⏸️<br/>3. Wait";
      $("c3-cur-lbl").textContent = meta.lbl;
      $("c3-outcome-icon").textContent = meta.icon;
      $("c3-outcome-title").textContent = "Please Take Photo Again";
      $("c3-outcome-desc").textContent = rec.recapture_guidance || "Clean lens, dim lights, ask patient to look straight, and capture again.";
      $("c3-outcome-box").style.borderColor = "var(--danger)";
      return;
    }

    const stageMatch = String(rec.dr_stage).match(/Stage (\d)/);
    const stg = stageMatch ? Number(stageMatch[1]) : 0;
    const vis = STAGE_VISUALS[stg] || STAGE_VISUALS[0];
    $("c3-step-q").innerHTML = "✅<br/>2. Clear";
    $("c3-step-r").innerHTML = `${vis.tl === "green" ? "🟢" : vis.tl === "yellow" ? "🟡" : "🔴"}<br/>3. Stage ${stg}`;
    $("c3-cur-lbl").textContent = `${rec.scan_id} (Stage ${stg})`;
    $("c3-outcome-icon").textContent = vis.actionIcon;
    $("c3-outcome-title").textContent = vis.actionTitle;
    $("c3-outcome-desc").textContent = `${vis.actionTime} • ${rec.csme_risk}`;
    $("c3-outcome-box").style.borderColor = vis.tl === "green" ? "var(--success)" : vis.tl === "yellow" ? "var(--warning)" : "var(--danger)";
  }

  async function downloadCampZip() {
    if (!state.campFiles.length) return;
    const params = new URLSearchParams({
      camp_name: $("camp-name").value || "Community Camp",
      screener_id: $("camp-officer").value || "Field Officer",
      location: $("camp-loc").value || "Rural Camp"
    });
    const fd = new FormData();
    state.campFiles.forEach((item) => fd.append("files", item.blob, item.name));
    const resp = await fetch(`${state.apiBase}/api/v1/report/camp-archive?${params.toString()}`, { method: "POST", body: fd });
    if (!resp.ok) {
      alert(`ZIP export failed (HTTP ${resp.status})`);
      return;
    }
    const zipBlob = await resp.blob();
    const today = new Date().toISOString().slice(0, 10).replace(/-/g, "");
    triggerBlobDownload(zipBlob, `Camp_Triage_Package_${today}.zip`);
  }

  // ----------------- TAB 4: PATIENT AWARENESS -----------------
  function updateAwarenessStage(stage) {
    state.c4Stage = stage;
    const vis = STAGE_VISUALS[stage] || STAGE_VISUALS[0];
    const preset = SINGLE_PRESETS[String(stage)];

    $("c4-raw-img").src = preset.path;
    $("c4-raw-cap").textContent = vis.rawCap;
    $("c4-vis-cap").textContent = vis.visCap;
    $("c4-summary-bar").textContent = vis.summaryLine;
    $("c4-blur-std").setAttribute("stdDeviation", String(vis.blur));
    renderScotomas($("c4-scotomas"), vis.spots, "", 0.5, 0.85, 0.68);

    const riskBox = $("c4-risk-card");
    riskBox.style.borderColor = vis.tl === "green" ? "var(--success)" : vis.tl === "yellow" ? "var(--warning)" : "var(--danger)";
    riskBox.innerHTML = `
      <div style="font-size: 36px;">${vis.actionIcon}</div>
      <strong style="font-size: 14px;">${escapeHtml(vis.badgeText)}</strong>
      <div class="muted-label">${escapeHtml(vis.actionTime)}</div>
    `;
    document.querySelectorAll("#c4-stage-pills .pill-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.getAttribute("data-stage")) === stage);
    });
  }

  // ----------------- EVENT WIRING -----------------
  function init() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
    });
    $("mode-patient-btn").addEventListener("click", () => setAudienceMode("patient"));
    $("mode-doctor-btn").addEventListener("click", () => setAudienceMode("doctor"));

    $("api-config-toggle").addEventListener("click", () => $("api-config-bar").classList.toggle("hidden"));
    $("api-reconnect-btn").addEventListener("click", async () => {
      state.apiBase = $("api-base-input").value.trim().replace(/\/+$/, "");
      if (await checkApiHealth()) runSinglePreset();
    });

    // Voice controls
    $("voice-stop-btn").addEventListener("click", stopVoice);
    $("s-recapture-voice-btn").addEventListener("click", () => speakText(RECAPTURE_VOICE));
    $("bi-recapture-voice-btn").addEventListener("click", () => speakText(RECAPTURE_VOICE));
    $("sp-voice-btn").addEventListener("click", () => {
      const stg = state.singleResult ? state.singleResult.predicted_stage : 3;
      speakText((STAGE_VISUALS[stg] || STAGE_VISUALS[0]).voice);
    });
    $("bi-voice-btn").addEventListener("click", () => {
      if (!state.biResult) return;
      const vis = STAGE_VISUALS[state.biResult.overall_stage] || STAGE_VISUALS[0];
      speakText(`Both eyes checked. ${state.biResult.governing_eye} sets urgency. ${vis.voice}`);
    });
    $("voice-global-btn").addEventListener("click", () => {
      if (state.activeTab === "single" && state.singleResult) {
        speakText((STAGE_VISUALS[state.singleResult.predicted_stage] || STAGE_VISUALS[0]).voice);
      } else if (state.activeTab === "bilateral" && state.biResult) {
        const vis = STAGE_VISUALS[state.biResult.overall_stage] || STAGE_VISUALS[0];
        speakText(`Both eyes checked. ${state.biResult.governing_eye} sets urgency. ${vis.voice}`);
      } else if (state.activeTab === "awareness") {
        speakText(STAGE_VISUALS[state.c4Stage].voice);
      } else {
        speakText(state.lastSpokenText);
      }
    });

    // Wipe sliders
    bindWipeSlider("sd-wipe-slider", "sd-wipe-pct", "sd-wipe-top", "sd-wipe-divider");
    bindWipeSlider("b-od-wipe", "b-od-pct", "b-od-top", "b-od-div");
    bindWipeSlider("b-os-wipe", "b-os-pct", "b-os-top", "b-os-div");

    // Lesion pins (both views)
    document.querySelectorAll(".sp-pin").forEach((pin) => {
      pin.addEventListener("click", () => {
        const info = PLAIN_PINS[pin.getAttribute("data-pin")];
        if (!info) return;
        $("sp-pin-emoji").textContent = info.emoji;
        $("sp-pin-title").textContent = info.title;
        $("sp-pin-desc").textContent = info.desc;
      });
    });
    document.querySelectorAll(".sd-pin").forEach((pin) => {
      pin.addEventListener("click", () => {
        const info = DOCTOR_PINS[pin.getAttribute("data-pin")];
        if (!info) return;
        $("sd-pin-emoji").textContent = info.emoji;
        $("sd-pin-title").textContent = info.title;
        $("sd-pin-desc").textContent = info.desc;
      });
    });

    // Single view layer toggles & Accept/Override sign-off
    $("sp-show-raw-btn").addEventListener("click", () => { state.patientScanView = "raw"; updatePatientEyeImage(); });
    $("sp-show-spots-btn").addEventListener("click", () => { state.patientScanView = "spots"; updatePatientEyeImage(); });
    $("sd-layer-cam-btn").addEventListener("click", () => { state.singleLayer = "cam"; updateDoctorOverlayLayer(); });
    $("sd-layer-csme-btn").addEventListener("click", () => { state.singleLayer = "csme"; updateDoctorOverlayLayer(); });

    $("sd-accept-btn").addEventListener("click", () => { state.singleDecision = "accept"; updateSingleDecisionUI(); });
    $("sd-override-btn").addEventListener("click", () => { state.singleDecision = "override"; updateSingleDecisionUI(); });
    $("sd-override-stage").addEventListener("change", updateSingleDecisionUI);
    $("sd-certify-chk").addEventListener("change", updateSingleDecisionUI);

    $("single-blur-thresh").addEventListener("input", () => {
      $("single-blur-val").textContent = Number($("single-blur-thresh").value).toFixed(1);
    });
    $("single-preset-select").addEventListener("change", runSinglePreset);
    $("single-run-preset-btn").addEventListener("click", runSinglePreset);
    $("pt-location").addEventListener("input", updateSingleMaps);
    $("sd-download-pdf-btn").addEventListener("click", downloadSinglePdf);

    // Single dropzone
    const singleDrop = $("single-dropzone");
    const singleInput = $("single-file-input");
    $("single-browse-btn").addEventListener("click", (e) => { e.stopPropagation(); singleInput.click(); });
    singleDrop.addEventListener("click", () => singleInput.click());
    singleDrop.addEventListener("dragover", (e) => { e.preventDefault(); singleDrop.classList.add("dragover"); });
    singleDrop.addEventListener("dragleave", () => singleDrop.classList.remove("dragover"));
    singleDrop.addEventListener("drop", (e) => {
      e.preventDefault();
      singleDrop.classList.remove("dragover");
      const file = e.dataTransfer.files[0];
      if (file) {
        $("single-profile-badge").textContent = "Custom Upload (Editable)";
        runSingleScreening(file, file.name, URL.createObjectURL(file));
      }
    });
    singleInput.addEventListener("change", () => {
      const file = singleInput.files[0];
      if (file) {
        $("single-profile-badge").textContent = "Custom Upload (Editable)";
        runSingleScreening(file, file.name, URL.createObjectURL(file));
      }
    });

    // Bilateral controls
    $("bi-preset-select").addEventListener("change", runBilateralPreset);
    $("bi-run-preset-btn").addEventListener("click", runBilateralPreset);
    $("bi-od-browse").addEventListener("click", () => $("bi-od-input").click());
    $("bi-os-browse").addEventListener("click", () => $("bi-os-input").click());
    $("bi-od-input").addEventListener("change", () => {
      const f = $("bi-od-input").files[0];
      if (f) $("bi-od-file-lbl").textContent = `📸 OD: ${f.name}`;
    });
    $("bi-os-input").addEventListener("change", () => {
      const f = $("bi-os-input").files[0];
      if (f) $("bi-os-file-lbl").textContent = `📸 OS: ${f.name}`;
    });
    $("bi-run-upload-btn").addEventListener("click", () => {
      const fOd = $("bi-od-input").files[0];
      const fOs = $("bi-os-input").files[0];
      if (!fOd || !fOs) {
        $("bi-error-msg").textContent = "Please upload both Right Eye (OD) and Left Eye (OS) scans first.";
        $("bi-error").classList.remove("hidden");
        return;
      }
      runBilateralScreening(fOd, fOd.name, URL.createObjectURL(fOd), fOs, fOs.name, URL.createObjectURL(fOs));
    });
    $("b-accept-btn").addEventListener("click", () => { state.biDecision = "accept"; updateBilateralDecisionUI(); });
    $("b-override-btn").addEventListener("click", () => { state.biDecision = "override"; updateBilateralDecisionUI(); });
    $("b-override-stage").addEventListener("change", updateBilateralDecisionUI);
    $("b-certify-chk").addEventListener("change", updateBilateralDecisionUI);
    $("b-download-pdf-btn").addEventListener("click", downloadBilateralPdf);
    $("bi-pt-loc").addEventListener("input", () => {
      if (state.biResult) {
        const url = buildMapsUrl($("bi-pt-loc").value, state.biResult.overall_stage >= 3);
        $("b-maps-link").href = url;
        $("bp-maps-link").href = url;
      }
    });

    // Camp controls
    $("camp-load-sample-btn").addEventListener("click", async () => {
      try {
        const loaded = await Promise.all(
          CAMP_SAMPLE_PATHS.map(async (p, idx) => ({
            blob: await fetchSampleAsBlob(p),
            name: `PT-${String(idx + 1).padStart(3, "0")}_${p.split("/").pop()}`,
            previewUrl: p
          }))
        );
        await runCampBatch(loaded);
      } catch (err) {
        alert(`Could not load camp sample batch (${err.message}).`);
      }
    });
    $("camp-browse-btn").addEventListener("click", () => $("camp-files-input").click());
    $("camp-files-input").addEventListener("change", () => {
      const files = Array.from($("camp-files-input").files || []);
      if (!files.length) return;
      const mapped = files.map((f) => ({ blob: f, name: f.name, previewUrl: URL.createObjectURL(f) }));
      runCampBatch(mapped);
    });
    document.querySelectorAll("#camp-filter-pills .pill-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.campFilter = b.getAttribute("data-filter");
        document.querySelectorAll("#camp-filter-pills .pill-btn").forEach((x) => x.classList.toggle("active", x === b));
        renderCampTable();
      });
    });
    $("camp-search").addEventListener("input", () => {
      state.campSearch = $("camp-search").value;
      renderCampTable();
    });
    $("camp-voice-btn").addEventListener("click", () => {
      const title = $("c3-outcome-title").textContent;
      const desc = $("c3-outcome-desc").textContent;
      speakText(`${title}. ${desc}`);
    });
    $("camp-zip-btn").addEventListener("click", downloadCampZip);

    // Awareness controls
    document.querySelectorAll("#c4-stage-pills .pill-btn").forEach((b) => {
      b.addEventListener("click", () => updateAwarenessStage(Number(b.getAttribute("data-stage"))));
    });
    $("c4-voice-btn").addEventListener("click", () => speakText(STAGE_VISUALS[state.c4Stage].voice));
    updateAwarenessStage(3);
    applyAudienceModeVisibility();

    checkApiHealth().then((ok) => {
      if (ok) runSinglePreset();
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
