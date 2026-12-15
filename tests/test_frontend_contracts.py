"""
tests/test_frontend_contracts.py: Black-box acceptance & contract tests for R1-R6
covering the FastAPI-served Dual-Mode Frontend (/ui/), CSS/JS contracts,
backend benchmark sync, Swin-T compatibility fallback, and white-label / Zero-PHI rules.
"""
from html.parser import HTMLParser
import json
import re
import shutil
import subprocess
import pytest

from engine import load_inference_system


VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}


class _SubtreeAndTagParser(HTMLParser):
    """Lightweight stdlib HTML parser to extract subtrees by element ID and inspect tags."""

    def __init__(self, target_id=None):
        super().__init__(convert_charrefs=True)
        self.target_id = target_id
        self._capture_depth = 0
        self.captured_html = []
        self.captured_text = []
        self.elements = []
        self._tag_stack = []

    def handle_starttag(self, tag, attrs):
        attr_dict = dict(attrs)
        is_void = tag.lower() in VOID_TAGS
        if self.target_id is not None:
            if self._capture_depth == 0 and attr_dict.get("id") == self.target_id:
                self._capture_depth = 1
            elif self._capture_depth > 0 and not is_void:
                self._capture_depth += 1

        in_scope = self.target_id is None or self._capture_depth > 0
        if in_scope:
            elem = {
                "tag": tag.lower(),
                "attrs": attr_dict,
                "classes": set((attr_dict.get("class") or "").split()),
                "text": [],
            }
            self.elements.append(elem)
            if not is_void:
                self._tag_stack.append(elem)
            attrs_str = "".join(
                f' {k}' if v is None else f' {k}="{v}"'
                for k, v in attrs
            )
            self.captured_html.append(f"<{tag}{attrs_str}>")

    def handle_endtag(self, tag):
        if tag.lower() in VOID_TAGS:
            return
        in_scope = self.target_id is None or self._capture_depth > 0
        if in_scope:
            self.captured_html.append(f"</{tag}>")
            if self._tag_stack:
                self._tag_stack.pop()
        if self.target_id is not None and self._capture_depth > 0:
            self._capture_depth -= 1

    def handle_data(self, data):
        in_scope = self.target_id is None or self._capture_depth > 0
        if in_scope:
            self.captured_html.append(data)
            self.captured_text.append(data)
            if self._tag_stack:
                self._tag_stack[-1]["text"].append(data)


def _parse_subtree(html: str, element_id: str | None = None):
    parser = _SubtreeAndTagParser(target_id=element_id)
    parser.feed(html)
    parser.close()
    for elem in parser.elements:
        elem["text_str"] = "".join(elem["text"]).strip()
    return {
        "html": "".join(parser.captured_html),
        "text": "".join(parser.captured_text),
        "elements": parser.elements,
    }


def _extract_css_block(css: str, selector_pattern: str) -> str:
    match = re.search(
        selector_pattern + r"\s*\{([^}]*)\}",
        css,
        flags=re.DOTALL,
    )
    assert match is not None, f"CSS rule matching {selector_pattern!r} not found"
    return match.group(1)


def _extract_js_function_body(js: str, fn_name: str) -> str:
    marker = f"function {fn_name}("
    start = js.find(marker)
    assert start != -1, f"JS function {fn_name} not found"
    brace_start = js.find("{", start)
    assert brace_start != -1, f"Opening brace for {fn_name} not found"
    depth = 0
    for idx in range(brace_start, len(js)):
        ch = js[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return js[start : idx + 1]
    raise AssertionError(f"Unclosed braces in JS function {fn_name}")


# ----------------- R1: SWIN-T DISABLED OPTION IN UI -----------------

def test_r1_swin_t_disabled_in_ui_and_default_backbone(client):
    """R1: /ui/ exposes swin_t only as a disabled Phase-II option with efficientnet_b0 selected."""
    resp = client.get("/ui/")
    assert resp.status_code == 200
    html = resp.text

    assert '<option value="swin_t" disabled>' in html
    assert "Phase-II Planned" in html

    select_tree = _parse_subtree(html, "single-backbone")
    assert select_tree["elements"], "#single-backbone select element missing"
    options = [el for el in select_tree["elements"] if el["tag"] == "option"]
    assert len(options) >= 4

    swin_opts = [opt for opt in options if opt["attrs"].get("value") == "swin_t"]
    assert len(swin_opts) == 1
    assert "disabled" in swin_opts[0]["attrs"]
    assert "Phase-II Planned" in swin_opts[0]["text_str"]

    b0_opts = [opt for opt in options if opt["attrs"].get("value") == "efficientnet_b0"]
    assert len(b0_opts) == 1
    assert "selected" in b0_opts[0]["attrs"]
    assert "disabled" not in b0_opts[0]["attrs"]

    # Ensure no enabled swin_t <option> appears anywhere in the document
    all_parsed = _parse_subtree(html)
    all_swin_opts = [
        el for el in all_parsed["elements"]
        if el["tag"] == "option" and el["attrs"].get("value") == "swin_t"
    ]
    assert all_swin_opts and all("disabled" in opt["attrs"] for opt in all_swin_opts)


# ----------------- R2: STATIC ANATOMICAL REFERENCE GUIDES -----------------

def test_r2_anatomical_reference_guides_html_css_and_js(client):
    """R2: Patient & Doctor views clarify static reference guides without pulse-pin."""
    html_resp = client.get("/ui/")
    css_resp = client.get("/ui/styles.css")
    js_resp = client.get("/ui/app.js")
    assert html_resp.status_code == 200
    assert css_resp.status_code == 200
    assert js_resp.status_code == 200

    html = html_resp.text
    css = css_resp.text
    js = js_resp.text

    for root_id, pin_cls in [("s-patient-root", "sp-pin"), ("s-doctor-root", "sd-pin")]:
        subtree = _parse_subtree(html, root_id)
        assert subtree["html"], f"#{root_id} missing from /ui/"
        assert "Anatomical Reference Guide" in subtree["html"]
        assert "ref-guide-pin" in subtree["html"]
        assert "tag-guide" in subtree["html"]
        assert "Static Landmarks" in subtree["text"]

        pin_buttons = [
            el for el in subtree["elements"]
            if el["tag"] == "button" and pin_cls in el["classes"]
        ]
        assert len(pin_buttons) == 3, f"Expected 3 .{pin_cls} buttons in #{root_id}"
        assert {btn["attrs"].get("data-pin") for btn in pin_buttons} == {"1", "2", "3"}

        for btn in pin_buttons:
            assert "ref-guide-pin" in btn["classes"], f"Missing ref-guide-pin on .{pin_cls}"
            assert "pulse-pin" not in btn["classes"], f"Static .{pin_cls} must not have pulse-pin"
            assert (btn["attrs"].get("title") or "").strip(), f"Missing title on .{pin_cls}"
            assert (btn["attrs"].get("aria-label") or "").strip(), f"Missing aria-label on .{pin_cls}"

        guide_tags = [
            el for el in subtree["elements"]
            if "corner-tag" in el["classes"] and "tag-guide" in el["classes"]
        ]
        assert len(guide_tags) >= 1, f"Missing .corner-tag.tag-guide in #{root_id}"
        assert any("Static Landmarks" in t["text_str"] for t in guide_tags)

    # CSS contract
    ref_pin_css = _extract_css_block(css, r"\.lesion-pin\.ref-guide-pin")
    assert "dashed" in ref_pin_css

    tag_guide_css = _extract_css_block(css, r"\.corner-tag\.tag-guide")
    assert "max-width: calc(100% - 16px)" in tag_guide_css
    assert "pointer-events: none" in tag_guide_css

    # CSS ordering guarantees override over base classes
    base_pin_match = re.search(r"\.lesion-pin\s*\{", css)
    ref_pin_match = re.search(r"\.lesion-pin\.ref-guide-pin\s*\{", css)
    assert base_pin_match and ref_pin_match
    assert base_pin_match.start() < ref_pin_match.start()

    base_tag_match = re.search(r"\.corner-tag\s*\{", css)
    guide_tag_match = re.search(r"\.corner-tag\.tag-guide\s*\{", css)
    assert base_tag_match and guide_tag_match
    assert base_tag_match.start() < guide_tag_match.start()

    # JS pin dictionaries contract
    for map_name in ("PLAIN_PINS", "DOCTOR_PINS"):
        m = re.search(rf"const\s+{map_name}\s*=\s*\{{(.*?)\n\s*\}};", js, flags=re.DOTALL)
        assert m is not None, f"{map_name} missing in app.js"
        block = m.group(1)
        for pin_id in ('"1"', '"2"', '"3"'):
            assert pin_id in block
        assert block.count("Anatomical Reference Guide") >= 3


# ----------------- R3: BENCHMARKS GRID ALIGNMENT -----------------

def test_r3_benchmarks_grid_alignment_and_ids(client):
    """R3: #benchmarks-grid matches verified 20-epoch APTOS & IDRiD n=103 metrics and preserves IDs."""
    resp = client.get("/ui/")
    assert resp.status_code == 200
    grid = _parse_subtree(resp.text, "benchmarks-grid")
    assert grid["html"], "#benchmarks-grid missing from /ui/"

    required_tokens = [
        "0.8918 QWK",
        "0.9827",
        "4.04%",
        "0.8886",
        "0.9829",
        "3.48%",
        "0.8911",
        "0.9817",
        "3.68%",
        "0.7212",
        "0.9034",
        "50.49%",
        "0.7190",
        "0.9167",
        "8.50%",
    ]
    for token in required_tokens:
        assert token in grid["text"], f"Expected {token!r} inside #benchmarks-grid"

    elements_by_id = {
        el["attrs"]["id"]: el
        for el in grid["elements"]
        if "id" in el["attrs"]
    }
    for required_id in ("bm-idrid-auc", "bm-temp", "bm-thresh"):
        assert required_id in elements_by_id, f"#{required_id} missing inside #benchmarks-grid"

    assert "0.9034" in elements_by_id["bm-idrid-auc"]["text_str"]


# ----------------- R4: RUNTIME BACKEND, INFERENCE_MS & ERROR HINTS -----------------

def test_r4_runtime_backend_inference_ms_and_error_hints(client):
    """R4: app.js hoists q, validates numbers strictly, renders runtime_backend/inference_ms, and removes 8501."""
    html_resp = client.get("/ui/")
    js_resp = client.get("/ui/app.js")
    css_resp = client.get("/ui/styles.css")
    assert html_resp.status_code == 200
    assert js_resp.status_code == 200
    assert css_resp.status_code == 200

    html = html_resp.text
    js = js_resp.text
    css = css_resp.text

    render_fn = _extract_js_function_body(js, "renderSingleResult")
    q_hoist_idx = render_fn.find("const q = data.quality || {}")
    banner_sub_idx = render_fn.find('$("#sd-banner-sub")')
    if banner_sub_idx == -1:
        banner_sub_idx = render_fn.find('$("sd-banner-sub")')
    assert q_hoist_idx != -1, "renderSingleResult must hoist `const q = data.quality || {}`"
    assert banner_sub_idx != -1, "renderSingleResult must update #sd-banner-sub"
    assert q_hoist_idx < banner_sub_idx, "`const q = data.quality || {}` must precede `#sd-banner-sub`"
    assert "data.quality.blur_score" not in render_fn
    assert "data.quality.brightness" not in render_fn

    # Strict numeric guard against null, "", and boolean coercion
    assert re.search(r'!==\s*["\']["\']', render_fn)
    assert re.search(r'typeof\s+\w+\s*!==\s*["\']boolean["\']', render_fn)
    assert "Number.isFinite" in render_fn
    assert "referable_probability_pct" in render_fn
    assert "runtime_backend" in render_fn
    assert "inference_ms" in render_fn
    assert "sd-quality-chip" in render_fn

    # Error hints in runSingleScreening and runSinglePreset
    for fn_name in ("runSingleScreening", "runSinglePreset"):
        fn_body = _extract_js_function_body(js, fn_name)
        assert "uvicorn api:app --host 127.0.0.1 --port 8000" in fn_body
        assert "/ui/" in fn_body

    # Zero stale http.server or Streamlit 8501 references across all frontend assets
    for name, content in [("index.html", html), ("app.js", js), ("styles.css", css)]:
        assert "http.server" not in content, f"Stale http.server reference in {name}"
        assert "8501" not in content, f"Stale port 8501 reference in {name}"


def test_r4_render_single_result_js_runtime_boundaries(client):
    """R4 (JS runtime): Execute served app.js renderSingleResult in Node vm across null/empty/bool cases."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js not installed; skipping live JS vm boundary execution")

    js_resp = client.get("/ui/app.js")
    assert js_resp.status_code == 200
    js_src = js_resp.text

    # Expose renderSingleResult from a copy of served app.js without altering the file on disk
    patched_js = re.sub(
        r"\}\)\(\);\s*$",
        "  globalThis.__renderSingleResult = renderSingleResult;\n})();\n",
        js_src,
    )
    assert "__renderSingleResult" in patched_js

    harness = r"""
const vm = require("vm");
const fs = require("fs");

const appCode = fs.readFileSync(0, "utf8");
const domMap = new Map();
function makeEl(id) {
  if (!domMap.has(id)) {
    const classes = new Set();
    domMap.set(id, {
      id,
      textContent: "",
      innerHTML: "",
      className: "",
      value: id === "pt-location" ? "Hyderabad" : "",
      checked: false,
      src: "",
      href: "",
      style: {},
      classList: {
        add: (...c) => c.forEach((x) => classes.add(x)),
        remove: (...c) => c.forEach((x) => classes.delete(x)),
        toggle: (c, force) => {
          if (force === undefined) {
            if (classes.has(c)) classes.delete(c); else classes.add(c);
          } else if (force) classes.add(c); else classes.delete(c);
        },
        contains: (c) => classes.has(c),
      },
      setAttribute: () => {},
      addEventListener: () => {},
    });
  }
  return domMap.get(id);
}

const sandbox = {
  console,
  Math,
  Number,
  String,
  Boolean,
  Array,
  Object,
  JSON,
  URL: { createObjectURL: () => "blob:mock", revokeObjectURL: () => {} },
  encodeURIComponent,
  setTimeout: () => 0,
  fetch: async () => ({ ok: false }),
  window: { location: { pathname: "/ui/", origin: "http://127.0.0.1:8000" } },
  document: {
    getElementById: makeEl,
    querySelectorAll: () => [],
    addEventListener: () => {},
    createElementNS: () => makeEl("__svg_" + Math.random()),
    createElement: () => makeEl("__el_" + Math.random()),
    body: { appendChild: () => {} },
  },
};
vm.createContext(sandbox);
vm.runInContext(appCode, sandbox);

const render = sandbox.__renderSingleResult;
if (typeof render !== "function") throw new Error("renderSingleResult not exposed");

// Case 1: Full numeric metadata
render({
  predicted_stage: 2,
  stage_name: "Stage 2: Moderate DR",
  referable_dr: true,
  calibrated_confidence_pct: 84.5,
  referable_probability_pct: 91.2,
  runtime_backend: "onnxruntime-cpu",
  inference_ms: 42.6,
  quality: { blur_score: 120.4, brightness: 135.2 },
  csme: { risk_level: "Low", score: 12 },
  care_plan: { triage_urgency: "Referable DR" },
  stage_probabilities: [],
});
const c1Chip = domMap.get("sd-quality-chip").textContent;
const c1Sub = domMap.get("sd-banner-sub").textContent;

// Case 2: Absent quality + null inference_ms / null referable_probability_pct
render({
  predicted_stage: 0,
  stage_name: "Stage 0: No Diabetic Retinopathy",
  referable_dr: false,
  calibrated_confidence_pct: 95.0,
  referable_probability_pct: null,
  runtime_backend: "",
  inference_ms: null,
  quality: undefined,
  csme: {},
  care_plan: {},
  stage_probabilities: [],
});
const c2Chip = domMap.get("sd-quality-chip").textContent;
const c2Sub = domMap.get("sd-banner-sub").textContent;

// Case 3: Empty string referable_probability_pct + boolean inference_ms
render({
  predicted_stage: 1,
  stage_name: "Stage 1: Mild DR",
  referable_dr: false,
  calibrated_confidence_pct: 70.0,
  referable_probability_pct: "",
  runtime_backend: "pytorch-cpu",
  inference_ms: false,
  quality: {},
  csme: {},
  care_plan: {},
  stage_probabilities: [],
});
const c3Chip = domMap.get("sd-quality-chip").textContent;
const c3Sub = domMap.get("sd-banner-sub").textContent;

console.log(JSON.stringify({ c1Chip, c1Sub, c2Chip, c2Sub, c3Chip, c3Sub }));
"""
    proc = subprocess.run(
        [node_bin, "-e", harness],
        input=patched_js,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Node harness failed: {proc.stderr}"
    out = json.loads(proc.stdout.strip())

    assert out["c1Chip"] == "Blur 120.4 • Illum 135.2 • onnxruntime-cpu • 43 ms"
    assert "Referable Prob: 91.2%" in out["c1Sub"]

    assert out["c2Chip"] == "Blur — • Illum —"
    assert "Referable Prob" not in out["c2Sub"]
    assert "undefined" not in out["c2Sub"]

    assert out["c3Chip"] == "Blur — • Illum — • pytorch-cpu"
    assert "0 ms" not in out["c3Chip"]
    assert "Referable Prob" not in out["c3Sub"]


# ----------------- R5: BACKEND BENCHMARK SYNC & SWIN-T COMPAT -----------------

def test_r5_api_benchmarks_synced_to_flagship_and_swin_t_fallback(client):
    """R5: /api/v1/benchmarks aligns APTOS & IDRiD metrics to ConvNeXt-Tiny and swin_t fallback works."""
    resp = client.get("/api/v1/benchmarks")
    assert resp.status_code == 200
    data = resp.json()

    aptos = data["aptos_validation_split"]
    assert aptos["qwk"] == "0.8918"
    assert aptos["accuracy"] == "80.18%"
    assert aptos["ece"] == "4.04%"

    idrid = data["idrid_external_test"]
    assert idrid["accuracy"] == "50.49%"
    assert idrid["qwk"] == "0.7212"
    assert idrid["auc_referable"] == "0.9034"

    model, grad_cam, temp, temp_from_file, device = load_inference_system(backbone="swin_t")
    assert model is not None
    assert grad_cam is not None
    assert temp > 0
    assert temp_from_file is True
    assert device is not None


# ----------------- R6: WHITE-LABEL & ZERO-PHI PRIVACY INVARIANTS -----------------

def test_r6_white_label_and_zero_phi_in_frontend(client):
    """R6: Served frontend assets contain zero institutional/Streamlit branding or client-side PHI storage."""
    for path in ("/ui/", "/ui/app.js", "/ui/styles.css"):
        resp = client.get(path)
        assert resp.status_code == 200
        body = resp.text
        lowered = body.lower()

        assert "cmr college" not in lowered, f"Forbidden institutional branding in {path}"
        assert "streamlit" not in lowered, f"Forbidden Streamlit branding in {path}"
        for forbidden_token in ("localStorage", "sessionStorage", "indexedDB", "screening_records.csv"):
            assert forbidden_token not in body, f"Forbidden persistence token {forbidden_token!r} in {path}"


# ----------------- R7: DOCTOR WIPE OFFSET (65%) & ENSEMBLE_3 OPTION -----------------

def test_r7_doctor_wipe_initial_65_percent_away_from_pin2(client):
    """Doctor Review wipe handle initializes at 65% so it does not overlap Pin 2 at left: 50%."""
    resp = client.get("/ui/")
    assert resp.status_code == 200
    doc_tree = _parse_subtree(resp.text, "s-doctor-root")
    assert doc_tree["html"], "#s-doctor-root missing from /ui/"

    by_id = {
        el["attrs"]["id"]: el
        for el in doc_tree["elements"]
        if "id" in el["attrs"]
    }
    assert by_id["sd-wipe-slider"]["attrs"].get("value") == "65"
    assert by_id["sd-wipe-pct"]["text_str"] == "65%"
    assert "clip-path: inset(0 35% 0 0)" in (by_id["sd-wipe-top"]["attrs"].get("style") or "")
    assert "left: 65%" in (by_id["sd-wipe-divider"]["attrs"].get("style") or "")


def test_r7_ensemble_3_option_enabled_and_loading_hint(client):
    """#single-backbone exposes enabled ensemble_3 while keeping efficientnet_b0 selected and swin_t disabled."""
    html_resp = client.get("/ui/")
    js_resp = client.get("/ui/app.js")
    assert html_resp.status_code == 200
    assert js_resp.status_code == 200

    select_tree = _parse_subtree(html_resp.text, "single-backbone")
    options = {
        el["attrs"].get("value"): el
        for el in select_tree["elements"]
        if el["tag"] == "option"
    }
    assert "ensemble_3" in options
    assert "disabled" not in options["ensemble_3"]["attrs"]
    assert "3-Model Calibrated Ensemble" in options["ensemble_3"]["text_str"]
    assert "selected" in options["efficientnet_b0"]["attrs"]
    assert "disabled" in options["swin_t"]["attrs"]

    loading_tree = _parse_subtree(html_resp.text, "single-loading-text")
    assert loading_tree["elements"], "#single-loading-text missing from /ui/"

    fn_body = _extract_js_function_body(js_resp.text, "runSingleScreening")
    assert '=== "ensemble_3"' in fn_body
    assert "single-loading-text" in fn_body
