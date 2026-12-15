"""
Full evaluation of the Retina Insight DR model on a HELD-OUT test set.

Usage (PowerShell, from the project folder):
    python evaluate_model.py --data test_images
    python evaluate_model.py --data path\\to\\images --csv path\\to\\test.csv
    python evaluate_model.py --data idrid_test --csv idrid_test.csv --id-col "Image name" --label-col "Retinopathy grade" --out eval_idrid

Labels are found automatically, in this order:
  1. --csv with columns id_code,diagnosis  (APTOS style; image = <data>/<id_code>.png/.jpg)
  2. the parent folder name when it is 0-4          (test_images/2/xyz.png)
  3. the file name when it starts with stage_<N>    (stage_2_case_1.png)

IMPORTANT: use only images that were NOT used for training, validation, or fitting the
temperature. Otherwise the numbers are optimistic and not valid for a paper.

Outputs (in --out, default eval_results/):
  metrics.txt, predictions.csv, confusion_matrix.png, reliability_diagram.png
"""
import argparse
import csv
import os
import re

import numpy as np

NUM_CLASSES = 5
STAGE_NAMES = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 Proliferative"]

# ======================= METRICS (numpy only) =======================
def confusion_matrix(y_true, y_pred, n=NUM_CLASSES):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def quadratic_weighted_kappa(y_true, y_pred, n=NUM_CLASSES):
    O = confusion_matrix(y_true, y_pred, n).astype(float)
    hist_t = O.sum(axis=1)
    hist_p = O.sum(axis=0)
    E = np.outer(hist_t, hist_p) / max(O.sum(), 1.0)
    W = np.array([[(i - j) ** 2 for j in range(n)] for i in range(n)], dtype=float) / ((n - 1) ** 2)
    denom = (W * E).sum()
    return float(1.0 - (W * O).sum() / denom) if denom > 0 else float("nan")

def per_class_metrics(cm):
    rows = []
    total = cm.sum()
    for c in range(cm.shape[0]):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = total - tp - fn - fp
        sens = tp / (tp + fn) if (tp + fn) else float("nan")
        spec = tn / (tn + fp) if (tn + fp) else float("nan")
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        f1 = 2 * prec * sens / (prec + sens) if (prec + sens) and not np.isnan(prec) and not np.isnan(sens) else float("nan")
        rows.append((c, int(cm[c, :].sum()), sens, spec, prec, f1))
    return rows

def binary_auc(scores, labels):
    """AUC via pairwise comparison (chunked). labels are 0/1."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    total = 0.0
    for start in range(0, len(pos), 500):
        chunk = pos[start:start + 500][:, None]
        total += (chunk > neg[None, :]).sum() + 0.5 * (chunk == neg[None, :]).sum()
    return float(total / (len(pos) * len(neg)))

def expected_calibration_error(probs, y_true, n_bins=15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        acc_b, conf_b = correct[m].mean(), conf[m].mean()
        ece += (m.sum() / len(y_true)) * abs(acc_b - conf_b)
        bins.append((conf_b, acc_b, int(m.sum())))
    return float(ece), bins

def negative_log_likelihood(probs, y_true):
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.log(p).mean())

def softmax_np(logits, temp=1.0):
    z = logits / temp
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

# ======================= DATA DISCOVERY =======================
IMG_EXT = (".png", ".jpg", ".jpeg")

def find_image(data_dir, code):
    # id may already include the extension (e.g. IDRiD_001.jpg)
    direct = os.path.join(data_dir, code)
    if code.lower().endswith(IMG_EXT) and os.path.exists(direct):
        return direct
    for ext in IMG_EXT:
        p = os.path.join(data_dir, code + ext)
        if os.path.exists(p):
            return p
    return None

def collect_samples(data_dir, csv_path=None, id_col="id_code", label_col="diagnosis"):
    samples = []
    if csv_path:
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
                if id_col not in row or label_col not in row:
                    raise SystemExit(f"CSV columns are {list(row.keys())}; use --id-col and --label-col to name the right ones.")
                if not row[id_col] or not row[label_col]:
                    continue
                path = find_image(data_dir, row[id_col])
                if path is None:
                    print(f"[skip] image not found for {row[id_col]}")
                    continue
                samples.append((path, int(row[label_col])))
        return samples

    for root, _, files in os.walk(data_dir):
        for f in sorted(files):
            if not f.lower().endswith(IMG_EXT):
                continue
            label = None
            parent = os.path.basename(root)
            if parent in {"0", "1", "2", "3", "4"}:
                label = int(parent)
            else:
                m = re.match(r"stage_(\d)", f.lower())
                if m:
                    label = int(m.group(1))
            if label is None or label > 4:
                print(f"[skip] cannot determine label for {os.path.join(root, f)}")
                continue
            samples.append((os.path.join(root, f), label))
    return samples

# ======================= MODEL / INFERENCE =======================
def load_model(model_path, device, backbone="auto"):
    """Loads single-tensor state_dict or rich training checkpoint dict (multi-backbone / CORAL)."""
    import torch
    from engine import build_retina_model

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    meta = {
        "backbone": "efficientnet_b0",
        "target_size": 256,
        "use_ordinal": False,
        "framing_invariant": False,
        "fitted_temperature": None,
        "referable_threshold": None,
    }
    if isinstance(ckpt, dict) and ("state_dict" in ckpt or "model" in ckpt):
        meta["backbone"] = ckpt.get("backbone", "efficientnet_b0") if backbone == "auto" else backbone
        meta["target_size"] = int(ckpt.get("target_size", 256))
        meta["use_ordinal"] = bool(ckpt.get("use_ordinal", False))
        meta["framing_invariant"] = bool(ckpt.get("framing_invariant", False))
        meta["fitted_temperature"] = ckpt.get("fitted_temperature")
        meta["referable_threshold"] = ckpt.get("referable_threshold")
        state = ckpt.get("state_dict") or ckpt.get("model")
    else:
        meta["backbone"] = "efficientnet_b0" if backbone == "auto" else backbone
        state = ckpt

    num_out = 4 if meta["use_ordinal"] else NUM_CLASSES
    model, _ = build_retina_model(backbone=meta["backbone"], num_classes=num_out)
    model.load_state_dict(state)
    model = model.to(device).eval()
    model._eval_meta = meta
    return model


def crop_black_borders(bgr, thresh=15, min_frac=0.02):
    """Crop the dark margins around the fundus disc, then pad to a square (keeps aspect ratio)."""
    from engine import crop_fundus_fov
    return crop_fundus_fov(bgr, thresh=thresh, min_frac=min_frac, mask_exterior=True)


def preprocess_image(path, crop=False, target_size=256, framing_invariant=False):
    """Preprocesses fundus image; crop=False, target_size=256, framing_invariant=False matches legacy baseline."""
    import cv2
    from PIL import Image
    from engine import fast_ben_graham
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    use_fi = bool(crop or framing_invariant)
    enhanced = fast_ben_graham(bgr, target_size=target_size, framing_invariant=use_fi)
    return Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))


def get_logits(model, samples, device, batch_size=32, crop=False, use_tta=False, target_size=256, framing_invariant=False, ort_session=None):
    import torch
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    all_logits, kept = [], []

    def _infer(batch_tensor):
        if ort_session is not None:
            in_name = ort_session.get_inputs()[0].name
            return ort_session.run(None, {in_name: batch_tensor.numpy().astype(np.float32)})[0]
        with torch.inference_mode():
            return model(batch_tensor.to(device)).cpu().numpy()

    if use_tta:
        from PIL import Image
        for i, (path, _) in enumerate(samples):
            img = preprocess_image(path, crop, target_size=target_size, framing_invariant=framing_invariant)
            if img is None:
                print(f"[skip] unreadable image {path}")
                continue
            img_np = np.array(img)
            tta_tensors = [
                tf(img),
                tf(Image.fromarray(np.fliplr(img_np).copy())),
                tf(Image.fromarray(np.flipud(img_np).copy())),
                tf(Image.fromarray(np.rot90(img_np, 2).copy()))
            ]
            out = _infer(torch.stack(tta_tensors)).mean(axis=0, keepdims=True)
            all_logits.append(out)
            kept.append(i)
            if (i + 1) % 50 == 0:
                print(f"  processed {i + 1}/{len(samples)}")
        return (np.concatenate(all_logits, axis=0) if all_logits else np.empty((0, NUM_CLASSES))), kept

    batch, batch_idx = [], []

    def flush():
        if not batch:
            return
        out = _infer(torch.stack(batch))
        all_logits.append(out)
        kept.extend(batch_idx)
        batch.clear()
        batch_idx.clear()

    for i, (path, _) in enumerate(samples):
        img = preprocess_image(path, crop, target_size=target_size, framing_invariant=framing_invariant)
        if img is None:
            print(f"[skip] unreadable image {path}")
            continue
        batch.append(tf(img))
        batch_idx.append(i)
        if len(batch) == batch_size:
            flush()
        if (i + 1) % 200 == 0:
            print(f"  processed {i + 1}/{len(samples)}")
    flush()
    return (np.concatenate(all_logits, axis=0) if all_logits else np.empty((0, NUM_CLASSES))), kept

# ======================= PLOTS =======================
def save_plots(cm, bins_raw, bins_cal, ece_raw, ece_cal, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plots (pip install matplotlib)")
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xlabel("Predicted stage"); ax.set_ylabel("True stage"); ax.set_title("Confusion matrix")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, bins, ece, title in [(axes[0], bins_raw, ece_raw, "Before temperature scaling (T=1)"),
                                 (axes[1], bins_cal, ece_cal, "After temperature scaling")]:
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        if bins:
            ax.plot([b[0] for b in bins], [b[1] for b in bins], "o-", label="Model")
        ax.set_xlabel("Confidence"); ax.set_title(f"{title}\nECE = {ece*100:.2f}%"); ax.legend()
    axes[0].set_ylabel("Accuracy")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "reliability_diagram.png"), dpi=200); plt.close(fig)

def resolve_eval_temperature(meta, temp_path=None, default_temp=1.3782):
    """Resolves calibration temperature: explicit --temp > checkpoint fitted_temperature > temperature.txt > default."""
    if temp_path is not None:
        if not os.path.exists(temp_path):
            raise SystemExit(f"Temperature file not found: {temp_path}")
        with open(temp_path, encoding="utf-8") as f:
            val = float(f.read().strip())
        if val <= 0:
            raise SystemExit(f"Invalid non-positive temperature in {temp_path}: {val}")
        return val
    ckpt_temp = (meta or {}).get("fitted_temperature")
    if ckpt_temp is not None:
        val = float(ckpt_temp)
        if val > 0:
            return val
    if os.path.exists("temperature.txt"):
        with open("temperature.txt", encoding="utf-8") as f:
            val = float(f.read().strip())
        if val > 0:
            return val
    return float(default_temp)


# ======================= MAIN =======================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with held-out test images")
    ap.add_argument("--csv", default=None, help="optional labels CSV (default columns: id_code,diagnosis)")
    ap.add_argument("--id-col", default="id_code", help="CSV column with the image name (no extension)")
    ap.add_argument("--label-col", default="diagnosis", help="CSV column with the DR grade 0-4")
    ap.add_argument("--model", default="best_retina_model.pth")
    ap.add_argument("--temp", default=None, help="optional temperature file (overrides checkpoint fitted_temperature)")
    ap.add_argument("--out", default="eval_results")
    ap.add_argument("--backbone", default="auto", help="Backbone (auto, efficientnet_b0, convnext_tiny, efficientnet_b4, swin_t)")
    ap.add_argument("--size", type=int, default=None, help="Input resolution override (256, 380, 512)")
    ap.add_argument("--crop", action="store_true",
                    help="crop black borders and pad to square before resizing (differs from app.py preprocessing)")
    ap.add_argument("--framing-invariant", action="store_true",
                    help="enable framing-invariant FOV cropping + neutral border masking")
    ap.add_argument("--coral", action="store_true", help="treat model logits as CORAL ordinal outputs")
    ap.add_argument("--referable-threshold", type=float, default=None,
                    help="optional P(stage>=2) operating threshold for Referable DR sensitivity")
    ap.add_argument("--onnx", default=None, help="optional ONNX model path for CPU ORT evaluation")
    ap.add_argument("--tta", action="store_true",
                    help="enable 4-fold Test-Time Augmentation (flips and rotation) for maximum accuracy")
    args = ap.parse_args()

    import torch
    from engine import ordinal_logits_to_probs_np, load_onnx_session
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    samples = collect_samples(args.data, args.csv, args.id_col, args.label_col)
    if not samples:
        raise SystemExit("No labelled images found. Check --data / --csv.")

    model = load_model(args.model, device, backbone=args.backbone)
    meta = getattr(model, "_eval_meta", {})
    use_ordinal = bool(args.coral or meta.get("use_ordinal", False))
    target_size = int(args.size if args.size is not None else meta.get("target_size", 256))
    use_fi = bool(args.framing_invariant or meta.get("framing_invariant", False))
    use_crop = bool(args.crop or use_fi)
    ref_thr = args.referable_threshold if args.referable_threshold is not None else meta.get("referable_threshold")
    ort_session = load_onnx_session(args.onnx) if args.onnx else None

    temperature = resolve_eval_temperature(meta, args.temp)

    print(
        f"Found {len(samples)} labelled images. Running {meta.get('backbone', 'efficientnet_b0')}@{target_size} on "
        f"{'ONNX-CPU' if ort_session else device} (TTA: {'ON' if args.tta else 'off'}, FramingCrop: {'ON' if use_crop else 'off'})..."
    )

    logits, kept = get_logits(
        model, samples, device, crop=use_crop, use_tta=args.tta,
        target_size=target_size, framing_invariant=use_fi, ort_session=ort_session
    )
    y_true = np.array([samples[i][1] for i in kept])
    paths = [samples[i][0] for i in kept]

    if use_ordinal:
        probs_raw = ordinal_logits_to_probs_np(logits, 1.0)
        probs = ordinal_logits_to_probs_np(logits, temperature)
    else:
        probs_raw = softmax_np(logits, 1.0)
        probs = softmax_np(logits, temperature)
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    cm = confusion_matrix(y_true, y_pred)
    acc = float((y_pred == y_true).mean())
    adjacent = float((np.abs(y_pred - y_true) <= 1).mean())
    mae = float(np.abs(y_pred - y_true).mean())
    qwk = quadratic_weighted_kappa(y_true, y_pred)
    over = int((y_pred > y_true).sum())
    under = int((y_pred < y_true).sum())

    ece_raw, bins_raw = expected_calibration_error(probs_raw, y_true)
    ece_cal, bins_cal = expected_calibration_error(probs, y_true)
    nll_raw = negative_log_likelihood(probs_raw, y_true)
    nll_cal = negative_log_likelihood(probs, y_true)

    # Referable DR = stage >= 2 (standard screening threshold or calibrated operating threshold)
    ref_true = (y_true >= 2).astype(int)
    p_ref = probs[:, 2:].sum(axis=1)
    if ref_thr is not None:
        ref_pred = ((y_pred >= 2) | (p_ref >= float(ref_thr))).astype(int)
    else:
        ref_pred = (y_pred >= 2).astype(int)
    tp = int(((ref_pred == 1) & (ref_true == 1)).sum()); fn = int(((ref_pred == 0) & (ref_true == 1)).sum())
    tn = int(((ref_pred == 0) & (ref_true == 0)).sum()); fp = int(((ref_pred == 1) & (ref_true == 0)).sum())
    ref_sens = tp / (tp + fn) if (tp + fn) else float("nan")
    ref_spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ref_auc = binary_auc(p_ref, ref_true)

    lines = []
    P = lines.append
    P(f"Images evaluated: {len(y_true)}   (temperature T = {temperature:.4f})   TTA: {'ON' if args.tta else 'off'}   Border crop: {'ON' if use_crop else 'off (same as app.py)'}")
    P(f"Accuracy: {acc*100:.2f}%   Within +/-1 stage: {adjacent*100:.2f}%   Mean abs. stage error: {mae:.3f}")
    P(f"Quadratic weighted kappa (QWK): {qwk:.4f}")
    P(f"Over-graded (pred > true): {over}   Under-graded (pred < true): {under}")
    P("")
    P("Confusion matrix (rows = true, columns = predicted):")
    P(str(cm))
    P("")
    P(f"{'Stage':<18}{'N':>5}{'Sens':>9}{'Spec':>9}{'Prec':>9}{'F1':>9}")
    for c, n, sens, spec, prec, f1 in per_class_metrics(cm):
        P(f"{STAGE_NAMES[c]:<18}{n:>5}{sens*100:>8.1f}%{spec*100:>8.1f}%{prec*100:>8.1f}%{f1*100:>8.1f}%")
    P("")
    P("Referable DR (stage >= 2 vs < 2):")
    P(f"  Sensitivity: {ref_sens*100:.1f}%   Specificity: {ref_spec*100:.1f}%   AUC: {ref_auc:.4f}   (TP={tp} FN={fn} TN={tn} FP={fp})")
    P("")
    P("Calibration:")
    P(f"  ECE before scaling: {ece_raw*100:.2f}%   after: {ece_cal*100:.2f}%")
    P(f"  NLL before scaling: {nll_raw:.4f}   after: {nll_cal:.4f}")
    P("")
    P("Accuracy by confidence level (for the low-confidence warning):")
    for lo, hi in [(0.0, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            P(f"  confidence {lo*100:.0f}-{min(hi,1)*100:.0f}%: n={int(m.sum())}, accuracy={(y_pred[m]==y_true[m]).mean()*100:.1f}%")
    P("")
    P("NOTE: valid only if these images were never used for training, validation, or temperature fitting.")

    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.out, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    with open(os.path.join(args.out, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "true", "pred", "confidence_pct", "correct"] + [f"p_stage{i}" for i in range(5)])
        for p, t, pr, c, pv in zip(paths, y_true, y_pred, conf, probs):
            w.writerow([p, int(t), int(pr), f"{c*100:.1f}", int(t == pr)] + [f"{x:.4f}" for x in pv])

    save_plots(cm, bins_raw, bins_cal, ece_raw, ece_cal, args.out)
    print(f"\nSaved results to: {os.path.abspath(args.out)}")

if __name__ == "__main__":
    main()