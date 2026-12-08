"""
train_advanced_retina_models.py: Advanced Deep Learning Training Pipeline for Diabetic Retinopathy.
Supports:
  - Modern Architectures: ConvNeXt-Tiny, EfficientNet-B4, EfficientNet-B0, Swin Transformer (Swin-T)
  - High-Resolution Ingestion: 512x512 (and 384x384 / 256x256)
  - Multi-Cohort Ingestion: APTOS 2019, EyePACS, Messidor-2, IDRiD
  - Loss Functions: Class-Weighted Cross-Entropy, Ordinal CORAL Loss, Label Smoothing
  - Post-Hoc Uncertainty Calibration: L-BFGS Temperature Scaling
  - Comprehensive Clinical Metrics: QWK, Within-1-Stage, Referable DR (Stage >= 2) AUC / Sensitivity / Specificity
"""
import os
import sys
import argparse
import math
import json
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# ----------------- REPRODUCIBILITY -----------------
def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ----------------- FRAMING-INVARIANT FOV CROP & BEN GRAHAM FILTER -----------------
def crop_fundus_fov(img_bgr, thresh=15, min_frac=0.02, mask_exterior=True):
    """
    Trims asymmetric dark borders/letterboxes around the retinal disc and pads
    symmetrically to a 1:1 square so portable & clinical cameras share uniform framing.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    h0, w0 = img_bgr.shape[:2]
    # Downscale oversized multi-megapixel scans first for fast FOV detection
    if max(h0, w0) > 1024:
        scale = 1024.0 / float(max(h0, w0))
        img_bgr = cv2.resize(img_bgr, (max(1, int(w0 * scale)), max(1, int(h0 * scale))), interpolation=cv2.INTER_AREA)
    max_ch = img_bgr.max(axis=2)
    mask = max_ch > thresh
    rows = np.where(mask.mean(axis=1) > min_frac)[0]
    cols = np.where(mask.mean(axis=0) > min_frac)[0]
    if len(rows) == 0 or len(cols) == 0:
        return img_bgr
    cropped = img_bgr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = cropped.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    squared = cv2.copyMakeBorder(
        cropped, top, side - h - top, left, side - w - left,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    if mask_exterior:
        ext_mask = squared.max(axis=2) <= thresh
        squared = squared.copy()
        squared[ext_mask] = 0
    return squared


def fast_ben_graham(img_bgr, target_size=512, framing_invariant=True, simulate_shift=False):
    """Standardized Ben Graham local contrast enhancement with optional framing-invariant FOV crop."""
    if framing_invariant:
        img_bgr = crop_fundus_fov(img_bgr, mask_exterior=True)
    interp = cv2.INTER_AREA if max(img_bgr.shape[:2]) > target_size else cv2.INTER_LINEAR
    img_resized = cv2.resize(img_bgr, (target_size, target_size), interpolation=interp)
    if simulate_shift:
        img_resized = simulate_portable_camera_shift(img_resized)
    sigma = max(5, int(10 * (target_size / 256.0)))
    blurred = cv2.GaussianBlur(img_resized, (0, 0), sigma)
    enhanced = cv2.addWeighted(img_resized, 4, blurred, -4, 128)
    if framing_invariant:
        ext_mask = img_resized.max(axis=2) <= 12
        enhanced[ext_mask] = (128, 128, 128)
    return enhanced


def simulate_portable_camera_shift(img_bgr):
    """Lightweight on-the-fly camera domain-shift perturbation on target-sized image."""
    out = img_bgr.astype(np.float32)
    # Gamma / sensor response shift
    if np.random.rand() < 0.6:
        gamma = float(np.random.uniform(0.80, 1.25))
        norm = np.clip(out / 255.0, 0.0, 1.0)
        out = (np.power(norm, gamma) * 255.0)
    # Channel white-balance drift (portable LED vs xenon flash)
    if np.random.rand() < 0.6:
        gains = np.random.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
        out = np.clip(out * gains, 0.0, 255.0)
    out_u8 = out.astype(np.uint8)
    # Mild optical defocus
    if np.random.rand() < 0.25:
        out_u8 = cv2.GaussianBlur(out_u8, (3, 3), float(np.random.uniform(0.4, 1.1)))
    return out_u8


def prepare_image_cache(df, img_dir, cache_dir, cache_size=768, framing_invariant=True):
    """
    One-time pre-crop & downscale cache into /tmp so 20-epoch training never repeatedly decodes
    multi-megapixel PNGs. Reused across ConvNeXt-512, EfficientNet-B4-380, and EfficientNet-B0-256.
    """
    from concurrent.futures import ThreadPoolExecutor

    os.makedirs(cache_dir, exist_ok=True)
    done_flag = os.path.join(cache_dir, "_cache_complete.ok")
    if os.path.exists(done_flag):
        print(f"[+] Reusing existing pre-cropped image cache: {cache_dir}", flush=True)
        return cache_dir

    ids = [str(x).strip() for x in df["id_code"].tolist()]
    t0 = time.time()
    print(f"[*] Building one-time {cache_size}px FOV cache for {len(ids)} images in {cache_dir}...", flush=True)

    def _process_one(img_id):
        out_path = os.path.join(cache_dir, f"{os.path.splitext(img_id)[0]}.jpg")
        if os.path.exists(out_path):
            return
        src_path = None
        for ext in ['', '.png', '.jpg', '.jpeg']:
            p = os.path.join(img_dir, f"{img_id}{ext}")
            if os.path.exists(p):
                src_path = p
                break
        if src_path is None:
            return
        bgr = cv2.imread(src_path)
        if bgr is None:
            return
        if framing_invariant:
            bgr = crop_fundus_fov(bgr, mask_exterior=True)
        interp = cv2.INTER_AREA if max(bgr.shape[:2]) > cache_size else cv2.INTER_LINEAR
        resized = cv2.resize(bgr, (cache_size, cache_size), interpolation=interp)
        cv2.imwrite(out_path, resized, [cv2.IMWRITE_JPEG_QUALITY, 96])

    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, _ in enumerate(ex.map(_process_one, ids), 1):
            if i % 500 == 0 or i == len(ids):
                print(f"    cached {i}/{len(ids)} ({time.time() - t0:.1f}s)", flush=True)

    with open(done_flag, "w", encoding="utf-8") as f:
        f.write(str(len(ids)))
    return cache_dir


def _worker_init_fn(_worker_id):
    """Prevent OpenCV OpenMP thread oversubscription inside PyTorch DataLoader workers."""
    cv2.setNumThreads(0)


# ----------------- DATASET & MULTI-COHORT INGESTION -----------------
class AdvancedRetinaDataset(Dataset):
    """High-resolution dataset supporting multi-cohort image formats and framing-invariant cropping."""
    def __init__(self, df, img_dir, target_size=512, transform=None, framing_invariant=True, simulate_camera_shift=False, cache_dir=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.target_size = target_size
        self.transform = transform
        self.framing_invariant = framing_invariant
        self.simulate_camera_shift = simulate_camera_shift
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = str(row['id_code']).strip()

        img_bgr = None
        if self.cache_dir:
            cached_p = os.path.join(self.cache_dir, f"{os.path.splitext(img_id)[0]}.jpg")
            if os.path.exists(cached_p):
                img_bgr = cv2.imread(cached_p)

        if img_bgr is None:
            img_path = None
            for ext in ['', '.png', '.jpg', '.jpeg']:
                p = os.path.join(self.img_dir, f"{img_id}{ext}")
                if os.path.exists(p):
                    img_path = p
                    break
            if img_path and os.path.exists(img_path):
                img_bgr = cv2.imread(img_path)

        if img_bgr is None:
            img_bgr = np.zeros((self.target_size, self.target_size, 3), dtype=np.uint8)

        # Apply camera shift AFTER crop & resize to target_size (avoids slow 20M-pixel float ops)
        enhanced_bgr = fast_ben_graham(
            img_bgr,
            target_size=self.target_size,
            framing_invariant=(self.framing_invariant and self.cache_dir is None),
            simulate_shift=self.simulate_camera_shift,
        )
        if self.framing_invariant and self.cache_dir is not None:
            # Neutralize exterior border mask when reading from already-cropped cache
            interp = cv2.INTER_AREA if max(img_bgr.shape[:2]) > self.target_size else cv2.INTER_LINEAR
            resized = cv2.resize(img_bgr, (self.target_size, self.target_size), interpolation=interp)
            ext_mask = resized.max(axis=2) <= 12
            enhanced_bgr[ext_mask] = (128, 128, 128)

        enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(enhanced_rgb)

        if self.transform:
            tensor_img = self.transform(pil_img)
        else:
            tensor_img = transforms.ToTensor()(pil_img)

        label = torch.tensor(int(row['diagnosis']), dtype=torch.long)
        return tensor_img, label

# ----------------- MODERN MODEL FACTORY -----------------
def create_model(backbone="convnext_tiny", num_classes=5, pretrained=True):
    """Instantiates modern medical computer vision backbones with customized 5-class heads."""
    b_lower = backbone.lower().replace("-", "_")
    
    if b_lower in ["convnext_tiny", "convnext"]:
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_feat = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_feat, num_classes)
        )
    elif b_lower in ["efficientnet_b4", "effnet_b4"]:
        weights = models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b4(weights=weights)
        in_feat = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_feat, num_classes)
        )
    elif b_lower in ["swin_t", "swin_tiny", "swin"]:
        weights = models.Swin_T_Weights.DEFAULT if pretrained else None
        model = models.swin_t(weights=weights)
        in_feat = model.head.in_features
        model.head = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_feat, num_classes)
        )
    elif b_lower in ["resnet50", "resnet_50"]:
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_feat = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_feat, num_classes)
        )
    else: # Default: EfficientNet-B0
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_feat = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_feat, num_classes)
        )

    return model

# ----------------- ORDINAL CORAL LOSS -----------------
class CoralLoss(nn.Module):
    """Consistent Rank Logits (CORAL) loss with optional per-threshold pos_weight for ordinal DR stages (0..4)."""
    def __init__(self, num_classes=5, pos_weight=None):
        super(CoralLoss, self).__init__()
        self.num_classes = num_classes
        if pos_weight is not None:
            self.register_buffer("pos_weight", torch.as_tensor(pos_weight, dtype=torch.float))
        else:
            self.pos_weight = None

    def forward(self, logits, targets):
        num_tasks = self.num_classes - 1
        # Convert integer targets into binary ordinal indicators: e.g. Stage 2 -> [1, 1, 0, 0]
        binary_targets = torch.zeros((targets.size(0), num_tasks), dtype=torch.float, device=targets.device)
        for i in range(num_tasks):
            binary_targets[:, i] = (targets > i).float()

        task_logits = logits[:, :num_tasks]
        pos_w = self.pos_weight.to(targets.device) if self.pos_weight is not None else None
        loss = F.binary_cross_entropy_with_logits(task_logits, binary_targets, pos_weight=pos_w)
        return loss


def calibrate_referable_threshold(probs, targets, target_sensitivity=0.92):
    """
    Finds the Referable DR probability threshold P(stage >= 2) >= thr on validation probabilities
    that meets target_sensitivity while maximizing specificity.
    """
    ref_true = (np.asarray(targets) >= 2).astype(int)
    p_ref = np.sum(np.asarray(probs)[:, 2:], axis=1)
    if ref_true.sum() == 0 or (1 - ref_true).sum() == 0:
        return 0.50

    best_thr = 0.50
    best_spec = -1.0
    for thr in np.linspace(0.10, 0.70, 61):
        pred = (p_ref >= thr).astype(int)
        sens = float((pred & ref_true).sum() / max(ref_true.sum(), 1))
        spec = float(((1 - pred) & (1 - ref_true)).sum() / max((1 - ref_true).sum(), 1))
        if sens >= target_sensitivity and spec > best_spec:
            best_spec = spec
            best_thr = float(thr)

    if best_spec < 0.0:
        # Fallback to threshold maximizing Youden's J (sensitivity + specificity - 1)
        best_j = -1.0
        for thr in np.linspace(0.10, 0.70, 61):
            pred = (p_ref >= thr).astype(int)
            sens = float((pred & ref_true).sum() / max(ref_true.sum(), 1))
            spec = float(((1 - pred) & (1 - ref_true)).sum() / max((1 - ref_true).sum(), 1))
            if (sens + spec - 1.0) > best_j:
                best_j = sens + spec - 1.0
                best_thr = float(thr)
    return round(best_thr, 4)

def ordinal_logits_to_probs(logits, temp=1.0):
    """Converts (B, K-1) CORAL ordinal logits P(y > k) into calibrated (B, K) class probabilities."""
    cum_probs = torch.sigmoid(logits / temp)
    num_tasks = cum_probs.size(1)
    probs = torch.zeros((cum_probs.size(0), num_tasks + 1), dtype=cum_probs.dtype, device=cum_probs.device)
    probs[:, 0] = 1.0 - cum_probs[:, 0]
    for k in range(1, num_tasks):
        probs[:, k] = cum_probs[:, k - 1] - cum_probs[:, k]
    probs[:, num_tasks] = cum_probs[:, num_tasks - 1]
    probs = torch.clamp(probs, min=1e-7)
    return probs / probs.sum(dim=1, keepdim=True)


# ----------------- TEMPERATURE SCALING -----------------
class TemperatureScaler(nn.Module):
    """Optimizes temperature T via L-BFGS on validation logits to minimize negative log likelihood."""
    def __init__(self, use_ordinal=False):
        super(TemperatureScaler, self).__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)
        self.use_ordinal = use_ordinal

    def forward(self, logits):
        return logits / self.temperature

    def fit(self, val_logits, val_labels):
        if self.use_ordinal:
            num_tasks = val_logits.size(1)
            binary_targets = torch.zeros_like(val_logits)
            for i in range(num_tasks):
                binary_targets[:, i] = (val_labels > i).float()
            criterion = nn.BCEWithLogitsLoss()
            targets_for_loss = binary_targets
        else:
            criterion = nn.CrossEntropyLoss()
            targets_for_loss = val_labels

        optimizer = optim.LBFGS([self.temperature], lr=0.01, max_iter=50)

        def eval_loss():
            optimizer.zero_grad()
            loss = criterion(self.forward(val_logits), targets_for_loss)
            loss.backward()
            return loss

        optimizer.step(eval_loss)
        return max(float(self.temperature.item()), 0.01)

def _evaluate_loader(model, loader, device, use_ordinal, temp):
    """Runs evaluation on a DataLoader and returns (probs_np, preds_np, targets_np)."""
    all_logits, all_targets = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            all_logits.append(model(imgs).cpu())
            all_targets.append(lbls)
    logits_t = torch.cat(all_logits)
    targets_np = torch.cat(all_targets).numpy()
    if use_ordinal:
        probs_np = ordinal_logits_to_probs(logits_t, temp=temp).numpy()
    else:
        probs_np = F.softmax(logits_t / max(float(temp), 1e-4), dim=1).numpy()
    preds_np = np.argmax(probs_np, axis=1)
    return probs_np, preds_np, targets_np


def _compute_ece_and_nll(probs_np, targets_np, n_bins=15):
    """Computes Expected Calibration Error (ECE) and Negative Log-Likelihood (NLL)."""
    conf = probs_np.max(axis=1)
    pred = probs_np.argmax(axis=1)
    correct = (pred == targets_np).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            ece += (m.sum() / max(len(targets_np), 1)) * abs(correct[m].mean() - conf[m].mean())
    p_true = np.clip(probs_np[np.arange(len(targets_np)), targets_np], 1e-12, 1.0)
    nll = float(-np.log(p_true).mean())
    return float(ece), nll


def _harmonize_eval_df(ext_raw, id_col_hint, label_col_hint):
    """Resolves image ID and DR grade columns across APTOS and IDRiD CSV schemas."""
    ext_raw = ext_raw.copy()
    ext_raw.columns = [str(c).strip() for c in ext_raw.columns]
    cols_lower = {c.lower(): c for c in ext_raw.columns}

    id_col = id_col_hint if id_col_hint in ext_raw.columns else None
    if id_col is None:
        for cand in ["id_code", "image name", "image_name", "image_id", "image"]:
            if cand in cols_lower:
                id_col = cols_lower[cand]
                break

    label_col = label_col_hint if label_col_hint in ext_raw.columns else None
    if label_col is None:
        for cand in ["diagnosis", "retinopathy grade", "grade", "level"]:
            if cand in cols_lower:
                label_col = cols_lower[cand]
                break

    if id_col is None or label_col is None:
        raise ValueError(f"Could not find ID/label columns in external CSV columns: {list(ext_raw.columns)}")

    ext_df = ext_raw[[id_col, label_col]].dropna().copy()
    ext_df.columns = ['id_code', 'diagnosis']
    ext_df['diagnosis'] = ext_df['diagnosis'].astype(int)
    return ext_df


def _compute_referable_metrics(probs_np, preds_np, targets_np, referable_threshold=None):
    from sklearn.metrics import roc_auc_score
    ref_true = (targets_np >= 2).astype(int)
    p_ref = np.sum(probs_np[:, 2:], axis=1)
    ref_auc = float(roc_auc_score(ref_true, p_ref)) if (ref_true.sum() > 0 and (1 - ref_true).sum() > 0) else float("nan")
    if referable_threshold is not None:
        ref_pred = (preds_np >= 2) | (p_ref >= float(referable_threshold))
    else:
        ref_pred = (preds_np >= 2)
    tp = int((ref_pred & (ref_true == 1)).sum())
    fn = int((~ref_pred & (ref_true == 1)).sum())
    tn = int((~ref_pred & (ref_true == 0)).sum())
    fp = int((ref_pred & (ref_true == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return ref_auc, sens, spec


# ----------------- TRAINING & EVALUATION ENGINE -----------------
def run_training_pipeline(
    data_csv,
    img_dir,
    output_dir="./model_checkpoints",
    backbone="convnext_tiny",
    target_size=512,
    epochs=15,
    batch_size=16,
    lr=2e-4,
    use_ordinal=False,
    framing_invariant=True,
    target_rdr_sens=0.92,
    eval_csv=None,
    eval_img_dir=None,
    eval_id_col="Image name",
    eval_label_col="Retinopathy grade",
    export_onnx=True,
):
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.metrics import cohen_kappa_score, accuracy_score

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[*] Training Device: {device} | Architecture: {backbone} | "
        f"Resolution: {target_size}x{target_size} | Loss: {'CORAL' if use_ordinal else 'CE'} | "
        f"Framing-Invariant FOV: {framing_invariant}"
    )
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load dataset metadata
    df = pd.read_csv(data_csv)
    col_map = {'id_code': 'id_code', 'image': 'id_code', 'image_id': 'id_code', 'diagnosis': 'diagnosis', 'level': 'diagnosis'}
    df = df.rename(columns={c: col_map[c] for c in df.columns if c in col_map})
    df['diagnosis'] = df['diagnosis'].astype(int)

    # 2. Strict 3-Way Stratified Split: 70% Train, 15% Val, 15% Test
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df['diagnosis'], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df['diagnosis'], random_state=42)

    print(f"[+] Dataset Split: Train={len(train_df)}, Val={len(val_df)}, Held-Out Test={len(test_df)}")

    # 3. Class & Ordinal Imbalance Weights
    all_classes = np.array([0, 1, 2, 3, 4])
    cls_weights = compute_class_weight(class_weight='balanced', classes=all_classes, y=train_df['diagnosis'].values)
    weights_tensor = torch.tensor(cls_weights, dtype=torch.float).to(device)

    train_y = train_df['diagnosis'].values
    coral_pos_weights = []
    for k in range(4):
        pos = int((train_y > k).sum())
        neg = int((train_y <= k).sum())
        coral_pos_weights.append(float(np.clip(neg / max(pos, 1), 0.75, 6.0)))

    # 4. Portable-Camera Domain-Generalizable Data Transforms
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(target_size, scale=(0.72, 1.05), ratio=(0.92, 1.08)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    eval_transforms = transforms.Compose([
        transforms.Resize((target_size, target_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    cache_dir = os.path.join(
        "/tmp" if os.path.isdir("/tmp") else output_dir,
        f"retina_fov_cache_768_fi{1 if framing_invariant else 0}"
    )
    prepare_image_cache(df, img_dir, cache_dir, cache_size=768, framing_invariant=framing_invariant)

    dl_workers = 0 if os.name == "nt" else 2
    pin_mem = torch.cuda.is_available()
    dl_extra = {"worker_init_fn": _worker_init_fn, "persistent_workers": True} if dl_workers > 0 else {}
    train_loader = DataLoader(
        AdvancedRetinaDataset(
            train_df, img_dir, target_size, train_transforms,
            framing_invariant=framing_invariant, simulate_camera_shift=True, cache_dir=cache_dir
        ),
        batch_size=batch_size, shuffle=True, num_workers=dl_workers, pin_memory=pin_mem, **dl_extra
    )
    val_loader = DataLoader(
        AdvancedRetinaDataset(val_df, img_dir, target_size, eval_transforms, framing_invariant=framing_invariant, cache_dir=cache_dir),
        batch_size=batch_size, shuffle=False, num_workers=dl_workers, pin_memory=pin_mem, **dl_extra
    )
    test_loader = DataLoader(
        AdvancedRetinaDataset(test_df, img_dir, target_size, eval_transforms, framing_invariant=framing_invariant, cache_dir=cache_dir),
        batch_size=batch_size, shuffle=False, num_workers=dl_workers, pin_memory=pin_mem, **dl_extra
    )

    # 5. Model Initialization
    num_out = 4 if use_ordinal else 5
    model = create_model(backbone=backbone, num_classes=num_out, pretrained=True).to(device)

    if use_ordinal:
        criterion = CoralLoss(num_classes=5, pos_weight=coral_pos_weights).to(device)
    else:
        criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.08)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    use_amp = (device.type == "cuda")
    scaler_amp = torch.amp.GradScaler("cuda") if use_amp else None

    best_score = -1.0
    best_checkpoint_path = os.path.join(output_dir, f"best_{backbone}_{target_size}.pth")

    print(f"[*] Commencing {epochs}-Epoch Training Loop (AMP={use_amp})...", flush=True)
    num_batches = len(train_loader)
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        train_loss, train_total = 0.0, 0
        for b_idx, (imgs, lbls) in enumerate(train_loader, 1):
            imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = model(imgs)
                    loss = criterion(outputs, lbls)
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler_amp.step(optimizer)
                scaler_amp.update()
            else:
                outputs = model(imgs)
                loss = criterion(outputs, lbls)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            train_total += lbls.size(0)
            if b_idx % 40 == 0 or b_idx == num_batches:
                print(
                    f"    [Epoch {epoch:02d}/{epochs:02d}] Batch {b_idx:03d}/{num_batches:03d} | "
                    f"Loss: {train_loss / max(train_total, 1):.4f} | {time.time() - t_ep:.1f}s",
                    flush=True,
                )

        scheduler.step()
        epoch_loss = train_loss / max(train_total, 1)

        # Validation Phase
        model.eval()
        val_probs, val_preds, val_targets = _evaluate_loader(model, val_loader, device, use_ordinal, temp=1.0)
        val_acc = accuracy_score(val_targets, val_preds)
        val_qwk = cohen_kappa_score(val_targets, val_preds, weights='quadratic')
        val_auc, val_rdr_sens, _ = _compute_referable_metrics(val_probs, val_preds, val_targets)
        composite_score = 0.70 * float(val_qwk) + 0.30 * float(val_auc if not np.isnan(val_auc) else val_qwk)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {epoch_loss:.4f} | "
            f"Val Acc: {val_acc*100:.2f}% | Val QWK: {val_qwk:.4f} | "
            f"Val RDR-AUC: {val_auc:.4f} | RDR-Sens: {val_rdr_sens*100:.1f}%"
        )

        if composite_score > best_score:
            best_score = composite_score
            torch.save({
                'epoch': epoch,
                'backbone': backbone,
                'target_size': target_size,
                'state_dict': model.state_dict(),
                'val_qwk': float(val_qwk),
                'val_acc': float(val_acc),
                'val_rdr_auc': float(val_auc),
                'use_ordinal': use_ordinal,
                'framing_invariant': framing_invariant,
            }, best_checkpoint_path)
            print(f"    [+] Saved New Best Model Checkpoint: {best_checkpoint_path} (QWK: {val_qwk:.4f}, AUC: {val_auc:.4f})")

    # 6. Post-Hoc Temperature Calibration & Referable Operating Point Calibration
    print("\n[*] Fitting Temperature Scaling & Referable DR Operating Threshold on Validation Logits...")
    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    val_logits_list, val_targets_list = [], []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs = imgs.to(device)
            val_logits_list.append(model(imgs))
            val_targets_list.append(lbls.to(device))

    val_logits_all = torch.cat(val_logits_list)
    val_targets_all = torch.cat(val_targets_list)

    scaler = TemperatureScaler(use_ordinal=use_ordinal).to(device)
    fitted_temp = scaler.fit(val_logits_all, val_targets_all)

    if use_ordinal:
        cal_val_probs = ordinal_logits_to_probs(val_logits_all, temp=fitted_temp).cpu().numpy()
    else:
        cal_val_probs = F.softmax(val_logits_all / fitted_temp, dim=1).cpu().numpy()
    referable_threshold = calibrate_referable_threshold(
        cal_val_probs, val_targets_all.cpu().numpy(), target_sensitivity=target_rdr_sens
    )

    # Persist calibration metadata directly inside checkpoint
    checkpoint['fitted_temperature'] = float(fitted_temp)
    checkpoint['referable_threshold'] = float(referable_threshold)
    torch.save(checkpoint, best_checkpoint_path)
    with open(os.path.join(output_dir, f"temperature_{backbone}_{target_size}.txt"), "w", encoding="utf-8") as tf:
        tf.write(str(fitted_temp))
    print(f"[+] Fitted Temperature (T): {fitted_temp:.4f} | Calibrated RDR Threshold: {referable_threshold:.4f}")

    # 7. Unbiased Evaluation on Strict Held-Out Test Set
    test_probs_raw, _, _ = _evaluate_loader(model, test_loader, device, use_ordinal, temp=1.0)
    test_probs, test_preds, test_targets = _evaluate_loader(model, test_loader, device, use_ordinal, temp=fitted_temp)
    test_acc = accuracy_score(test_targets, test_preds)
    test_qwk = cohen_kappa_score(test_targets, test_preds, weights='quadratic')
    within_one = np.mean(np.abs(test_preds - test_targets) <= 1) * 100
    test_ece_raw, test_nll_raw = _compute_ece_and_nll(test_probs_raw, test_targets)
    test_ece_cal, test_nll_cal = _compute_ece_and_nll(test_probs, test_targets)
    referable_auc, rdr_sens_argmax, rdr_spec_argmax = _compute_referable_metrics(test_probs, test_preds, test_targets)
    _, rdr_sens_cal, rdr_spec_cal = _compute_referable_metrics(
        test_probs, test_preds, test_targets, referable_threshold=referable_threshold
    )

    test_pred_df = pd.DataFrame({
        "id_code": test_df["id_code"].values,
        "true": test_targets,
        "pred": test_preds,
        "p_stage0": test_probs[:, 0],
        "p_stage1": test_probs[:, 1],
        "p_stage2": test_probs[:, 2],
        "p_stage3": test_probs[:, 3],
        "p_stage4": test_probs[:, 4],
    })
    test_pred_csv = os.path.join(output_dir, f"test_predictions_{backbone}_{target_size}.csv")
    test_pred_df.to_csv(test_pred_csv, index=False)

    summary = {
        "model_backbone": backbone,
        "input_resolution": f"{target_size}x{target_size}",
        "loss": "coral" if use_ordinal else "ce",
        "framing_invariant": framing_invariant,
        "seed": 42,
        "split_counts": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "test_accuracy": f"{test_acc*100:.2f}%",
        "test_qwk": f"{test_qwk:.4f}",
        "within_one_stage": f"{within_one:.2f}%",
        "test_ece_before_scaling": f"{test_ece_raw*100:.2f}%",
        "test_ece_after_scaling": f"{test_ece_cal*100:.2f}%",
        "test_nll_before_scaling": f"{test_nll_raw:.4f}",
        "test_nll_after_scaling": f"{test_nll_cal:.4f}",
        "referable_dr_auc": f"{referable_auc:.4f}",
        "referable_dr_sens_argmax": f"{rdr_sens_argmax*100:.2f}%",
        "referable_dr_spec_argmax": f"{rdr_spec_argmax*100:.2f}%",
        "referable_dr_sens_calibrated": f"{rdr_sens_cal*100:.2f}%",
        "referable_dr_spec_calibrated": f"{rdr_spec_cal*100:.2f}%",
        "referable_threshold": f"{referable_threshold:.4f}",
        "fitted_temperature": f"{fitted_temp:.4f}",
        "checkpoint_file": best_checkpoint_path,
        "test_predictions_csv": test_pred_csv,
    }

    # 8. Optional External Unseen-Camera Evaluation (e.g. IDRiD)
    if eval_csv and eval_img_dir and os.path.exists(eval_csv) and os.path.exists(eval_img_dir):
        ext_raw = pd.read_csv(eval_csv)
        ext_df = _harmonize_eval_df(ext_raw, eval_id_col, eval_label_col)
        ext_loader = DataLoader(
            AdvancedRetinaDataset(ext_df, eval_img_dir, target_size, eval_transforms, framing_invariant=framing_invariant),
            batch_size=batch_size, shuffle=False, num_workers=dl_workers
        )
        ext_probs_raw, _, _ = _evaluate_loader(model, ext_loader, device, use_ordinal, temp=1.0)
        ext_probs, ext_preds, ext_targets = _evaluate_loader(model, ext_loader, device, use_ordinal, temp=fitted_temp)
        ext_acc = accuracy_score(ext_targets, ext_preds)
        ext_within_one = np.mean(np.abs(ext_preds - ext_targets) <= 1) * 100
        ext_qwk = cohen_kappa_score(ext_targets, ext_preds, weights='quadratic')
        ext_ece_raw, _ = _compute_ece_and_nll(ext_probs_raw, ext_targets)
        ext_ece_cal, _ = _compute_ece_and_nll(ext_probs, ext_targets)
        ext_auc, ext_sens_a, ext_spec_a = _compute_referable_metrics(ext_probs, ext_preds, ext_targets)
        _, ext_sens_c, ext_spec_c = _compute_referable_metrics(
            ext_probs, ext_preds, ext_targets, referable_threshold=referable_threshold
        )
        ext_pred_csv = os.path.join(output_dir, f"external_predictions_{backbone}_{target_size}.csv")
        pd.DataFrame({
            "id_code": ext_df["id_code"].values,
            "true": ext_targets,
            "pred": ext_preds,
            "p_stage0": ext_probs[:, 0],
            "p_stage1": ext_probs[:, 1],
            "p_stage2": ext_probs[:, 2],
            "p_stage3": ext_probs[:, 3],
            "p_stage4": ext_probs[:, 4],
        }).to_csv(ext_pred_csv, index=False)
        summary["external_eval"] = {
            "samples": int(len(ext_targets)),
            "accuracy": f"{ext_acc*100:.2f}%",
            "within_one_stage": f"{ext_within_one:.2f}%",
            "qwk": f"{ext_qwk:.4f}",
            "ece_before_scaling": f"{ext_ece_raw*100:.2f}%",
            "ece_after_scaling": f"{ext_ece_cal*100:.2f}%",
            "referable_dr_auc": f"{ext_auc:.4f}",
            "referable_dr_sens_argmax": f"{ext_sens_a*100:.2f}%",
            "referable_dr_spec_argmax": f"{ext_spec_a*100:.2f}%",
            "referable_dr_sens_calibrated": f"{ext_sens_c*100:.2f}%",
            "referable_dr_spec_calibrated": f"{ext_spec_c*100:.2f}%",
            "predictions_csv": ext_pred_csv,
        }

    # 9. Optional ONNX Export for Fast CPU Inference
    if export_onnx:
        onnx_path = os.path.splitext(best_checkpoint_path)[0] + ".onnx"
        try:
            import inspect
            model_cpu = model.to("cpu").eval()
            dummy = torch.randn(1, 3, target_size, target_size, dtype=torch.float32)
            export_kwargs = dict(
                export_params=True,
                opset_version=14,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            )
            try:
                torch.onnx.export(model_cpu, dummy, onnx_path, **export_kwargs)
            except Exception:
                if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                    torch.onnx.export(model_cpu, dummy, onnx_path, dynamo=False, **export_kwargs)
                else:
                    raise
            summary["onnx_file"] = onnx_path
            print(f"[+] Exported ONNX Runtime graph: {onnx_path}")
        except Exception as exc:
            print(f"[!] ONNX export skipped ({type(exc).__name__}: {exc})")

    # Save summary
    summary_path = os.path.join(output_dir, f"training_summary_{backbone}_{target_size}.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print("\n=======================================================")
    print("FINAL UNBIASED HELD-OUT TEST EVALUATION:")
    for k, v in summary.items():
        print(f"  - {k}: {v}")
    print("=======================================================")
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Advanced Retina Insight Model")
    parser.add_argument("--csv", type=str, default="train.csv", help="Path to labels CSV")
    parser.add_argument("--images", type=str, default="train_images", help="Path to images directory")
    parser.add_argument("--backbone", type=str, default="convnext_tiny", choices=["convnext_tiny", "efficientnet_b4", "efficientnet_b0", "swin_t"])
    parser.add_argument("--size", "--resolution", dest="size", type=int, default=512, choices=[256, 380, 384, 512])
    parser.add_argument("--loss", type=str, default="coral", choices=["ce", "coral"], help="Loss function: ce (Cross-Entropy) or coral (Ordinal CORAL)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--out", type=str, default="./model_checkpoints")
    parser.add_argument(
        "--framing-invariant",
        dest="framing_invariant",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable active-FOV square cropping + neutral border suppression (default: enabled)",
    )
    parser.add_argument("--target-rdr-sens", type=float, default=0.92, help="Target validation Referable DR sensitivity for operating threshold")
    parser.add_argument("--eval-csv", type=str, default=None, help="Optional external cohort CSV (e.g., idrid_test.csv)")
    parser.add_argument("--eval-images", type=str, default=None, help="Optional external cohort images folder (e.g., test_images)")
    parser.add_argument("--eval-id-col", type=str, default="id_code")
    parser.add_argument("--eval-label-col", type=str, default="diagnosis")
    parser.add_argument(
        "--export-onnx",
        dest="export_onnx",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export dynamic-batch .onnx graph alongside .pth checkpoint (default: enabled)",
    )
    parser.add_argument("--no-onnx", dest="export_onnx", action="store_false", help=argparse.SUPPRESS)
    args = parser.parse_args()

    run_training_pipeline(
        data_csv=args.csv,
        img_dir=args.images,
        output_dir=args.out,
        backbone=args.backbone,
        target_size=args.size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_ordinal=(args.loss == "coral"),
        framing_invariant=args.framing_invariant,
        target_rdr_sens=args.target_rdr_sens,
        eval_csv=args.eval_csv,
        eval_img_dir=args.eval_images,
        eval_id_col=args.eval_id_col,
        eval_label_col=args.eval_label_col,
        export_onnx=args.export_onnx,
    )
