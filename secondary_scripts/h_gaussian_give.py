###############################################################################################################
# This plots gaussian curves and histograms for predicted vs actual building heights. I used generative AI
# to help with this.
###############################################################################################################

from __future__ import annotations
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from h_dataset import BuildingDataset
from h_model    import BuildingHeightCNN

# ─────────── paths ───────────────────────────────────────────────────
CSV_PATH       = "variables/building_dataset.csv"
BUILDING_DIR   = "data/building_masks"
ZONE_DIR       = "data/zone_masks"
CKPT_PATH      = "checkpoints/building_height_mse.pth"   # <- set me

OUT_CSV        = Path("outputs/h_trainset_inferred.csv")
OUT_DIR_PLOTS  = Path("images/plots")
OUT_DIR_PLOTS.mkdir(parents=True, exist_ok=True)

OUT_HIST_UNCAPPED        = OUT_DIR_PLOTS / "hist_real_vs_pred_uncapped.png"
OUT_HIST_CAPPED          = OUT_DIR_PLOTS / "hist_real_vs_pred_cap25.png"
OUT_CURVES_UNCAPPED      = OUT_DIR_PLOTS / "curves_real_vs_pred_uncapped.png"
OUT_CURVES_CAPPED        = OUT_DIR_PLOTS / "curves_real_vs_pred_cap25.png"
OUT_COMBO_UNCAPPED       = OUT_DIR_PLOTS / "hist_plus_curves_uncapped.png"
OUT_COMBO_CAPPED         = OUT_DIR_PLOTS / "hist_plus_curves_cap25.png"

BATCH_SIZE     = 8
NUM_WORKERS    = 4
CAP_VALUE_M    = 25.0

# ─────────── helpers ─────────────────────────────────────────────────
def make_unnorm_from_minmax(mm: dict[str, dict[str, float]], target_key: str = "hgt_log"):
    """Return f(norm_log)->meters using checkpoint min/max. Assumes log1p during prep."""
    log_min = mm[target_key]["min"]
    log_max = mm[target_key]["max"]
    def to_meters(norm_log: torch.Tensor) -> torch.Tensor:
        h_log = norm_log * (log_max - log_min) + log_min
        return torch.expm1(h_log)  # change to torch.exp(h_log) if you used plain log
    return to_meters

def ensure_tuple_output(out):
    """Accept y or (y, logvar) from the model."""
    if isinstance(out, tuple) and len(out) == 2:
        return out
    return out, torch.zeros_like(out)

def fit_gaussian(arr: np.ndarray):
    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mu, sigma

def gaussian_pdf(x: np.ndarray, mu: float, sigma: float):
    sigma = max(sigma, 1e-9)  # avoid div-by-zero
    return (1.0 / (sigma * math.sqrt(2*math.pi))) * np.exp(-0.5 * ((x - mu)/sigma)**2)

def common_bins(a: np.ndarray, b: np.ndarray, bins=60):
    lo = max(0.0, min(a.min(), b.min()))
    hi = max(a.max(), b.max())
    return np.linspace(lo, hi, bins + 1)

def plot_hist_overlay(a: np.ndarray, b: np.ndarray, out_path: Path, title: str, labels=("Predicted","Real")):
    bins = common_bins(a, b, bins=60)
    plt.figure(figsize=(8,5))
    plt.hist(a, bins=bins, density=True, alpha=0.5, label=labels[0])
    plt.hist(b, bins=bins, density=True, alpha=0.5, label=labels[1])
    plt.xlabel("Height (m)")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_curves_overlay(a: np.ndarray, b: np.ndarray, out_path: Path, title: str, labels=("Predicted","Real")):
    mu_a, sd_a = fit_gaussian(a)
    mu_b, sd_b = fit_gaussian(b)
    lo = max(0.0, min(a.min(), b.min()))
    hi = max(a.max(), b.max())
    xs = np.linspace(lo, hi, 600)
    plt.figure(figsize=(8,5))
    plt.plot(xs, gaussian_pdf(xs, mu_a, sd_a), linewidth=2, label=f"{labels[0]} N({mu_a:.2f}, {sd_a:.2f}²)")
    plt.plot(xs, gaussian_pdf(xs, mu_b, sd_b), linewidth=2, label=f"{labels[1]} N({mu_b:.2f}, {sd_b:.2f}²)")
    plt.xlabel("Height (m)")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_combo_hist_plus_curves(a: np.ndarray, b: np.ndarray, out_path: Path, title: str, labels=("Predicted","Real")):
    mu_a, sd_a = fit_gaussian(a)
    mu_b, sd_b = fit_gaussian(b)
    bins = common_bins(a, b, bins=60)
    xs = np.linspace(bins[0], bins[-1], 600)
    pdf_a = gaussian_pdf(xs, mu_a, sd_a)
    pdf_b = gaussian_pdf(xs, mu_b, sd_b)

    plt.figure(figsize=(8,5))
    plt.hist(a, bins=bins, density=True, alpha=0.5, label=labels[0])
    plt.hist(b, bins=bins, density=True, alpha=0.5, label=labels[1])
    plt.plot(xs, pdf_a, linewidth=2, label=f"{labels[0]} N({mu_a:.2f}, {sd_a:.2f}²)")
    plt.plot(xs, pdf_b, linewidth=2, label=f"{labels[1]} N({mu_b:.2f}, {sd_b:.2f}²)")
    plt.xlabel("Height (m)")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

# ─────────── main ────────────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load checkpoint
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    state_dict = ckpt["state_dict"]
    min_max    = ckpt["min_max"]

    # Dataset
    full_ds = BuildingDataset(
        CSV_PATH,
        BUILDING_DIR,
        ZONE_DIR,
        min_max_override=min_max,
    )
    loader = DataLoader(
        full_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda")
    )

    # Model
    model = BuildingHeightCNN().to(device)
    model.load_state_dict(state_dict)
    model.eval()

    to_meters = make_unnorm_from_minmax(min_max, target_key="hgt_log")

    preds_meters, actual_m, bldg_ids = [], [], []

    with torch.no_grad():
        for masks, feats, log_norm, raw_h, bldg_id in tqdm(loader, desc="Inferring", smoothing=0.1):
            masks = masks.to(device)
            feats = feats.to(device)
            pred_norm, _ = ensure_tuple_output(model(masks, feats))
            pred_m = to_meters(pred_norm).detach().cpu().numpy()

            preds_meters.extend(pred_m.reshape(-1).tolist())
            actual_m.extend(raw_h.numpy().reshape(-1).tolist())
            bldg_ids.extend(list(bldg_id))

    preds_meters = np.asarray(preds_meters, dtype=np.float64)
    actual_m     = np.asarray(actual_m, dtype=np.float64)

    # Save CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "sf16_bldgid": bldg_ids,
        "pred_height_m": preds_meters,
        "actual_height_m": actual_m,
        "abs_error_m": np.abs(actual_m - preds_meters),
    }).to_csv(OUT_CSV, index=False)
    print(f"✓ Saved predictions → {OUT_CSV}")

    # --- Stats: uncapped ---
    mu_pred_u, sd_pred_u = fit_gaussian(preds_meters)
    mu_real_u, sd_real_u = fit_gaussian(actual_m)
    print("\n—— Uncapped Gaussian fits (m) ——")
    print(f"Predicted: μ={mu_pred_u:.3f}, σ={sd_pred_u:.3f}, n={len(preds_meters)}")
    print(f"Real     : μ={mu_real_u:.3f}, σ={sd_real_u:.3f}, n={len(actual_m)}")

    # --- Stats: capped ≤ 25 m ---
    mask_pred_c = preds_meters <= CAP_VALUE_M
    mask_real_c = actual_m     <= CAP_VALUE_M
    preds_cap   = preds_meters[mask_pred_c]
    real_cap    = actual_m[mask_real_c]

    mu_pred_c, sd_pred_c = fit_gaussian(preds_cap) if len(preds_cap) > 1 else (float("nan"), float("nan"))
    mu_real_c, sd_real_c = fit_gaussian(real_cap)  if len(real_cap)  > 1 else (float("nan"), float("nan"))
    print("\n—— Capped (≤25m) Gaussian fits (m) ——")
    print(f"Predicted: μ={mu_pred_c:.3f}, σ={sd_pred_c:.3f}, n={len(preds_cap)}")
    print(f"Real     : μ={mu_real_c:.3f}, σ={sd_real_c:.3f}, n={len(real_cap)}")

    # 1) Histogram (uncapped)
    plot_hist_overlay(preds_meters, actual_m, OUT_HIST_UNCAPPED, "Histogram — Real vs Predicted (Uncapped)")

    # 2) Histogram (capped)
    if len(preds_cap) and len(real_cap):
        plot_hist_overlay(preds_cap, real_cap, OUT_HIST_CAPPED, "Histogram — Real vs Predicted (≤ 25 m)")
    else:
        print("! Skipped capped histogram — no data after cap.")

    # 3) Curves only (uncapped)
    plot_curves_overlay(preds_meters, actual_m, OUT_CURVES_UNCAPPED, "Gaussian Curves — Real vs Predicted (Uncapped)")

    # 4) Curves only (capped)
    if len(preds_cap) > 1 and len(real_cap) > 1:
        plot_curves_overlay(preds_cap, real_cap, OUT_CURVES_CAPPED, "Gaussian Curves — Real vs Predicted (≤ 25 m)")
    else:
        print("! Skipped capped curves — insufficient data after cap.")

    # 5) Combined hist + curves (uncapped)
    plot_combo_hist_plus_curves(preds_meters, actual_m, OUT_COMBO_UNCAPPED, "Histogram + Gaussian Curves (Uncapped)")

    # 6) Combined hist + curves (capped)
    if len(preds_cap) and len(real_cap):
        plot_combo_hist_plus_curves(preds_cap, real_cap, OUT_COMBO_CAPPED, "Histogram + Gaussian Curves (≤ 25 m)")
    else:
        print("! Skipped capped combo — no data after cap.")
