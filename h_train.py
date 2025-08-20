###############################################################################################################
# TRAINING SCRIPT FOR BUILDING HEIGHT PREDICTION MODEL
###############################################################################################################

import os
import torch 
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.nn import MSELoss, SmoothL1Loss, HuberLoss, L1Loss, GaussianNLLLoss
from tqdm import tqdm
from pathlib import Path

from h_dataset import BuildingDataset
from h_model import BuildingHeightCNN
from h_dataset_min_max import get_min_max

# config
csv_path = "variables/building_dataset.csv"
building_dir = "data/building_masks"
zone_dir = "data/zone_masks"
checkpoint_dir = "checkpoints"    
features = ["area", "perimeter", "compactness", "n_vertices", "nbrs30m"]
target_col = "hgt_log"

# Hyperparameters
batch_size = 4
epochs = 10
lr = 1e-5
seed = 1703

# min/max normalisation stats that we can save as well
min_max = get_min_max(csv_path, features + [target_col])
log_min = min_max[target_col]["min"]
log_max = min_max[target_col]["max"]

# Undo normalisation and convert log to meters
def unnormalize_to_meters(norm_log: torch.Tensor) -> torch.Tensor:
    h_log = norm_log * (log_max - log_min) + log_min
    return torch.expm1(h_log)

# Callable loop to try multiple losses
def train(model, optimizer, loss_fn, train_loader, val_loader, device):
    # two term loss needs special handling
    is_nll = isinstance(loss_fn, nn.GaussianNLLLoss)

    for epoch in range(1, epochs + 1):
        model.train()
        # keep track of errors in m as well
        tr_loss, tr_errors = 0.0, []
        for masks, feats, log_norm, raw_h, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} (Train)"):
            masks, feats, log_norm = masks.to(device), feats.to(device), log_norm.to(device)
            raw_h = raw_h.to(device)
            optimizer.zero_grad()

            # Get mean, var
            pred_norm, logvar = model(masks, feats)

            loss = ( loss_fn(pred_norm, log_norm, logvar.exp().clamp(min=1e-6)) # NLL, do not allow 0 variance
                     if is_nll else loss_fn(pred_norm, log_norm) ) # MSE, L1, etc.

            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * masks.size(0)
            tr_errors += torch.abs(unnormalize_to_meters(pred_norm.detach().cpu()) - raw_h.cpu()).tolist()

        avg_tr_loss = tr_loss / len(train_loader.dataset)
        tr_mae, tr_max = float(np.mean(tr_errors)), float(np.max(tr_errors))

        # Validation loop
        model.eval()
        vl_loss, vl_errors = 0.0, []
        with torch.no_grad():
            for masks, feats, log_norm, raw_h, _ in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} (val)"):
                masks, feats, log_norm = masks.to(device), feats.to(device), log_norm.to(device)
                raw_h = raw_h.to(device)

                pred_norm, logvar = model(masks, feats)
                loss = ( loss_fn(pred_norm, log_norm, logvar.exp().clamp(min=1e-6))
                         if is_nll else loss_fn(pred_norm, log_norm) )

                vl_loss += loss.item() * masks.size(0)
                vl_errors += torch.abs(unnormalize_to_meters(pred_norm.cpu()) - raw_h.cpu()).tolist()

        avg_vl_loss = vl_loss / len(val_loader.dataset)
        vl_mae, vl_max = float(np.mean(vl_errors)), float(np.max(vl_errors))

        print(f"train {avg_tr_loss:.4f} (MAE {tr_mae:.2f}/{tr_max:.2f}) | "
              f"val {avg_vl_loss:.4f} (MAE {vl_mae:.2f}/{vl_max:.2f})")

if __name__ == "__main__":
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    
    # dataset and dataloaders
    full_ds   = BuildingDataset(csv_path, building_dir, zone_dir)

    # can choose split ratio, here 80% train, 20% validation
    n = len(full_ds)
    split = int(0.8 * n)
    train_ds = Subset(full_ds, range(split))
    val_ds = Subset(full_ds, range(split, n))

    train_ld = DataLoader(train_ds, batch_size=batch_size,
                           shuffle=True,  num_workers=4, pin_memory=True)
    val_ld = DataLoader(val_ds,   batch_size=batch_size,
                           shuffle=False, num_workers=4, pin_memory=True)

    # Losses, all were tried, MSE best
    losses = [
        (MSELoss(), "mse"),
        # (SmoothL1Loss(), "smoothl1"),
        # (HuberLoss(delta=1.), "huber"),
        # (L1Loss(), "l1"),
        # (GaussianNLLLoss(), "nll"),
    ]

    for loss_fn, suffix in losses:
        model = BuildingHeightCNN().to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr)

        print(f"Training with {suffix}")
        train(model, optimizer, loss_fn, train_ld, val_ld, device)

        ckpt_path = Path(checkpoint_dir) / f"building_height_{suffix}.pth"
        torch.save({"state_dict": model.state_dict(), "min_max": min_max}, ckpt_path)        # preserve min/max for unnormalisation
        print("Saved ", ckpt_path)
