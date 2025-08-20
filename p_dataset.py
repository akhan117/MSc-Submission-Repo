###############################################################################################################
# DATASET FOR PLACEMENT PIPELINE
###############################################################################################################

from pathlib import Path
import random
import numpy as np
import pandas as pd 
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

# config
zone_dir = Path("data/zone_masks_aug") 
mask_dir = Path("data/cluster_masks") 
cluster_members_dir = Path("data/cluster_members")


# Super simple list of  zone masks
class ZoneDataset(Dataset):
    def __init__(self, zone_dir = zone_dir):
        zone_dir = Path(zone_dir)
        self.zpaths = sorted(zone_dir.glob("*.npy"))

    def __len__(self) -> int:
        return len(self.zpaths)

    def __getitem__(self, idx: int):
        Z = np.load(self.zpaths[idx]).astype(np.float32)[None] 
        return torch.from_numpy(Z)


# Randomly loads cluster masks
def build_template_bank( keep_fraction = 1.0,  mask_dir = mask_dir, device= "cpu", seed= 1703): 
    rng = random.Random(seed)

    # Get all mask paths
    mask_dir = Path(mask_dir)
    cluster_members_dir = Path("data/cluster_members")

    all_mask_paths = sorted(mask_dir.glob("*.npy"))

    # Shuffle and select a fraction of them
    rng.shuffle(all_mask_paths)
    sel_mask_paths = all_mask_paths[: int(len(all_mask_paths) * keep_fraction)]


    bank_data = []
    for p in tqdm(sel_mask_paths, desc="loading templates", unit="mask"):
        # Extract cluster ID from filename
        cluster_id = int(p.stem.split('_')[-1]) 
        mask = torch.from_numpy(np.load(p)).unsqueeze(0).float().to(device, non_blocking=True)
        
        # Load corresponding cluster members CSV
        members_csv_path = cluster_members_dir / f"cluster_{cluster_id:05d}.csv"
        if not members_csv_path.exists():
            print(f"Cluster members not found for {p.name}")
            continue
        members_df = pd.read_csv(members_csv_path, dtype={"sf16_bldgid": str})

        # Store information for later reconstruction and height model inference
        bank_data.append({
            "mask": mask,
            "members_df": members_df,
            "cluster_id": cluster_id 
        })

    # Ensure masks in bank_data are on the correct device and don't require grad
    for item in bank_data:
        item["mask"].requires_grad_(False)

    return bank_data