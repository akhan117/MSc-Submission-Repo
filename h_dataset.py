###############################################################################################################
# DATASET FOR BUILDING HEIGHT PIPELINE
###############################################################################################################

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from h_dataset_min_max import get_min_max


class BuildingDataset(Dataset):
    # Which features to use for training
    features = ["area", "perimeter", "compactness", "n_vertices", "nbrs30m"]

    # log height used to improve distribution
    target = "hgt_log"

    def __init__(self, csv_path, building_mask_dir, zone_mask_dir, min_max_override=None):
        super().__init__()
        self.df = pd.read_csv(csv_path, dtype={"sf16_bldgid": str}).reset_index(drop=True)

        self.building_mask_dir = Path(building_mask_dir)
        self.zone_mask_dir = Path(zone_mask_dir)

        # use min_max to figure out normalisation ranges - the model saves these later, so we can use those
        # overrides for inference mainly if I ever change the training dataset in some way
        mm = get_min_max(csv_path, self.features + [self.target]) if min_max_override is None else min_max_override
        self.min_vals = {k: mm[k]["min"] for k in mm}
        self.max_vals = {k: mm[k]["max"] for k in mm}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        bldg_id = str(row["sf16_bldgid"])
        zone_id = str(row["zone_id"])

        # npz loading using either 'mask' or default 'arr_0', this caused errors but should be fixed now
        # but left in just in case
        mask_path_candidates = [
            self.building_mask_dir / f"{bldg_id}.npz",
            self.building_mask_dir / f"{zone_id}_{bldg_id}.npz",
        ]

        # Find and load the building mask, try all the options
        bmask = None
        for p in mask_path_candidates:
            if p.exists():
                data = np.load(p)
                key  = "mask" if "mask" in data else "arr_0"
                bmask = data[key].astype(np.float32)
                break

        if bmask is None:
            raise FileNotFoundError(f'Building ID:' f'{bldg_id} not found')

        # Load the zone mask
        zmask_path = self.zone_mask_dir / f"{zone_id}.npy"
        if not zmask_path.exists():
            raise FileNotFoundError(f"Zone ID: {zmask_path} not found")
        zmask = np.load(zmask_path).astype(np.float32)

        # Prepare image feature vector
        input_mask = np.stack([zmask, bmask], axis=0)

        # Normalize Scalars
        feat_vals = []
        for f in self.features:
            v_min = self.min_vals[f]
            v_max = self.max_vals[f]
            if v_max == v_min:
                raise ValueError(f"{f} has no range")
            norm_val = (row[f] - v_min) / (v_max - v_min)
            feat_vals.append(norm_val)

        # Prepare scalar feature vector
        feat_vec = torch.tensor(feat_vals, dtype=torch.float32)

        # Nromalise and prepare target vector
        rng_h = self.max_vals[self.target] - self.min_vals[self.target]
        if rng_h == 0:
            raise ValueError(f"{self.target} has no range")
        h_norm = (row[self.target] - self.min_vals[self.target]) / rng_h
        height_tensor = torch.tensor(h_norm, dtype=torch.float32)
        raw_height_m  = torch.tensor(row["hgt_median_m"], dtype=torch.float32)


        return (
            torch.from_numpy(input_mask), # [2,512,512]
            feat_vec, # [5]
            height_tensor, # scalar
            raw_height_m, # scalar (m)
            bldg_id, # string
        )