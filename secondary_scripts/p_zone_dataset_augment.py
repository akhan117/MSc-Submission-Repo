###############################################################################################################
# AUGMENT ZONE MASK DATASET FOR DISCRIMINATOR
###############################################################################################################

import os
import numpy as np
import matplotlib.pyplot as plt

src_dir = "data/zone_masks"        
dest_dir = "data/zone_masks_aug"
# atleast 20% coverage to keep, which is strict but helps the dataset quality
cover_min = 0.2                    

os.makedirs(dest_dir, exist_ok=True)

# go through all masks
for fname in os.listdir(src_dir):
    if not fname.endswith(".npy"):
        continue

    mask = np.load(os.path.join(src_dir, fname))
    coverage = mask.mean()           # 0–1 fraction

    # delete lower coverage masks
    if coverage < cover_min:
        print(f"{fname}: skipped, bad coverage ({coverage * 100})")
        continue

    print(f"{fname}: {coverage * 100}: kept")

    # all augmentations
    aug = {
        "0": mask,
        "90": np.rot90(mask, 1),
        "180": np.rot90(mask, 2),
        "270": np.rot90(mask, 3),
        "hflip": np.flip(mask, axis=1),
        "vflip": np.flip(mask, axis=0),
    }

    base = os.path.splitext(fname)[0]
    for tag, arr in aug.items():
        np.save(os.path.join(dest_dir, f"{base}_{tag}.npy"), arr)
