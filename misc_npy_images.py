###############################################################################################################
# TAKE A FOLDER OF .npy/.npz FILES AND PLOT THEM AS PNG IMAGES
###############################################################################################################

import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

def load_array_any(path: str):
    # npz
    if path.lower().endswith(".npz"):
        with np.load(path) as data:
            key = "mask" if "mask" in data.files else data.files[0]
            arr = data[key]   
    # npy
    else:
        arr = np.load(path)

    return np.squeeze(np.asarray(arr))

def plot_and_save_npy_images(input_folder, output_folder, cmap="gray", vmin=0, vmax=1, add_colorbar=False):
    os.makedirs(output_folder, exist_ok=True)

    # Only consider .npy/.npz
    fnames = [f for f in os.listdir(input_folder)
              if f.lower().endswith((".npy", ".npz"))]
    fnames.sort()

    print(f"Processing {input_folder}")
    for fname in tqdm(fnames):
        path = os.path.join(input_folder, fname)
        arr = load_array_any(path)

        plt.figure(figsize=(4, 4))
        im = plt.imshow(arr, cmap=cmap, interpolation="none", vmin=vmin, vmax=vmax)
        plt.axis("off")
        plt.title(os.path.splitext(fname)[0])
        if add_colorbar:
            plt.colorbar(im, fraction=0.046, pad=0.04)

        out_name = os.path.splitext(fname)[0] + ".png"
        output_path = os.path.join(output_folder, out_name)
        plt.savefig(output_path, bbox_inches="tight", pad_inches=0.1, dpi=150)
        plt.close()

if __name__ == "__main__":
    plot_and_save_npy_images(
        input_folder=f"data/building_masks",
        output_folder=f"images/building_masks",
        cmap="gray",
        vmin=0, vmax=1,
        add_colorbar=False,
    )

