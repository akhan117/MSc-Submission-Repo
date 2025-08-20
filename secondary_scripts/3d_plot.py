###############################################################################################################
# 3D RENDER REAL AND INFERRED ZONES (USING HEIGHTS), used genai to help me understand vista
###############################################################################################################

import numpy as np
import pandas as pd
import pyvista as pv
from pathlib import Path
from tqdm import tqdm
import gc

# Render entire folder of zones
def render_3d_buildings(height_dir, mask_dir, img_dir, canvas_sz, height_col):
    height_dir = Path(height_dir)
    mask_dir = Path(mask_dir)
    img_dir = Path(img_dir)

    # Only CSVs
    for csv_file in tqdm(sorted(height_dir.glob("*.csv"))):
        try:
            SAMPLE_ID = csv_file.stem.split("_")[-1]
            df = pd.read_csv(csv_file, dtype={"sf16_bldgid": str})

            # Blank canvas
            heightmap = np.zeros((canvas_sz, canvas_sz), dtype=np.float32)

            # Go building by building
            for _, row in df.iterrows():
                bldgid = row["sf16_bldgid"]
                height = float(row[height_col]) if pd.notna(row[height_col]) else 0.0
                zone_id = str(row.get("zone_id", ""))

                # Try both naming schemes
                candidates = [f"{bldgid}.npz"]
                if zone_id:
                    candidates.insert(0, f"{zone_id}_{bldgid}.npz")
                
                # try multiple name combos (there was some confusion earlier)
                found = False
                for name in candidates:
                    npz_path = mask_dir / name
                    if npz_path.exists():
                        with np.load(npz_path) as data:
                            if "mask" in data:
                                mask = data["mask"]
                            elif "arr_0" in data:
                                mask = data["arr_0"]
                            else:
                                raise KeyError(f"'mask' not found in {npz_path.name}")

                            # If there's overlap, the tallest will overwite on the heightmap
                            mask_f = (mask > 0.5).astype(np.float32)
                            candidate = mask_f * height
                            heightmap = np.maximum(heightmap, candidate)

                        found = True
                        break

                if not found:
                    raise FileNotFoundError(f"No matching mask found for building {bldgid}")

            # Build structured grid
            x, y = np.meshgrid(np.arange(canvas_sz), np.arange(canvas_sz))
            z = heightmap
            grid = pv.StructuredGrid()
            grid.points = np.c_[x.ravel(), y.ravel(), z.ravel()]
            grid.dimensions = [canvas_sz, canvas_sz, 1]

            # Color map (there used to be 3 options but it was ugly, so now it's just one)
            colors = np.zeros((canvas_sz, canvas_sz, 3), dtype=np.uint8)
            nonzero_mask = heightmap > 0
            palette = np.array([
                [238, 225, 182],  # cream 
                [238, 225, 182],
                [238, 225, 182],
            ], dtype=np.uint8)
            k = len(palette)
            if nonzero_mask.any():
                choices = np.random.randint(0, k, size=int(nonzero_mask.sum()))
                colors[nonzero_mask] = palette[choices]

            # Green grass..
            colors[~nonzero_mask] = [20, 120, 20] 

            # Render
            plotter = pv.Plotter(off_screen=True)
            plotter.set_background("skyblue")
            plotter.add_mesh(grid, scalars=colors.reshape(-1, 3), rgb=True, show_edges=False)
            plotter.camera.zoom(2)

            # Save
            img_path = img_dir / f"rendered_buildings_{SAMPLE_ID}.png"
            plotter.screenshot(str(img_path))
            plotter.close()
            del plotter
            gc.collect()

        except Exception as e:
            print(f"Failed to render sample {csv_file.name}: {e}")


if __name__ == "__main__":
    canvas_sz = 512

    # inference renders
    height_dir = "outputs/inferred_heights"
    mask_dir = "data/inferred_building_masks"
    img_dir = "images/inferred_renders"
    height_col = "predicted_height_m"

    Path(img_dir).mkdir(parents=True, exist_ok=True)
    render_3d_buildings(height_dir, mask_dir, img_dir, canvas_sz, height_col)

    # zone renders
    # height_dir = "variables/zones"
    # mask_dir = "data/building_masks"
    # img_dir = "images/inferred_renders_zones"
    # height_col = "hgt_median_m"

    # Path(img_dir).mkdir(parents=True, exist_ok=True)
    # render_3d_buildings(height_dir, mask_dir, img_dir, canvas_sz, height_col)
