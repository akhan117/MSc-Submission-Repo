###############################################################################################################
# INFER PLACEMENTS USING PRETRAINED MODEL
###############################################################################################################

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from shapely import wkt
from shapely.geometry import Polygon, MultiPolygon
from rasterio.features import rasterize
from affine import Affine

from p_models import TemplateGen

# config
checkpoint = "checkpoints/checkpoint_p.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

# number of samples to generate
num_samples = 1000

# convenience
out = 512         
half_side = 500.0 / 2.0

# Inputs
cluster_mem_dir = Path("data/cluster_members")
bmask_root = Path("data/inferred_building_masks")
zmask_root = Path("data/inferred_zone_masks")

# outputs
img_dir = Path("images/placement_output")
csv_dir_raw = Path("outputs/p_infer_params")        
csv_dir_filt = Path("variables/inferred_placements")  


# Load G checkpoint
def load_generator():
    # load checkpoint dict (weights + hyperparams + maybe bank)
    ckpt = torch.load(checkpoint, map_location=device)

    # get template bank (stored in ckpt or rebuild if missing/old format)
    bank = ckpt.get("bank")
    if not isinstance(bank, list):
        from p_dataset import build_template_bank
        bank = build_template_bank(device=device)

    # rebuild generator with saved hyperparams
    G = TemplateGen(
        bank,
        K=ckpt["K"],
        latent_dim=ckpt["latent_dim"],
        hidden_dim=ckpt["hidden_dim"],
    ).to(device)

    # load weights, force strict match
    G.load_state_dict(ckpt["weights"], strict=True)
    G.eval()  

    # return generator + latent_dim (needed for sampling)
    return G, ckpt["latent_dim"]

# Obtain random clusters
def sample_ids(B: int, K: int, N: int, device):
    return torch.stack([torch.randperm(N, device=device)[:K] for _ in range(B)])

# map builing onto the canvas
def transform_ring_to_canvas(ring_xy_m, dx_m, dy_m, tx_norm, ty_norm, theta):

    # Find centroid of the ring, then apply offset
    cx, cy = ring_xy_m[:, 0].mean(), ring_xy_m[:, 1].mean()
    x_local, y_local = ring_xy_m[:, 0] - cx, ring_xy_m[:, 1] - cy
    x_rel, y_rel = x_local + dx_m, y_local + dy_m

    # meters -> norm
    u_src =  x_rel / half_side
    v_src = -y_rel / half_side
    c, s = math.cos(theta), math.sin(theta)
    du, dv = u_src - tx_norm, v_src - ty_norm

    # Rotate by Theta
    u_out =  c * du - s * dv
    v_out =  s * du + c * dv

    # norm -> pixels
    x_px = (u_out * 0.5 + 0.5) * (out - 1)
    y_px = (v_out * 0.5 + 0.5) * (out - 1)
    return np.stack([x_px, y_px], axis=1)

# transform_ring_to_canvas for entire cluster
def transform_geometry(geom, dx_m, dy_m, tx, ty, th):
    if isinstance(geom, Polygon):
        ext = transform_ring_to_canvas(np.asarray(geom.exterior.coords), dx_m, dy_m, tx, ty, th)
        holes = [transform_ring_to_canvas(np.asarray(r.coords), dx_m, dy_m, tx, ty, th)
                 for r in geom.interiors]
        return Polygon(ext, holes)
    
    if isinstance(geom, MultiPolygon):
        polys = []
        for p in geom.geoms:
            ext = transform_ring_to_canvas(np.asarray(p.exterior.coords), dx_m, dy_m, tx, ty, th)
            holes = [transform_ring_to_canvas(np.asarray(r.coords), dx_m, dy_m, tx, ty, th)
                     for r in p.interiors]
            polys.append(Polygon(ext, holes))
        return MultiPolygon(polys)
    return None

# Vector to pixel mask
def rasterize_shapes_px(shapes, out_shape=(out, out)):
    return rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=Affine(1, 0, 0, 0, 1, 0),
        fill=0,
        default_value=1,
        dtype=np.uint8,
    )


def main():
    for d in (img_dir, csv_dir_raw, csv_dir_filt, bmask_root, zmask_root):
        d.mkdir(parents=True, exist_ok=True)

    # Load generator, make canvas
    G, latent_dim = load_generator()
    bank_size, K = G.bank_masks.shape[0], G.K
    canvas_rect = Polygon([(0, 0), (out - 1, 0), (out - 1, out - 1), (0, out - 1)])

    for i in range(num_samples):
        # Generate placements
        z = torch.randn(1, latent_dim, device=device)
        ids = sample_ids(1, K, bank_size, device)
        with torch.no_grad():
            canvas, stamps, placements = G(z, ids, need_meta=True)

        # generator model gives us what we need to make this list
        df = pd.DataFrame(placements)

        # Transform buildings onto canvas
        shapes_px, per_build_px, kept_idx = [], [], []
        for idx, row in df.iterrows():
            try:
                geom = wkt.loads(row["shape"])
            except Exception:
                continue
            geom_px = transform_geometry(
                geom,
                float(row["dx"]), float(row["dy"]),
                float(row["tx_norm"]), float(row["ty_norm"]),
                float(row["theta"]),
            )

            # skip invalid or if not on canvas
            if geom_px is None or geom_px.is_empty or not canvas_rect.covers(geom_px):
                continue
            shapes_px.append((geom_px, 1))

            # prefix building id with sample index here
            original_id = str(row["sf16_bldgid"])
            pref_id = f"{i}_{original_id}"
            per_build_px.append((pref_id, geom_px))
            kept_idx.append(idx)

        # rasterize the shapes to a mask
        zmask = rasterize_shapes_px(shapes_px) if shapes_px else np.zeros((out, out), np.uint8)
        np.save(zmask_root / f"{i}.npy", zmask)

        # per building as npz, otherwise too large
        for pref_id, geom_px in per_build_px:
            mask_i = rasterize_shapes_px([(geom_px, 1)])
            np.savez_compressed(bmask_root / f"{pref_id}.npz", mask=mask_i)

        # save the kept buildings only
        if len(df):
            kept = df.loc[kept_idx].copy()
        else:
            kept = df.copy()
        kept["zone_id"] = int(i)
        if "sf16_bldgid" in kept.columns:
            kept["sf16_bldgid"] = kept["sf16_bldgid"].astype(str).map(lambda x: f"{i}_{x}")
        kept.to_csv(csv_dir_filt / f"inferred_placements_{i}.csv", index=False)

        # save image 
        canvas_np = (canvas[0, 0].detach().cpu().numpy() > 0.5).astype(int)
        plt.figure(figsize=(6, 6))
        plt.imshow(canvas_np, cmap="gray", vmin=0, vmax=1)
        plt.axis("off")
        plt.savefig(img_dir / f"inferred_canvas_{i}.png", dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close()

        print(f"[{i}] stamps={int(stamps.item())}/{K} | kept={len(per_build_px)}")

if __name__ == "__main__":
    main()
