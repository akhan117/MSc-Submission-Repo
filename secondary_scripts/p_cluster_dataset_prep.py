###############################################################################################################
# BUILDING CLUSTERING SCRIPT (PLACEMENT PIPELINE)
###############################################################################################################

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely import wkt
from shapely.ops import unary_union
from scipy.spatial import cKDTree
import rasterio.features as rft
from tqdm import tqdm

from misc_npy_images import plot_and_save_npy_images

# config
src_csv = Path("variables") / "building_dataset.csv"
id_col = "sf16_bldgid"

# params
max_radius_m = 150            
max_neighbors = 100            
min_polygons = 50     
min_building_pixels = 1000  

# convenience
pix_res = 500.0 / 512       
half_side = 500.0 / 2               


out_dir = Path("data/cluster_masks")
csv_dir = Path("data/cluster_members")
out_dir.mkdir(parents=True, exist_ok=True)
csv_dir.mkdir(parents=True, exist_ok=True)

# helpers
def merge_polys(polys):
    # merge polygons into one
    # try shapely union_all (newer), else fallback to unary_union
    try:
        from shapely import union_all
        return union_all(polys)
    except ImportError:
        return unary_union(polys)


def polys_to_mask_fixed(polys, size=512):
    # merge all polys first
    merged = merge_polys(polys)
    if merged.is_empty:
        return np.zeros((size, size), dtype=np.uint8)

    # square around centroid
    cx, cy = merged.centroid.coords[0]
    xmin, ymin = cx - half_side, cy - half_side
    xmax, ymax = cx + half_side, cy + half_side

    # affine transform: pixels -> coords
    transform = rft.Affine(
        pix_res, 0, xmin,
        0, -pix_res, ymax
    )

    # rasterize polygon into mask [0,1]
    mask = rft.rasterize(
        [(merged, 1)],
        out_shape=(size, size),
        transform=transform,
        dtype=np.uint8
    )
    return mask


def main():
    print("• Loading CSV …")
    # load everything so we have all columns for CSV output
    df = pd.read_csv(src_csv)
    # parse WKT
    df["shape"] = df["shape"].apply(wkt.loads)

    # project to metric CRS for distance & offsets
    gdf = gpd.GeoDataFrame(df, geometry="shape", crs="EPSG:4326").to_crs("EPSG:32610")

    # centroids in metres (for KDTree)
    centroids = np.column_stack((gdf.geometry.centroid.x, gdf.geometry.centroid.y))
    N = len(gdf)                  # number of buildings
    tree = cKDTree(centroids)     # spatial index for neighbour search - this is a speed optimization

    # must keep track for loop
    visited = np.zeros(N, dtype=bool)
    cluster_id = -np.ones(N, dtype=int)
    cid = 0

    print("Clustering...")
    for i in tqdm(range(N)):
        # skip if already assigned to a cluster
        if visited[i]:
            continue

        # neighbours within max_radius_m
        neigh_idxs = tree.query_ball_point(centroids[i], r=max_radius_m)
        # drop self + already visited
        neigh_idxs = [idx for idx in neigh_idxs if idx != i and not visited[idx]]

        # cap to max_neighbors closest
        if neigh_idxs:
            dists = np.linalg.norm(centroids[neigh_idxs] - centroids[i], axis=1)
            order = np.argsort(dists)[:max_neighbors]
            neigh_idxs = [neigh_idxs[k] for k in order]

        # proposed group
        group = [i] + neigh_idxs
        visited[group] = True

        # skip tiny groups
        if len(group) < min_polygons:
            continue

        # render fixed-scale mask around group centroid
        mask = polys_to_mask_fixed(gdf.geometry.iloc[group])
        # skip visually tiny clusters (by pixel count)
        if mask.sum() < min_building_pixels:
            continue

        # record cluster assignment
        cluster_id[group] = cid

        # save mask
        mask_path = out_dir / f"cluster_{cid:05d}.npy"
        np.save(mask_path, mask)

        # compute cluster centroid (in metric CRS)
        cluster_poly = merge_polys(gdf.geometry.iloc[group])
        cx, cy       = cluster_poly.centroid.x, cluster_poly.centroid.y

        # per-cluster CSV with offsets (dx, dy in metres)
        members = gdf.iloc[group].copy()
        members = members.reset_index(drop=True)

        # this all has to be saved for reconstruction later
        members_df = pd.DataFrame({
            "sf16_bldgid": members[id_col],
            "shape": members["shape"],
            "dx": members.geometry.centroid.x - cx,
            "dy": members.geometry.centroid.y - cy,
            "hgt_median_m": members["hgt_median_m"],
            "zone_id": members["zone_id"],
            "n_vertices": members["n_vertices"],
            "nbrs30m": members["nbrs30m"],
            "area": members["area"],
            "perimeter": members["perimeter"],
            "compactness": members["compactness"],
            "hgt_log": members["hgt_log"],
        })

        # write CSV
        csv_path = csv_dir / f"cluster_{cid:05d}.csv"
        members_df.to_csv(csv_path, index=False)
        cid += 1

    print(f"{cid} clusters saved in {csv_dir.resolve()}")

if __name__ == "__main__":
    main()
    plot_and_save_npy_images(out_dir, "images/cluster_masks", cmap="gray", vmin=0, vmax=1)
