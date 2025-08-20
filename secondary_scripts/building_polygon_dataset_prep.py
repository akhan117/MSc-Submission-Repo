###############################################################################################################
# PREPARE BUILDING DATASET
###############################################################################################################

import pandas as pd
import geopandas as gpd
from shapely import wkt, geometry
from shapely.geometry import Polygon, MultiPolygon
from sklearn.neighbors import BallTree
import numpy as np
import pickle

# load bulding dataset
df = pd.read_csv("variables/Building_Footprints_backup.csv", dtype={"sf16_bldgid": str})
subset = df[["sf16_bldgid", "hgt_median_m", "shape"]].copy()
initial_count = len(subset)


# parse geometries
subset["shape"] = subset["shape"].apply(wkt.loads)
gdf = gpd.GeoDataFrame(subset, geometry="shape", crs="EPSG:4326")

# vertices count function
def vertex_count(geom):
    if isinstance(geom, Polygon):
        return len(geom.exterior.coords)
    elif isinstance(geom, MultiPolygon):
        return sum(len(poly.exterior.coords) for poly in geom.geoms)
    return 0

gdf["n_vertices"] = gdf.geometry.apply(vertex_count)

# neighbors within 30m
gdf_proj = gdf.to_crs(gdf.estimate_utm_crs())
centroids = gdf_proj.geometry.centroid
coords = np.vstack([centroids.x, centroids.y]).T

# balltree stores so can search instead of brute force
tree = BallTree(coords, metric="euclidean")
idx_lists = tree.query_radius(coords, r=30)
gdf["nbrs30m"] = [len(idxs) - 1 for idxs in idx_lists]

# area, perimeter, compactness
gdf_proj["area"] = gdf_proj.geometry.area
gdf_proj["perimeter"] = gdf_proj.geometry.length
gdf_proj["compactness"] = gdf_proj["area"] / (gdf_proj["perimeter"] ** 2 + 1e-6)
gdf["area"] = gdf_proj["area"]
gdf["perimeter"] = gdf_proj["perimeter"]
gdf["compactness"] = gdf_proj["compactness"]

# filter outliers
before_outlier = len(gdf)
for col in ["perimeter", "n_vertices", "area", "compactness"]:
    prev_len = len(gdf)
    low, high = gdf[col].quantile([0.01, 0.99])
    gdf = gdf[(gdf[col] > low) & (gdf[col] < high)]
    print(f"Filtered {prev_len - len(gdf)} by {col}")
print(f"Total filtered: {before_outlier - len(gdf)}")

# heights filter - not currently used
before_height = len(gdf)
gdf = gdf[gdf["hgt_median_m"] >= 0]
print(f"Filtered {before_height - len(gdf)} with height < 0 m")
print(f"Height variance: {gdf['hgt_median_m'].var():.2f} m²")

# log height to improve distribution
gdf["hgt_log"] = np.log1p(gdf["hgt_median_m"])

# assign zone IDs based on bounding boxes vs centroids
with open("variables/zones.pkl", "rb") as f:
    zone_dict = pickle.load(f)

def find_zone_id(lon, lat):
    for zone_id, bbox in zone_dict.items():
        if bbox["lon_min"] <= lon <= bbox["lon_max"] and bbox["lat_min"] <= lat <= bbox["lat_max"]:
            return zone_id
    return None

gdf["lon"] = gdf.geometry.centroid.x
gdf["lat"] = gdf.geometry.centroid.y
gdf["zone_id"] = gdf.apply(lambda r: find_zone_id(r["lon"], r["lat"]), axis=1)

# save the final dataset
final_count = len(gdf)
print(f"\nTotal input: {initial_count}")
print(f"Final size: {final_count} (filtered {initial_count - final_count})")
gdf.to_csv("variables/building_dataset.csv", index=False)
print("variables/building_dataset.csv")
