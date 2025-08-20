###############################################################################################################
# MAKE NPZ BINARY MASKS FOR BUILDINGS (HEIGHT PIPELINE)
###############################################################################################################

import os
import pandas as pd
import geopandas as gpd
import numpy as np
import pickle
from shapely import wkt
from rasterio.features import rasterize
from tqdm import tqdm

# Config
csv_path = "variables/building_dataset.csv"
out_dir = "data/building_masks"

os.makedirs(out_dir, exist_ok=True)

# Prepare all building shapes
df = pd.read_csv(csv_path, dtype={"sf16_bldgid": str})
df["shape"] = df["shape"].apply(wkt.loads)
gdf = gpd.GeoDataFrame(df, geometry="shape", crs="EPSG:4326")

# Load zone coordinates
zone_coords = pickle.load(open("variables/zones.pkl", "rb"))

# Generate and save building masks
for idx, row in tqdm(gdf.iterrows(), total=len(gdf)):
    try:
        zone_id = str(row["zone_id"])
        bldg_id = row["sf16_bldgid"]
        geometry = row["shape"]

        # sanity check - all zones should be covered in zone_coords, if not something went wrong
        # way before
        if zone_id not in zone_coords:
            raise KeyError(f"Zone {zone_id} not found for building {bldg_id}")

        # lan/lot -> 512x512
        bounds = zone_coords[zone_id]
        transform = [
            (bounds["lon_max"] - bounds["lon_min"]) / 512, 0, bounds["lon_min"],
            0, -(bounds["lat_max"] - bounds["lat_min"]) / 512, bounds["lat_max"]
        ]

        # polygon -> binary mask
        mask = rasterize(
            [(geometry, 1)],
            out_shape=(512, 512),
            transform=transform,
            fill=0,
            dtype=np.uint8
        )

        if mask.sum() == 0:
            raise ValueError(f"{bldg_id} in {zone_id} has no area.")

        # Far too big as npys (150,000+)
        np.savez_compressed(os.path.join(out_dir, f"{zone_id}_{bldg_id}.npz"), mask)

    except Exception as e:
        print("DIDN'T WORK")
        print(f"row: {idx}")
        print(f"bldg_id: {row.get('sf16_bldgid')}")
        print(f"zone_id: {row.get('zone_id')}")
        raise e 
