###############################################################################################################
# INFER HEIGHTS USING PRETRAINED CNN.
###############################################################################################################

import torch
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader

from h_dataset import BuildingDataset
from h_model import BuildingHeightCNN

# config
placement_dir = Path("variables/inferred_placements")
build_dir = "data/inferred_building_masks"
zone_dir = "data/inferred_zone_masks"
ckpt_path = "checkpoints/building_height_mse.pth"
out_dir = Path("outputs/inferred_heights")
batch_size = 4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    out_dir.mkdir(parents=True, exist_ok=True)

    # load checkpoint, model, and min/max ranges for override
    ckpt = torch.load(ckpt_path, map_location=device)
    min_max = ckpt["min_max"]
    log_min = min_max["hgt_log"]["min"]
    log_max = min_max["hgt_log"]["max"]

    model = BuildingHeightCNN().to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    # Undo normalisation and convert log to meters
    def unnormalize_to_meters(norm_log: torch.Tensor) -> torch.Tensor:
        h_log = norm_log * (log_max - log_min) + log_min
        return torch.expm1(h_log)

    # loop over each inferred placement CSV (From the placement pipeline)
    csv_files = sorted(placement_dir.glob("inferred_placements_*.csv"))
    for csv_path in csv_files:

        ds = BuildingDataset(csv_path, build_dir, zone_dir, min_max_override=min_max)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

        # Typical stuff
        results = []
        predictions = []
        with torch.no_grad():
            for z_masks, feats, _, raw_h, b_ids in loader:
                pred_norm_log, _ = model(z_masks.to(device), feats.to(device))
                # Unnormalise and convert to meters
                pred_m = unnormalize_to_meters(pred_norm_log).cpu().numpy()
                raw_m  = raw_h.numpy()

                # for every building, store the original and predicted heights - 
                # the original height does not really matter for inferred placements
                # but was just used to check if there was anything crazy happening
                for i, pid in enumerate(b_ids):
                    idx = ds.df.index[ds.df["sf16_bldgid"] == pid]
                    if len(idx) == 0:
                        continue
                    row = ds.df.loc[idx[0]].copy()
                    row["predicted_height_m"] = float(pred_m[i])
                    row["actual_height_m"]    = float(raw_m[i])
                    row["error_m"]            = abs(row["predicted_height_m"] - row["actual_height_m"])
                    results.append(row)
                    predictions.append(float(pred_m[i]))

        # Save the outputs keeping all relevant columns for 3D rendering
        sample_id = csv_path.stem.split("_")[-1]
        out_csv = out_dir / f"inferred_heights_{sample_id}.csv"

        if results:
            df_out = pd.DataFrame(results)
            df_out.to_csv(out_csv, index=False)
            print(f"{out_csv.name}")


if __name__ == "__main__":
    main()
