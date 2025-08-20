###############################################################################################################
# SMALL HELPER USE TO GET FEATURE MIN-MAX FOR NORMALIZATION/DENORMALIZATION
###############################################################################################################

import pandas as pd

# Super simple function to get min/max for features
def get_min_max(csv, features):
    df = pd.read_csv(csv)
    min_max_dict = {
        feat: {
            "min": float(df[feat].min()),
            "max": float(df[feat].max())
        } for feat in features
    }

    return min_max_dict


