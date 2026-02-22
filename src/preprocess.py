import pandas as pd
import numpy as np
import json

from src.feature_builder import build_features


# =====================================================
# 🔹 LOAD CRESCI DATASET (CSV)
# =====================================================

def load_cresci(csv_path="final_dataset.csv"):

    df = pd.read_csv(csv_path)

    features = []
    labels = []

    for _, row in df.iterrows():

        # Safe extraction (avoid NaN issues)
        followers = float(row.get("followers_count", 0) or 0)
        friends = float(row.get("friends_count", 0) or 0)
        statuses = float(row.get("statuses_count", 0) or 0)

        verified = 1 if str(row.get("verified", "0")).lower() in ["1", "true"] else 0
        default_profile = 1 if str(row.get("default_profile", "0")).lower() in ["1", "true"] else 0

        account_dict = {
            "followers_count": followers,
            "friends_count": friends,
            "statuses_count": statuses,
            "verified": verified,
            "default_profile": default_profile
        }

        feature_vector = build_features(account_dict)
        features.append(feature_vector)

        # Label handling
        label_raw = row.get("label", 0)

        if str(label_raw).lower() in ["bot", "fake", "1"]:
            labels.append(1)
        else:
            labels.append(0)

    return np.array(features), np.array(labels)


# =====================================================
# 🔹 LOAD TWIBOT DATASET (JSON)
# =====================================================

def load_twibot(json_path="train.json"):

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    features = []
    labels = []

    for user in data:

        profile = user.get("profile", {})

        followers = float(profile.get("followers_count", 0) or 0)
        friends = float(profile.get("friends_count", 0) or 0)
        statuses = float(profile.get("statuses_count", 0) or 0)

        verified = 1 if str(profile.get("verified", "False")).lower() == "true" else 0
        default_profile = 1 if str(profile.get("default_profile", "False")).lower() == "true" else 0

        account_dict = {
            "followers_count": followers,
            "friends_count": friends,
            "statuses_count": statuses,
            "verified": verified,
            "default_profile": default_profile
        }

        feature_vector = build_features(account_dict)
        features.append(feature_vector)

        label_raw = user.get("label", 0)

        if str(label_raw).lower() in ["bot", "fake", "1"]:
            labels.append(1)
        else:
            labels.append(0)

    return np.array(features), np.array(labels)


# =====================================================
# 🔹 MASTER FUNCTION
# =====================================================

def load_and_prepare_data():

    X1, y1 = load_cresci("final_dataset.csv")
    X2, y2 = load_twibot("train.json")

    return X1, y1, X2, y2