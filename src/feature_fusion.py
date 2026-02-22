import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib


def fuse_features(X1, y1, X2, y2):

    # Combine datasets (now identical schema)
    X = np.vstack([X1, X2])
    y = np.concatenate([y1, y2])

    # Clean
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Scale
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    joblib.dump(scaler, "saved_scaler.pkl")

    return X, y