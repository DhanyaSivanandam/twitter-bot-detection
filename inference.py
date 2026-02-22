import torch
import numpy as np
import joblib

from src.feature_builder import build_features
from src.standalone_classifier import StandaloneClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

THRESHOLD = 0.48  # You can tune this
bot_account_1 = {
    "followers_count": 15,
    "friends_count": 6000,
    "statuses_count": 12000,
    "verified": False,
    "default_profile": True
}
bot_account_2 = {
    "followers_count": 40,
    "friends_count": 3000,
    "statuses_count": 25000,
    "verified": False,
    "default_profile": True
}
borderline_account = {
    "followers_count": 250,
    "friends_count": 800,
    "statuses_count": 7000,
    "verified": False,
    "default_profile": False
}
genuine_account_1 = {
    "followers_count": 1200,
    "friends_count": 400,
    "statuses_count": 3500,
    "verified": False,
    "default_profile": False
}
genuine_account_2 = {
    "followers_count": 15000,
    "friends_count": 800,
    "statuses_count": 18000,
    "verified": False,
    "default_profile": False
}
verified_account = {
    "followers_count": 250000,
    "friends_count": 500,
    "statuses_count": 12000,
    "verified": True,
    "default_profile": False
}
low_activity_account = {
    "followers_count": 80,
    "friends_count": 120,
    "statuses_count": 15,
    "verified": False,
    "default_profile": False
}

def predict_account(account_dict):
    """
    Predict whether a new account is bot or genuine.
    """

    # 1️⃣ Build features
    features = build_features(account_dict)

    if features is None:
        raise ValueError("Feature building failed.")

    features = np.array(features, dtype=float).reshape(1, -1)

    # 2️⃣ Load scaler
    scaler = joblib.load("saved_scaler.pkl")
    features = scaler.transform(features)

    # 3️⃣ Load model (IMPORTANT: input_dim must match training)
    model = StandaloneClassifier(input_dim=features.shape[1]).to(DEVICE)
    model.load_state_dict(
        torch.load("saved_standalone.pth", map_location=DEVICE)
    )
    model.eval()

    # 4️⃣ Convert to tensor
    X_tensor = torch.tensor(features, dtype=torch.float32).to(DEVICE)

    # 5️⃣ Predict
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1)

    bot_prob = probs[0][1].item()
    genuine_prob = probs[0][0].item()

    # 6️⃣ Decision
    prediction = "BOT" if bot_prob > THRESHOLD else "GENUINE"

    return {
        "bot_probability": round(bot_prob, 4),
        "genuine_probability": round(genuine_prob, 4),
        "prediction": prediction
    }


# -----------------------------------------------------
# Example Usage
# -----------------------------------------------------

if __name__ == "__main__":

    test_accounts = [
        bot_account_1,
        bot_account_2,
        borderline_account,
        genuine_account_1,
        genuine_account_2,
        verified_account,
        low_activity_account
    ]

    for i, acc in enumerate(test_accounts):
        print(f"\n--- Testing Account {i+1} ---")
        result = predict_account(acc)
        print(result)