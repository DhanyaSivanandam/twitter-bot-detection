import torch
import numpy as np
from src.standalone_classifier import StandaloneClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_single_account(input_features):

    X = np.array(input_features, dtype=float).reshape(1, -1)

    model = StandaloneClassifier(input_dim=7).to(DEVICE)
    model.load_state_dict(torch.load("saved_standalone.pth", map_location=DEVICE))
    model.eval()

    X_tensor = torch.tensor(X, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1)

    print("\nRaw probabilities:", probs.cpu().numpy())

    prediction = torch.argmax(probs, dim=1).item()

    label = "🚨 BOT ACCOUNT" if prediction == 1 else "✅ GENUINE ACCOUNT"
    confidence = probs[0][prediction].item() * 100

    print("\nPrediction:", label)
    print(f"Confidence: {confidence:.2f}%\n")


# THIS PART ONLY RUNS WHEN YOU EXECUTE test_account DIRECTLY
if __name__ == "__main__":

    real_data = np.load("train_original.npy")

    for i in range(5):
        print("\nTesting sample", i)
        predict_single_account(real_data[i])
