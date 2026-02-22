import torch
import numpy as np
from sklearn.model_selection import train_test_split

# Project imports
from src.preprocess import load_and_prepare_data
from src.feature_fusion import fuse_features
from src.autoencoder import Autoencoder
from src.hybrid_model import HybridGNN
from src.standalone_classifier import StandaloneClassifier
from src.graph_builder import build_knn_graph
from src.trainer import train_autoencoder, train_hybrid
from src.hybrid_evaluator import evaluate_hybrid
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


# =====================================================
# DEVICE
# =====================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n🚀 Using device: {DEVICE}\n")


# =====================================================
# LOAD DATA
# =====================================================

X1, y1, X2, y2 = load_and_prepare_data()
X, y = fuse_features(X1, y1, X2, y2)
print("FINAL FEATURE COUNT:", X.shape[1])
print(f"✅ Combined Dataset Shape: {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
X_test = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

print(f"✅ Train Size: {X_train.shape}")
print(f"✅ Test Size: {X_test.shape}")
np.save("train_original.npy", X_train.cpu().numpy())
print("First training label:", y_train[0].item())
# Save original train features and labels for testing
np.save("train_original.npy", X_train.numpy())
np
print("FINAL FEATURE COUNT:", X.shape[1])
# =====================================================
# AUTOENCODER
# =====================================================

input_dim = X_train.shape[1]
latent_dim = 32

autoencoder = Autoencoder(input_dim=input_dim, latent_dim=latent_dim)

train_autoencoder(
    model=autoencoder,
    X=X_train,
    epochs=120,
    lr=0.001,
    device=DEVICE
)

print("\n✅ Autoencoder Training Complete\n")


# =====================================================
# STANDALONE CLASSIFIER (ON ORIGINAL FEATURES)
# =====================================================

print("🔹 Training Standalone Classifier...\n")

standalone_model = StandaloneClassifier(input_dim=input_dim).to(DEVICE)

optimizer_cls = torch.optim.Adam(standalone_model.parameters(), lr=0.003)


class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train.numpy()),
    y=y_train.numpy()
)

class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

criterion_cls= torch.nn.CrossEntropyLoss(weight=class_weights)

for epoch in range(60):

    standalone_model.train()

    outputs = standalone_model(X_train)
    loss = criterion_cls(outputs, y_train)

    optimizer_cls.zero_grad()
    loss.backward()
    optimizer_cls.step()

    print(f"Standalone Epoch [{epoch+1}/60] | Loss: {loss.item():.4f}")
standalone_model.eval()

with torch.no_grad():
    test_logits = standalone_model(X_test)
    test_probs = torch.softmax(test_logits, dim=1)
    test_preds = torch.argmax(test_probs, dim=1)

accuracy = (test_preds == y_test).float().mean()
print("Standalone Test Accuracy:", accuracy.item())
print("\n✅ Standalone Classifier Training Complete\n")


# =====================================================
# BUILD LATENT GRAPH
# =====================================================

print("🔹 Building KNN Graphs on Latent Space...\n")

with torch.no_grad():
    latent_train = autoencoder.encoder(X_train).cpu().numpy()
    latent_test = autoencoder.encoder(X_test).cpu().numpy()

edge_index_train = build_knn_graph(latent_train, k=9).to(DEVICE)
edge_index_test = build_knn_graph(latent_test, k=9).to(DEVICE)


# =====================================================
# HYBRID GNN
# =====================================================

print("🔹 Training Hybrid GNN...\n")

hybrid_model = HybridGNN(input_dim=latent_dim)

train_hybrid(
    model=hybrid_model,
    encoder=autoencoder.encoder,
    X=X_train,
    y=y_train,
    edge_index=edge_index_train,
    epochs=40,
    lr=0.0005,
    device=DEVICE
)

print("\n✅ Hybrid Training Complete\n")


# =====================================================
# EVALUATION
# =====================================================

print("📊 Evaluation on Test Set:\n")

evaluate_hybrid(
    model=hybrid_model,
    encoder=autoencoder.encoder,
    X_test=X_test,
    y_test=y_test,
    edge_index=edge_index_test,
    device=DEVICE
)

print("Class distribution:", np.bincount(y))


# =====================================================
# SAVE MODELS
# =====================================================

torch.save(autoencoder.state_dict(), "saved_autoencoder.pth")
torch.save(hybrid_model.state_dict(), "saved_hybrid.pth")
torch.save(standalone_model.state_dict(), "saved_standalone.pth")

print("\n💾 Models Saved Successfully\n")
if __name__ == "__main__":

    # Load a real sample from training distribution
   

    data = np.load("train_latent.npy")

   