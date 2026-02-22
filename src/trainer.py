import torch
import torch.nn as nn


# =====================================================
# AUTOENCODER TRAINING
# =====================================================

def train_autoencoder(model, X, epochs=100, lr=0.001, device="cpu"):

    model = model.to(device)
    X = X.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()

    for epoch in range(epochs):

        reconstructed = model(X)
        loss = criterion(reconstructed, X)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Autoencoder Epoch [{epoch+1}/{epochs}] | Loss: {loss.item():.4f}")

    return model


# =====================================================
# HYBRID GNN TRAINING
# =====================================================

def train_hybrid(model, encoder, X, y, edge_index,
                 epochs=40, lr=0.0005, device="cpu"):

    model = model.to(device)
    encoder = encoder.to(device)

    X = X.to(device)
    y = y.to(device)
    edge_index = edge_index.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(epochs):

        with torch.no_grad():
            latent = encoder(X)

        output = model(latent, edge_index)
        loss = criterion(output, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Hybrid Epoch [{epoch+1}/{epochs}] | Loss: {loss.item():.4f}")

    return model