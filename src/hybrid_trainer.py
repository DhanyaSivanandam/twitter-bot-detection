import torch

def train_hybrid(model, encoder, X, y, edge_index, epochs, lr):

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    class_counts = torch.bincount(y)
    weights = 1.0 / class_counts.float()
    weights = weights / weights.sum()

    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    for epoch in range(epochs):

        optimizer.zero_grad()

        with torch.no_grad():
            z = encoder(X)

        outputs = model(z, edge_index)

        loss = loss_fn(outputs, y)
        loss.backward()
        optimizer.step()

        print(f"Hybrid Epoch {epoch+1}, Loss {loss.item():.4f}")