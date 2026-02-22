import torch
from sklearn.metrics import classification_report


def evaluate_hybrid(model, encoder, X_test, y_test, edge_index, device="cpu"):

    model = model.to(device)
    encoder = encoder.to(device)

    X_test = X_test.to(device)
    y_test = y_test.to(device)
    edge_index = edge_index.to(device)

    model.eval()

    with torch.no_grad():
        latent = encoder(X_test)
        output = model(latent, edge_index)

        predictions = torch.argmax(output, dim=1)

    print(classification_report(
        y_test.cpu().numpy(),
        predictions.cpu().numpy()
    ))