import shap
import torch

def explain(model, encoder, X_sample):
    with torch.no_grad():
        z = encoder(X_sample)

    explainer = shap.DeepExplainer(model, z)
    shap_values = explainer.shap_values(z)
    shap.summary_plot(shap_values, z.numpy())