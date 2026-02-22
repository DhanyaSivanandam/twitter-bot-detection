import torch
import torch.nn as nn
from torch_geometric.nn import GATConv


class HybridGNN(nn.Module):

    def __init__(self, input_dim, hidden_dim=64, heads=6):
        super(HybridGNN, self).__init__()

        # 🔹 GAT Layer 1
        self.gat1 = GATConv(
            input_dim,
            hidden_dim,
            heads=heads,
            dropout=0.3
        )

        # 🔹 GAT Layer 2
        self.gat2 = GATConv(
            hidden_dim * heads,
            hidden_dim,
            heads=1,
            concat=False,
            dropout=0.3
        )

        # 🔹 Final Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

    def forward(self, x, edge_index):

        x = self.gat1(x, edge_index)
        x = torch.relu(x)

        x = self.gat2(x, edge_index)
        x = torch.relu(x)

        x = self.classifier(x)

        return x