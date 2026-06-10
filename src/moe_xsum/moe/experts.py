# Feed-forward expert networks used inside the MoE layer.
import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class ExpertDropout(nn.Module):

    def __init__(self, dropout_rate: float = 0.4):
        super().__init__()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, is_expert_layer: bool = False) -> torch.Tensor:
        if is_expert_layer:
            return self.dropout(x)
        else:
            return F.dropout(x, p=0.1, training=self.training)
