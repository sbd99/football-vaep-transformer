"""
Transformer-based VAEP model.

Architecture:
- Linear projection of per-action features into d_model dimensions
- Positional encoding (learned)
- N Transformer encoder layers
- CLS token pooled → two binary classification heads (scores / concedes)

The key difference from the baseline: the Transformer explicitly models the
temporal dependencies between the sequence of N preceding actions, rather than
treating them as a flat concatenated feature vector.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score


class ActionSequenceDataset(Dataset):
    def __init__(self, sequences: np.ndarray, scores: np.ndarray, concedes: np.ndarray):
        self.X = torch.tensor(sequences, dtype=torch.float32)
        self.y_scores = torch.tensor(scores, dtype=torch.float32)
        self.y_concedes = torch.tensor(concedes, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_scores[idx], self.y_concedes[idx]


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return x + self.pe(positions)


class VAEPTransformer(nn.Module):
    """
    Transformer encoder that values a football action given its N-action context.

    Args:
        input_dim: number of features per action step
        d_model: transformer hidden dimension
        nhead: number of attention heads
        num_layers: number of encoder layers
        dim_feedforward: feedforward dimension inside each layer
        dropout: dropout rate
        max_seq_len: maximum sequence length (= N_ACTIONS)
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_seq_len: int = 10,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = LearnedPositionalEncoding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Two independent classification heads
        self.scores_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.concedes_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, seq_len, input_dim)
        # Returns raw logits (no sigmoid) — apply sigmoid externally for inference
        x = self.input_proj(x)
        x = self.pos_encoding(x)
        x = self.encoder(x)
        # Pool: use the last token (most recent action)
        x = x[:, -1, :]
        logits_scores = self.scores_head(x).squeeze(-1)
        logits_concedes = self.concedes_head(x).squeeze(-1)
        return logits_scores, logits_concedes


class VAEPTransformerTrainer:
    def __init__(
        self,
        model: VAEPTransformer,
        lr: float = 1e-3,
        device: str = "cpu",
        pos_weight_scores: float = None,
        pos_weight_concedes: float = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        pw_s = torch.tensor([pos_weight_scores], device=device) if pos_weight_scores else None
        pw_c = torch.tensor([pos_weight_concedes], device=device) if pos_weight_concedes else None
        self.criterion_s = nn.BCEWithLogitsLoss(pos_weight=pw_s)
        self.criterion_c = nn.BCEWithLogitsLoss(pos_weight=pw_c)

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        for X, y_s, y_c in loader:
            X, y_s, y_c = X.to(self.device), y_s.to(self.device), y_c.to(self.device)
            self.optimizer.zero_grad()
            logits_s, logits_c = self.model(X)
            loss = self.criterion_s(logits_s, y_s) + self.criterion_c(logits_c, y_c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict:
        self.model.eval()
        all_p_s, all_p_c, all_y_s, all_y_c = [], [], [], []
        for X, y_s, y_c in loader:
            X = X.to(self.device)
            logits_s, logits_c = self.model(X)
            all_p_s.append(torch.sigmoid(logits_s).cpu().numpy())
            all_p_c.append(torch.sigmoid(logits_c).cpu().numpy())
            all_y_s.append(y_s.numpy())
            all_y_c.append(y_c.numpy())

        p_s = np.concatenate(all_p_s)
        p_c = np.concatenate(all_p_c)
        y_s = np.concatenate(all_y_s)
        y_c = np.concatenate(all_y_c)

        return {
            "scores_auc": roc_auc_score(y_s, p_s),
            "concedes_auc": roc_auc_score(y_c, p_c),
            "val_loss": float(
                self.criterion_s(torch.tensor(p_s), torch.tensor(y_s))
                + self.criterion_c(torch.tensor(p_c), torch.tensor(y_c))
            ),
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 20,
    ) -> list[dict]:
        history = []
        best_auc = -1.0
        best_state = None

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            metrics = self.evaluate(val_loader)
            metrics["epoch"] = epoch
            metrics["train_loss"] = train_loss
            history.append(metrics)

            mean_auc = (metrics["scores_auc"] + metrics["concedes_auc"]) / 2
            if mean_auc > best_auc:
                best_auc = mean_auc
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

            print(
                f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
                f"scores_auc={metrics['scores_auc']:.4f} | "
                f"concedes_auc={metrics['concedes_auc']:.4f}"
                + (" *" if mean_auc == best_auc else "")
            )

        # Restore best checkpoint
        self.model.load_state_dict(best_state)
        print(f"\nRestored best model (mean val AUC={best_auc:.4f})")
        return history
