"""
Sequential Recommendation using GRU (Gated Recurrent Unit).

Architecture
------------
input → Embedding layer (song acoustic features) → GRU → Linear → output logits

The model learns to predict the *next song* given a sequence of recent plays,
capturing temporal patterns in listening behaviour.

Classes
-------
SequenceDataset   : PyTorch Dataset for sliding-window sequences
GRURecommender    : GRU-based next-song predictor (PyTorch nn.Module)
SequentialTrainer : trains & evaluates the GRU model
SequentialPredictor : loads a trained model and produces recommendations
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.features.dataset import NORM_FEATURE_COLS

MODEL_DIR = Path(__file__).parent.parent.parent / "data" / "processed"
MODEL_PATH = MODEL_DIR / "gru_model.pt"
VOCAB_PATH = MODEL_DIR / "song_index.pkl"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SequenceDataset(Dataset):
    """
    Sliding-window dataset.
    Each sample: (sequence of song_indices of length `seq_len`,
                  next song_index as label)
    """

    def __init__(
        self,
        sequences: List[List[int]],
        seq_len: int = 10,
    ):
        self.seq_len = seq_len
        self.samples: List[Tuple[List[int], int]] = []

        for seq in sequences:
            if len(seq) < seq_len + 1:
                continue
            for i in range(len(seq) - seq_len):
                x = seq[i : i + seq_len]
                y = seq[i + seq_len]
                self.samples.append((x, y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GRURecommender(nn.Module):
    """
    GRU-based sequential recommender.

    Embedding: each song → dense vector (embedding_dim)
    GRU:       processes sequence → hidden state
    FC:        hidden state → logits over vocabulary (all songs)
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len)
        emb = self.dropout(self.embedding(x))          # (batch, seq_len, emb_dim)
        out, _ = self.gru(emb)                          # (batch, seq_len, hidden)
        last = out[:, -1, :]                            # last step: (batch, hidden)
        logits = self.fc(self.dropout(last))             # (batch, vocab_size)
        return logits


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class SequentialTrainer:
    """Train the GRU recommender on user listening history."""

    def __init__(
        self,
        history_df: pd.DataFrame,
        seq_len: int = 10,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        lr: float = 1e-3,
        epochs: int = 20,
        batch_size: int = 256,
        device: str = "cpu",
    ):
        self.seq_len = seq_len
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")

        # Build vocabulary: song_id (DB) → index
        all_ids = history_df["song_id"].unique().tolist()
        self.song2idx = {sid: i + 1 for i, sid in enumerate(all_ids)}  # 0 = padding
        self.idx2song = {v: k for k, v in self.song2idx.items()}
        self.vocab_size = len(self.song2idx) + 1

        # Build per-user sequences
        seqs = (
            history_df.sort_values(["user_id", "played_at"])
            .groupby("user_id")["song_id"]
            .apply(lambda ids: [self.song2idx[s] for s in ids if s in self.song2idx])
            .tolist()
        )

        dataset = SequenceDataset(seqs, seq_len=seq_len)
        # Auto-scale batch size to avoid empty DataLoader
        effective_bs = min(batch_size, max(1, len(dataset) // 2))
        self.loader = DataLoader(dataset, batch_size=effective_bs, shuffle=True, drop_last=False)

        self.model = GRURecommender(
            vocab_size=self.vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=5, gamma=0.5)

    def train(self, verbose: bool = True) -> list[float]:
        losses = []
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            total_loss = 0.0
            for x_batch, y_batch in self.loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(x_batch)
                loss = self.criterion(logits, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                total_loss += loss.item()
            avg = total_loss / max(len(self.loader), 1)
            losses.append(avg)
            self.scheduler.step()  # Called after optimizer.step() — correct order
            if verbose:
                print(f"  Epoch {epoch}/{self.epochs}  loss={avg:.4f}")
        return losses

    def save(self, model_path: Path = MODEL_PATH, vocab_path: Path = VOCAB_PATH) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), model_path)
        with open(vocab_path, "wb") as f:
            pickle.dump({"song2idx": self.song2idx, "idx2song": self.idx2song,
                         "vocab_size": self.vocab_size, "seq_len": self.seq_len,
                         "hidden_dim": self.model.gru.hidden_size,
                         "embedding_dim": self.model.embedding.embedding_dim,
                         "num_layers": self.model.gru.num_layers}, f)
        print(f"[GRU] Model saved -> {model_path}")


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class SequentialPredictor:
    """Load a trained GRU model and produce next-song recommendations."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        vocab_path: Path = VOCAB_PATH,
        device: str = "cpu",
    ):
        if not model_path.exists() or not vocab_path.exists():
            raise FileNotFoundError(
                "Trained model not found. Run train_sequential() first."
            )
        with open(vocab_path, "rb") as f:
            meta = pickle.load(f)

        self.song2idx: dict = meta["song2idx"]
        self.idx2song: dict = meta["idx2song"]
        self.seq_len: int = meta["seq_len"]
        self.vocab_size: int = meta["vocab_size"]
        self.device = torch.device(device)

        self.model = GRURecommender(
            vocab_size=self.vocab_size,
            embedding_dim=meta["embedding_dim"],
            hidden_dim=meta["hidden_dim"],
            num_layers=meta["num_layers"],
        ).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()

    def predict(
        self,
        recent_song_ids: List[int],
        top_k: int = 20,
        exclude_ids: Optional[List[int]] = None,
    ) -> List[int]:
        """
        Given the `recent_song_ids` (DB ids), return top-K predicted next songs.

        Parameters
        ----------
        recent_song_ids : list of DB song ids (most recent last)
        top_k           : how many candidates to return
        exclude_ids     : DB song ids to exclude from output

        Returns
        -------
        list of DB song ids (predicted candidates, best first)
        """
        exclude_set = set(exclude_ids or [])

        # Map to indices; use only known songs
        idxs = [self.song2idx[s] for s in recent_song_ids if s in self.song2idx]
        if not idxs:
            return []

        # Pad or trim to seq_len
        if len(idxs) < self.seq_len:
            idxs = [0] * (self.seq_len - len(idxs)) + idxs
        else:
            idxs = idxs[-self.seq_len:]

        x = torch.tensor([idxs], dtype=torch.long).to(self.device)
        with torch.no_grad():
            logits = self.model(x)[0]  # (vocab_size,)
            probs = torch.softmax(logits, dim=-1)

        probs_np = probs.cpu().numpy()

        # Get sorted indices (descending probability)
        sorted_vocab_idxs = np.argsort(probs_np)[::-1]

        results = []
        for vi in sorted_vocab_idxs:
            if vi == 0:
                continue  # skip padding
            db_id = self.idx2song.get(int(vi))
            if db_id is None:
                continue
            if db_id in exclude_set:
                continue
            results.append(db_id)
            if len(results) >= top_k:
                break

        return results


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def train_sequential(history_df: pd.DataFrame, epochs: int = 20, **kwargs) -> SequentialPredictor:
    """Train and save the GRU model; return a ready-to-use predictor."""
    print(f"[GRU] Training on {len(history_df):,} history records …")
    trainer = SequentialTrainer(history_df, epochs=epochs, **kwargs)
    losses = trainer.train(verbose=True)
    trainer.save()
    print(f"[GRU] Final loss: {losses[-1]:.4f}")
    return SequentialPredictor()
