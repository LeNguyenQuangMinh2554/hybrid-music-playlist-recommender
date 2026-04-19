"""
Evaluation metrics for the music recommender system.

Metrics implemented
-------------------
1.  Smoothness Score        – mean cosine similarity between consecutive songs
2.  Feature Variance Score  – mean std of each acoustic feature across playlist
3.  Diversity Score         – 1 - mean pairwise similarity (intra-list diversity)
4.  Novelty Score           – avg (1 - popularity_normalised) in playlist
5.  Precision@K             – fraction of recommended songs that were in held-out set
6.  Recall@K                – fraction of held-out songs recovered
7.  Hit Rate@K              – 1 if any held-out song is in top-K
8.  NDCG@K                  – Normalised Discounted Cumulative Gain
9.  Tempo Gradient          – absolute BPM change per transition (lower = smoother)
10. Energy Gradient         – absolute energy change per transition

Usage
-----
    from src.evaluation.metrics import PlaylistEvaluator
    ev = PlaylistEvaluator(songs_df)
    report = ev.evaluate(playlist_df, ground_truth_ids=[...])
    print(report)
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.features.dataset import NORM_FEATURE_COLS, FEATURE_COLS


# ---------------------------------------------------------------------------

class PlaylistEvaluator:

    def __init__(self, songs_df: pd.DataFrame):
        """
        songs_df : full songs catalogue DataFrame (with id, acoustic features,
                   popularity, etc.)
        """
        self.songs_df = songs_df.copy()
        self._max_pop = float(self.songs_df["popularity"].max()) if "popularity" in songs_df.columns else 100.0

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def evaluate(
        self,
        playlist_df: pd.DataFrame,
        ground_truth_ids: Optional[List[int]] = None,
        k: int = 10,
    ) -> dict:
        """
        Compute all metrics for a playlist.

        Parameters
        ----------
        playlist_df       : result of PlaylistGenerator.generate()
        ground_truth_ids  : held-out song ids (for Precision/Recall/NDCG)
        k                 : cutoff for ranking metrics

        Returns
        -------
        dict of metric_name → value
        """
        if playlist_df.empty:
            return {"error": "empty playlist"}

        results = {}

        # acoustic features
        feat_cols = [c for c in NORM_FEATURE_COLS if c in playlist_df.columns]
        if not feat_cols:
            feat_cols = [c for c in FEATURE_COLS if c in playlist_df.columns]

        if feat_cols:
            mat = playlist_df[feat_cols].values.astype(float)

            # Use pre-computed transition_score for smoothness (consistent with generator).
            # ts_transitions = scores for positions 2..N (skip the seed song's dummy 1.0)
            if "transition_score" in playlist_df.columns:
                ts_all = playlist_df["transition_score"].dropna().values
                ts_transitions = ts_all[1:] if len(ts_all) > 1 else ts_all
                results["smoothness_score"] = float(ts_transitions.mean()) if len(ts_transitions) > 0 else 1.0
                results["min_transition"]   = float(ts_transitions.min())  if len(ts_transitions) > 0 else 1.0
                results["mean_transition"]  = float(ts_transitions.mean()) if len(ts_transitions) > 0 else 1.0
            else:
                results["smoothness_score"] = self._smoothness(mat)

            results["feature_variance"]     = self._feature_variance(mat)
            results["diversity_score"]      = self._diversity(mat)
            results["avg_tempo_gradient"]   = self._gradient(playlist_df, "tempo")
            results["avg_energy_gradient"]  = self._gradient(playlist_df, "energy")
            results["avg_valence_gradient"] = self._gradient(playlist_df, "valence")

        if "popularity" in playlist_df.columns:
            results["novelty_score"] = self._novelty(playlist_df)

        # Ranking metrics (if ground truth provided)
        if ground_truth_ids:
            rec_ids = playlist_df["id"].tolist()[:k]
            gt_set = set(ground_truth_ids)
            results["precision_at_k"] = self._precision_at_k(rec_ids, gt_set)
            results["recall_at_k"]    = self._recall_at_k(rec_ids, gt_set)
            results["hit_rate_at_k"]  = self._hit_rate(rec_ids, gt_set)
            results["ndcg_at_k"]      = self._ndcg(rec_ids, gt_set, k)

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_normalize(mat: np.ndarray) -> np.ndarray:
        """
        Min-max normalize each column to [0, 1].
        Handles features of any scale (raw tempo, loudness, etc.) safely.
        """
        col_min = mat.min(axis=0)
        col_max = mat.max(axis=0)
        col_range = np.where(col_max > col_min, col_max - col_min, 1.0)
        return (mat - col_min) / col_range

    # ------------------------------------------------------------------
    # Smoothness metrics
    # ------------------------------------------------------------------

    def _smoothness(self, mat: np.ndarray) -> float:
        """
        Mean transition smoothness = exp(-3 * normalised_euclidean_dist).
        Normalises features to [0,1] first so raw/unnormalised inputs work.
        score in (0, 1]: 1 = identical, ~0.74 @ dist=0.1, ~0.41 @ dist=0.3
        """
        if len(mat) < 2:
            return 1.0
        m = self._safe_normalize(mat)
        scores = [
            float(np.exp(-3.0 * np.linalg.norm(m[i] - m[i + 1])))
            for i in range(len(m) - 1)
        ]
        return float(np.mean(scores))

    def _feature_variance(self, mat: np.ndarray) -> float:
        """Mean standard deviation across all features (lower = more uniform playlist)."""
        return float(np.mean(np.std(mat, axis=0)))

    def _gradient(self, df: pd.DataFrame, col: str) -> float:
        """Mean absolute change of `col` between consecutive songs."""
        if col not in df.columns or len(df) < 2:
            return 0.0
        vals = df[col].values
        return float(np.mean(np.abs(np.diff(vals))))

    # ------------------------------------------------------------------
    # Diversity / Novelty
    # ------------------------------------------------------------------

    def _diversity(self, mat: np.ndarray) -> float:
        """
        Intra-list diversity = mean pairwise normalised Euclidean distance.
        Normalises features to [0,1] first, so result is always in [0, 1].
        Higher = more diverse playlist.
        """
        if len(mat) < 2:
            return 0.0
        m = self._safe_normalize(mat)
        n = len(m)
        total = 0.0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                # Max possible dist for [0,1]^D vectors is sqrt(D)
                total += float(np.linalg.norm(m[i] - m[j])) / np.sqrt(m.shape[1])
                count += 1
        return float(total / count) if count > 0 else 0.0

    def _novelty(self, df: pd.DataFrame) -> float:
        """Average (1 - normalised popularity). Higher = more novel / less mainstream."""
        pop = df["popularity"].values.astype(float) / self._max_pop
        return float(np.mean(1.0 - pop))

    # ------------------------------------------------------------------
    # Ranking metrics
    # ------------------------------------------------------------------

    def _precision_at_k(self, rec_ids: List[int], gt: set) -> float:
        hits = sum(1 for r in rec_ids if r in gt)
        return hits / len(rec_ids) if rec_ids else 0.0

    def _recall_at_k(self, rec_ids: List[int], gt: set) -> float:
        hits = sum(1 for r in rec_ids if r in gt)
        return hits / len(gt) if gt else 0.0

    def _hit_rate(self, rec_ids: List[int], gt: set) -> float:
        return 1.0 if any(r in gt for r in rec_ids) else 0.0

    def _ndcg(self, rec_ids: List[int], gt: set, k: int) -> float:
        dcg = sum(
            1.0 / np.log2(rank + 2)
            for rank, r in enumerate(rec_ids[:k])
            if r in gt
        )
        idcg = sum(1.0 / np.log2(rank + 2) for rank in range(min(len(gt), k)))
        return float(dcg / idcg) if idcg > 0 else 0.0

    # ------------------------------------------------------------------
    # Pretty print
    # ------------------------------------------------------------------

    @staticmethod
    def format_report(metrics: dict) -> str:
        lines = ["┌─────────────────────────────────────────┐",
                 "│  Playlist Evaluation Report              │",
                 "├─────────────────────────────────────────┤"]
        for k, v in metrics.items():
            if isinstance(v, float):
                lines.append(f"│  {k:<30} {v:>6.4f}  │")
            else:
                lines.append(f"│  {k:<30} {str(v):>8}  │")
        lines.append("└─────────────────────────────────────────┘")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline A/B style evaluation
# ---------------------------------------------------------------------------

def leave_one_out_evaluation(
    history_df: pd.DataFrame,
    generator,          # PlaylistGenerator instance
    songs_df: pd.DataFrame,
    n_users: int = 10,
    k: int = 10,
) -> pd.DataFrame:
    """
    Simple leave-one-out offline evaluation.
    For each sampled user:
      - hold out their LAST listened song as ground truth
      - generate a playlist from the second-to-last song
      - compute Precision@K, Recall@K, NDCG@K, Smoothness

    Returns a DataFrame with per-user metrics.
    """
    evaluator = PlaylistEvaluator(songs_df)
    rows = []

    users = history_df["user_id"].unique()
    if len(users) > n_users:
        rng = np.random.default_rng(42)
        users = rng.choice(users, n_users, replace=False)

    for uid in users:
        user_hist = (
            history_df[history_df["user_id"] == uid]
            .sort_values("played_at")
        )
        if len(user_hist) < 3:
            continue

        held_out_id = int(user_hist.iloc[-1]["song_id"])
        seed_id     = int(user_hist.iloc[-2]["song_id"])
        history_ids = user_hist.iloc[:-1]["song_id"].tolist()

        try:
            playlist = generator.generate(
                seed_song_id=seed_id,
                songs_df=songs_df,
                history_song_ids=history_ids,
                playlist_size=k,
            )
            metrics = evaluator.evaluate(playlist, ground_truth_ids=[held_out_id], k=k)
            metrics["user_id"] = uid
            rows.append(metrics)
        except Exception as e:
            rows.append({"user_id": uid, "error": str(e)})

    return pd.DataFrame(rows)
