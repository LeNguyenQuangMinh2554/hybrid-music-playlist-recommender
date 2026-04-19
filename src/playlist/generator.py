"""
Playlist generator — Hybrid Recommender + Smoothing Transition Logic.

Pipeline
--------
1.  Sequential model (GRU)  →  candidate song pool (broad, context-aware)
2.  Content-based model     →  re-score / expand candidates by acoustic similarity
3.  Smoothing               →  greedy nearest-neighbour ordering so that adjacent
                                songs minimise acoustic feature variance
4.  DB persistence          →  save playlist to MySQL

Algorithm detail (Smoothing)
----------------------------
Given a set of N candidate songs, we build a playlist of length K using a
greedy nearest-neighbour approach seeded by the current playing song:

    playlist = [seed_song]
    remaining = candidates - {seed_song}
    while len(playlist) < K and remaining:
        next_song = argmax cosine_similarity(playlist[-1], s) for s in remaining
        playlist.append(next_song)
        remaining.remove(next_song)

This is O(K·N) and produces a locally optimal "smooth" ordering.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.features.dataset import NORM_FEATURE_COLS, FEATURE_COLS
from src.models.content_based import ContentBasedRecommender
from src.models.sequential import SequentialPredictor, MODEL_PATH, VOCAB_PATH


# ---------------------------------------------------------------------------

class PlaylistGenerator:
    """
    Hybrid playlist generator:
      - Uses GRUPredictor for sequential context (if model is trained)
      - Uses ContentBasedRecommender for acoustic similarity
      - Applies greedy smoothing to order the final playlist
    """

    def __init__(
        self,
        cb_recommender: ContentBasedRecommender,
        seq_predictor: Optional[SequentialPredictor] = None,
        alpha: float = 0.6,   # weight for CB score; (1-alpha) for sequential score
    ):
        self.cb = cb_recommender
        self.seq = seq_predictor
        self.alpha = alpha

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        seed_song_id: int,
        songs_df: pd.DataFrame,
        history_song_ids: Optional[List[int]] = None,
        playlist_size: int = 20,
        candidate_pool: int = 100,
        genre_filter: Optional[str] = None,
        exclude_listened: bool = True,
        diversity_weight: float = 0.3,
    ) -> pd.DataFrame:
        """
        Generate a smooth playlist starting from `seed_song_id`.

        Parameters
        ----------
        seed_song_id    : DB id of the first / currently playing song
        songs_df        : full songs DataFrame (with id, acoustic features, etc.)
        history_song_ids: list of recently played DB song ids (for GRU context)
        playlist_size   : desired playlist length
        candidate_pool  : size of the candidate pool before smoothing
        genre_filter    : optionally restrict to a specific genre
        exclude_listened: exclude songs from history

        Returns
        -------
        DataFrame of playlist songs, in smooth order, with a 'position' column.
        """
        exclude_ids = list(set(history_song_ids or []))

        # ── Step 1: Content-based candidates ───────────────────────────
        cb_candidates = self.cb.recommend_from_song(
            song_id=seed_song_id,
            top_k=candidate_pool,
            exclude_ids=exclude_ids if exclude_listened else None,
            genre_filter=genre_filter,
        )
        # cb_candidates has a 'similarity' column

        # ── Step 2: Sequential candidates (if model available) ─────────
        if self.seq is not None and history_song_ids:
            seq_ids = self.seq.predict(
                recent_song_ids=history_song_ids[-20:],
                top_k=candidate_pool,
                exclude_ids=exclude_ids if exclude_listened else None,
            )

            # Build a sequential score series (rank-based: 1/rank)
            seq_score = {sid: 1.0 / (rank + 1) for rank, sid in enumerate(seq_ids)}

            # Add seq_score to cb_candidates
            cb_candidates["seq_score"] = cb_candidates["id"].map(seq_score).fillna(0.0)

            # Expand candidates with seq-only songs not yet in cb_candidates
            seq_only_ids = [s for s in seq_ids if s not in cb_candidates["id"].values]
            if seq_only_ids:
                extra = songs_df[songs_df["id"].isin(seq_only_ids)].copy()
                # compute CB similarity for extras
                extras_sims = []
                for sid in extra["id"]:
                    try:
                        s = self.cb.similarity_between(seed_song_id, sid)
                    except Exception:
                        s = 0.0
                    extras_sims.append(s)
                extra["similarity"] = extras_sims
                extra["seq_score"] = extra["id"].map(seq_score).fillna(0.0)
                cb_candidates = pd.concat([cb_candidates, extra], ignore_index=True)

            # Hybrid score
            cb_candidates["hybrid_score"] = (
                self.alpha * cb_candidates["similarity"]
                + (1 - self.alpha) * cb_candidates["seq_score"]
            )
        else:
            cb_candidates["hybrid_score"] = cb_candidates["similarity"]

        # Deduplicate, keep the best score per song
        cb_candidates = (
            cb_candidates
            .sort_values("hybrid_score", ascending=False)
            .drop_duplicates(subset=["id"])
            .head(candidate_pool)
        )

        # ── Step 3: MMR diversification of candidate pool ──────────────────
        # Diversity is applied HERE (candidate selection), not in ordering.
        # This keeps transitions smooth while ensuring global playlist variety.
        if diversity_weight > 0:
            cb_candidates = self._mmr_select(
                candidates=cb_candidates,
                pool_size=min(playlist_size * 3, len(cb_candidates)),
                diversity_weight=diversity_weight,
            )

        # ── Step 4: Greedy smooth ordering ─────────────────────────────
        playlist_df = self._smooth_order(
            seed_song_id=seed_song_id,
            candidates=cb_candidates,
            playlist_size=playlist_size,
        )

        return playlist_df

    # ------------------------------------------------------------------
    # MMR diversification
    # ------------------------------------------------------------------

    def _mmr_select(
        self,
        candidates: pd.DataFrame,
        pool_size: int,
        diversity_weight: float,
    ) -> pd.DataFrame:
        """
        Maximal Marginal Relevance (MMR) candidate selection.
        Uses boolean mask + vectorised numpy — no list.remove() calls.
        """
        if len(candidates) <= pool_size:
            return candidates

        feat_cols = [c for c in NORM_FEATURE_COLS if c in candidates.columns]
        if not feat_cols:
            feat_cols = [c for c in FEATURE_COLS if c in candidates.columns]
        if not feat_cols:
            return candidates.head(pool_size)

        mat = candidates[feat_cols].values.astype(float)
        col_min = mat.min(axis=0)
        col_max = mat.max(axis=0)
        col_range = np.where(col_max > col_min, col_max - col_min, 1.0)
        mat = (mat - col_min) / col_range

        raw_scores = candidates["hybrid_score"].values if "hybrid_score" in candidates.columns else np.ones(len(candidates))
        scores = np.nan_to_num(raw_scores.astype(float), nan=0.0, posinf=1.0, neginf=0.0)
        s_min, s_max = scores.min(), scores.max()
        if s_max > s_min:
            scores = (scores - s_min) / (s_max - s_min)

        n = len(candidates)
        selected_mask = np.zeros(n, dtype=bool)

        # Seed with highest-relevance song
        first = int(np.argmax(scores))
        selected_mask[first] = True
        selected_list = [first]

        # Track min distance from each candidate to the nearest selected song
        min_dist_to_sel = np.linalg.norm(mat - mat[first], axis=1)  # shape (n,)

        while len(selected_list) < pool_size and int(selected_mask.sum()) < n:
            mmr_scores = (1 - diversity_weight) * scores + diversity_weight * min_dist_to_sel
            mmr_scores[selected_mask] = -np.inf   # mask out already-selected

            best = int(np.argmax(mmr_scores))
            selected_list.append(best)
            selected_mask[best] = True

            # Update min distances incrementally
            dist_to_new = np.linalg.norm(mat - mat[best], axis=1)
            min_dist_to_sel = np.minimum(min_dist_to_sel, dist_to_new)

        return candidates.iloc[selected_list].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Smooth ordering
    # ------------------------------------------------------------------

    def _smooth_order(
        self,
        seed_song_id: int,
        candidates: pd.DataFrame,
        playlist_size: int,
    ) -> pd.DataFrame:
        """
        Pure greedy nearest-neighbour ordering for smooth transitions.
        Diversity is handled upstream by _mmr_select.
        """
        if candidates.empty:
            return pd.DataFrame()

        # Prefer normalised features; fall back to raw
        feat_cols = [c for c in NORM_FEATURE_COLS if c in candidates.columns]
        if not feat_cols:
            feat_cols = [c for c in FEATURE_COLS if c in candidates.columns]

        ids = candidates["id"].tolist()
        raw_mat = candidates[feat_cols].values.astype(float)
        # Sanitise NaN/inf — seq_only songs from DB don't have _n columns
        raw_mat = np.nan_to_num(raw_mat, nan=0.0, posinf=1.0, neginf=0.0)

        # Always work on a locally min-max normalised copy so distances are in [0,1]
        col_min = raw_mat.min(axis=0)
        col_max = raw_mat.max(axis=0)
        col_range = np.where(col_max > col_min, col_max - col_min, 1.0)
        mat = (raw_mat - col_min) / col_range

        # Seed vector (also normalised to same scale)
        try:
            seed_raw = self.cb.get_feature_vector(seed_song_id).reshape(1, -1)
            # The CB model may return weighted normalised vectors of different length
            if seed_raw.shape[1] == raw_mat.shape[1]:
                seed_vec = (seed_raw - col_min) / col_range
            else:
                seed_vec = mat[0:1]
        except Exception:
            seed_vec = mat[0:1]

        ordered_indices = []
        remaining = list(range(len(ids)))

        current_vec = seed_vec.copy()
        for _ in range(min(playlist_size, len(remaining))):
            if not remaining:
                break
            rem_mat = mat[remaining]
            # Pick the candidate closest (minimum Euclidean distance) to current song
            dists = np.linalg.norm(current_vec - rem_mat, axis=1)
            best_local = int(np.argmin(dists))
            best_global = remaining[best_local]
            ordered_indices.append(best_global)
            current_vec = mat[best_global : best_global + 1]
            remaining.pop(best_local)

        result = candidates.iloc[ordered_indices].copy().reset_index(drop=True)
        result["position"] = range(1, len(result) + 1)

        # Transition score: exp(-3 * normalised_euclidean_dist)
        # dist=0 →1.0, dist=0.1→0.74, dist=0.3→0.41, dist=0.7→0.12
        smoothness = [1.0]
        for i in range(1, len(result)):
            va = mat[ordered_indices[i - 1]]
            vb = mat[ordered_indices[i]]
            dist = float(np.linalg.norm(va - vb))
            smoothness.append(float(np.exp(-3.0 * dist)))
        result["transition_score"] = smoothness

        return result

    # ------------------------------------------------------------------
    # Convenience: compute overall playlist smoothness score
    # ------------------------------------------------------------------

    @staticmethod
    def playlist_smoothness(playlist_df: pd.DataFrame) -> float:
        """Return mean transition score (0–1, higher = smoother). Returns 0 if unavailable."""
        if "transition_score" not in playlist_df.columns or len(playlist_df) < 2:
            return 0.0
        vals = playlist_df["transition_score"].iloc[1:]
        vals = vals.dropna()
        return float(vals.mean()) if len(vals) > 0 else 0.0
