"""
Content-Based Filtering module.

Recommends songs based on acoustic feature similarity (Cosine Similarity)
between a query song / user profile vector and all songs in the catalogue.

Key classes
-----------
ContentBasedRecommender
    - build_index(df)      : build in-memory feature matrix from a DataFrame
    - recommend_from_song  : top-K most similar to a single song
    - recommend_from_profile : top-K most similar to a user's mean taste vector
    - recommend_for_user   : convenience wrapper that reads history from DB
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from src.features.dataset import FEATURE_COLS, NORM_FEATURE_COLS

# ---------------------------------------------------------------------------


class ContentBasedRecommender:
    """
    Content-based recommender using cosine similarity on normalised
    acoustic features.
    """

    # Weights for each feature — can be tuned; default = uniform
    DEFAULT_WEIGHTS = {
        "danceability_n": 1.0,
        "energy_n":       1.2,   # slightly upweight energy for "feel"
        "loudness_n":     0.8,
        "speechiness_n":  0.5,
        "acousticness_n": 1.0,
        "instrumentalness_n": 0.8,
        "liveness_n":     0.5,
        "valence_n":      1.2,   # mood — important for smoothness
        "tempo_n":        1.0,
    }

    def __init__(self, weights: Optional[dict[str, float]] = None):
        self.weights = weights or self.DEFAULT_WEIGHTS
        self._df: pd.DataFrame | None = None
        self._matrix: np.ndarray | None = None   # shape (n_songs, n_features)
        self._song_ids: np.ndarray | None = None  # DB ids aligned with matrix rows

    # ------------------------------------------------------------------
    def build_index(self, df: pd.DataFrame) -> None:
        """
        Build (or rebuild) the feature index.

        Parameters
        ----------
        df : DataFrame that must contain the NORM_FEATURE_COLS columns and
             at minimum an 'id' (DB song id) column.
             If NORM_FEATURE_COLS are missing, raw FEATURE_COLS are used and
             normalised on the fly.
        """
        df = df.copy().reset_index(drop=True)

        # Ensure normalised columns exist
        missing_norm = [c for c in NORM_FEATURE_COLS if c not in df.columns]
        if missing_norm:
            scaler = MinMaxScaler()
            df[NORM_FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS])

        # Apply weights
        weight_vector = np.array(
            [self.weights.get(c, 1.0) for c in NORM_FEATURE_COLS], dtype=float
        )
        feature_matrix = df[NORM_FEATURE_COLS].values.astype(float)
        self._matrix = feature_matrix * weight_vector   # broadcast

        self._df = df
        self._song_ids = df["id"].values if "id" in df.columns else np.arange(len(df))
        print(
            f"[CB] Index built: {self._matrix.shape[0]:,} songs × "
            f"{self._matrix.shape[1]} features"
        )

    # ------------------------------------------------------------------
    def _check_index(self) -> None:
        if self._matrix is None:
            raise RuntimeError("Call build_index() before recommending.")

    def _vector_from_song(self, song_id: int) -> np.ndarray:
        """Return the feature vector for a song given its DB id."""
        idx = np.where(self._song_ids == song_id)[0]
        if len(idx) == 0:
            raise ValueError(f"song_id {song_id} not found in index.")
        return self._matrix[idx[0]]

    # ------------------------------------------------------------------
    def recommend_from_song(
        self,
        song_id: int,
        top_k: int = 10,
        exclude_ids: Optional[List[int]] = None,
        genre_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Return top-K songs most similar to `song_id`.

        Returns a DataFrame with columns:
            id, track_name, artist_name, genre, similarity, [feature cols]
        """
        self._check_index()
        query_vec = self._vector_from_song(song_id).reshape(1, -1)
        return self._topk(query_vec, top_k, exclude_ids={song_id} | set(exclude_ids or []), genre_filter=genre_filter)

    # ------------------------------------------------------------------
    def recommend_from_profile(
        self,
        profile_vector: np.ndarray,
        top_k: int = 10,
        exclude_ids: Optional[List[int]] = None,
        genre_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Recommend using a pre-built profile vector (mean of user's history).

        profile_vector : 1-D array of length == len(NORM_FEATURE_COLS),
                         already weighted.
        """
        self._check_index()
        query_vec = profile_vector.reshape(1, -1)
        return self._topk(query_vec, top_k, exclude_ids=set(exclude_ids or []), genre_filter=genre_filter)

    # ------------------------------------------------------------------
    def recommend_for_user(
        self,
        history_df: pd.DataFrame,
        top_k: int = 10,
        recent_n: int = 10,
        exclude_listened: bool = True,
    ) -> pd.DataFrame:
        """
        Recommend based on the mean feature vector of the user's `recent_n`
        most-recently played songs.

        history_df : result of db.get_user_history(user_id) — must contain
                     NORM_FEATURE_COLS (or at least FEATURE_COLS).
        """
        self._check_index()
        if history_df.empty:
            raise ValueError("User has no listening history.")

        # Build user profile from most recent songs
        recent = history_df.head(recent_n)

        # Try to use normalised cols; fall back to raw and normalise
        if NORM_FEATURE_COLS[0] in recent.columns:
            feat_cols = NORM_FEATURE_COLS
        else:
            feat_cols = FEATURE_COLS

        profile = recent[feat_cols].mean().values.astype(float)

        # Apply weights (if we used raw cols, weight after normalising)
        weight_vector = np.array(
            [self.weights.get(c.replace("_n", "_n"), self.weights.get(c + "_n", 1.0))
             for c in feat_cols],
            dtype=float,
        )
        profile = profile * weight_vector

        exclude = set(history_df["song_id"].tolist()) if exclude_listened else set()
        return self.recommend_from_profile(profile, top_k=top_k, exclude_ids=list(exclude))

    # ------------------------------------------------------------------
    def _topk(
        self,
        query_vec: np.ndarray,
        top_k: int,
        exclude_ids: set,
        genre_filter: Optional[str],
    ) -> pd.DataFrame:
        sims = cosine_similarity(query_vec, self._matrix)[0]   # shape (n_songs,)

        df = self._df.copy()
        df["similarity"] = sims

        # Exclude already-heard / seed song
        if exclude_ids:
            mask_col = "id" if "id" in df.columns else df.columns[0]
            df = df[~df[mask_col].isin(exclude_ids)]

        # Optional genre filter
        if genre_filter and "genre" in df.columns:
            df = df[df["genre"].str.lower() == genre_filter.lower()]

        df = df.sort_values("similarity", ascending=False).head(top_k)

        # Include both raw features AND normalised (_n) features so downstream
        # modules (generator, evaluator) always have normalised vectors available.
        out_cols = (
            ["id", "track_name", "artist_name", "genre", "popularity", "similarity"]
            + FEATURE_COLS
            + NORM_FEATURE_COLS
        )
        out_cols = [c for c in out_cols if c in df.columns]
        return df[out_cols].reset_index(drop=True)

    # ------------------------------------------------------------------
    def similarity_between(self, song_id_a: int, song_id_b: int) -> float:
        """Return cosine similarity between two songs."""
        self._check_index()
        va = self._vector_from_song(song_id_a).reshape(1, -1)
        vb = self._vector_from_song(song_id_b).reshape(1, -1)
        return float(cosine_similarity(va, vb)[0, 0])

    def get_feature_vector(self, song_id: int) -> np.ndarray:
        """Return the (weighted, normalised) feature vector of a song."""
        self._check_index()
        return self._vector_from_song(song_id)

    @property
    def feature_matrix(self) -> np.ndarray:
        self._check_index()
        return self._matrix

    @property
    def song_ids(self) -> np.ndarray:
        self._check_index()
        return self._song_ids
