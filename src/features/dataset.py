"""
Dataset downloader and loader.
Downloads the TidyTuesday Spotify Songs dataset (32 k tracks, pre-extracted
acoustic features) and loads / normalises it for the recommender.

Direct download URL (no Kaggle login required):
https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
RAW_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent.parent / "data" / "processed"

DATASET_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday"
    "/master/data/2020/2020-01-21/spotify_songs.csv"
)
RAW_CSV = RAW_DIR / "spotify_songs.csv"
PROCESSED_CSV = PROCESSED_DIR / "songs_clean.csv"

# Acoustic feature columns we use throughout the system
FEATURE_COLS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

# Normalised versions (suffix _n)
NORM_FEATURE_COLS = [f"{c}_n" for c in FEATURE_COLS]


# ---------------------------------------------------------------------------
def download_dataset(force: bool = False) -> Path:
    """Download raw CSV if not already present."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_CSV.exists() and not force:
        print(f"[dataset] Raw CSV already exists: {RAW_CSV}")
        return RAW_CSV

    print(f"[dataset] Downloading from {DATASET_URL} …")
    resp = requests.get(DATASET_URL, stream=True, timeout=30)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(RAW_CSV, "wb") as fh, tqdm(
        total=total, unit="B", unit_scale=True, desc="spotify_songs.csv"
    ) as bar:
        for chunk in resp.iter_content(chunk_size=8192):
            fh.write(chunk)
            bar.update(len(chunk))
    print(f"[dataset] Saved to {RAW_CSV}")
    return RAW_CSV


def load_raw() -> pd.DataFrame:
    if not RAW_CSV.exists():
        download_dataset()
    return pd.read_csv(RAW_CSV)


# ---------------------------------------------------------------------------
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean, deduplicate, and normalise the raw Spotify dataset.
    Returns a DataFrame ready for DB insertion and model training.
    """
    df = df.copy()

    # ---- rename columns to match our schema --------------------------------
    rename = {
        "track_id": "track_id",
        "track_name": "track_name",
        "track_artist": "artist_name",
        "track_album_name": "album_name",
        "playlist_genre": "genre",
        "track_popularity": "popularity",
        "danceability": "danceability",
        "energy": "energy",
        "loudness": "loudness",
        "speechiness": "speechiness",
        "acousticness": "acousticness",
        "instrumentalness": "instrumentalness",
        "liveness": "liveness",
        "valence": "valence",
        "tempo": "tempo",
        "duration_ms": "duration_ms",
        "time_signature": "time_signature",
        "key": "music_key",
        "mode": "mode",
    }
    existing = {k: v for k, v in rename.items() if k in df.columns}
    df = df.rename(columns=existing)

    # ---- keep required columns only ----------------------------------------
    keep = [
        "track_id", "track_name", "artist_name", "album_name", "genre",
        "popularity", "duration_ms", "time_signature", "music_key", "mode",
    ] + FEATURE_COLS
    df = df[[c for c in keep if c in df.columns]]

    # ---- drop duplicates (same track_id, then same track+artist) ----------
    df = df.drop_duplicates(subset=["track_id"])
    # The same song can appear under multiple playlist_ids with different track_ids;
    # deduplicate by (track_name, artist_name) keeping highest popularity row.
    df = (
        df.sort_values("popularity", ascending=False)
          .drop_duplicates(subset=["track_name", "artist_name"], keep="first")
          .sort_index()
    )

    # ---- drop rows with NaN in feature columns -----------------------------
    df = df.dropna(subset=FEATURE_COLS)

    # ---- fill missing meta with empty string / 0 ---------------------------
    for col in ["track_name", "artist_name", "album_name", "genre"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    for col in ["popularity", "duration_ms", "time_signature", "music_key", "mode"]:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)

    # ---- min-max normalise acoustic features → [0, 1] ----------------------
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    df[NORM_FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS])

    df = df.reset_index(drop=True)
    return df


def get_processed() -> pd.DataFrame:
    """Load (or create) the processed CSV."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if PROCESSED_CSV.exists():
        return pd.read_csv(PROCESSED_CSV)
    raw = load_raw()
    df = preprocess(raw)
    df.to_csv(PROCESSED_CSV, index=False)
    print(f"[dataset] Processed {len(df):,} songs -> {PROCESSED_CSV}")
    return df


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = get_processed()
    print(df.shape)
    print(df.head(3))
