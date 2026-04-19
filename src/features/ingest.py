"""
Script: ingest dataset into MySQL.
Run once (or with --force to re-ingest).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a script
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
from tqdm import tqdm

from src.database.db import get_engine, execute_sql_file, query_to_df
from src.features.dataset import get_processed

SCHEMA_SQL = Path(__file__).parent.parent / "database" / "schema.sql"
BATCH_SIZE = 500


def ingest(force: bool = False) -> None:
    print("[ingest] Ensuring schema …")
    execute_sql_file(str(SCHEMA_SQL))

    engine = get_engine()

    # Check if already ingested
    with engine.connect() as conn:
        from sqlalchemy import text
        count = conn.execute(text("SELECT COUNT(*) FROM songs")).scalar()

    if count > 0 and not force:
        print(f"[ingest] Songs table already has {count:,} rows. Use --force to re-ingest.")
        return

    if force:
        with engine.connect() as conn:
            from sqlalchemy import text
            conn.execute(text("DELETE FROM playlist_songs"))
            conn.execute(text("DELETE FROM listening_history"))
            conn.execute(text("DELETE FROM playlists"))
            conn.execute(text("DELETE FROM song_similarity"))
            conn.execute(text("DELETE FROM songs"))
            conn.commit()

    df = get_processed()
    print(f"[ingest] Inserting {len(df):,} songs in batches of {BATCH_SIZE} …")

    cols_db = [
        "track_id", "track_name", "artist_name", "album_name", "genre",
        "danceability", "energy", "loudness", "speechiness",
        "acousticness", "instrumentalness", "liveness", "valence",
        "tempo", "duration_ms", "time_signature", "music_key", "mode", "popularity",
    ]
    # Keep only columns that exist in both df and cols_db
    cols_use = [c for c in cols_db if c in df.columns]
    df_insert = df[cols_use].copy()

    # truncate long strings to avoid DB errors
    for col in ["track_name", "artist_name", "album_name"]:
        if col in df_insert.columns:
            df_insert[col] = df_insert[col].str[:500]
    if "genre" in df_insert.columns:
        df_insert["genre"] = df_insert["genre"].str[:100]

    # Replace NaN / inf with safe defaults before inserting
    float_cols = ["danceability","energy","loudness","speechiness","acousticness",
                  "instrumentalness","liveness","valence","tempo"]
    int_cols   = ["duration_ms","time_signature","music_key","mode","popularity"]
    for col in float_cols:
        if col in df_insert.columns:
            df_insert[col] = pd.to_numeric(df_insert[col], errors="coerce").fillna(0.0)
    for col in int_cols:
        if col in df_insert.columns:
            df_insert[col] = pd.to_numeric(df_insert[col], errors="coerce").fillna(0).astype(int)
    for col in ["track_name", "artist_name", "album_name", "genre"]:
        if col in df_insert.columns:
            df_insert[col] = df_insert[col].fillna("").astype(str)

    total = 0
    for start in tqdm(range(0, len(df_insert), BATCH_SIZE), desc="Inserting"):
        batch = df_insert.iloc[start : start + BATCH_SIZE]
        rows = batch.to_dict(orient="records")
        # Sanitize NaN values to None for SQL NULL
        rows = [{k: (None if (isinstance(v, float) and __import__('math').isnan(v)) else v)
                 for k, v in row.items()} for row in rows]
        stmt = (
            "INSERT IGNORE INTO songs ("
            + ", ".join(cols_use)
            + ") VALUES ("
            + ", ".join(f":{c}" for c in cols_use)
            + ")"
        )
        with engine.connect() as conn:
            from sqlalchemy import text
            conn.execute(text(stmt), rows)
            conn.commit()
        total += len(batch)

    print(f"[ingest] Done. Inserted {total:,} songs.")

    # Create demo users if none exist
    with engine.connect() as conn:
        from sqlalchemy import text
        u_count = conn.execute(text("SELECT COUNT(*) FROM users")).scalar()
        if u_count == 0:
            for name in ["alice", "bob", "charlie"]:
                conn.execute(
                    text("INSERT IGNORE INTO users (username) VALUES (:n)"),
                    {"n": name},
                )
            conn.commit()
            print("[ingest] Created 3 demo users: alice, bob, charlie")

    # Seed some random listening history for demo users
    _seed_history(engine, df_insert)


def _seed_history(engine, df: pd.DataFrame) -> None:
    """Create synthetic listening history for demo users."""
    import random
    from sqlalchemy import text

    random.seed(42)

    with engine.connect() as conn:
        users = conn.execute(text("SELECT id FROM users")).fetchall()
        song_ids = conn.execute(text("SELECT id FROM songs LIMIT 5000")).fetchall()

    song_id_list = [r[0] for r in song_ids]

    print("[ingest] Seeding listening history…")
    with engine.connect() as conn:
        for user in users:
            uid = user[0]
            # Each user listens to 200 random songs to create meaningful sequences
            picks = random.sample(song_id_list, min(200, len(song_id_list)))
            for sid in picks:
                conn.execute(
                    text(
                        "INSERT INTO listening_history (user_id, song_id, session_id) "
                        "VALUES (:uid, :sid, :sess)"
                    ),
                    {"uid": uid, "sid": sid, "sess": f"seed-{uid}"},
                )
        conn.commit()
    print("[ingest] History seeded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Spotify dataset into MySQL")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if data exists")
    args = parser.parse_args()
    ingest(force=args.force)
