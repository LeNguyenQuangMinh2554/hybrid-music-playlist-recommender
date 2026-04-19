"""
Database connection and query helpers using SQLAlchemy + mysql-connector-python.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Generator

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, Session

# ---------------------------------------------------------------------------
# Configuration  (override via env-vars or pass explicitly to get_engine())
# ---------------------------------------------------------------------------
_DEFAULT_HOST = os.getenv("DB_HOST", "127.0.0.1")
_DEFAULT_PORT = int(os.getenv("DB_PORT", "3306"))
_DEFAULT_USER = os.getenv("DB_USER", "root")
_DEFAULT_PASS = os.getenv("DB_PASSWORD", "root")
_DEFAULT_DB   = os.getenv("DB_NAME", "music_recommender")

_engine: Engine | None = None


def get_engine(
    host: str = _DEFAULT_HOST,
    port: int = _DEFAULT_PORT,
    user: str = _DEFAULT_USER,
    password: str = _DEFAULT_PASS,
    db: str = _DEFAULT_DB,
) -> Engine:
    """Return (and cache) a SQLAlchemy engine."""
    global _engine
    if _engine is None:
        url = (
            f"mysql+mysqlconnector://{user}:{password}"
            f"@{host}:{port}/{db}?charset=utf8mb4"
        )
        _engine = create_engine(url, pool_pre_ping=True, pool_size=5)
    return _engine


def reset_engine() -> None:
    global _engine
    if _engine:
        _engine.dispose()
        _engine = None


_SessionFactory: sessionmaker | None = None


def get_session_factory() -> sessionmaker:
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(bind=get_engine())
    return _SessionFactory


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Provide a transactional DB session."""
    factory = get_session_factory()
    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def bootstrap_database(db: str = _DEFAULT_DB) -> None:
    """
    Create the target database if it doesn't yet exist.
    Connects WITHOUT specifying a database (so no 'Unknown database' error).
    """
    url_no_db = (
        f"mysql+mysqlconnector://{_DEFAULT_USER}:{_DEFAULT_PASS}"
        f"@{_DEFAULT_HOST}:{_DEFAULT_PORT}/?charset=utf8mb4"
    )
    engine_no_db = create_engine(url_no_db)
    with engine_no_db.connect() as conn:
        conn.execute(
            text(
                f"CREATE DATABASE IF NOT EXISTS `{db}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        )
        conn.commit()
    engine_no_db.dispose()


def execute_sql_file(path: str) -> None:
    """Execute a .sql file (multi-statement). Auto-creates the DB if missing."""
    # Ensure database exists before connecting to it
    bootstrap_database()

    engine = get_engine()
    with open(path, "r", encoding="utf-8") as f:
        sql = f.read()
    statements = [s.strip() for s in sql.split(";") if s.strip()]
    with engine.connect() as conn:
        for stmt in statements:
            # Skip CREATE DATABASE / USE statements — already handled
            if stmt.upper().startswith("CREATE DATABASE") or stmt.upper().startswith("USE "):
                continue
            try:
                conn.execute(text(stmt))
            except Exception as e:
                # Skip "already exists" type errors when re-running schema
                if "already exists" in str(e).lower() or "1050" in str(e):
                    continue
                raise
        conn.commit()


def query_to_df(sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(text(sql), params or {})
        return pd.DataFrame(result.fetchall(), columns=list(result.keys()))


def get_all_songs() -> pd.DataFrame:
    return query_to_df("SELECT * FROM songs")


def get_songs_by_genre(genre: str) -> pd.DataFrame:
    return query_to_df(
        "SELECT * FROM songs WHERE genre = :genre", {"genre": genre}
    )


def get_user_history(user_id: int, limit: int = 50) -> pd.DataFrame:
    """Return listening history ordered by time DESC."""
    sql = """
        SELECT lh.id, lh.played_at, lh.session_id,
               s.id AS song_id, s.track_name, s.artist_name,
               s.danceability, s.energy, s.valence, s.tempo,
               s.loudness, s.acousticness, s.instrumentalness,
               s.liveness, s.speechiness
        FROM listening_history lh
        JOIN songs s ON s.id = lh.song_id
        WHERE lh.user_id = :uid
        ORDER BY lh.played_at DESC
        LIMIT :lim
    """
    return query_to_df(sql, {"uid": user_id, "lim": limit})


def insert_song(song: dict[str, Any]) -> int:
    """Insert a song and return its new id."""
    engine = get_engine()
    cols = ", ".join(song.keys())
    placeholders = ", ".join(f":{k}" for k in song.keys())
    sql = f"INSERT IGNORE INTO songs ({cols}) VALUES ({placeholders})"
    with engine.connect() as conn:
        result = conn.execute(text(sql), song)
        conn.commit()
        return result.lastrowid


def insert_history(user_id: int, song_id: int, session_id: str | None = None) -> None:
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(
            text(
                "INSERT INTO listening_history (user_id, song_id, session_id) "
                "VALUES (:uid, :sid, :sess)"
            ),
            {"uid": user_id, "sid": song_id, "sess": session_id},
        )
        conn.commit()


def save_playlist(user_id: int, name: str, song_ids: list[int]) -> int:
    """Save a generated playlist; return playlist_id."""
    engine = get_engine()
    with engine.connect() as conn:
        r = conn.execute(
            text("INSERT INTO playlists (user_id, name) VALUES (:uid, :name)"),
            {"uid": user_id, "name": name},
        )
        playlist_id = r.lastrowid
        for pos, sid in enumerate(song_ids):
            conn.execute(
                text(
                    "INSERT INTO playlist_songs (playlist_id, song_id, position) "
                    "VALUES (:pid, :sid, :pos)"
                ),
                {"pid": playlist_id, "sid": sid, "pos": pos},
            )
        conn.commit()
    return playlist_id
