"""
main.py — convenience entry point.
Run:  uv run python main.py [--user <username>]
      uv run python main.py --ingest [--force]
      uv run python main.py --train
      uv run python main.py --eval
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(
        prog="music-recommender",
        description="Hybrid Music Playlist Recommender System",
    )
    parser.add_argument("--user",   default="alice",  help="Username (default: alice)")
    parser.add_argument("--ingest", action="store_true", help="Run data ingest into MySQL")
    parser.add_argument("--force",  action="store_true", help="Force re-ingest")
    parser.add_argument("--train",  action="store_true", help="Train GRU sequential model")
    parser.add_argument("--eval",   action="store_true", help="Run offline evaluation")
    args = parser.parse_args()

    if args.ingest:
        from src.features.ingest import ingest
        ingest(force=args.force)
        return

    if args.train:
        from src.database.db import query_to_df
        from src.models.sequential import train_sequential
        print("[train] Loading history …")
        hist = query_to_df(
            "SELECT user_id, song_id, played_at FROM listening_history ORDER BY played_at"
        )
        print(f"[train] {len(hist):,} records found.")
        train_sequential(hist, epochs=20)
        return

    if args.eval:
        _run_eval()
        return

    # Default: interactive CLI
    from app.cli import MusicRecommenderCLI
    cli = MusicRecommenderCLI(username=args.user)
    cli.run()


def _run_eval():
    from src.database.db import get_all_songs, query_to_df
    from src.models.content_based import ContentBasedRecommender
    from src.models.sequential import SequentialPredictor, MODEL_PATH, VOCAB_PATH
    from src.playlist.generator import PlaylistGenerator
    from src.evaluation.metrics import leave_one_out_evaluation

    print("[eval] Loading data …")
    songs_df = get_all_songs()
    history  = query_to_df(
        "SELECT user_id, song_id, played_at FROM listening_history ORDER BY played_at"
    )

    cb = ContentBasedRecommender()
    cb.build_index(songs_df)

    seq = None
    if MODEL_PATH.exists() and VOCAB_PATH.exists():
        seq = SequentialPredictor()
        print("[eval] Sequential model loaded.")

    gen = PlaylistGenerator(cb, seq)

    print("[eval] Running leave-one-out evaluation …")
    results = leave_one_out_evaluation(history, gen, songs_df, n_users=20, k=10)
    print("\n── Per-user results ──")
    print(results.to_string(index=False))

    num_cols = results.select_dtypes("number").columns.tolist()
    if num_cols:
        print("\n── Aggregate (mean) ──")
        print(results[num_cols].mean().to_string())


if __name__ == "__main__":
    main()
