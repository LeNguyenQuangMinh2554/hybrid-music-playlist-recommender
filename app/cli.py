"""
Music Recommender CLI — interactive terminal interface.

Commands available in the REPL
-------------------------------
  search  <query>           search songs by name / artist
  play    <song_id>         set seed song and generate playlist
  history                   show your listening history
  eval                      run evaluation on your last playlist
  train                     (re)train the GRU sequential model
  genre   <genre>           filter playlist by genre
  help                      show this message
  quit / exit               close the application

Usage
-----
    uv run python app/cli.py
    uv run python app/cli.py --user alice
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make sure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

from src.database.db import (
    get_engine, execute_sql_file, get_all_songs, get_user_history,
    insert_history, save_playlist, query_to_df,
)
from src.features.dataset import NORM_FEATURE_COLS
from src.features.ingest import ingest
from src.models.content_based import ContentBasedRecommender
from src.models.sequential import SequentialPredictor, MODEL_PATH, VOCAB_PATH
from src.playlist.generator import PlaylistGenerator
from src.evaluation.metrics import PlaylistEvaluator

console = Console()

SCHEMA_SQL = Path(__file__).parent.parent / "src" / "database" / "schema.sql"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_data() -> None:
    """Make sure DB is populated."""
    engine = get_engine()
    from sqlalchemy import text
    with engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM songs")).scalar()
    if count == 0:
        console.print("[yellow]Database empty — running initial data ingest …[/yellow]")
        ingest()


def _build_cb(songs_df) -> ContentBasedRecommender:
    cb = ContentBasedRecommender()
    cb.build_index(songs_df)
    return cb


def _try_load_seq() -> SequentialPredictor | None:
    if MODEL_PATH.exists() and VOCAB_PATH.exists():
        try:
            return SequentialPredictor()
        except Exception:
            return None
    return None


def _search_songs(songs_df, query: str, limit: int = 10):
    q = query.lower()
    mask = (
        songs_df["track_name"].str.lower().str.contains(q, na=False) |
        songs_df["artist_name"].str.lower().str.contains(q, na=False)
    )
    return songs_df[mask].head(limit)


def _print_song_table(df, title: str = "Songs") -> None:
    if df.empty:
        console.print(f"[red]No results.[/red]")
        return
    t = Table(title=title, box=box.ROUNDED, show_lines=False)
    t.add_column("ID",     style="cyan",  justify="right", no_wrap=True)
    t.add_column("Track",  style="white", max_width=40)
    t.add_column("Artist", style="green", max_width=25)
    t.add_column("Genre",  style="yellow")
    t.add_column("Tempo",  justify="right")
    t.add_column("Energy", justify="right")
    t.add_column("Valence",justify="right")
    for _, row in df.iterrows():
        t.add_row(
            str(int(row["id"])),
            str(row.get("track_name", ""))[:40],
            str(row.get("artist_name", ""))[:25],
            str(row.get("genre", "")),
            f"{row.get('tempo', 0):.1f}",
            f"{row.get('energy', 0):.2f}",
            f"{row.get('valence', 0):.2f}",
        )
    console.print(t)


def _print_playlist(df) -> None:
    if df.empty:
        console.print("[red]Empty playlist.[/red]")
        return
    t = Table(title="🎵  Generated Playlist", box=box.SIMPLE_HEAVY)
    t.add_column("#",   style="dim",    justify="right", no_wrap=True)
    t.add_column("Track",  style="bold white", max_width=40)
    t.add_column("Artist", style="green", max_width=25)
    t.add_column("Genre",  style="yellow")
    t.add_column("Tempo",  justify="right")
    t.add_column("Energy", justify="right")
    t.add_column("Valence",justify="right")
    t.add_column("🔗 Smooth", justify="right")
    for _, row in df.iterrows():
        ts = row.get("transition_score", 0)
        color = "green" if ts > 0.9 else "yellow" if ts > 0.75 else "red"
        t.add_row(
            str(int(row.get("position", 0))),
            str(row.get("track_name", ""))[:40],
            str(row.get("artist_name", ""))[:25],
            str(row.get("genre", "")),
            f"{row.get('tempo', 0):.1f}",
            f"{row.get('energy', 0):.2f}",
            f"{row.get('valence', 0):.2f}",
            f"[{color}]{ts:.3f}[/{color}]",
        )
    console.print(t)


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------

class MusicRecommenderCLI:
    def __init__(self, username: str = "alice"):
        self.username = username
        self.songs_df = None
        self.cb: ContentBasedRecommender | None = None
        self.seq: SequentialPredictor | None = None
        self.generator: PlaylistGenerator | None = None
        self.user_id: int | None = None
        self.current_playlist = None
        self.genre_filter: str | None = None

    def startup(self) -> None:
        console.print(Panel.fit(
            "[bold cyan]🎶 Music Recommender System[/bold cyan]\n"
            "[dim]Hybrid Content-Based + Sequential (GRU) + Smooth Transitions[/dim]",
            border_style="cyan",
        ))

        # Ensure schema & data
        _ensure_data()

        # Resolve user
        engine = get_engine()
        from sqlalchemy import text
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT id FROM users WHERE username = :u"),
                {"u": self.username},
            ).fetchone()
            if row is None:
                conn.execute(
                    text("INSERT INTO users (username) VALUES (:u)"),
                    {"u": self.username},
                )
                conn.commit()
                row = conn.execute(
                    text("SELECT id FROM users WHERE username = :u"),
                    {"u": self.username},
                ).fetchone()
        self.user_id = row[0]
        console.print(f"[green]✓ Logged in as[/green] [bold]{self.username}[/bold] (id={self.user_id})")

        # Load data & build index
        console.print("[dim]Loading songs catalogue …[/dim]")
        self.songs_df = get_all_songs()
        console.print(f"[green]✓ {len(self.songs_df):,} songs loaded[/green]")

        self.cb = _build_cb(self.songs_df)
        self.seq = _try_load_seq()
        if self.seq:
            console.print("[green]✓ Sequential model loaded[/green]")
        else:
            console.print("[yellow]ℹ No sequential model found. Run 'train' to train one.[/yellow]")

        self.generator = PlaylistGenerator(self.cb, self.seq)
        console.print("[green]✓ System ready.[/green]  Type [bold]help[/bold] for commands.\n")

    def run(self) -> None:
        self.startup()
        while True:
            try:
                raw = console.input("[bold cyan]♫ > [/bold cyan]").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[yellow]Bye![/yellow]")
                break
            if not raw:
                continue
            parts = raw.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd in ("quit", "exit", "q"):
                console.print("[yellow]Bye![/yellow]")
                break
            elif cmd == "help":
                self._cmd_help()
            elif cmd == "search":
                self._cmd_search(arg)
            elif cmd == "play":
                self._cmd_play(arg)
            elif cmd == "history":
                self._cmd_history()
            elif cmd == "eval":
                self._cmd_eval()
            elif cmd == "train":
                self._cmd_train()
            elif cmd == "genre":
                self._cmd_genre(arg)
            elif cmd == "save":
                self._cmd_save(arg)
            else:
                console.print(f"[red]Unknown command:[/red] {cmd}. Type 'help'.")

    # ------------------------------------------------------------------
    def _cmd_help(self):
        t = Table(box=box.SIMPLE, show_header=False)
        t.add_column("cmd",  style="bold cyan")
        t.add_column("desc", style="white")
        cmds = [
            ("search <query>",    "Search songs by name or artist"),
            ("play <song_id>",    "Generate playlist from a seed song"),
            ("history",           "Show your listening history"),
            ("eval",              "Evaluate the last generated playlist"),
            ("train",             "Train the GRU sequential model"),
            ("genre <genre>",     "Set genre filter (empty to clear)"),
            ("save <name>",       "Save last playlist to database"),
            ("quit / exit",       "Exit the application"),
        ]
        for c, d in cmds:
            t.add_row(c, d)
        console.print(t)

    def _cmd_search(self, query: str):
        if not query:
            console.print("[yellow]Usage: search <query>[/yellow]")
            return
        results = _search_songs(self.songs_df, query)
        _print_song_table(results, title=f'Search: "{query}"')

    def _cmd_play(self, arg: str):
        if not arg.isdigit():
            console.print("[yellow]Usage: play <song_id>[/yellow]")
            return
        seed_id = int(arg)

        # Record in history
        insert_history(self.user_id, seed_id)

        history_df = get_user_history(self.user_id, limit=30)
        history_ids = history_df["song_id"].tolist() if not history_df.empty else []

        seed_info = self.songs_df[self.songs_df["id"] == seed_id]
        if not seed_info.empty:
            sr = seed_info.iloc[0]
            console.print(
                f"\n[bold]Now playing:[/bold] {sr['track_name']} — {sr['artist_name']}"
            )

        console.print("[dim]Generating playlist …[/dim]")
        try:
            playlist = self.generator.generate(
                seed_song_id=seed_id,
                songs_df=self.songs_df,
                history_song_ids=history_ids,
                playlist_size=20,
                genre_filter=self.genre_filter,
            )
            self.current_playlist = playlist
            _print_playlist(playlist)
            smoothness = PlaylistGenerator.playlist_smoothness(playlist)
            console.print(f"[green]Playlist smoothness: {smoothness:.4f}[/green]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")

    def _cmd_history(self):
        hist = get_user_history(self.user_id, limit=20)
        if hist.empty:
            console.print("[yellow]No listening history yet.[/yellow]")
            return
        _print_song_table(hist.rename(columns={"song_id": "id"}), title="Your Listening History")

    def _cmd_eval(self):
        if self.current_playlist is None:
            console.print("[yellow]No playlist generated yet. Use 'play <id>' first.[/yellow]")
            return
        evaluator = PlaylistEvaluator(self.songs_df)
        metrics = evaluator.evaluate(self.current_playlist)
        console.print(evaluator.format_report(metrics))

    def _cmd_train(self):
        console.print("[dim]Loading all listening history …[/dim]")
        hist = query_to_df(
            "SELECT user_id, song_id, played_at FROM listening_history ORDER BY played_at"
        )
        if len(hist) < 50:
            console.print("[yellow]Not enough history to train (need ≥ 50 records).[/yellow]")
            return
        console.print(f"[dim]Training on {len(hist):,} records …[/dim]")
        from src.models.sequential import train_sequential
        self.seq = train_sequential(hist, epochs=15)
        self.generator = PlaylistGenerator(self.cb, self.seq)
        console.print("[green]✓ GRU model trained & loaded![/green]")

    def _cmd_genre(self, arg: str):
        if not arg:
            self.genre_filter = None
            console.print("[green]Genre filter cleared.[/green]")
        else:
            self.genre_filter = arg
            console.print(f"[green]Genre filter set to:[/green] {arg}")

    def _cmd_save(self, name: str):
        if self.current_playlist is None:
            console.print("[yellow]No playlist to save.[/yellow]")
            return
        name = name or "My Playlist"
        song_ids = self.current_playlist["id"].tolist()
        pid = save_playlist(self.user_id, name, song_ids)
        console.print(f"[green]✓ Playlist '{name}' saved (id={pid})[/green]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Music Recommender CLI")
    parser.add_argument("--user", default="alice", help="Username to log in as")
    args = parser.parse_args()

    cli = MusicRecommenderCLI(username=args.user)
    cli.run()


if __name__ == "__main__":
    main()
