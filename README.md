# Hybrid Music Playlist Recommender

A playlist-generation prototype combining content-based similarity, a GRU
sequence model, and smooth track ordering.

---

## System Architecture

```
Listening History ──► GRU Sequential Model ──┐
                                              ├──► Hybrid Scorer ──► Greedy Smoother ──► Playlist
Song Catalogue ───► Content-Based (Cosine) ──┘
```

### Three-Layer Hybrid Pipeline
| Layer | Method | Purpose |
|-------|--------|---------|
| **Content-Based** | Cosine Similarity on 9 acoustic features | Find acoustically similar songs |
| **Sequential (GRU)** | Gated Recurrent Unit neural network | Capture temporal listening patterns |
| **Smoothing** | Greedy Nearest-Neighbour ordering | Minimize feature variance between consecutive songs |

### Acoustic Features Used
`danceability`, `energy`, `loudness`, `speechiness`, `acousticness`,
`instrumentalness`, `liveness`, `valence`, `tempo (BPM)`

---

## Dataset
**TidyTuesday Spotify Songs** — 28,356 tracks with pre-extracted Spotify audio features
- Source: `rfordatascience/tidytuesday` (GitHub, no login required)
- Downloaded automatically on first run

---

## Requirements
- Python 3.11+
- MySQL 8+ (configured with `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, and `DB_NAME`)
- [uv](https://github.com/astral-sh/uv) package manager

---

## Quick Start

```bash
# 1. Ingest dataset into MySQL (first time only)
uv run python main.py --ingest

# 2. Train the GRU sequential model
uv run python main.py --train

# 3. Run offline evaluation
uv run python main.py --eval

# 4. Launch interactive CLI
uv run python main.py --user alice

# Or with a different user
uv run python main.py --user bob
```

### Run the web interface
```bash
uv run streamlit run app/web.py
```

---

## Interactive CLI Commands
```
search <query>     Search songs by name or artist
play <song_id>     Generate a 20-song playlist from a seed song
history            Show your listening history
eval               Run evaluation metrics on the last playlist
train              (Re)train the GRU sequential model
genre <genre>      Set genre filter (e.g. 'pop', 'edm', 'latin')
save <name>        Save the last playlist to the database
help               Show all commands
quit               Exit
```

---

## Project Structure
```
Project/
├── main.py                    # Main entry point
├── app/
│   └── cli.py                 # Interactive terminal UI (rich)
├── src/
│   ├── database/
│   │   ├── db.py              # MySQL connection & query helpers
│   │   └── schema.sql         # Database schema
│   ├── features/
│   │   ├── dataset.py         # Dataset download & preprocessing
│   │   └── ingest.py          # MySQL ingestion pipeline
│   ├── models/
│   │   ├── content_based.py   # Cosine similarity recommender
│   │   └── sequential.py      # GRU next-song predictor
│   ├── playlist/
│   │   └── generator.py       # Hybrid generator + smoothing
│   └── evaluation/
│       └── metrics.py         # Smoothness, diversity, ranking metrics
├── data/
│   ├── raw/                   # Raw downloaded CSV
│   └── processed/             # Cleaned CSV + trained model
└── pyproject.toml
```

---

## Evaluation Metrics
| Metric | Description |
|--------|-------------|
| `smoothness_score` | Mean cosine similarity between consecutive songs (↑ better) |
| `feature_variance` | Mean std of acoustic features across playlist (↓ = more uniform) |
| `diversity_score` | 1 - mean pairwise similarity (↑ = more diverse) |
| `avg_tempo_gradient` | Mean BPM change per transition (↓ = smoother) |
| `avg_energy_gradient` | Mean energy change per transition (↓ = smoother) |
| `novelty_score` | Avg (1 - popularity) — how non-mainstream the playlist is |
| `precision@K` | Fraction of recommended songs in held-out ground truth |
| `recall@K` | Fraction of ground truth recovered in top-K |
| `NDCG@K` | Normalised Discounted Cumulative Gain |
