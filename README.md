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
- Docker Desktop with Docker Compose v2
- WSL 2 enabled on Windows
- At least 8 GB free disk space for Python and PyTorch dependencies
- Internet access for the first image build and dataset download

---

## Quick Start with Docker

Docker is the recommended setup. Python, uv, MySQL, and SQL schema
initialization all run inside containers. Nothing needs to be installed directly
on the host except Docker Desktop.

### Windows setup

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/).
2. Enable **Use the WSL 2 based engine** in Docker Desktop.
3. If Docker reports that WSL needs updating, run PowerShell as Administrator:

```powershell
wsl --update
```

Restart Docker Desktop after the update.

### Start the project

Clone the repository, open a terminal in its directory, then run:

```bash
docker compose up --build -d
docker compose ps
```

Open <http://localhost:8501> after `mysql` is `healthy` and `app` is `Up`.
The first build downloads PyTorch and can take several minutes. The first app
start downloads the Spotify dataset.

```bash
# Ingest the dataset into MySQL (normally first time only)
docker compose run --rm app uv run --no-sync python main.py --ingest

# Train the GRU sequential model
docker compose run --rm app uv run --no-sync python main.py --train

# Run offline evaluation
docker compose run --rm app uv run --no-sync python main.py --eval

# Launch the interactive CLI
docker compose run --rm app uv run --no-sync python main.py --user alice

# Or with a different user
docker compose run --rm app uv run --no-sync python main.py --user bob
```

### View logs
```bash
docker compose logs -f app
```

### Useful Docker commands

```bash
# Force a fresh ingest
docker compose run --rm app uv run --no-sync python main.py --ingest --force

# Stop containers without deleting data
docker compose down

# Stop containers and permanently reset database/application data
docker compose down -v

# Rebuild after changing pyproject.toml or Dockerfile
docker compose build --no-cache
docker compose up -d
```

Named volumes persist across normal stops and rebuilds. The SQL schema is
applied automatically when the MySQL volume is created for the first time.

### Optional native development

Native execution is not required. If needed, install Python 3.11, uv, and
MySQL 8+ yourself, configure `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, and
`DB_NAME`, then run:

```bash
uv sync
uv run python main.py --ingest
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
