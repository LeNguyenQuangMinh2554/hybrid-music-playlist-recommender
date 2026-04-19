"""
🎵 Music Recommender System — Streamlit Web App

Run:
    uv run streamlit run app/web.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ── Page config (MUST be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="🎵 Music Recommender",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* Spotify-inspired dark theme tweaks */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #121212 30%);
}
[data-testid="stSidebar"] {
    background-color: #000000 !important;
    border-right: 1px solid #282828;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stTextInput label {
    color: #b3b3b3 !important;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
}
/* Song cards */
.song-card {
    background: #282828;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 4px 0;
    border-left: 3px solid #1DB954;
    transition: background 0.2s;
}
.song-card:hover { background: #3e3e3e; }
.song-title { font-weight: 700; font-size: 14px; color: #fff; }
.song-artist { color: #b3b3b3; font-size: 12px; }
.song-meta { color: #535353; font-size: 11px; }
/* Metric cards */
.metric-card {
    background: #282828;
    border-radius: 10px;
    padding: 18px;
    text-align: center;
    border-top: 3px solid #1DB954;
}
.metric-value { font-size: 28px; font-weight: 900; color: #1DB954; }
.metric-label { font-size: 11px; color: #b3b3b3; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
/* Section headers */
.section-header {
    font-size: 22px; font-weight: 900; color: #fff;
    border-bottom: 2px solid #1DB954;
    padding-bottom: 8px; margin-bottom: 16px;
}
/* Playlist row states */
.smooth-high { color: #1DB954; font-weight: 700; }
.smooth-mid  { color: #ffa500; }
.smooth-low  { color: #e74c3c; }
/* Search result item */
.search-item {
    background: #222;
    border-radius: 6px;
    padding: 8px 12px;
    margin: 3px 0;
    cursor: pointer;
    font-size: 13px;
}
.stButton button {
    background: #1DB954 !important;
    color: #000 !important;
    border: none !important;
    font-weight: 700 !important;
    border-radius: 20px !important;
    padding: 6px 20px !important;
}
.stButton button:hover {
    background: #1ed760 !important;
    transform: scale(1.02);
}
</style>
""",
    unsafe_allow_html=True,
)

# ── Lazy imports (heavy — cached) ──────────────────────────────────────────

@st.cache_resource(show_spinner="⏳ Loading catalogue from database…")
def load_resources():
    from src.database.db import get_all_songs, get_engine, execute_sql_file, query_to_df
    from src.features.ingest import ingest
    from src.models.content_based import ContentBasedRecommender
    from src.models.sequential import SequentialPredictor, MODEL_PATH, VOCAB_PATH
    from src.playlist.generator import PlaylistGenerator

    engine = get_engine()
    from sqlalchemy import text
    with engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM songs")).scalar()
    if count == 0:
        ingest()

    songs_df = get_all_songs()

    cb = ContentBasedRecommender()
    cb.build_index(songs_df)

    seq = None
    if MODEL_PATH.exists() and VOCAB_PATH.exists():
        try:
            seq = SequentialPredictor()
        except Exception:
            seq = None

    gen = PlaylistGenerator(cb, seq)
    return songs_df, cb, seq, gen


@st.cache_data(ttl=30)
def get_user_history_cached(user_id: int, limit: int = 50):
    from src.database.db import get_user_history
    return get_user_history(user_id, limit)


@st.cache_data(ttl=60)
def get_users():
    from src.database.db import query_to_df
    return query_to_df("SELECT id, username FROM users ORDER BY username")


def resolve_user(username: str) -> int:
    from src.database.db import get_engine
    from sqlalchemy import text
    engine = get_engine()
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT id FROM users WHERE username = :u"), {"u": username}
        ).fetchone()
        if row is None:
            conn.execute(text("INSERT INTO users (username) VALUES (:u)"), {"u": username})
            conn.commit()
            row = conn.execute(
                text("SELECT id FROM users WHERE username = :u"), {"u": username}
            ).fetchone()
    return row[0]


# ── Charts ─────────────────────────────────────────────────────────────────

def radar_chart(row: pd.Series, title: str = "") -> go.Figure:
    features = ["danceability", "energy", "speechiness",
                "acousticness", "instrumentalness", "liveness", "valence"]
    labels = ["Dance", "Energy", "Speech", "Acoustic", "Instrum.", "Live", "Valence"]
    values = [float(row.get(f, 0)) for f in features]
    values_closed = values + [values[0]]
    labels_closed = labels + [labels[0]]

    fig = go.Figure(go.Scatterpolar(
        r=values_closed,
        theta=labels_closed,
        fill="toself",
        fillcolor="rgba(29,185,84,0.25)",
        line=dict(color="#1DB954", width=2),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="#1a1a1a",
            radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, gridcolor="#333"),
            angularaxis=dict(tickfont=dict(color="#b3b3b3", size=11), gridcolor="#333"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(l=30, r=30, t=30, b=10),
        title=dict(text=title, font=dict(color="#fff", size=13), x=0.5),
    )
    return fig


def transition_chart(playlist_df: pd.DataFrame) -> go.Figure:
    if playlist_df.empty:
        return go.Figure()

    fig = go.Figure()
    pos = playlist_df["position"].tolist()
    names = [f"{i}. {str(r['track_name'])[:25]}" for i, (_, r) in enumerate(playlist_df.iterrows(), 1)]

    for feat, color in [
        ("energy",       "#1DB954"),
        ("valence",      "#3498db"),
        ("danceability", "#e74c3c"),
    ]:
        if feat in playlist_df.columns:
            fig.add_trace(go.Scatter(
                x=pos,
                y=playlist_df[feat].tolist(),
                name=feat.capitalize(),
                mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=6),
                hovertext=names,
                hoverinfo="text+y",
            ))

    if "transition_score" in playlist_df.columns:
        fig.add_trace(go.Bar(
            x=pos,
            y=playlist_df["transition_score"].tolist(),
            name="Smoothness",
            marker_color="rgba(255,165,0,0.3)",
            yaxis="y2",
        ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1a1a1a",
        font=dict(color="#b3b3b3"),
        xaxis=dict(title="Position", gridcolor="#282828", tickvals=pos, ticktext=[str(p) for p in pos]),
        yaxis=dict(title="Feature Value [0–1]", gridcolor="#282828", range=[0, 1.1]),
        yaxis2=dict(title="Smoothness", overlaying="y", side="right", range=[0, 1.2], showgrid=False),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#333", borderwidth=1),
        margin=dict(l=10, r=10, t=10, b=10),
        height=280,
    )
    return fig


def bpm_chart(playlist_df: pd.DataFrame) -> go.Figure:
    if playlist_df.empty or "tempo" not in playlist_df.columns:
        return go.Figure()

    names = [f"{i}. {str(r['track_name'])[:20]}" for i, (_, r) in enumerate(playlist_df.iterrows(), 1)]
    tempos = playlist_df["tempo"].tolist()

    fig = go.Figure(go.Bar(
        x=list(range(1, len(tempos) + 1)),
        y=tempos,
        marker_color=[
            f"rgba(29,185,84,{min(1.0, 0.4 + t/200)})" for t in tempos
        ],
        hovertext=names,
        hoverinfo="text+y",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1a1a1a",
        font=dict(color="#b3b3b3"),
        xaxis=dict(title="Track #", gridcolor="#282828"),
        yaxis=dict(title="BPM", gridcolor="#282828"),
        margin=dict(l=10, r=10, t=10, b=10),
        height=200,
    )
    return fig


def feature_heatmap(playlist_df: pd.DataFrame) -> go.Figure:
    feats = ["danceability", "energy", "acousticness", "valence",
             "liveness", "instrumentalness", "speechiness"]
    feats = [f for f in feats if f in playlist_df.columns]
    if not feats:
        return go.Figure()

    names = [f"{i}. {str(r['track_name'])[:22]}" for i, (_, r) in enumerate(playlist_df.iterrows(), 1)]
    z = playlist_df[feats].values.T.tolist()

    fig = go.Figure(go.Heatmap(
        z=z,
        x=names,
        y=[f.capitalize() for f in feats],
        colorscale=[[0, "#121212"], [0.5, "#1DB954"], [1, "#ffffff"]],
        showscale=True,
        colorbar=dict(tickfont=dict(color="#b3b3b3")),
        hovertemplate="%{y}: %{z:.3f}<br>%{x}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1a1a1a",
        font=dict(color="#b3b3b3"),
        xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=11)),
        margin=dict(l=10, r=10, t=10, b=10),
        height=260,
    )
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────

def render_sidebar(songs_df: pd.DataFrame):
    with st.sidebar:
        st.markdown(
            "<div style='text-align:center;padding:20px 0 10px'>"
            "<span style='font-size:40px'>🎵</span><br>"
            "<span style='font-size:18px;font-weight:900;color:#1DB954'>Music Recommender</span><br>"
            "<span style='font-size:11px;color:#535353'>Hybrid AI Playlist Generator</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.divider()

        # User
        st.markdown("**👤 User**")
        users_df = get_users()
        user_options = users_df["username"].tolist()
        username = st.selectbox("Select user", user_options, label_visibility="collapsed")
        new_user = st.text_input("Or create new user:", placeholder="Enter username…")
        if new_user and new_user not in user_options:
            if st.button("Create user"):
                resolve_user(new_user)
                st.cache_data.clear()
                st.rerun()

        st.divider()

        # Genre filter
        st.markdown("**🎸 Genre Filter**")
        genres = ["All"] + sorted(songs_df["genre"].dropna().unique().tolist())
        genre = st.selectbox("Genre", genres, label_visibility="collapsed")
        genre_filter = None if genre == "All" else genre

        st.divider()

        # Playlist settings
        st.markdown("**⚙️ Playlist Settings**")
        playlist_size = st.slider("Playlist length", 5, 30, 20)
        cb_weight = st.slider(
            "Content ↔ Sequential weight",
            min_value=0.0, max_value=1.0, value=0.6, step=0.05,
            help="0 = pure sequential (GRU), 1 = pure content-based"
        )
        diversity_weight = st.slider(
            "Diversity",
            min_value=0.0, max_value=1.0, value=0.3, step=0.05,
            help="Higher = more varied playlist; 0 = maximum smoothness only"
        )
        exclude_listened = st.checkbox("Exclude heard songs", value=True)

        st.divider()

        # DB stats
        st.markdown("**📊 Database**")
        col1, col2 = st.columns(2)
        col1.metric("Songs", f"{len(songs_df):,}")
        from src.database.db import query_to_df
        hist_count = query_to_df("SELECT COUNT(*) as c FROM listening_history").iloc[0]["c"]
        col2.metric("History", int(hist_count))

    return username, genre_filter, playlist_size, cb_weight, diversity_weight, exclude_listened


# ── Main tabs ──────────────────────────────────────────────────────────────

def tab_search(songs_df: pd.DataFrame, username: str, genre_filter, playlist_size, cb_weight, diversity_weight, exclude_listened):
    st.markdown('<div class="section-header">🔍 Search & Generate Playlist</div>', unsafe_allow_html=True)

    col_search, col_btn = st.columns([4, 1])
    with col_search:
        query = st.text_input("Search by song or artist", placeholder="e.g. Shape of You, Ariana Grande…", label_visibility="collapsed")
    with col_btn:
        do_search = st.button("Search", use_container_width=True)

    if query:
        mask = (
            songs_df["track_name"].str.lower().str.contains(query.lower(), na=False) |
            songs_df["artist_name"].str.lower().str.contains(query.lower(), na=False)
        )
        if genre_filter:
            mask &= songs_df["genre"].str.lower() == genre_filter.lower()
        results = songs_df[mask].head(15)

        if results.empty:
            st.warning(f"No results for **{query}**")
        else:
            st.markdown(f"<span style='color:#b3b3b3;font-size:13px'>{len(results)} results</span>", unsafe_allow_html=True)
            for _, row in results.iterrows():
                c1, c2, c3, c4 = st.columns([3, 2, 1, 1])
                with c1:
                    st.markdown(
                        f"<div class='song-title'>🎵 {row['track_name']}</div>"
                        f"<div class='song-artist'>{row['artist_name']}</div>",
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.markdown(
                        f"<div class='song-meta'>🎸 {row.get('genre','')}</div>"
                        f"<div class='song-meta'>🥁 {row.get('tempo',0):.0f} BPM</div>",
                        unsafe_allow_html=True,
                    )
                with c3:
                    st.markdown(
                        f"<div class='song-meta'>⚡ E: {row.get('energy',0):.2f}</div>"
                        f"<div class='song-meta'>🌈 V: {row.get('valence',0):.2f}</div>",
                        unsafe_allow_html=True,
                    )
                with c4:
                    if st.button("▶ Play", key=f"play_{row['id']}"):
                        st.session_state["seed_id"]   = int(row["id"])
                        st.session_state["seed_name"] = f"{row['track_name']} — {row['artist_name']}"
                        st.session_state["username"]  = username
                        st.session_state["generate_now"] = True
                        st.rerun()
                st.markdown("<hr style='border:0;border-top:1px solid #282828;margin:4px 0'>", unsafe_allow_html=True)


def tab_playlist(songs_df, gen, username, genre_filter, playlist_size, cb_weight, diversity_weight, exclude_listened):
    from src.database.db import insert_history, get_user_history, save_playlist
    from src.evaluation.metrics import PlaylistEvaluator
    from src.playlist.generator import PlaylistGenerator

    st.markdown('<div class="section-header">🎶 Your Playlist</div>', unsafe_allow_html=True)

    # Trigger generation
    should_generate = st.session_state.get("generate_now", False)
    seed_id   = st.session_state.get("seed_id")
    seed_name = st.session_state.get("seed_name", "")

    if seed_name:
        st.markdown(
            f"<div style='background:#282828;border-radius:8px;padding:14px 18px;margin-bottom:16px;"
            f"border-left:4px solid #1DB954'>"
            f"<span style='color:#b3b3b3;font-size:11px'>NOW PLAYING</span><br>"
            f"<span style='font-size:17px;font-weight:900;color:#fff'>{seed_name}</span></div>",
            unsafe_allow_html=True,
        )

    if should_generate and seed_id:
        st.session_state["generate_now"] = False
        user_id = resolve_user(username)
        insert_history(user_id, seed_id)
        get_user_history_cached.clear()

        hist = get_user_history_cached(user_id, 30)
        hist_ids = hist["song_id"].tolist() if not hist.empty else []

        # Rebuild generator with updated alpha
        gen_used = PlaylistGenerator(gen.cb, gen.seq, alpha=cb_weight)

        with st.spinner("✨ Generating your perfect playlist…"):
            try:
                pl = gen_used.generate(
                    seed_song_id=seed_id,
                    songs_df=songs_df,
                    history_song_ids=hist_ids,
                    playlist_size=playlist_size,
                    genre_filter=genre_filter,
                    exclude_listened=exclude_listened,
                    diversity_weight=diversity_weight,
                )
                st.session_state["playlist"] = pl
                st.session_state["user_id"] = user_id
            except Exception as e:
                st.error(f"Error generating playlist: {e}")
                return

    playlist = st.session_state.get("playlist")
    if playlist is None or playlist.empty:
        st.markdown(
            "<div style='text-align:center;padding:60px;color:#535353'>"
            "<div style='font-size:48px'>🎵</div>"
            "<div style='font-size:16px;margin-top:12px'>Search a song and click ▶ Play to generate a playlist</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    # ── Stats row ──────────────────────────────────────────────────────────
    from src.playlist.generator import PlaylistGenerator as PG
    smooth = PG.playlist_smoothness(playlist)
    smooth_disp = f"{smooth:.3f}" if smooth == smooth else "N/A"
    avg_e  = float(playlist["energy"].mean()) if "energy" in playlist.columns else 0
    avg_v  = float(playlist["valence"].mean()) if "valence" in playlist.columns else 0
    avg_bpm = float(playlist["tempo"].mean()) if "tempo" in playlist.columns else 0
    # Replace NaN aggregates with 0
    avg_e = avg_e if avg_e == avg_e else 0.0
    avg_v = avg_v if avg_v == avg_v else 0.0
    avg_bpm = avg_bpm if avg_bpm == avg_bpm else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        f"<div class='metric-card'><div class='metric-value'>{smooth_disp}</div>"
        f"<div class='metric-label'>Smoothness</div></div>", unsafe_allow_html=True
    )
    m2.markdown(
        f"<div class='metric-card'><div class='metric-value'>{avg_e:.2f}</div>"
        f"<div class='metric-label'>Avg Energy</div></div>", unsafe_allow_html=True
    )
    m3.markdown(
        f"<div class='metric-card'><div class='metric-value'>{avg_v:.2f}</div>"
        f"<div class='metric-label'>Avg Valence</div></div>", unsafe_allow_html=True
    )
    m4.markdown(
        f"<div class='metric-card'><div class='metric-value'>{avg_bpm:.0f}</div>"
        f"<div class='metric-label'>Avg BPM</div></div>", unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts & Track list ────────────────────────────────────────────────
    col_list, col_charts = st.columns([1, 1])

    with col_list:
        st.markdown("**Track List**")
        for _, row in playlist.iterrows():
            ts_raw = row.get("transition_score", float("nan"))
            try:
                ts = float(ts_raw)
                if ts != ts:  # NaN check
                    ts = 0.0
            except (TypeError, ValueError):
                ts = 0.0
            color = "#1DB954" if ts > 0.96 else "#ffa500" if ts > 0.88 else "#e74c3c"
            st.markdown(
                f"<div class='song-card'>"
                f"<span style='color:#535353;font-size:11px;margin-right:8px'>{int(row['position']):02d}</span>"
                f"<span class='song-title'>{str(row['track_name'])[:38]}</span><br>"
                f"<span class='song-artist'>{str(row['artist_name'])[:30]}</span>"
                f"<span class='song-meta' style='float:right;margin-top:-18px'>"
                f"<span style='color:{color}'>{ts:.3f}</span> 🎵 {row.get('tempo',0):.0f} BPM"
                f"</span></div>",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            save_name = st.text_input("Playlist name", value="My Playlist", label_visibility="collapsed")
        with c2:
            if st.button("💾 Save Playlist", use_container_width=True):
                uid = st.session_state.get("user_id", resolve_user(username))
                song_ids = playlist["id"].tolist()
                from src.database.db import save_playlist
                pid = save_playlist(uid, save_name, song_ids)
                st.success(f"✅ Saved as **{save_name}** (id={pid})")

    with col_charts:
        st.markdown("**Feature Flow**")
        st.plotly_chart(transition_chart(playlist), use_container_width=True, config={"displayModeBar": False})

        st.markdown("**BPM Progression**")
        st.plotly_chart(bpm_chart(playlist), use_container_width=True, config={"displayModeBar": False})


def tab_analysis(songs_df, gen):
    st.markdown('<div class="section-header">📊 Deep Analysis</div>', unsafe_allow_html=True)

    playlist = st.session_state.get("playlist")
    if playlist is None or playlist.empty:
        st.info("Generate a playlist first to see analysis.")
        return

    # Heatmap
    st.markdown("**Feature Heatmap — All Tracks**")
    st.plotly_chart(feature_heatmap(playlist), use_container_width=True, config={"displayModeBar": False})

    st.markdown("<br>", unsafe_allow_html=True)

    # Seed song radar vs playlist average
    if "seed_id" in st.session_state:
        seed_row = songs_df[songs_df["id"] == st.session_state["seed_id"]]
        if not seed_row.empty:
            avg_row = playlist.mean(numeric_only=True)
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                st.markdown("**Seed Song Profile**")
                st.plotly_chart(
                    radar_chart(seed_row.iloc[0], title=str(seed_row.iloc[0].get("track_name", ""))[:25]),
                    use_container_width=True, config={"displayModeBar": False}
                )
            with col_r2:
                st.markdown("**Playlist Average Profile**")
                st.plotly_chart(
                    radar_chart(avg_row, title="Playlist Average"),
                    use_container_width=True, config={"displayModeBar": False}
                )

    st.markdown("<br>", unsafe_allow_html=True)

    # Full evaluation report
    st.markdown("**Evaluation Metrics**")
    from src.evaluation.metrics import PlaylistEvaluator
    ev = PlaylistEvaluator(songs_df)
    metrics = ev.evaluate(playlist)

    smooth_keys = ["smoothness_score", "min_transition", "mean_transition"]
    flow_keys   = ["avg_tempo_gradient", "avg_energy_gradient", "avg_valence_gradient"]
    qty_keys    = ["diversity_score", "novelty_score", "feature_variance"]

    def metrics_section(title, keys):
        st.markdown(f"*{title}*")
        cols = st.columns(len(keys))
        for col, k in zip(cols, keys):
            val = metrics.get(k, None)
            try:
                fval = float(val)
                is_valid = fval == fval  # False if NaN
            except (TypeError, ValueError):
                is_valid = False
            disp = f"{fval:.4f}" if is_valid else "N/A"
            col.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-value' style='font-size:20px'>{disp}</div>"
                f"<div class='metric-label'>{k.replace('_', ' ')}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    metrics_section("🔗 Smoothness", smooth_keys)
    st.markdown("<br>", unsafe_allow_html=True)
    metrics_section("🌊 Feature Gradients (↓ better)", flow_keys)
    st.markdown("<br>", unsafe_allow_html=True)
    metrics_section("🌟 Quality", qty_keys)


def tab_history(username: str, songs_df: pd.DataFrame):
    st.markdown('<div class="section-header">📜 Listening History</div>', unsafe_allow_html=True)
    user_id = resolve_user(username)
    hist = get_user_history_cached(user_id, 30)

    if hist.empty:
        st.info("No listening history yet. Start by searching and playing a song!")
        return

    st.markdown(f"<span style='color:#b3b3b3;font-size:13px'>Last {len(hist)} plays</span>", unsafe_allow_html=True)

    for _, row in hist.iterrows():
        c1, c2, c3 = st.columns([3, 2, 1])
        with c1:
            st.markdown(
                f"<div class='song-title'>🎵 {str(row.get('track_name',''))[:40]}</div>"
                f"<div class='song-artist'>{str(row.get('artist_name',''))[:30]}</div>",
                unsafe_allow_html=True,
            )
        with c2:
            played = str(row.get("played_at", ""))[:16]
            st.markdown(f"<div class='song-meta'>🕐 {played}</div>", unsafe_allow_html=True)
        with c3:
            sid = int(row.get("song_id", 0))
            if st.button("▶ Play again", key=f"hist_{sid}_{row.get('id',0)}"):
                st.session_state["seed_id"]   = sid
                st.session_state["seed_name"] = f"{row.get('track_name','')} — {row.get('artist_name','')}"
                st.session_state["generate_now"] = True
                st.session_state["active_tab"] = 1
                st.rerun()
        st.markdown("<hr style='border:0;border-top:1px solid #282828;margin:3px 0'>", unsafe_allow_html=True)


def tab_catalogue(songs_df: pd.DataFrame, genre_filter):
    st.markdown('<div class="section-header">🗂️ Song Catalogue</div>', unsafe_allow_html=True)

    # Genre distribution
    col_chart, col_stats = st.columns([3, 1])
    with col_chart:
        genre_counts = songs_df["genre"].value_counts().reset_index()
        genre_counts.columns = ["genre", "count"]
        fig = px.bar(
            genre_counts, x="genre", y="count",
            color="count",
            color_continuous_scale=[[0, "#282828"], [1, "#1DB954"]],
            labels={"count": "Songs", "genre": "Genre"},
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1a1a",
            font=dict(color="#b3b3b3"),
            xaxis=dict(gridcolor="#282828"),
            yaxis=dict(gridcolor="#282828"),
            showlegend=False,
            margin=dict(l=10, r=10, t=10, b=10),
            height=280,
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with col_stats:
        st.metric("Total Songs", f"{len(songs_df):,}")
        st.metric("Genres", songs_df["genre"].nunique())
        st.metric("Artists", songs_df["artist_name"].nunique())
        avg_bpm = songs_df["tempo"].mean()
        st.metric("Avg BPM", f"{avg_bpm:.0f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Energy / Valence scatter
    st.markdown("**Energy vs Valence Distribution**")
    sample = songs_df.sample(min(2000, len(songs_df)), random_state=42)
    if genre_filter:
        sample = songs_df[songs_df["genre"] == genre_filter].sample(
            min(2000, len(songs_df[songs_df["genre"] == genre_filter])), random_state=42
        )
    fig2 = px.scatter(
        sample, x="energy", y="valence", color="genre",
        hover_data=["track_name", "artist_name", "tempo"],
        opacity=0.6, size_max=4,
        color_discrete_sequence=px.colors.qualitative.Vivid,
    )
    fig2.update_traces(marker_size=4)
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1a1a",
        font=dict(color="#b3b3b3"),
        xaxis=dict(title="Energy", gridcolor="#282828"),
        yaxis=dict(title="Valence", gridcolor="#282828"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=10, b=10),
        height=350,
    )
    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})


# ── App entry ──────────────────────────────────────────────────────────────

def main():
    songs_df, cb, seq, gen = load_resources()

    username, genre_filter, playlist_size, cb_weight, diversity_weight, exclude_listened = render_sidebar(songs_df)

    tab_labels = ["🔍 Search", "🎶 Playlist", "📊 Analysis", "📜 History", "🗂️ Catalogue"]
    active = st.session_state.get("active_tab", 0)

    tabs = st.tabs(tab_labels)

    with tabs[0]:
        tab_search(songs_df, username, genre_filter, playlist_size, cb_weight, diversity_weight, exclude_listened)

    with tabs[1]:
        tab_playlist(songs_df, gen, username, genre_filter, playlist_size, cb_weight, diversity_weight, exclude_listened)

    with tabs[2]:
        tab_analysis(songs_df, gen)

    with tabs[3]:
        tab_history(username, songs_df)

    with tabs[4]:
        tab_catalogue(songs_df, genre_filter)


if __name__ == "__main__":
    main()
