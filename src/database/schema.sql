-- ====================================================
-- Music Recommender System - Database Schema
-- MySQL 9.6
-- ====================================================

CREATE DATABASE IF NOT EXISTS music_recommender
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE music_recommender;

-- --------------------------------------------------
-- Songs table: stores tracks + acoustic features
-- --------------------------------------------------
CREATE TABLE IF NOT EXISTS songs (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    track_id      VARCHAR(64)    NOT NULL UNIQUE,
    track_name    VARCHAR(512)   NOT NULL,
    artist_name   VARCHAR(512)   NOT NULL,
    album_name    VARCHAR(512),
    genre         VARCHAR(128),
    -- acoustic features (all [0,1] normalized by Spotify, except tempo & loudness)
    danceability  FLOAT          NOT NULL DEFAULT 0,
    energy        FLOAT          NOT NULL DEFAULT 0,
    loudness      FLOAT          NOT NULL DEFAULT 0,  -- dB, typically -60 to 0
    speechiness   FLOAT          NOT NULL DEFAULT 0,
    acousticness  FLOAT          NOT NULL DEFAULT 0,
    instrumentalness FLOAT       NOT NULL DEFAULT 0,
    liveness      FLOAT          NOT NULL DEFAULT 0,
    valence       FLOAT          NOT NULL DEFAULT 0,
    tempo         FLOAT          NOT NULL DEFAULT 0,  -- BPM
    duration_ms   INT            NOT NULL DEFAULT 0,
    time_signature TINYINT       NOT NULL DEFAULT 4,
    music_key     TINYINT        NOT NULL DEFAULT 0,  -- 0-11 (C..B)
    mode          TINYINT        NOT NULL DEFAULT 1,  -- 0=minor, 1=major
    popularity    TINYINT        NOT NULL DEFAULT 0,  -- 0-100
    created_at    TIMESTAMP      DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_genre (genre),
    INDEX idx_artist (artist_name(64)),
    INDEX idx_popularity (popularity)
) ENGINE=InnoDB;


-- --------------------------------------------------
-- Users table
-- --------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    username      VARCHAR(128)   NOT NULL UNIQUE,
    created_at    TIMESTAMP      DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;


-- --------------------------------------------------
-- Listening history: ordered stream of plays per user
-- --------------------------------------------------
CREATE TABLE IF NOT EXISTS listening_history (
    id            BIGINT AUTO_INCREMENT PRIMARY KEY,
    user_id       INT            NOT NULL,
    song_id       INT            NOT NULL,
    played_at     TIMESTAMP      DEFAULT CURRENT_TIMESTAMP,
    session_id    VARCHAR(64),
    FOREIGN KEY (user_id)  REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (song_id)  REFERENCES songs(id) ON DELETE CASCADE,
    INDEX idx_user_time (user_id, played_at),
    INDEX idx_session (session_id)
) ENGINE=InnoDB;


-- --------------------------------------------------
-- Playlists
-- --------------------------------------------------
CREATE TABLE IF NOT EXISTS playlists (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    user_id       INT            NOT NULL,
    name          VARCHAR(256),
    created_at    TIMESTAMP      DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS playlist_songs (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    playlist_id   INT            NOT NULL,
    song_id       INT            NOT NULL,
    position      SMALLINT       NOT NULL,
    FOREIGN KEY (playlist_id) REFERENCES playlists(id) ON DELETE CASCADE,
    FOREIGN KEY (song_id)     REFERENCES songs(id) ON DELETE CASCADE,
    UNIQUE KEY uq_playlist_pos (playlist_id, position)
) ENGINE=InnoDB;


-- --------------------------------------------------
-- Pre-computed song-song similarity cache (optional)
-- --------------------------------------------------
CREATE TABLE IF NOT EXISTS song_similarity (
    song_a        INT NOT NULL,
    song_b        INT NOT NULL,
    cosine_sim    FLOAT NOT NULL,
    PRIMARY KEY (song_a, song_b),
    FOREIGN KEY (song_a) REFERENCES songs(id) ON DELETE CASCADE,
    FOREIGN KEY (song_b) REFERENCES songs(id) ON DELETE CASCADE
) ENGINE=InnoDB;
