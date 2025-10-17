# NBA-datapipline
NBA analytics stack: ETL to PostgreSQL, SQL features, and logistic regression predictions.

End-to-end NBA analytics stack: Python ETL → PostgreSQL → SQL feature layer → scikit-learn baseline model (home-win probability). Includes robust upserts, opponent joins, and leakage-free rolling features across 2010–2025 seasons.

Results (baseline): AUC 0.669, Accuracy 0.629, LogLoss 0.639 on a held-out test set.

Features

Data ingest from nba_api (teams, players, games, box scores) with polite rate limiting and retry logic

PostgreSQL warehouse with a simple dimensional schema (dim_team, dim_player, fact_game, fact_box_score)

Robust upserts to keep data fresh/idempotent

Analytics layer in SQL: opponent joins, materialized views, and leak-free rolling features

Modeling in scikit-learn (Logistic Regression) to predict home-win probability

Reproducible scripts and lightweight configs

Repository structure
.
├─ sql/
│  ├─ schema.sql
│  ├─ views/
│  │  ├─ mv_features.sql
│  │  └─ helpers.sql
│  └─ seeds/                # optional static maps / lookups
├─ src/
│  ├─ ingest_nba.py         # ETL entrypoint
│  ├─ db.py                 # engine helpers, upsert utilities
│  ├─ features_sql.py       # deploy materialized views
│  ├─ train_baseline.py     # model training & eval
│  └─ utils.py              # retry, sleep_polite, parsing helpers
├─ notebooks/               # optional EDA
├─ .env.example
├─ requirements.txt
└─ README.md

Quick start
1) Prereqs

Python 3.11+

PostgreSQL 14+

Git

2) Setup environment
# clone
git clone https://github.com/<your-username>/<repo>.git
cd <repo>

# venv
python -m venv .venv
# Windows
. .venv/Scripts/activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

3) Configure database

Create a database and a user (example):

CREATE DATABASE nba_analytics;
CREATE USER nba_user WITH PASSWORD 'nba_pass';
GRANT ALL PRIVILEGES ON DATABASE nba_analytics TO nba_user;


Set your connection string in .env:

# .env
DATABASE_URL=postgresql+psycopg2://nba_user:nba_pass@localhost:5432/nba_analytics


Initialize schema:

psql $DATABASE_URL -f sql/schema.sql

Load data (ETL)
Seasons to ingest

By default the scripts target 2010–2025. You can change the range with flags.

# Teams & players (dimensions) + games + box scores
python src/ingest_nba.py --start-season 2010 --end-season 2025


What it does

Calls nba_api endpoints with retries and backoff

Normalizes to DataFrames

Upserts into:

dim_team(team_id, team_name, abbreviation, ...)

dim_player(player_id, full_name, ...)

fact_game(game_id, season, game_date, home_team_id, away_team_id, home_pts, away_pts, result, ...)

fact_box_score(game_id, player_id, minutes, fga, fgm, pts, ast, reb, stl, tov, ... )

Expected scale after first run: ~19k+ player-game rows (and growing as seasons load).

Tip: nba_api rate limits. The script uses sleep_polite() and retries to avoid timeouts.

Analytics layer (SQL)

Deploy helper functions and materialized views:

psql $DATABASE_URL -f sql/views/helpers.sql
psql $DATABASE_URL -f sql/views/mv_features.sql

Example: opponent join + leak-free rolling features
-- Simplified illustration
CREATE MATERIALIZED VIEW IF NOT EXISTS mv_team_rolling AS
WITH games AS (
  SELECT
    g.game_id,
    g.season,
    g.game_date,
    g.home_team_id,
    g.away_team_id,
    g.home_pts,
    g.away_pts,
    CASE WHEN g.home_pts > g.away_pts THEN 1 ELSE 0 END AS home_win
  FROM fact_game g
),
per_team AS (
  SELECT
    game_id,
    team_id,
    opp_team_id,
    is_home,
    team_pts,
    opp_pts,
    game_date,
    season
  FROM (
    SELECT
      game_id, season, game_date,
      home_team_id  AS team_id,
      away_team_id  AS opp_team_id,
      TRUE          AS is_home,
      home_pts      AS team_pts,
      away_pts      AS opp_pts
    FROM games
    UNION ALL
    SELECT
      game_id, season, game_date,
      away_team_id, home_team_id, FALSE, away_pts, home_pts
    FROM games
  ) t
),
rolled AS (
  SELECT
    team_id,
    game_id,
    is_home,
    season,
    game_date,
    team_pts,
    opp_pts,
    -- leakage-free: only prior games count
    AVG(team_pts) OVER w AS avg_pts_last_10,
    AVG(opp_pts)  OVER w AS avg_opp_pts_last_10
  FROM per_team
  WINDOW w AS (
    PARTITION BY team_id
    ORDER BY game_date
    ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
  )
)
SELECT * FROM rolled;


Materialized views are refreshed when needed:

REFRESH MATERIALIZED VIEW CONCURRENTLY mv_team_rolling;

Modeling

Train and evaluate a baseline home-win classifier:

python src/train_baseline.py \
  --feature-view mv_team_rolling \
  --label-source fact_game \
  --test-size 0.2 \
  --seed 42


Model: scikit-learn LogisticRegression
Metrics (held-out): AUC 0.669, Accuracy 0.629, LogLoss 0.639

Outputs:

models/baseline_logreg.joblib

reports/metrics.json

reports/feature_importance.csv (when applicable)

Common tasks

Update latest season only

python src/ingest_nba.py --start-season 2025 --end-season 2025
psql $DATABASE_URL -c "REFRESH MATERIALIZED VIEW CONCURRENTLY mv_team_rolling;"


Inspect what’s loaded

SELECT season, COUNT(*) AS games
FROM fact_game
GROUP BY season
ORDER BY season;

SELECT COUNT(*) FROM fact_box_score;


Run from VS Code

Open the folder → select your Python interpreter (.venv)

Use the built-in Run button on ingest_nba.py or train_baseline.py

Configure args in .vscode/launch.json if you want one-click runs

Configuration

.env.example

DATABASE_URL=postgresql+psycopg2://nba_user:nba_pass@localhost:5432/nba_analytics
START_SEASON=2010
END_SEASON=2025
NBA_API_TIMEOUT=30
SLEEP_SECS=1.0

Roadmap

Add team/game Elo and rest-day features

XGBoost / LightGBM comparison

Hyperparameter tuning and calibration

Backtesting by season “as of” date

Docker compose (Postgres + app) for 1-command spin-up

Troubleshooting

ReadTimeout from nba_api → rerun; the ETL auto-retries with backoff

Nothing appears in Postgres → confirm DATABASE_URL, run sql/schema.sql, check script logs

Duplicate rows → upserts should prevent this; re-run ETL safely

Slow queries → add indexes in sql/schema.sql (game_date, team_id, season)
