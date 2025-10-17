#pulls nba data into postgres table
# pulls NBA data into Postgres tables
import argparse, time
from typing import Optional
import pandas as pd
from requests.exceptions import ReadTimeout, RequestException
from urllib3.exceptions import ReadTimeoutError
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from nba_api.stats.static import teams as nba_teams
from nba_api.stats.static import players as nba_players
from nba_api.stats.endpoints import leaguegamefinder, boxscoretraditionalv2

# ---------- utils ----------
def get_engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True, future=True)

def sleep_polite(sec: float = 1.0): time.sleep(sec)

def parse_minutes(mmss: Optional[str]) -> Optional[float]:
    """'MM:SS' -> decimal minutes (e.g. '34:21' -> 34.35)"""
    if not mmss or not isinstance(mmss, str):
        return None
    if ":" not in mmss:
        try: return float(mmss)
        except: return None
    mm, ss = mmss.split(":")
    try: return round(int(mm) + int(ss)/60.0, 2)
    except: return None

PER_GAME_SLEEP_SECONDS = 1.5
REST_EVERY_GAMES = 50
REST_DURATION_SECONDS = 90.0
MAX_BOX_SCORE_ATTEMPTS = 3
BOX_SCORE_RETRIES = 8
BOX_SCORE_TIMEOUT = 90.0
BOX_SCORE_RETRY_DELAY = 4.0

# ---------- fetch ----------
def fetch_dim_team_df() -> pd.DataFrame:
    df = pd.DataFrame(nba_teams.get_teams()).rename(
        columns={"id": "team_id", "full_name": "team_name", "abbreviation": "team_abbr"}
    )
    for c in ("conference", "division"):
        if c not in df.columns:
            df[c] = None
    df["is_active"] = True
    return df[["team_id", "team_name", "team_abbr", "conference", "division", "is_active"]]

def fetch_dim_player_df(active_only: bool = False) -> pd.DataFrame:
    p = nba_players.get_active_players() if active_only else nba_players.get_players()
    df = pd.DataFrame(p).rename(columns={
        "id":"player_id",
        "full_name":"player_fullname",
        "first_name":"player_firstname",
        "last_name":"player_lastname",
    })
    df["position"] = None
    df["is_active"] = df.get("is_active", True)
    return df[["player_id","player_fullname","player_firstname","player_lastname","position","is_active"]]

def fetch_team_game_rows(season: str, season_type: str) -> pd.DataFrame:
    lgf = leaguegamefinder.LeagueGameFinder(
        league_id_nullable="00",
        season_nullable=season,
        season_type_nullable=season_type
    )
    df = lgf.get_data_frames()[0][["GAME_ID","TEAM_ID","GAME_DATE","MATCHUP","PTS"]].rename(
        columns={"GAME_ID":"game_id","TEAM_ID":"team_id","GAME_DATE":"game_date","PTS":"pts"}
    )
    # home row if " vs ", away row if " @ "
    m = df["MATCHUP"].astype(str)
    df["is_home"] = m.str.contains(r"\svs\.?\s", case=False, na=False)
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
    df = df.sort_values(["game_id","team_id"]).drop_duplicates(subset=["game_id","is_home"], keep="first")
    return df

def derive_fact_game_df(team_rows: pd.DataFrame, season: str, season_type: str) -> pd.DataFrame:
    df = team_rows.dropna(subset=["game_id"]).copy()
    home = (
        df[df["is_home"]]
        .sort_values(["game_id","team_id"])
        .drop_duplicates(subset=["game_id"], keep="first")
        .rename(columns={"team_id":"home_team_id","pts":"home_pts"})
        [["game_id","game_date","home_team_id","home_pts"]]
    )

    # One unique away row per game
    away = (
        df[~df["is_home"]]
        .sort_values(["game_id","team_id"])
        .drop_duplicates(subset=["game_id"], keep="first")
        .rename(columns={"team_id":"away_team_id","pts":"away_pts"})
        [["game_id","away_team_id","away_pts"]]
    )
    m = home.merge(away, on="game_id", suffixes=("_home","_away"), validate="one_to_one")
    m = m.rename(columns={
        "team_id_home":"home_team_id",
        "team_id_away":"away_team_id",
        "pts_home":"home_pts",
        "pts_away":"away_pts",
    })
    merged = home.merge(away, on="game_id", how="inner", validate="one_to_one")
    merged["season"] = season
    merged["season_type"] = season_type

    return merged[[
        "game_id","season","season_type","game_date",
        "home_team_id","away_team_id","home_pts","away_pts"
    ]]

def fetch_boxscore_player_df(
    game_id: str,
    *,
    retries: int = BOX_SCORE_RETRIES,
    timeout: float = BOX_SCORE_TIMEOUT,
    retry_delay: float = BOX_SCORE_RETRY_DELAY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    last_err: Optional[Exception] = None
    frames = None
    for attempt in range(1, retries + 1):
        try:
            frames = boxscoretraditionalv2.BoxScoreTraditionalV2(
                game_id=game_id,
                timeout=timeout,
            ).get_data_frames()
            break
        except (ReadTimeout, RequestException, ReadTimeoutError) as exc:
            last_err = exc
            if attempt == retries:
                raise
            wait = retry_delay * attempt
            print(
                f"[WARN] box score timeout for {game_id} "
                f"(attempt {attempt}/{retries}): {exc}; retrying in {wait:.1f}s"
            )
            sleep_polite(wait)
        except Exception:
            raise
    if frames is None:
        if last_err is not None:
            raise last_err
        raise RuntimeError(f"Box score fetch failed for {game_id}")

    raw = frames[0]
    p = raw.rename(columns={
        "GAME_ID":"game_id","PLAYER_ID":"player_id","TEAM_ID":"team_id",
        "START_POSITION":"started","MIN":"minutes",
        "PTS":"pts","REB":"reb","AST":"ast","STL":"stl","BLK":"blk","TO":"tov",
        "FGM":"fgm","FGA":"fga","FG3M":"fg3m","FG3A":"fg3a","FTM":"ftm","FTA":"fta",
        "PLUS_MINUS":"plus_minus",
    })
    # started: non-empty string -> True
    p["started"] = p["started"].fillna("").astype(str).str.len().gt(0)
    p["minutes"] = p["minutes"].apply(parse_minutes)
    keep = ["game_id","player_id","team_id","started","minutes","pts","reb","ast","stl","blk","tov","fgm","fga","fg3m","fg3a","ftm","fta","plus_minus"]
    p = p[keep]
    stat_cols = ["pts","reb","ast","stl","blk","tov","fgm","fga","fg3m","fg3a","ftm","fta","plus_minus"]
    p[stat_cols] = (
        p[stat_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .round()
        .astype(int)
    )

    player_meta = build_player_meta_df(raw)
    return p, player_meta

def build_player_meta_df(raw: pd.DataFrame) -> pd.DataFrame:
    cols = ["PLAYER_ID", "PLAYER_NAME"]
    if not all(c in raw.columns for c in cols):
        return pd.DataFrame(columns=["player_id", "player_fullname", "player_firstname", "player_lastname", "position", "is_active"])
    meta = raw[cols].dropna(subset=["PLAYER_ID"]).drop_duplicates(subset=["PLAYER_ID"]).copy()
    meta["player_id"] = pd.to_numeric(meta["PLAYER_ID"], errors="coerce")
    meta = meta.dropna(subset=["player_id"]).copy()
    meta["player_id"] = meta["player_id"].astype(int)
    meta["player_fullname"] = meta["PLAYER_NAME"].astype(str)
    parts = meta["player_fullname"].str.split(" ", n=1)
    meta["player_firstname"] = parts.str[0]
    meta["player_lastname"] = parts.str[1].fillna("")
    meta["position"] = None
    meta["is_active"] = True
    meta = meta[["player_id", "player_fullname", "player_firstname", "player_lastname", "position", "is_active"]]
    return meta

def ensure_players_exist(engine: Engine, player_meta: pd.DataFrame):
    if player_meta.empty:
        return
    meta = player_meta.dropna(subset=["player_id"]).copy()
    if meta.empty:
        return
    meta["player_id"] = meta["player_id"].astype(int)
    ids = sorted(meta["player_id"].unique().tolist())
    if not ids:
        return
    existing_sql = text("SELECT player_id FROM public.dim_player WHERE player_id = ANY(:ids)")
    with engine.connect() as conn:
        existing_ids = {row[0] for row in conn.execute(existing_sql, {"ids": ids})}
    missing = meta[~meta["player_id"].isin(existing_ids)]
    if not missing.empty:
        upsert_dim_player(engine, missing)

def load_boxscore(
    engine: Engine,
    game_id: str,
    *,
    retries: int = BOX_SCORE_RETRIES,
    timeout: float = BOX_SCORE_TIMEOUT,
    retry_delay: float = BOX_SCORE_RETRY_DELAY,
):
    player_stats, player_meta = fetch_boxscore_player_df(
        game_id,
        retries=retries,
        timeout=timeout,
        retry_delay=retry_delay,
    )
    ensure_players_exist(engine, player_meta)
    if not player_stats.empty:
        upsert_fact_player_game(engine, player_stats)


def process_game_attempt(
    engine: Engine,
    game_ids: list[str],
    *,
    attempt: int,
    total_games: int,
    completed_before: int,
    per_game_sleep: float,
    rest_every: int,
    rest_duration: float,
    fetch_kwargs: dict,
) -> list[str]:
    failed: list[str] = []
    count = len(game_ids)
    consecutive_failures = 0
    for offset, gid in enumerate(game_ids, 1):
        global_idx = completed_before + offset
        try:
            load_boxscore(engine, gid, **fetch_kwargs)
            consecutive_failures = 0
        except Exception as e:
            print(f"[WARN] box score failed for {gid} (attempt {attempt}): {e}")
            failed.append(gid)
            consecutive_failures += 1
            if consecutive_failures >= 3:
                cooldown = max(rest_duration, 60.0) * min(3, attempt + 1)
                print(
                    f"[INFO] Extra cooldown for {cooldown:.1f}s after {consecutive_failures} consecutive failures"
                )
                sleep_polite(cooldown)
                consecutive_failures = 0
        sleep_polite(per_game_sleep)
        if rest_every and offset % rest_every == 0 and offset < count:
            print(f"[INFO] Cooling down for {rest_duration:.1f}s (attempt {attempt})...")
            sleep_polite(rest_duration)
        if attempt == 1 and global_idx % 50 == 0:
            print(f"...processed {global_idx}/{total_games} games")
    return failed

def upsert_dim_team(engine: Engine, df: pd.DataFrame):
    sql = text("""
        INSERT INTO public.dim_team
            (team_id, team_name, team_abbr, conference, division, is_active, src_updated_at)
        VALUES
            (:team_id, :team_name, :team_abbr, :conference, :division, :is_active, now())
        ON CONFLICT (team_id) DO UPDATE SET
            team_name = EXCLUDED.team_name,
            team_abbr = EXCLUDED.team_abbr,
            conference = EXCLUDED.conference,
            division = EXCLUDED.division,
            is_active = EXCLUDED.is_active,
            src_updated_at = now();
    """)
    with engine.begin() as c:
        c.execute(sql, df.to_dict(orient="records"))

def upsert_dim_player(engine: Engine, df: pd.DataFrame):
    sql = text("""
        INSERT INTO public.dim_player
            (player_id, player_fullname, player_firstname, player_lastname, position, is_active, src_updated_at)
        VALUES
            (:player_id, :player_fullname, :player_firstname, :player_lastname, :position, :is_active, now())
        ON CONFLICT (player_id) DO UPDATE SET
            player_fullname = EXCLUDED.player_fullname,
            player_firstname = EXCLUDED.player_firstname,
            player_lastname = EXCLUDED.player_lastname,
            position = EXCLUDED.position,
            is_active = EXCLUDED.is_active,
            src_updated_at = now();
    """)
    with engine.begin() as c:
        c.execute(sql, df.to_dict(orient="records"))

def upsert_fact_game(engine: Engine, df: pd.DataFrame):
    sql = text("""
        INSERT INTO public.fact_game
            (game_id, season, season_type, game_date, home_team_id, away_team_id, home_pts, away_pts, src_updated_at)
        VALUES
            (:game_id, :season, :season_type, :game_date, :home_team_id, :away_team_id, :home_pts, :away_pts, now())
        ON CONFLICT (game_id) DO UPDATE SET
            season = EXCLUDED.season,
            season_type = EXCLUDED.season_type,
            game_date = EXCLUDED.game_date,
            home_team_id = EXCLUDED.home_team_id,
            away_team_id = EXCLUDED.away_team_id,
            home_pts = EXCLUDED.home_pts,
            away_pts = EXCLUDED.away_pts,
            src_updated_at = now();
    """)
    d = df.copy()
    d["game_date"] = pd.to_datetime(d["game_date"]).dt.date
    with engine.begin() as c:
        c.execute(sql, d.to_dict(orient="records"))

def upsert_fact_player_game(engine: Engine, df: pd.DataFrame):
    sql = text("""
        INSERT INTO public.fact_player_game
            (game_id, player_id, team_id, started, minutes,
             pts, reb, ast, stl, blk, tov, fgm, fga, fg3m, fg3a, ftm, fta, plus_minus)
        VALUES
            (:game_id, :player_id, :team_id, :started, :minutes,
             :pts, :reb, :ast, :stl, :blk, :tov, :fgm, :fga, :fg3m, :fg3a, :ftm, :fta, :plus_minus)
        ON CONFLICT (game_id, player_id) DO UPDATE SET
            team_id = EXCLUDED.team_id,
            started = EXCLUDED.started,
            minutes = EXCLUDED.minutes,
            pts = EXCLUDED.pts, reb = EXCLUDED.reb, ast = EXCLUDED.ast,
            stl = EXCLUDED.stl, blk = EXCLUDED.blk, tov = EXCLUDED.tov,
            fgm = EXCLUDED.fgm, fga = EXCLUDED.fga,
            fg3m = EXCLUDED.fg3m, fg3a = EXCLUDED.fg3a,
            ftm = EXCLUDED.ftm, fta = EXCLUDED.fta,
            plus_minus = EXCLUDED.plus_minus;
    """)
    with engine.begin() as c:
        c.execute(sql, df.to_dict(orient="records"))

# ---------- flow ----------
def load_dimensions(engine: Engine, active_only=False):
    team_df = fetch_dim_team_df()
    upsert_dim_team(engine, team_df)
    player_df = fetch_dim_player_df(active_only=active_only)
    upsert_dim_player(engine, player_df)


def ingest_season(engine: Engine, season: str, season_type: str):
    team_rows = fetch_team_game_rows(season, season_type)
    fact_games = derive_fact_game_df(team_rows, season, season_type)
    upsert_fact_game(engine, fact_games)

    game_ids = sorted(fact_games["game_id"].unique())
    total_games = len(game_ids)
    if not total_games:
        print(f"[INFO] No games found for {season} ({season_type}).")
        return

    remaining = game_ids
    fetch_kwargs = {
        "retries": BOX_SCORE_RETRIES,
        "timeout": BOX_SCORE_TIMEOUT,
        "retry_delay": BOX_SCORE_RETRY_DELAY,
    }

    for attempt in range(1, MAX_BOX_SCORE_ATTEMPTS + 1):
        if not remaining:
            break

        completed_before = total_games - len(remaining)

        attempt_fetch_kwargs = dict(fetch_kwargs)
        if attempt > 1:
            attempt_fetch_kwargs["retries"] = fetch_kwargs["retries"] + 2
            attempt_fetch_kwargs["timeout"] = fetch_kwargs["timeout"] + 15 * attempt
            attempt_fetch_kwargs["retry_delay"] = fetch_kwargs["retry_delay"] * attempt
            wait = REST_DURATION_SECONDS * max(2, attempt)
            print(
                f"[INFO] Retrying {len(remaining)} game(s) (attempt {attempt}/{MAX_BOX_SCORE_ATTEMPTS}) after a {wait:.1f}s cooldown..."
            )
            sleep_polite(wait)

        per_game_sleep = PER_GAME_SLEEP_SECONDS * attempt
        rest_duration = REST_DURATION_SECONDS * attempt

        failures = process_game_attempt(
            engine,
            remaining,
            attempt=attempt,
            total_games=total_games,
            completed_before=completed_before,
            per_game_sleep=per_game_sleep,
            rest_every=REST_EVERY_GAMES,
            rest_duration=rest_duration,
            fetch_kwargs=attempt_fetch_kwargs,
        )
        remaining = failures

    if remaining:
        sample = ", ".join(remaining[:10])
        if len(remaining) > 10:
            sample += ", ..."
        print(
            f"[WARN] {len(remaining)} game(s) still failed after {MAX_BOX_SCORE_ATTEMPTS} attempts: {sample}"
        )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--season", required=True)                       # e.g., "2023-24"
    ap.add_argument("--season_type", "--season-type",
                    dest="season_type", default="Regular Season")    # accept both names
    ap.add_argument("--active-players-only", action="store_true")
    a = ap.parse_args()

    print("[INFO] DB URL:", a.db)
    engine = get_engine(a.db)

    print("[INFO] Loading dimensions...")
    load_dimensions(engine, active_only=a.active_players_only)

    print(f"[INFO] Ingesting games/boxes for {a.season} ({a.season_type})...")
    ingest_season(engine, a.season, a.season_type)

    print("[DONE]")

if __name__ == "__main__":
    main()




