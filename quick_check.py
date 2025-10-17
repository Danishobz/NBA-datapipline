import argparse, pandas as pd
from sqlalchemy import create_engine, text
from nba_api.stats.static import teams as nba_teams

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True)
args = ap.parse_args()

engine = create_engine(args.db, pool_pre_ping=True, future=True)

# A) Can we fetch teams from nba_api?
teams = nba_teams.get_teams()
print(f"[A] nba_api returned teams: {len(teams)} (should be > 0)")

# B) Can we see the table and write a single upsert?
with engine.begin() as c:
    # existence + rowcount before
    before = c.execute(text("SELECT COUNT(*) FROM public.dim_team")).scalar()
    print(f"[B] dim_team BEFORE: {before}")

    # upsert two real teams (no duplicates thanks to ON CONFLICT)
    df = pd.DataFrame(teams)[:2].rename(columns={
        "id":"team_id","full_name":"team_name","abbreviation":"team_abbr"
    })
    rows = df[["team_id","team_name","team_abbr"]].assign(is_active=True).to_dict("records")

    c.execute(text("""
        INSERT INTO public.dim_team (team_id, team_name, team_abbr, is_active, src_updated_at)
        VALUES (:team_id, :team_name, :team_abbr, :is_active, now())
        ON CONFLICT (team_id) DO UPDATE SET
          team_name=EXCLUDED.team_name, team_abbr=EXCLUDED.team_abbr,
          is_active=EXCLUDED.is_active, src_updated_at=now();
    """), rows)

    after = c.execute(text("SELECT COUNT(*) FROM public.dim_team")).scalar()
    print(f"[B] dim_team AFTER:  {after}  (should be >= BEFORE)")
