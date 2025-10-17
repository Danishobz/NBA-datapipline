import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
from joblib import dump
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--model", default="baseline_homewin.joblib")
    args = ap.parse_args()

    eng = create_engine(args.db, future=True)
    sql = """
      SELECT
        (home_form10 - away_form10) AS d_form10,
        (home_form5  - away_form5 ) AS d_form5,
        (home_winrate10 - away_winrate10) AS d_winrate10,
        label_home_win
      FROM public.mv_training
    """
    df = pd.read_sql(sql, eng)
    X = df[["d_form10","d_form5","d_winrate10"]]
    y = df["label_home_win"]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, shuffle=True)
    clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)

    p = clf.predict_proba(Xte)[:,1]
    print("AUC:", round(roc_auc_score(yte, p), 3))
    print("ACC:", round(accuracy_score(yte, (p>0.5).astype(int)), 3))
    print("LogLoss:", round(log_loss(yte, p), 3))
    dump(clf, args.model)
    print("Saved ->", args.model)

if __name__ == "__main__":
    main()