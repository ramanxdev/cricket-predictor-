"""
Cricket "who wins?" predictor using free Cricsheet data.

Run:
    pip install pandas scikit-learn
    python cricket_predictor.py

Data: https://cricsheet.org/downloads/  (ipl_json.zip, t20s_json.zip, odis_json.zip ...)
Change URL below to try other formats. Features are built strictly from
matches BEFORE each game, so there is no data leakage.
"""
import io
import json
import urllib.request
import zipfile
from collections import defaultdict, deque

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://cricsheet.org/downloads/ipl_json.zip"
K = 24            # Elo update speed
FORM_WINDOW = 5   # last N matches for form

# Franchise renames so history carries over
ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}


def norm(team):
    return ALIASES.get(team, team)


def load_matches(url=URL):
    raw = urllib.request.urlopen(url).read()
    rows = []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            info = json.loads(z.read(name))["info"]
            winner = info.get("outcome", {}).get("winner")
            if not winner or len(info["teams"]) != 2:  # skip ties / no results
                continue
            t1, t2 = map(norm, info["teams"])
            toss = info.get("toss", {})
            rows.append({
                "date": info["dates"][0],
                "t1": t1,
                "t2": t2,
                "venue": info.get("venue", ""),
                "winner": norm(winner),
                "toss_winner": norm(toss.get("winner", "")),
                "toss_decision": toss.get("decision", ""),
            })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


class State:
    """Rolling team knowledge: Elo, recent form, head-to-head."""

    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.form = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
        self.h2h = defaultdict(lambda: defaultdict(int))  # h2h[frozenset][team] = wins

    def features(self, t1, t2, toss_winner="", decision=""):
        f1 = sum(self.form[t1]) / len(self.form[t1]) if self.form[t1] else 0.5
        f2 = sum(self.form[t2]) / len(self.form[t2]) if self.form[t2] else 0.5
        key = frozenset((t1, t2))
        w1, w2 = self.h2h[key][t1], self.h2h[key][t2]
        h2h = (w1 - w2) / (w1 + w2) if (w1 + w2) else 0.0
        return {
            "elo_diff": self.elo[t1] - self.elo[t2],
            "form_diff": f1 - f2,
            "h2h": h2h,
            "toss_t1": 1 if toss_winner == t1 else (-1 if toss_winner == t2 else 0),
            "toss_bat": 1 if decision == "bat" else 0,
        }

    def update(self, t1, t2, winner):
        exp1 = 1 / (1 + 10 ** ((self.elo[t2] - self.elo[t1]) / 400))
        s1 = 1.0 if winner == t1 else 0.0
        self.elo[t1] += K * (s1 - exp1)
        self.elo[t2] -= K * (s1 - exp1)
        self.form[t1].append(int(winner == t1))
        self.form[t2].append(int(winner == t2))
        self.h2h[frozenset((t1, t2))][winner] += 1


def build_dataset(df):
    state, rows = State(), []
    for r in df.itertuples():
        feats = state.features(r.t1, r.t2, r.toss_winner, r.toss_decision)
        feats["y"] = int(r.winner == r.t1)
        rows.append(feats)
        state.update(r.t1, r.t2, r.winner)  # update AFTER recording features
    return pd.DataFrame(rows), state


def main():
    print("Downloading data...")
    df = load_matches()
    print(f"{len(df)} completed matches, {df.date.min().date()} to {df.date.max().date()}")

    data, state = build_dataset(df)
    X, y = data.drop(columns="y"), data["y"]

    # time-based split: train on the past, test on the most recent 20%
    cut = int(len(data) * 0.8)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(X[:cut], y[:cut])
    proba = model.predict_proba(X[cut:])[:, 1]
    print(f"Test accuracy: {accuracy_score(y[cut:], proba > 0.5):.3f}  (coin flip = 0.500)")
    print(f"Test log loss: {log_loss(y[cut:], proba):.3f}  (coin flip = 0.693)")

    # refit on everything, then predict an upcoming match
    model.fit(X, y)

    def predict(t1, t2, toss_winner="", decision=""):
        feats = pd.DataFrame([state.features(t1, t2, toss_winner, decision)])
        p = model.predict_proba(feats)[0, 1]
        print(f"{t1}: {p:.0%}  |  {t2}: {1 - p:.0%}")

    predict("Mumbai Indians", "Chennai Super Kings", toss_winner="Mumbai Indians", decision="field")

    print("\nTop Elo ratings:")
    for team, r in sorted(state.elo.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  {team}: {r:.0f}")


if __name__ == "__main__":
    main()
