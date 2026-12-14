"""Run this ONCE locally (and again whenever you want fresh data).
It downloads Cricsheet data, trains the model and saves model.pkl + state.pkl.
"""
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cricket_predictor import build_dataset, load_matches

df = load_matches()
data, state = build_dataset(df)
X, y = data.drop(columns="y"), data["y"]

model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
joblib.dump(model, "model.pkl")

# convert to plain dicts/lists so the file loads anywhere
joblib.dump(
    {
        "elo": dict(state.elo),
        "form": {t: list(d) for t, d in state.form.items()},
        "h2h": {tuple(sorted(k)): dict(v) for k, v in state.h2h.items()},
    },
    "state.pkl",
)
print("Saved model.pkl and state.pkl")
