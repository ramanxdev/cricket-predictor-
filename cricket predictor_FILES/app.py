from collections import defaultdict, deque

import joblib
import pandas as pd
import streamlit as st

from cricket_predictor import FORM_WINDOW, State

st.set_page_config(page_title="IPL Match Predictor", page_icon="🏏", layout="centered")

TEAMS = {
    "Chennai Super Kings": ("CSK", "#F9CD05"),
    "Delhi Capitals": ("DC", "#3B82F6"),
    "Gujarat Titans": ("GT", "#6C8CE0"),
    "Kolkata Knight Riders": ("KKR", "#8B5CF6"),
    "Lucknow Super Giants": ("LSG", "#06B6D4"),
    "Mumbai Indians": ("MI", "#2E86DE"),
    "Punjab Kings": ("PBKS", "#EF4444"),
    "Rajasthan Royals": ("RR", "#EC4899"),
    "Royal Challengers Bengaluru": ("RCB", "#DC2626"),
    "Sunrisers Hyderabad": ("SRH", "#FB923C"),
}


def html(s):
    # strip indentation so markdown never turns the HTML into a code block
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


st.markdown(
    """
<style>
.stApp {background: radial-gradient(circle at 20% 0%, #1b2a4a 0%, #0b1020 45%, #070a14 100%);}
.block-container {padding-top: 2rem; max-width: 760px;}
header[data-testid="stHeader"] {background: transparent;}
.hero {text-align:center; padding: 18px 0 8px;}
.hero h1 {font-size: 2.6rem; margin:0; font-weight: 800;
  background: linear-gradient(90deg,#fbbf24,#f97316,#ec4899); -webkit-background-clip:text;
  -webkit-text-fill-color: transparent;}
.hero p {color:#94a3b8; margin:6px 0 0; font-size: 0.95rem;}
.card {background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.09);
  border-radius: 18px; padding: 18px; backdrop-filter: blur(6px);}
.badge {display:inline-block; font-weight:800; letter-spacing:1px; padding:6px 14px;
  border-radius: 999px; color:#0b1020; font-size: 1.05rem;}
.tname {color:#e2e8f0; font-weight:600; margin-top:8px;}
.vs {text-align:center; color:#64748b; font-weight:800; font-size:1.4rem; padding-top: 28px;}
.section {color:#cbd5e1; font-weight:700; margin: 26px 0 10px; font-size:1.05rem;}
.stButton>button {width:100%; border:0; border-radius: 14px; padding: 0.8rem 0; font-weight:700;
  font-size: 1.05rem; color:#0b1020; background: linear-gradient(90deg,#fbbf24,#f97316);}
.stButton>button:hover {filter: brightness(1.08); color:#0b1020;}
.result {text-align:center; padding: 22px;}
.pct {font-size: 3rem; font-weight: 800; line-height: 1;}
.bar {display:flex; height: 16px; border-radius: 999px; overflow:hidden; margin: 18px 0 6px;
  background:#1e293b;}
.fav {color:#fbbf24; font-weight:700; margin-top: 10px;}
.tile {text-align:center;}
.tile .lbl {color:#94a3b8; font-size:0.8rem; text-transform: uppercase; letter-spacing: 1px;}
.tile .val {color:#f1f5f9; font-weight:700; font-size:1.15rem; margin-top:4px;}
.dot {display:inline-block; width:12px; height:12px; border-radius:50%; margin:0 2px;}
.lb-row {display:flex; align-items:center; gap:10px; margin: 8px 0;}
.lb-name {width: 64px; color:#e2e8f0; font-weight:700; font-size:0.9rem;}
.lb-bar {height: 14px; border-radius: 999px;}
.lb-val {color:#94a3b8; font-size:0.85rem;}
.foot {text-align:center; color:#64748b; font-size:0.8rem; margin: 34px 0 10px;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load():
    model = joblib.load("model.pkl")
    saved = joblib.load("state.pkl")
    state = State()
    state.elo = defaultdict(lambda: 1500.0, saved["elo"])
    for team, results in saved["form"].items():
        state.form[team] = deque(results, maxlen=FORM_WINDOW)
    for key, wins in saved["h2h"].items():
        state.h2h[frozenset(key)].update(wins)
    return model, state


model, state = load()
teams = [t for t in TEAMS if t in state.elo]

html("""
<div class="hero">
  <h1>🏏 IPL Match Predictor</h1>
  <p>Elo rating · recent form · head-to-head · toss &mdash; trained on Cricsheet data</p>
</div>
""")

# ---------- team picker ----------
c1, cv, c2 = st.columns([5, 1, 5])
t1 = c1.selectbox("Team 1", teams, index=0)
cv.markdown('<div class="vs">VS</div>', unsafe_allow_html=True)
t2 = c2.selectbox("Team 2", teams, index=min(1, len(teams) - 1))

(a1, col1), (a2, col2) = TEAMS[t1], TEAMS[t2]
b1, b2 = st.columns(2)
b1.markdown(
    f'<div class="card" style="text-align:center;border-color:{col1}66">'
    f'<span class="badge" style="background:{col1}">{a1}</span>'
    f'<div class="tname">{t1}</div></div>', unsafe_allow_html=True)
b2.markdown(
    f'<div class="card" style="text-align:center;border-color:{col2}66">'
    f'<span class="badge" style="background:{col2}">{a2}</span>'
    f'<div class="tname">{t2}</div></div>', unsafe_allow_html=True)

# ---------- toss ----------
html('<div class="section">🪙 Toss (optional)</div>')
tc1, tc2 = st.columns(2)
toss_winner = tc1.selectbox("Toss winner", ["Not decided", t1, t2])
decision = tc2.selectbox("Toss decision", ["Not decided", "bat", "field"])

st.write("")
go = st.button("🔮 Predict winner")

# ---------- result ----------
if go:
    if t1 == t2:
        st.warning("Please pick two different teams.")
    else:
        tw = "" if toss_winner == "Not decided" else toss_winner
        dec = "" if decision == "Not decided" else decision
        feats = state.features(t1, t2, tw, dec)
        p = float(model.predict_proba(pd.DataFrame([feats]))[0, 1])
        fav, favp = (t1, p) if p >= 0.5 else (t2, 1 - p)

        html('<div class="section">📊 Prediction</div>')
        html(f"""
        <div class="card result">
          <div style="display:flex;justify-content:space-around;align-items:flex-end">
            <div><div class="pct" style="color:{col1}">{p:.0%}</div>
              <div class="tname">{a1}</div></div>
            <div><div class="pct" style="color:{col2}">{1 - p:.0%}</div>
              <div class="tname">{a2}</div></div>
          </div>
          <div class="bar">
            <div style="width:{p * 100:.1f}%;background:{col1}"></div>
            <div style="width:{(1 - p) * 100:.1f}%;background:{col2}"></div>
          </div>
          <div class="fav">🏆 Favourite: {fav} ({favp:.0%})</div>
        </div>
        """)

        # ---------- why ----------
        def dots(team):
            res = list(state.form[team])
            if not res:
                return "–"
            return "".join(
                f'<span class="dot" style="background:{"#22c55e" if r else "#ef4444"}"></span>'
                for r in res
            )

        key = frozenset((t1, t2))
        w1, w2 = state.h2h[key][t1], state.h2h[key][t2]

        html('<div class="section">🔍 What the model looked at</div>')
        s1, s2, s3 = st.columns(3)
        s1.markdown(
            f'<div class="card tile"><div class="lbl">Elo rating</div>'
            f'<div class="val">{state.elo[t1]:.0f} <span style="color:#64748b">vs</span> '
            f'{state.elo[t2]:.0f}</div></div>', unsafe_allow_html=True)
        s2.markdown(
            f'<div class="card tile"><div class="lbl">Head-to-head wins</div>'
            f'<div class="val">{w1} <span style="color:#64748b">–</span> {w2}</div></div>',
            unsafe_allow_html=True)
        s3.markdown(
            f'<div class="card tile"><div class="lbl">Toss</div>'
            f'<div class="val">{TEAMS[tw][0] + " · " + dec if tw and dec else "Not set"}</div></div>',
            unsafe_allow_html=True)

        st.write("")
        f1c, f2c = st.columns(2)
        f1c.markdown(
            f'<div class="card tile"><div class="lbl">{a1} last {FORM_WINDOW}</div>'
            f'<div class="val">{dots(t1)}</div></div>', unsafe_allow_html=True)
        f2c.markdown(
            f'<div class="card tile"><div class="lbl">{a2} last {FORM_WINDOW}</div>'
            f'<div class="val">{dots(t2)}</div></div>', unsafe_allow_html=True)

# ---------- leaderboard ----------
html('<div class="section">📈 Team strength (Elo)</div>')
ratings = sorted(((t, state.elo[t]) for t in teams), key=lambda x: -x[1])
hi, lo = ratings[0][1], ratings[-1][1]
rows = ""
for t, r in ratings:
    abbr, color = TEAMS[t]
    w = 30 + (r - lo) / (hi - lo + 1e-9) * 70
    rows += (
        f'<div class="lb-row"><div class="lb-name">{abbr}</div>'
        f'<div class="lb-bar" style="width:{w:.0f}%;background:{color}"></div>'
        f'<div class="lb-val">{r:.0f}</div></div>'
    )
html(f'<div class="card">{rows}</div>')

html('<div class="foot">For fun and analysis only &mdash; not betting or fantasy advice.</div>')
