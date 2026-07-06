"""
Sales Prediction Dashboard — Gradient UI
Run: streamlit run app.py
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DATA = Path(__file__).parent / "Advertising.csv"
FEATURES = ["TV", "Radio", "Newspaper"]

st.set_page_config(page_title="Sales Prediction", page_icon="📊", layout="wide")

# Load CSS from file (avoids raw CSS showing on screen)
_css = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA, index_col=0)
    return df.apply(pd.to_numeric, errors="coerce").dropna().drop_duplicates()


@st.cache_resource
def get_model(df):
    X, y = df[FEATURES], df["Sales"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    m = LinearRegression().fit(X_tr, y_tr)
    pred = m.predict(X_te)
    return m, r2_score(y_te, pred), mean_absolute_error(y_te, pred)


def run_predict(model, tv, radio, paper):
    return float(model.predict(pd.DataFrame([[tv, radio, paper]], columns=FEATURES))[0])


def make_scenarios(model, tv, radio, paper):
    cases = [
        ("Baseline", tv, radio, paper),
        ("TV +20%", tv * 1.2, radio, paper),
        ("Radio +20%", tv, radio * 1.2, paper),
        ("Print +20%", tv, radio, paper * 1.2),
        ("All +10%", tv * 1.1, radio * 1.1, paper * 1.1),
    ]
    rows = [{"Scenario": n, "TV ($k)": t, "Radio ($k)": r, "Print ($k)": p,
             "Sales": run_predict(model, t, r, p)} for n, t, r, p in cases]
    out = pd.DataFrame(rows)
    out["Lift"] = out["Sales"] - out.iloc[0]["Sales"]
    return out


df = load_data()
model, r2, mae = get_model(df)
corr = df[FEATURES + ["Sales"]].corr()["Sales"].drop("Sales")
avg = {c: float(df[c].mean()) for c in FEATURES}

def sidebar_bar(label, pct, css_class):
    return f"""
    <div class="sb-bar-row">
        <div class="sb-bar-top"><span>{label}</span><span>{pct:.0f}%</span></div>
        <div class="sb-bar-track">
            <div class="sb-bar-fill {css_class}" style="width:{max(pct,2):.0f}%"></div>
        </div>
    </div>"""


# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sb-head">
        <div class="sb-head-icon">🎯</div>
        <div class="sb-head-title">Ad Budget Planner</div>
        <div class="sb-head-sub">Set spend per channel ($k)</div>
    </div>""", unsafe_allow_html=True)

    tv = st.number_input("📺  Television", 0.0, 300.0, avg["TV"], 0.5)
    radio = st.number_input("📻  Radio", 0.0, 50.0, avg["Radio"], 0.5)
    paper = st.number_input("📰  Print Media", 0.0, 120.0, avg["Newspaper"], 0.5)
    total = tv + radio + paper

    st.markdown(f"""
    <div class="sb-total">
        <div class="sb-total-lbl">Total Budget</div>
        <div class="sb-total-val">${total:,.1f}k</div>
    </div>""", unsafe_allow_html=True)

    if total > 0:
        st.markdown('<div class="sb-alloc-title">Budget Split</div>', unsafe_allow_html=True)
        st.markdown(
            sidebar_bar("📺 Television", tv / total * 100, "tv")
            + sidebar_bar("📻 Radio", radio / total * 100, "radio")
            + sidebar_bar("📰 Print", paper / total * 100, "print"),
            unsafe_allow_html=True,
        )

    st.markdown(f"""
    <div class="sb-footer">
        <strong>Model</strong> · Linear Regression<br>
        <strong>Data</strong> · {len(df)} records · R² {r2:.0%}
    </div>""", unsafe_allow_html=True)

sales = run_predict(model, tv, radio, paper)
scen = make_scenarios(model, tv, radio, paper)
best = corr.idxmax()

# ── Header (always visible) ───────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <h1>Sales Prediction</h1>
    <span class="task-tag">Task 3</span>
</div>""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero-grad">
  <div>
    <h2>✨ Predicted Sales</h2>
    <div class="big">{sales:.2f} <span style="font-size:22px;font-weight:500;opacity:.8">units</span></div>
    <div class="sub">R² {r2:.1%} accuracy &nbsp;·&nbsp; MAE ±{mae:.2f} &nbsp;·&nbsp; {len(df)} records</div>
  </div>
  <div class="gchips">
    <div class="gchip"><small>TV</small><strong>${tv:,.1f}k</strong></div>
    <div class="gchip"><small>Radio</small><strong>${radio:,.1f}k</strong></div>
    <div class="gchip"><small>Print</small><strong>${paper:,.1f}k</strong></div>
    <div class="gchip"><small>Total</small><strong>${total:,.1f}k</strong></div>
  </div>
</div>""", unsafe_allow_html=True)

# ── Gradient KPI cards ────────────────────────────────────────────────
st.markdown(f"""
<div class="kpi-row">
  <div class="gkpi"><div class="gkpi-lbl">Forecast</div><div class="gkpi-val">{sales:.2f}</div><div class="gkpi-sub">sales units</div></div>
  <div class="gkpi"><div class="gkpi-lbl">Accuracy</div><div class="gkpi-val">{r2:.1%}</div><div class="gkpi-sub">R² score</div></div>
  <div class="gkpi"><div class="gkpi-lbl">Top Channel</div><div class="gkpi-val">{best}</div><div class="gkpi-sub">r = {corr.max():.2f}</div></div>
  <div class="gkpi"><div class="gkpi-lbl">TV +20%</div><div class="gkpi-val">+{scen.iloc[1]['Lift']:.2f}</div><div class="gkpi-sub">unit lift</div></div>
</div>""", unsafe_allow_html=True)

view = st.selectbox("View", ["📊 Analytics", "🔮 Scenarios", "💡 Insights"], label_visibility="collapsed")
st.write("")

chart_cfg = {"displayModeBar": False}
GCOLORS = ["#4F46E5", "#7C3AED", "#DB2777"]
layout = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
              margin=dict(l=40, r=20, t=50, b=40), font=dict(family="Inter", color="#6B7280"))

if view.startswith("📊"):
    c1, c2 = st.columns(2)
    with c1:
        pie = go.Figure(go.Pie(
            labels=["TV", "Radio", "Print"], values=[tv, radio, paper], hole=0.6,
            marker=dict(colors=GCOLORS, line=dict(color="#fff", width=2)),
        ))
        pie.update_layout(**layout, height=310, title=dict(text="Budget Split", font=dict(color="#374151")))
        st.plotly_chart(pie, use_container_width=True, config=chart_cfg)
    with c2:
        bar = go.Figure(go.Bar(
            x=["TV", "Radio", "Print"], y=model.coef_,
            marker=dict(color=GCOLORS, line=dict(width=0)),
            text=[f"{v:.3f}" for v in model.coef_], textposition="outside",
        ))
        bar.update_layout(**layout, height=310, title=dict(text="Impact per $1k", font=dict(color="#374151")),
                          yaxis=dict(gridcolor="#EDE9FE"))
        st.plotly_chart(bar, use_container_width=True, config=chart_cfg)

    sc = go.Figure()
    sc.add_trace(go.Scatter(x=df["TV"], y=df["Sales"], mode="markers", name="Historical",
        marker=dict(size=7, color="#C4B5FD", opacity=0.7)))
    sc.add_trace(go.Scatter(x=[tv], y=[sales], mode="markers", name="Your forecast",
        marker=dict(size=16, color="#4F46E5", line=dict(width=2, color="#fff"))))
    sc.update_layout(**layout, height=330,
        title=dict(text="TV Spend vs Sales", font=dict(color="#374151")),
        xaxis=dict(title="TV ($k)", gridcolor="#EDE9FE"),
        yaxis=dict(title="Sales", gridcolor="#EDE9FE"),
        legend=dict(orientation="h"))
    st.plotly_chart(sc, use_container_width=True, config=chart_cfg)

elif view.startswith("🔮"):
    colors = ["#4F46E5" if v >= 0 else "#EF4444" for v in scen["Lift"]]
    lb = go.Figure(go.Bar(
        x=scen["Scenario"], y=scen["Lift"], marker_color=colors,
        text=[f"{v:+.2f}" for v in scen["Lift"]], textposition="outside",
    ))
    lb.update_layout(**layout, height=310, title=dict(text="Sales Lift by Scenario", font=dict(color="#374151")),
                     yaxis=dict(gridcolor="#EDE9FE"))
    st.plotly_chart(lb, use_container_width=True, config=chart_cfg)
    st.dataframe(scen.round(2), use_container_width=True, hide_index=True)

else:
    tips = [
        (f"📺 Television — r={corr['TV']:.2f}", "Strongest driver. Allocate 60–70% of your budget here."),
        (f"📻 Radio — r={corr['Radio']:.2f}", "Solid secondary channel. Target 25–35% of spend."),
        (f"📰 Print — r={corr['Newspaper']:.2f}", "Weakest ROI. Minimize unless for brand awareness."),
        (f"🎯 Your Plan — ${total:,.1f}k", f"Forecasts {sales:.1f} units. TV +20% adds +{scen.iloc[1]['Lift']:.2f} units."),
    ]
    for title, body in tips:
        st.markdown(f'<div class="icard"><strong>{title}</strong><br><span style="color:#6B7280;font-size:13px">{body}</span></div>',
                    unsafe_allow_html=True)
