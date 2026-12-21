"""G5 Weld Bead Geometry Predictor: Streamlit app.

MME-429(L) Materials Engineering Lab-VI, Open-Ended Lab (Experiment 12), Group 5.
Run locally:  streamlit run app/app.py
"""
import io
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
CLEAN = ROOT / "data" / "clean"
FIG = ROOT / "results" / "figures"

INPUTS = ["wire_feed_m_min", "speed_mm_s", "voltage_v"]
TARGETS = ["width_mm", "height_mm", "depth_mm"]
LABEL = {"wire_feed_m_min": "Wire feed speed", "speed_mm_s": "Travel speed", "voltage_v": "Voltage",
         "width_mm": "Width", "height_mm": "Height", "depth_mm": "Depth"}
UNIT = {"wire_feed_m_min": "m/min", "speed_mm_s": "mm/s", "voltage_v": "V",
        "width_mm": "mm", "height_mm": "mm", "depth_mm": "mm"}
MODEL_KEY = {"Random Forest": ("RandomForest", "rf"), "Linear Regression": ("Linear", "linear")}
# Upload columns: names from the assignment, the Mendeley files and the clean data are all accepted
UPLOAD_ALIASES = {
    "wire_feed_m_min": ["wirev", "velocity", "wire_feed_m_min"],
    "speed_mm_s": ["weldv", "weld_velocity", "speed_mm_s"],
    "voltage_v": ["voltage", "tension", "voltage_v"],
    "width_mm": ["width", "width_mm"],
    "height_mm": ["height", "high", "height_mm"],
    "depth_mm": ["depth", "depth_mm"],
}
CITATION = ("R. Thompson Martinez, G. Alvarez Bestard and S. C. Absi Alfaro, \"Two gas metal arc welding "
            "process dataset of arc parameters and input parameters,\" *Data in Brief*, 35, 106790, 2021. "
            "Data: [doi:10.17632/2nyjpb89bf.1](https://doi.org/10.17632/2nyjpb89bf.1) (CC BY 4.0).")
LIMITATIONS = (
    "**Limitations.** Trained only on one GMAW dataset (2 experiments, 13 parameter combinations, "
    "2,155 measurements). Valid only inside the training range: wire feed 4.8–8.2 m/min, travel speed "
    "6.2–13.4 mm/s, voltage 17–32 V. Typical error is about ±0.6–1.0 mm, so predictions are a first "
    "estimate, not a welding procedure. Bead shape also depends on things the model does not see "
    "(plate material and thickness, shielding gas, torch angle, heating history), so always confirm with a test weld."
)

st.set_page_config(page_title="G5 Weld Bead Geometry Predictor", page_icon="🔥", layout="wide")

AUTHOR = "Maqsood Ahmad"   # shown in the banner and footer

st.markdown("""
<style>
.hero {background: linear-gradient(120deg, #ff512f 0%, #f09819 35%, #dd2476 70%, #6a3093 100%);
       border-radius: 22px; padding: 26px 32px; color: white; margin-bottom: 14px;
       box-shadow: 0 10px 30px rgba(221, 36, 118, .25);}
.hero h1 {color: white; margin: 0; font-size: 2.3rem; line-height: 1.15;}
.hero .sub {opacity: .95; font-size: 1.02rem; margin-top: 6px;}
.hero .by {display: inline-block; margin-top: 12px; background: rgba(255,255,255,.22);
           padding: 6px 16px; border-radius: 999px; font-weight: 700; letter-spacing: .3px;}
.card {border-radius: 18px; padding: 18px 20px; color: white; height: 100%;
       box-shadow: 0 8px 20px rgba(0,0,0,.12); transition: transform .15s;}
.card:hover {transform: translateY(-4px) rotate(-.5deg);}
.card .lbl {font-size: .95rem; opacity: .95; font-weight: 600;}
.card .val {font-size: 2.3rem; font-weight: 800; line-height: 1.1; margin: 4px 0;}
.card .rng {font-size: .85rem; opacity: .95;}
.c-width {background: linear-gradient(135deg, #ff6a00, #ee0979);}
.c-height {background: linear-gradient(135deg, #8e2de2, #4a00e0);}
.c-depth {background: linear-gradient(135deg, #00b09b, #0f7bdc);}
.quip {background: #fff; border-left: 6px solid #ff5a1f; border-radius: 12px; padding: 10px 16px;
       margin: 6px 0 14px 0; font-style: italic; box-shadow: 0 3px 10px rgba(0,0,0,.05);}
.stTabs [data-baseweb="tab"] {font-weight: 700;}
.madeby {text-align: center; padding: 14px; border-radius: 16px; margin-top: 8px; color: white;
         background: linear-gradient(90deg, #6a3093, #dd2476, #f09819); font-weight: 700;}
</style>
""", unsafe_allow_html=True)

QUIPS = [
    "🔥 Why did the weld bead go to therapy? It had too much stress at the toe.",
    "⚡ Keep calm and keep your arc length steady.",
    "🧲 Welders don't get angry, they just get a little heated.",
    "🛠️ Our models are like a good bead: not perfect, but they hold things together.",
    "🌈 Fun fact: a random split will make you feel great. A blocked split will tell you the truth.",
    "😎 A great weld and a great joke have one thing in common: good penetration of the material.",
]


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_models():
    models = {}
    for t in TARGETS:
        for _, (name, short) in MODEL_KEY.items():
            models[(t, name)] = joblib.load(APP_DIR / f"model_{t.replace('_mm', '')}_{short}.joblib")
    return models


@st.cache_data
def load_meta():
    return json.loads((APP_DIR / "model_meta.json").read_text())


@st.cache_data
def load_table(name):
    p = CLEAN / name
    return pd.read_csv(p) if p.exists() else None


try:
    MODELS, META = load_models(), load_meta()
except Exception as exc:  # missing or broken model files
    st.error(f"The trained models could not be loaded ({exc}). Run notebooks/analysis.ipynb first.")
    st.stop()

RANGE = META["training_range"]
WELDS = load_table("welds.csv")


def predict(model_name, X):
    X = pd.DataFrame(X, columns=INPUTS)
    return {t: MODELS[(t, model_name)].predict(X) for t in TARGETS}


def expected_mae(t, model_name):
    return META["expected_mae_mm"][f"{t}|{model_name}"]


def out_of_range(values):
    """List of messages for inputs outside the training range."""
    msgs = []
    for x, v in values.items():
        lo, hi = RANGE[x]
        if v < lo or v > hi:
            msgs.append(f"{LABEL[x]} = {v:g} {UNIT[x]} is outside the training range {lo:g}–{hi:g} {UNIT[x]}.")
    return msgs


# ---------------------------------------------------------------- header and inputs
st.markdown(f"""
<div class="hero">
  <h1>🔥 Weld Bead Geometry Predictor ⚡</h1>
  <div class="sub">Machine learning that guesses your GMAW bead's <b>width, height and depth</b> before you strike the arc.
  MME-429(L) Materials Engineering Lab-VI · Open-Ended Lab (Experiment 12) · Group 5</div>
  <div class="by">👨‍🏭 Made by {AUTHOR}</div>
</div>
""", unsafe_allow_html=True)
TEAM = [
    ("A", "12-3-1-007-2023", "Maqsood Ahmad", "Data loading, cleaning, exploring; data dictionary"),
    ("B", "12-3-1-009-2023", "Muhammad Abdullah", "Training, splitting, evaluation, physics checks"),
    ("C", "12-3-1-011-2023", "Muhammad Ahsan Khan", "Streamlit app"),
    ("D", "12-3-1-017-2023", "Shaan Muhammad", "Website and README"),
    ("E", "12-3-1-019-2023", "Shees Bin Rasheed", "Report, user manual, testing with the manual"),
]
TEAM_COLORS = ["#ff6a00", "#ee0979", "#8e2de2", "#0f7bdc", "#00b09b"]
team_rows = "".join(
    f'<tr><td><span class="badge" style="background:{c}">{s}</span></td><td>{r}</td>'
    f'<td><b>{n}</b></td><td>{job}</td></tr>'
    for (s, r, n, job), c in zip(TEAM, TEAM_COLORS))
st.markdown(f"""
<style>
.team {{background:#fff; border-radius:18px; padding:14px 18px 6px 18px; margin-bottom:14px;
        box-shadow:0 6px 18px rgba(106,48,147,.12); border-top:5px solid #dd2476;}}
.team h3 {{margin:0 0 8px 0; font-size:1.15rem;}}
.team table {{width:100%; border-collapse:collapse; font-size:.93rem;}}
.team th {{text-align:left; padding:7px 10px; color:white;
           background:linear-gradient(90deg,#6a3093,#dd2476,#f09819);}}
.team th:first-child {{border-radius:10px 0 0 10px;}} .team th:last-child {{border-radius:0 10px 10px 0;}}
.team td {{padding:7px 10px; border-bottom:1px solid #f3e6ee;}}
.team tr:last-child td {{border-bottom:none;}}
.team tr:hover td {{background:#fff4ea;}}
.team .badge {{display:inline-block; width:28px; height:28px; line-height:28px; text-align:center;
               border-radius:50%; color:white; font-weight:800;}}
</style>
<div class="team">
  <h3>👷 Group 5 team</h3>
  <table>
    <tr><th>Student</th><th>Registration No.</th><th>Name</th><th>Responsibility</th></tr>
    {team_rows}
  </table>
</div>
""", unsafe_allow_html=True)

st.markdown(f'<div class="quip">{QUIPS[st.session_state.get("_q", 0) % len(QUIPS)]}</div>',
            unsafe_allow_html=True)
st.info(LIMITATIONS, icon="ℹ️")

with st.sidebar:
    st.markdown("## 🎛️ Welding knobs")
    if st.button("😂 Tell me another welding joke", width="stretch"):
        st.session_state["_q"] = st.session_state.get("_q", 0) + 1
        st.rerun()
    st.header("Inputs")
    wfs = st.number_input("Wire feed speed (m/min)", min_value=0.0, max_value=30.0, value=6.5, step=0.1,
                          help=f"Training range {RANGE['wire_feed_m_min'][0]}–{RANGE['wire_feed_m_min'][1]} m/min")
    speed = st.number_input("Travel speed (mm/s)", min_value=0.0, max_value=50.0, value=10.0, step=0.1,
                            help=f"Training range {RANGE['speed_mm_s'][0]}–{RANGE['speed_mm_s'][1]} mm/s")
    volt = st.number_input("Voltage (V)", min_value=0.0, max_value=60.0, value=24.5, step=0.5,
                           help=f"Training range {RANGE['voltage_v'][0]}–{RANGE['voltage_v'][1]} V")
    model_label = st.radio("Model", list(MODEL_KEY), index=0,
                           help="Random Forest: lower error on unseen time blocks. Linear: smoother trends.")
    MODEL = MODEL_KEY[model_label][0]
    st.markdown("---")
    st.markdown("**Training ranges**")
    st.markdown("\n".join(f"- {LABEL[x]}: {RANGE[x][0]:g}–{RANGE[x][1]:g} {UNIT[x]}" for x in INPUTS))

values = {"wire_feed_m_min": wfs, "speed_mm_s": speed, "voltage_v": volt}
invalid = [f"{LABEL[x]} must be greater than 0 {UNIT[x]}." for x, v in values.items() if v is None or v <= 0]
oor = out_of_range(values) if not invalid else []

tabs = st.tabs(["🎯 1 · Prediction", "🌋 2 · Bead shape", "📊 3 · Model performance", "🧪 4 · Parameter effects",
                "🔍 5 · Data explorer", "🪄 6 · Reverse design", "📦 7 · Batch check"])

# ---------------------------------------------------------------- 1 prediction
with tabs[0]:
    st.subheader("Predicted bead geometry")
    if invalid:
        for m in invalid:
            st.error(f"Invalid input: {m} No prediction is made.", icon="⛔")
    else:
        if oor:
            st.warning("**Out of training range.** " + " ".join(oor) +
                       " The prediction below is an extrapolation and may be unreliable.", icon="⚠️")
        pred = {t: float(v[0]) for t, v in predict(MODEL, [[wfs, speed, volt]]).items()}
        cols = st.columns(3)
        rows = []
        icon = {"width_mm": "↔️", "height_mm": "⛰️", "depth_mm": "⬇️"}
        for c, t in zip(cols, TARGETS):
            mae = expected_mae(t, MODEL)
            lo, hi = max(pred[t] - mae, 0.0), pred[t] + mae
            c.markdown(f'<div class="card c-{t.replace("_mm", "")}"><div class="lbl">{icon[t]} {LABEL[t]} (mm)</div>'
                       f'<div class="val">{pred[t]:.2f} mm</div>'
                       f'<div class="rng">Likely range: {lo:.2f} – {hi:.2f} mm<br>(± typical error {mae:.2f} mm)</div></div>',
                       unsafe_allow_html=True)
            rows.append({"output": LABEL[t], "predicted (mm)": round(pred[t], 2),
                         "lower (mm)": round(lo, 2), "upper (mm)": round(hi, 2)})
        st.write("")
        ratio = pred["width_mm"] / max(pred["height_mm"], 0.01)
        mood = ("🥞 Flat and wide: a pancake bead. Great wetting, maybe check penetration." if ratio > 4 else
                "⛰️ Tall and narrow: a mountain bead. Watch out for poor toe blending." if ratio < 2 else
                "😄 Nicely balanced bead. Your weld inspector would smile.")
        st.markdown(f"**Bead mood:** {mood} (width ÷ height = {ratio:.1f})")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        heat_ratio = wfs / speed * 1000 / 60  # mm of wire per mm of weld
        st.markdown(f"Model: **{model_label}** · Wire deposited per mm of weld: **{heat_ratio:.1f} mm wire/mm** "
                    f"(wire feed ÷ travel speed). Status: **{'outside' if oor else 'inside'} training range**.")
        st.caption("The range is the prediction ± the model's mean absolute error on unseen time blocks "
                   "(blocked split). About half of real beads fall inside it.")
        st.session_state["pred"] = pred

# ---------------------------------------------------------------- 2 bead sketch
with tabs[1]:
    st.subheader("Scaled bead cross-section")
    if invalid:
        st.error("Enter valid inputs (all greater than 0) to draw the bead.", icon="⛔")
    else:
        p = st.session_state.get("pred") or {t: float(v[0]) for t, v in predict(MODEL, [[wfs, speed, volt]]).items()}
        w, h, dpt = max(p["width_mm"], 0.1), max(p["height_mm"], 0.0), max(p["depth_mm"], 0.0)
        fig, ax = plt.subplots(figsize=(7, 3))
        x = np.linspace(-w / 2, w / 2, 200)
        top = h * (1 - (2 * x / w) ** 2)                        # parabolic reinforcement
        bottom = -dpt * np.sqrt(np.clip(1 - (2 * x / w) ** 2, 0, None))   # elliptical penetration
        span = max(w, 4) * 1.45
        ax.add_patch(Polygon([[-span, 0], [span, 0], [span, -max(dpt, 1) * 1.8], [-span, -max(dpt, 1) * 1.8]],
                             closed=True, facecolor="#d9dde3", edgecolor="#555", label="base plate"))
        ax.fill_between(x, 0, top, color="#e0741f", alpha=0.85, label="reinforcement (height)")
        ax.fill_between(x, bottom, 0, color="#b34700", alpha=0.85, label="penetration (depth)")
        ax.annotate("", xy=(-w / 2, h + 0.35), xytext=(w / 2, h + 0.35), arrowprops=dict(arrowstyle="<->"))
        ax.text(0, h + 0.45, f"width {w:.2f} mm", ha="center", va="bottom")
        ax.annotate("", xy=(w / 2 + 0.3, 0), xytext=(w / 2 + 0.3, h), arrowprops=dict(arrowstyle="<->"))
        ax.text(w / 2 + 0.45, h / 2, f"height {h:.2f} mm", va="center")
        ax.annotate("", xy=(w / 2 + 0.3, 0), xytext=(w / 2 + 0.3, -dpt), arrowprops=dict(arrowstyle="<->"))
        ax.text(w / 2 + 0.45, -dpt / 2, f"depth {dpt:.2f} mm", va="center")
        ax.set_xlim(-span, span); ax.set_ylim(-max(dpt, 1) * 1.8, h + 1.2)
        ax.set_aspect("equal"); ax.set_xlabel("mm"); ax.set_ylabel("mm")
        ax.legend(loc="lower left", fontsize=8); ax.grid(alpha=0.3)
        ax.set_title("Cross-section to scale (1 mm horizontal = 1 mm vertical)")
        st.pyplot(fig, width=700)
        plt.close(fig)
        st.caption("Shape is idealised (parabolic cap, elliptical penetration); only the three dimensions are predicted.")

# ---------------------------------------------------------------- 3 model performance
with tabs[2]:
    st.subheader("Model performance on data the model did not see")
    st.markdown(
        "- **Experiment split** (hardest): train on experiment 1, test on experiment 2, then swap.\n"
        "- **Blocked split** (used for the uncertainty range): the data is cut into 5 contiguous time blocks; "
        "each block is predicted by a model trained on the others.\n"
        "- **Random 80/20 split** (comparison only): looks much better, but is misleading because neighbouring "
        "measurements are near-copies of each other.")
    res = load_table("model_results.csv")
    if res is not None:
        pooled = res[~res.split_method.str.contains("fold|1->2$|2->1$", regex=True)].copy()
        pooled["R² (–)"] = pooled.r2_test.round(3)
        pooled["MAE (mm)"] = pooled.mae_test_mm.round(3)
        st.dataframe(pooled[["target", "model", "split_method", "R² (–)", "MAE (mm)"]],
                     hide_index=True, width="stretch")
    for f, cap in [("05_split_method_comparison.png", "R² and MAE by split method"),
                   ("06b_parity_blocked_split.png", "Parity plots: blocked split"),
                   ("06_parity_experiment_split.png", "Parity plots: experiment split")]:
        if (FIG / f).exists():
            st.image(str(FIG / f), caption=cap, width="stretch")
    st.caption("R² below 0 means the model is worse than always predicting the average of the test data.")

# ---------------------------------------------------------------- 4 parameter effects
with tabs[3]:
    st.subheader("Effect of each parameter, with physics check")
    st.markdown("Each input is swept across its training range while the other two stay at your values. "
                "Expected from welding physics: more **wire feed** → larger bead; more **travel speed** → smaller bead.")
    if invalid:
        st.error("Enter valid inputs (all greater than 0) to show the effects.", icon="⛔")
    else:
        expected = {"wire_feed_m_min": +1, "speed_mm_s": -1, "voltage_v": 0}
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        checks = []
        for ax, x in zip(axes, INPUTS):
            grid = np.linspace(RANGE[x][0], RANGE[x][1], 30)
            X = pd.DataFrame({k: (grid if k == x else np.full_like(grid, values[k])) for k in INPUTS})
            P = predict(MODEL, X)
            for t, style in zip(TARGETS, ["-", "--", ":"]):
                ax.plot(grid, P[t], style, lw=2, label=LABEL[t])
                if expected[x] != 0:
                    change = P[t][-1] - P[t][0]
                    ok = np.sign(change) == expected[x]
                    checks.append({"input": f"{LABEL[x]} ({UNIT[x]})", "output": LABEL[t],
                                   "expected": "increase" if expected[x] > 0 else "decrease",
                                   "predicted change over range (mm)": round(float(change), 3),
                                   "physics check": "PASS" if ok else "FAIL"})
            ax.axvline(values[x], color="k", lw=0.8, ls="--")
            ax.set_xlabel(f"{LABEL[x]} ({UNIT[x]})"); ax.set_ylabel("predicted (mm)"); ax.grid(alpha=0.3)
        axes[0].legend()
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        chk = pd.DataFrame(checks)
        st.dataframe(chk, hide_index=True, width="stretch")
        n_fail = int((chk["physics check"] == "FAIL").sum())
        if n_fail:
            st.warning(f"{n_fail} of {len(chk)} trends do not follow the expected physics at these settings. "
                       "This comes from the training data: inputs were changed together in the experiments, "
                       "and the bead responds slowly to a change, so the model cannot fully separate the effects.",
                       icon="⚠️")
        else:
            st.success("All trends follow the expected physics at these settings (PASS).", icon="✅")
        st.caption("Voltage has no single expected direction in this check, so it is shown without PASS/FAIL. "
                   "The dashed vertical line marks your current input.")

# ---------------------------------------------------------------- 5 data explorer
with tabs[4]:
    st.subheader("Training data explorer")
    if oor:
        st.warning("**Your input is outside the training range.** " + " ".join(oor), icon="⚠️")
    elif not invalid:
        st.success("Your input is inside the training range.", icon="✅")
    tr = pd.DataFrame([{"input": f"{LABEL[x]} ({UNIT[x]})", "min": RANGE[x][0], "max": RANGE[x][1],
                        "your value": values[x],
                        "status": "inside" if RANGE[x][0] <= values[x] <= RANGE[x][1] else "OUTSIDE"}
                       for x in INPUTS])
    st.dataframe(tr, hide_index=True, width="stretch")
    cond = load_table("welding_conditions.csv")
    if cond is not None:
        st.markdown("**The 13 parameter combinations that were actually welded** (mean geometry, mm)")
        st.dataframe(cond.round(2), hide_index=True, width="stretch")
    if WELDS is not None:
        c1, c2 = st.columns(2)
        xvar = c1.selectbox("x axis", INPUTS, format_func=lambda k: f"{LABEL[k]} ({UNIT[k]})")
        yvar = c2.selectbox("y axis", TARGETS, format_func=lambda k: f"{LABEL[k]} ({UNIT[k]})")
        fig, ax = plt.subplots(figsize=(8, 4))
        for e, mk, col in [(1, "o", "#2a6fdb"), (2, "s", "#e0741f")]:
            g = WELDS[WELDS.experiment == e]
            ax.scatter(g[xvar], g[yvar], s=8, alpha=0.35, marker=mk, color=col, label=f"Experiment {e}")
        ax.axvline(values[xvar], color="k", ls="--", lw=1, label="your input")
        ax.axvspan(RANGE[xvar][0], RANGE[xvar][1], color="green", alpha=0.06, label="training range")
        ax.set_xlabel(f"{LABEL[xvar]} ({UNIT[xvar]})"); ax.set_ylabel(f"{LABEL[yvar]} ({UNIT[yvar]})")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(f"{len(WELDS):,} measurements. Experiments are shown with different markers (circle, square).")

# ---------------------------------------------------------------- 6 reverse design
with tabs[5]:
    st.subheader("Reverse design: find parameters for a target bead")
    st.markdown("Enter the bead you want. The app searches the training range and lists the closest predictions.")
    c1, c2, c3 = st.columns(3)
    tw = c1.number_input("Target width (mm)", min_value=0.0, max_value=30.0, value=6.0, step=0.1)
    td = c2.number_input("Target depth (mm)", min_value=0.0, max_value=20.0, value=2.0, step=0.1)
    use_h = c3.checkbox("Also match a height", value=False)
    th = c3.number_input("Target height (mm)", min_value=0.0, max_value=20.0, value=2.0, step=0.1,
                         disabled=not use_h)
    if tw <= 0 or td <= 0 or (use_h and th <= 0):
        st.error("Target values must be greater than 0 mm.", icon="⛔")
    else:
        n = 21
        grids = [np.linspace(RANGE[x][0], RANGE[x][1], n) for x in INPUTS]
        G = np.array(np.meshgrid(*grids, indexing="ij")).reshape(3, -1).T
        P = predict(MODEL, G)
        err = (P["width_mm"] - tw) ** 2 + (P["depth_mm"] - td) ** 2 + ((P["height_mm"] - th) ** 2 if use_h else 0)
        best = np.argsort(err)[:5]
        out = pd.DataFrame({
            "rank": range(1, 6),
            "wire feed (m/min)": G[best, 0].round(2), "travel speed (mm/s)": G[best, 1].round(2),
            "voltage (V)": G[best, 2].round(1),
            "pred. width (mm)": P["width_mm"][best].round(2), "pred. height (mm)": P["height_mm"][best].round(2),
            "pred. depth (mm)": P["depth_mm"][best].round(2), "distance to target (mm)": np.sqrt(err[best]).round(2)})
        st.dataframe(out, hide_index=True, width="stretch")
        dist = float(np.sqrt(err[best[0]]))
        tol = expected_mae(TARGETS[0], MODEL)
        if dist > tol:
            st.warning(f"The closest match is {dist:.2f} mm from your target, more than the typical error "
                       f"({tol:.2f} mm). This target is probably not reachable inside the training range.", icon="⚠️")
        else:
            st.success(f"Closest match is {dist:.2f} mm from the target (within the typical error).", icon="✅")
        st.caption(f"Searched {len(G):,} combinations ({n} levels of each input) inside the training range "
                   f"with the {model_label} model. Confirm the chosen parameters with a test weld.")

# ---------------------------------------------------------------- 7 batch check
with tabs[6]:
    st.subheader("Batch check: upload measured welds")
    st.markdown("Upload a CSV with columns **wirev** (m/min), **weldv** (mm/s), **voltage** (V), and optionally "
                "the measured **depth**, **height**, **width** (mm). The app predicts every row and, where "
                "measurements are given, reports the errors and MAE.")
    tpl = APP_DIR / "example_upload.csv"
    if tpl.exists():
        st.download_button("Download upload template (CSV)", tpl.read_bytes(), "example_upload.csv", "text/csv")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(io.BytesIO(up.getvalue()), sep=None, engine="python")
        except Exception as exc:
            st.error(f"The file could not be read as a CSV ({exc}). Use the template format.", icon="⛔")
            raw = None
        if raw is not None:
            raw.columns = [str(c).strip().lower() for c in raw.columns]
            colmap = {}
            for clean, names in UPLOAD_ALIASES.items():
                hit = next((n for n in names if n in raw.columns), None)
                if hit:
                    colmap[clean] = hit
            missing = [UPLOAD_ALIASES[x][0] for x in INPUTS if x not in colmap]
            if raw.empty:
                st.error("The file has no data rows.", icon="⛔")
            elif missing:
                st.error(f"Missing required column(s): {', '.join(missing)}. Found: {', '.join(raw.columns)}. "
                         "Use the template format.", icon="⛔")
            else:
                df = pd.DataFrame({k: pd.to_numeric(raw[v], errors="coerce") for k, v in colmap.items()})
                bad_rows = df[INPUTS].isna().any(axis=1) | (df[INPUTS] <= 0).any(axis=1)
                if bad_rows.any():
                    st.warning(f"{int(bad_rows.sum())} row(s) have a missing, non-numeric or non-positive input "
                               f"and were skipped (rows: {', '.join(str(i + 1) for i in df.index[bad_rows][:20])}).",
                               icon="⚠️")
                ok = df[~bad_rows].copy()
                if ok.empty:
                    st.error("No valid rows to predict.", icon="⛔")
                else:
                    P = predict(MODEL, ok[INPUTS])
                    ok["in_training_range"] = np.all(
                        [(ok[x] >= RANGE[x][0]) & (ok[x] <= RANGE[x][1]) for x in INPUTS], axis=0)
                    summary = []
                    for t in TARGETS:
                        ok[f"pred_{t}"] = P[t].round(3)
                        if t in ok:
                            ok[f"error_{t}"] = (ok[f"pred_{t}"] - ok[t]).round(3)
                            valid = ok[t].notna()
                            if valid.any():
                                summary.append({"output": f"{LABEL[t]} (mm)", "rows": int(valid.sum()),
                                                "MAE (mm)": round(float(ok.loc[valid, f'error_{t}'].abs().mean()), 3),
                                                "typical error from training (mm)": round(expected_mae(t, MODEL), 3)})
                    n_oor = int((~ok.in_training_range).sum())
                    if n_oor:
                        st.warning(f"{n_oor} row(s) are outside the training range (marked FALSE in "
                                   "'in_training_range'); their predictions are extrapolations.", icon="⚠️")
                    st.success(f"Predicted {len(ok)} row(s) with the {model_label} model.", icon="✅")
                    if summary:
                        st.markdown("**Error summary**")
                        st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
                    else:
                        st.info("No measured width/height/depth columns, so only predictions are shown.")
                    st.dataframe(ok, width="stretch")
                    st.download_button("Download results (CSV)", ok.to_csv(index=False).encode(),
                                       "batch_results.csv", "text/csv")

# ---------------------------------------------------------------- footer
st.markdown("---")
st.markdown(f"**Data source:** {CITATION}")
st.markdown("**Methods:** scikit-learn (Pedregosa et al., *J. Mach. Learn. Res.* 12, 2825–2830, 2011): "
            "LinearRegression and RandomForestRegressor (300 trees). Welding background: S. Kou, *Welding "
            "Metallurgy*, 2nd ed., Wiley, 2003.")
st.caption(LIMITATIONS.replace("**Limitations.**", "Limitations:"))
st.markdown(f'<div class="madeby">🔥 Made with sparks, sweat and scikit-learn by {AUTHOR} · '
            f'MME-429(L) Group 5 · 2026 ⚡</div>', unsafe_allow_html=True)
