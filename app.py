import json
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.special import exp1
import streamlit as st

# ==============================================================================
# PAGE CONFIG & STYLING
# ==============================================================================
st.set_page_config(
    page_title="UCLA C&EE 150 | Final Exam Step-by-Step Solver",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .step-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        background-color: #1e3a8a;
        color: #ffffff;
        margin-bottom: 0.4rem;
    }
    .pass-box {
        padding: 0.75rem 1rem;
        border-left: 4px solid #16a34a;
        background-color: rgba(22, 163, 74, 0.1);
        border-radius: 0.35rem;
        margin: 0.5rem 0 1rem 0;
    }
    .trap-box {
        padding: 0.75rem 1rem;
        border-left: 4px solid #d97706;
        background-color: rgba(217, 119, 6, 0.12);
        border-radius: 0.35rem;
        margin: 0.5rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# HYDROLOGY CONSTANTS & TABLE 9.1 (EXACT FROM EXAM EQUATION SHEET)
# ==============================================================================
CONSTANTS = {
    "rho_w": 1000.0,     # kg/m^3
    "rho_i": 917.0,      # kg/m^3
    "c_pw": 4216.0,      # J/(kg K)
    "c_i": 2102.0,       # J/(kg K)
    "c_p": 1004.0,       # J/(kg K)
    "L_v": 2.5e6,        # J/kg
    "L_f": 3.34e5,       # J/kg
    "L_s": 2.85e6,       # J/kg
    "R_d": 287.0,        # J/(kg K)
    "R_v": 461.0,        # J/(kg K)
    "eps": 0.622,        # R_d / R_v
    "T_0": 273.15,       # K
    "e_s0": 611.0,       # Pa
    "g": 9.81,           # m/s^2
    "sigma": 5.67e-8,    # W/(m^2 K^4)
    "kappa": 0.4,        # von Karman constant
}

# Exact Table 9.1 entries from the Sample Final Exam (u vs W(u))
TABLE_9_1_ROWS = {
    1e0:  [0.219, 0.049, 0.013, 3.8e-3, 1.1e-3, 3.6e-4, 1.2e-4, 3.8e-5, 1.2e-5],
    1e-1: [1.82, 1.22, 0.91, 0.70, 0.56, 0.45, 0.37, 0.31, 0.26],
    1e-2: [4.04, 3.35, 2.96, 2.68, 2.47, 2.30, 2.15, 2.03, 1.92],
    1e-3: [6.33, 5.64, 5.23, 4.95, 4.73, 4.54, 4.39, 4.26, 4.14],
    1e-4: [8.63, 7.94, 7.53, 7.25, 7.02, 6.84, 6.69, 6.55, 6.44],
    1e-5: [10.94, 10.24, 9.84, 9.55, 9.33, 9.14, 8.99, 8.86, 8.74],
    1e-6: [13.24, 12.55, 12.14, 11.85, 11.63, 11.45, 11.29, 11.16, 11.04],
    1e-7: [15.54, 14.85, 14.44, 14.15, 13.93, 13.75, 13.60, 13.46, 13.34],
    1e-8: [17.84, 17.15, 16.74, 16.46, 16.23, 16.05, 15.90, 15.76, 15.65],
}

_TABLE_PAIRS = sorted(
    (mult * (idx + 1), val)
    for mult, vals in TABLE_9_1_ROWS.items()
    for idx, val in enumerate(vals)
)
_TABLE_U = np.array([p[0] for p in _TABLE_PAIRS])
_TABLE_W = np.array([p[1] for p in _TABLE_PAIRS])


def well_function_table(u: float):
    """Linearly interpolate W(u) from exam Table 9.1 and return (W, (u0, W0), (u1, W1))."""
    if u <= _TABLE_U[0]:
        return float(exp1(u)), (float(_TABLE_U[0]), float(_TABLE_W[0])), (float(_TABLE_U[0]), float(_TABLE_W[0]))
    if u >= _TABLE_U[-1]:
        return float(exp1(u)), (float(_TABLE_U[-1]), float(_TABLE_W[-1])), (float(_TABLE_U[-1]), float(_TABLE_W[-1]))
    idx = int(np.searchsorted(_TABLE_U, u))
    if _TABLE_U[idx] == u:
        return float(_TABLE_W[idx]), (float(_TABLE_U[idx]), float(_TABLE_W[idx])), (float(_TABLE_U[idx]), float(_TABLE_W[idx]))
    u0, W0 = float(_TABLE_U[idx - 1]), float(_TABLE_W[idx - 1])
    u1, W1 = float(_TABLE_U[idx]), float(_TABLE_W[idx])
    W_interp = W0 + ((W1 - W0) / (u1 - u0)) * (u - u0)
    return float(W_interp), (u0, W0), (u1, W1)


# ==============================================================================
# STATE MANAGEMENT & GATING HELPERS
# ==============================================================================
MODULES = {
    "home": "🏠 Exam Roadmap & Equation Sheet",
    "topic0": "📐 Topic 0: Ch. 1–6 Exam Foundations",
    "prob1": "🕳️ Problem #1 (Ch. 9): Theis, ROI & Method of Images",
    "prob2": "🧱 Problem #2 (Ch. 9): 1D Steady-State BVP & Darcy Flux",
    "prob3": "🌊 Problem #3 (Ch. 7 & 10): Philip TCA & Runoff Forensics",
    "prob4": "💧 Problem #4 (Ch. 7): Unsaturated Flow & Matric Profiles",
    "prob5": "☀️ Problem #5 (Ch. 8): ET, Roughness & Surface Energy Balance",
}

ALL_STEP_KEYS = [
    # Topic 0
    "t0_s1", "t0_s2", "t0_s3",
    # Problem 1
    "p1_s1", "p1_s2", "p1_s3", "p1_s4",
    # Problem 2
    "p2_s1", "p2_s2", "p2_s3",
    # Problem 3
    "p3_s1", "p3_s2", "p3_s3", "p3_s4", "p3_s5", "p3_s6", "p3_s7",
    # Problem 4
    "p4_s1", "p4_s2", "p4_s3", "p4_s4",
    # Problem 5
    "p5_s1", "p5_s2", "p5_s3",
]

MODULE_STEPS = {
    "topic0": ["t0_s1", "t0_s2", "t0_s3"],
    "prob1": ["p1_s1", "p1_s2", "p1_s3", "p1_s4"],
    "prob2": ["p2_s1", "p2_s2", "p2_s3"],
    "prob3": ["p3_s1", "p3_s2", "p3_s3", "p3_s4", "p3_s5", "p3_s6", "p3_s7"],
    "prob4": ["p4_s1", "p4_s2", "p4_s3", "p4_s4"],
    "prob5": ["p5_s1", "p5_s2", "p5_s3"],
}


def init_state():
    if "completed" not in st.session_state:
        st.session_state.completed = {k: False for k in ALL_STEP_KEYS}
    else:
        for k in ALL_STEP_KEYS:
            st.session_state.completed.setdefault(k, False)
    if "unlock_all" not in st.session_state:
        st.session_state.unlock_all = False
    if "active_page" not in st.session_state:
        st.session_state.active_page = "home"


def is_unlocked(prev_key: str | None) -> bool:
    if prev_key is None or st.session_state.unlock_all:
        return True
    return st.session_state.completed.get(prev_key, False)


def mark_done(step_key: str):
    st.session_state.completed[step_key] = True


def module_progress(mod_key: str) -> tuple[int, int]:
    keys = MODULE_STEPS[mod_key]
    done = sum(1 for k in keys if st.session_state.completed.get(k, False))
    return done, len(keys)


def numeric_gate(
    step_key: str,
    label: str,
    expected: float | list[float],
    tol_rel: float = 0.03,
    tol_abs: float = 1e-4,
    hints: list[str] | None = None,
    traps: list[tuple[float, str]] | None = None,
    unit: str = "",
    fmt: str = "%.4f",
    default_val: float = 0.0,
    success_msg: str = "Correct! Next step unlocked.",
):
    """Render a graded numeric input with tolerance, unit-trap checks, and 3-tier hints."""
    targets = expected if isinstance(expected, list) else [expected]
    col1, col2 = st.columns([3, 1])
    with col1:
        val = st.number_input(
            f"{label} {f'({unit})' if unit else ''}",
            value=default_val,
            format=fmt,
            key=f"in_{step_key}",
        )
    with col2:
        st.write("")
        st.write("")
        submitted = st.button("Check Answer", key=f"btn_{step_key}", use_container_width=True)

    if submitted:
        passed = any(
            abs(val - t) <= max(tol_abs, tol_rel * abs(t)) for t in targets
        )
        if passed:
            mark_done(step_key)
            st.success(success_msg)
        else:
            trap_hit = False
            if traps:
                for trap_val, trap_msg in traps:
                    if abs(val - trap_val) <= max(tol_abs, 0.05 * abs(trap_val)):
                        st.markdown(f"<div class='trap-box'>⚠️ <b>Common Exam Trap Detected:</b> {trap_msg}</div>", unsafe_allow_html=True)
                        trap_hit = True
                        break
            if not trap_hit:
                st.error("Not quite there yet — check your units, signs, or equation setup, or open a hint below.")

    if st.session_state.completed.get(step_key, False):
        st.markdown(f"<div class='pass-box'>✅ <b>Completed</b> — {success_msg}</div>", unsafe_allow_html=True)

    if hints:
        with st.expander("💡 Step-by-Step Hints & Worked Solution"):
            for i, h in enumerate(hints, 1):
                st.markdown(f"**Hint {i}:** {h}")


def mc_gate(
    step_key: str,
    prompt: str,
    options: list[str],
    correct_idx: int,
    explanation: str,
    hints: list[str] | None = None,
):
    """Render a graded conceptual / derivation multiple-choice gate."""
    choice = st.radio(prompt, options, index=None, key=f"mc_{step_key}")
    if st.button("Verify Reasoning", key=f"btn_{step_key}"):
        if choice is None:
            st.warning("Select an option first.")
        elif options.index(choice) == correct_idx:
            mark_done(step_key)
            st.success("Spot on! Reasoning verified.")
        else:
            st.error("Not quite — re-check the governing equation and physical mechanism.")

    if st.session_state.completed.get(step_key, False):
        st.markdown(f"<div class='pass-box'>✅ <b>Verified:</b> {explanation}</div>", unsafe_allow_html=True)

    if hints:
        with st.expander("💡 Concept Hints"):
            for i, h in enumerate(hints, 1):
                st.markdown(f"**Hint {i}:** {h}")


# ==============================================================================
# SIDEBAR NAVIGATION & PROGRESS PERSISTENCE
# ==============================================================================
init_state()

with st.sidebar:
    st.title("💧 C&EE 150 Final Tutor")
    st.caption("Aligned strictly to Final Exam Study Tips & Sample Final Exam (#1–#5)")

    total_done = sum(1 for v in st.session_state.completed.values() if v)
    total_steps = len(ALL_STEP_KEYS)
    st.progress(total_done / total_steps, text=f"Overall Mastery: {total_done}/{total_steps} steps")

    st.divider()
    nav_labels = []
    nav_keys = list(MODULES.keys())
    for k in nav_keys:
        if k == "home":
            nav_labels.append(MODULES[k])
        else:
            d, n = module_progress(k)
            icon = "✅" if d == n else ("🔄" if d > 0 else "⬜")
            nav_labels.append(f"{icon} [{d}/{n}] {MODULES[k]}")

    selected_idx = st.radio(
        "Study Modules",
        range(len(nav_keys)),
        format_func=lambda i: nav_labels[i],
        index=nav_keys.index(st.session_state.active_page),
    )
    st.session_state.active_page = nav_keys[selected_idx]

    st.divider()
    with st.expander("⚙️ Cram Mode & Save/Load Progress"):
        st.session_state.unlock_all = st.toggle(
            "Unlock All Steps (Free Study Mode)",
            value=st.session_state.unlock_all,
            help="Skip step locks to view worked walkthroughs immediately.",
        )

        progress_json = json.dumps(st.session_state.completed, indent=2)
        st.download_button(
            "⬇️ Download Progress (.json)",
            data=progress_json,
            file_name="cee150_final_progress.json",
            mime="application/json",
            use_container_width=True,
        )

        uploaded = st.file_uploader("⬆️ Load Progress (.json)", type=["json"])
        if uploaded is not None:
            try:
                loaded = json.load(uploaded)
                for k in ALL_STEP_KEYS:
                    if k in loaded:
                        st.session_state.completed[k] = bool(loaded[k])
                st.success("Progress loaded!")
            except Exception:
                st.error("Invalid JSON progress file.")

        if st.button("🔄 Reset All Progress", use_container_width=True):
            st.session_state.completed = {k: False for k in ALL_STEP_KEYS}
            st.rerun()


# ==============================================================================
# PAGE 0: HOME ROADMAP & EQUATION SHEET
# ==============================================================================
def render_home():
    st.title("UCLA C&EE 150: Final Exam Step-by-Step Problem Solver")
    st.markdown(
        "This interactive guide is **refocused exclusively on the Final Exam Study Tips** "
        "(Topic 0 Ch. 1–6 foundations + Chapters 7–10) and walks you step-by-step through "
        "every problem type on the **Sample Final Exam**."
    )

    # Study Tips -> Sample Exam Mapping Table
    st.subheader("1. Study Tips → Sample Final Exam Map")
    roadmap_df = pd.DataFrame(
        [
            {
                "Study Tips Topic": "Topic 0: Ch. 1–6 Foundations",
                "Exam Weight / Link": "Feeds Ch. 7–10",
                "Core Skills Tested": "Mass balance, flux unit conversions, Clausius-Clapeyron & q, Net radiation Rn, Snowmelt M = G/(ρw Lf)",
                "Progress": f"{module_progress('topic0')[0]}/{module_progress('topic0')[1]}",
            },
            {
                "Study Tips Topic": "Topic 4: Groundwater — Wells & Images (Ch. 9)",
                "Exam Weight / Link": "Problem #1 (25%, ~45 min)",
                "Core Skills Tested": "Theis transient drawdown s(r,t), Table 9.1 interpolation, Radius of Influence check, Method of Images (fixed-head vs. no-flux)",
                "Progress": f"{module_progress('prob1')[0]}/{module_progress('prob1')[1]}",
            },
            {
                "Study Tips Topic": "Topic 4: Groundwater — 1D BVP & Darcy (Ch. 9)",
                "Exam Weight / Link": "Problem #2 (25%, ~45 min)",
                "Core Skills Tested": "Dupuit confined ODE with recharge R, applying fixed-head / no-flux BCs, Darcy flux qx(0), sketching h(x) & flow arrows",
                "Progress": f"{module_progress('prob2')[0]}/{module_progress('prob2')[1]}",
            },
            {
                "Study Tips Topic": "Topics 2 & 5: Infiltration & Runoff (Ch. 7 & 10)",
                "Exam Weight / Link": "Problem #3 (25%, ~45 min)",
                "Core Skills Tested": "Saturation excess (Dunne) vs. Infiltration excess (Hortonian), Philip sorptivity Sp, TCA ponding tp & tc, watershed runoff volumes",
                "Progress": f"{module_progress('prob3')[0]}/{module_progress('prob3')[1]}",
            },
            {
                "Study Tips Topic": "Topic 2: Unsaturated Zone Flow (Ch. 7)",
                "Exam Weight / Link": "Problem #4 (15%, ~27 min)",
                "Core Skills Tested": "Piezometric head h = ψ + z, vertical Darcy sign rule (∂ψ/∂z vs -1), Brooks-Corey ψ(θ) & K(θ), rootzone bucket mass balance",
                "Progress": f"{module_progress('prob4')[0]}/{module_progress('prob4')[1]}",
            },
            {
                "Study Tips Topic": "Topic 3: ET & Surface Energy Balance (Ch. 8)",
                "Exam Weight / Link": "Problem #5 (10%, ~18 min)",
                "Core Skills Tested": "SEB (Rn = LE + H + G), aerodynamic resistance raN (wind & roughness z0, d), potential vs. actual ET via β(θ)",
                "Progress": f"{module_progress('prob5')[0]}/{module_progress('prob5')[1]}",
            },
        ]
    )
    st.dataframe(roadmap_df, use_container_width=True, hide_index=True)

    st.subheader("2. Quick Exam Equation & Constants Reference (Ch. 7–10 Focus)")
    t1, t2, t3, t4, t5 = st.tabs([
        "Ch. 7 Unsaturated",
        "Ch. 8 ET & SEB",
        "Ch. 9 Groundwater",
        "Ch. 10 Runoff",
        "Constants & Units",
    ])
    with t1:
        st.latex(r"h = \psi + z \quad (z=0 \text{ at surface, negative downward}), \qquad q_z = -K(\theta)\left(\frac{\partial \psi}{\partial z} + 1\right)")
        st.latex(r"\psi(\theta)=\psi_s\left(\frac{\theta}{\theta_s}\right)^{-b}, \qquad K(\theta)=K_s\left(\frac{\theta}{\theta_s}\right)^{2b+3}")
        st.latex(r"\theta_{fc}=\theta_s\left(\frac{-340\text{ cm}}{\psi_s}\right)^{-1/b}, \qquad \theta_{wp}=\theta_s\left(\frac{-15000\text{ cm}}{\psi_s}\right)^{-1/b}")
        st.latex(r"d_{rz}\frac{d\theta_{rz}}{dt} = f - E_{\text{soil}} - q_{\text{drainage}}")
        st.latex(r"S_p = \left[(\theta_s - \theta_0) K_s |\psi_s| \frac{2b+3}{b+3}\right]^{1/2}, \qquad F_c(t) = S_p t^{1/2} + K_s t")
        st.latex(r"t_p = \frac{S_p^2}{2P(P-K_s)}\left[1 + \frac{K_s}{2(P-K_s)}\right], \qquad t_c = t_p - \left[\frac{S_p}{2(P-K_s)}\right]^2")
    with t
