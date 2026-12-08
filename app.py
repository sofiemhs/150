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
    with t2:
        st.latex(r"R_n = LE + H + G, \qquad R_n = R_s^\downarrow(1-\alpha) + R_l^\downarrow - R_l^\uparrow")
        st.latex(r"r_{aN} = \frac{\left(\ln\left[\frac{z-d}{z_0}\right]\right)^2}{\kappa^2 \overline{V}}, \qquad z_0 \approx 0.1 h, \quad d \approx 0.7 h, \quad \kappa = 0.4")
        st.latex(r"LE_p = \rho L_v \frac{q_s(T_{\text{surf}}) - q_a}{r_a}, \qquad LE = \beta(\theta) LE_p")
        st.latex(r"\beta(\theta) = \begin{cases} 1, & \theta \ge \theta_{fc} \\ \frac{\theta-\theta_{wp}}{\theta_{fc}-\theta_{wp}}, & \theta_{wp} \le \theta \le \theta_{fc} \\ 0, & \theta \le \theta_{wp} \end{cases}")
    with t3:
        st.latex(r"\text{Confined 2D: } S\frac{\partial h}{\partial t} = T\left(\frac{\partial^2 h}{\partial x^2} + \frac{\partial^2 h}{\partial y^2}\right) + R, \quad T = Kb, \quad q_x = -K\frac{\partial h}{\partial x}, \quad v = \frac{q}{\theta_s}")
        st.latex(r"\text{Unconfined 2D: } S_y\frac{\partial h}{\partial t} = \frac{\partial}{\partial x}\left(Kh\frac{\partial h}{\partial x}\right) + \frac{\partial}{\partial y}\left(Kh\frac{\partial h}{\partial y}\right) + R")
        st.latex(r"\text{1D Steady Unified: } \phi(x) = -\frac{R}{2C_2}x^2 + a_0 x + a_1 \quad (\text{Confined: }\phi=h, C_2=T;\; \text{Unconfined: }\phi=h^2/2, C_2=K)")
        st.latex(r"\text{Theis Transient: } s(r,t) = \frac{Q}{4\pi T}W(u), \qquad u = \frac{Sr^2}{4Tt}")
        st.latex(r"\text{Superposition / Images: } s(r,t) = s_{\text{real}}(r,t) + s_{\text{imag}}(r',t)")
        st.info("Real Pumping Well (+Q) → **Recharge Image (-Q)** across a Fixed-Head (lake/river) boundary; **Pumping Image (+Q)** across a No-Flux (impermeable) boundary.")
    with t4:
        st.latex(r"\text{Infiltration Excess (Hortonian): } q_{ie}(t) = P - f(t) \quad (\text{starts at } t = t_p \text{ when } P > K_s)")
        st.latex(r"\text{Saturation Excess (Dunne): } q_{se}(t) = P \quad (\text{starts immediately at } t = 0 \text{ on saturated soil})")
        st.latex(r"V_{\text{runoff}} = Q_{\text{depth}}\;[\text{m}] \times A_{\text{contributing}}\;[\text{m}^2]")
    with t5:
        const_df = pd.DataFrame(
            [
                ("Water density ρw", "1000 kg/m³", "1 cm depth over 1 km² = 10,000 m³"),
                ("Ice density ρi", "917 kg/m³", "SWE = (ρs / ρw) · ds"),
                ("Latent heat of vaporization Lv", "2.5 × 10⁶ J/kg", "LE [W/m²] / (ρw Lv) = E [m/s]"),
                ("Latent heat of fusion Lf", "3.34 × 10⁵ J/kg", "Isothermal melt M = G / (ρw Lf)"),
                ("Specific heat of ice ci", "2102 J/(kg·K)", "Cold content Qcc = -ci ρw SWE (Tsnow - Tm)"),
                ("Gas constants Rd / Rv / ε", "287 / 461 J/(kg·K) / 0.622", "q ≈ ε e / p"),
                ("Clausius-Clapeyron ref T0, es0", "273.15 K, 611 Pa", "1 mb = 100 Pa"),
                ("Stefan-Boltzmann σ", "5.67 × 10⁻⁸ W/(m²·K⁴)", "Rl = ε σ T⁴ (T in Kelvin!)"),
            ],
            columns=["Parameter", "Value", "Exam Conversion / Usage"],
        )
        st.dataframe(const_df, use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 1: TOPIC 0 (CH. 1-6 FOUNDATIONS USED IN CH. 7-10)
# ==============================================================================
def render_topic0():
    st.title("📐 Topic 0: Ch. 1–6 Foundations Used in Ch. 7–10")
    st.caption("Refocused strictly on the prerequisites listed in Study Tips Slide 2: units, humidity/Clausius-Clapeyron, radiation Rn, and snowmelt feeding runoff.")

    # Interactive Flux Unit Converter
    with st.expander("🧰 Interactive Hydrology Flux Unit Converter (Check Your Exam Conversions)", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            le_w = st.number_input("Latent Heat Flux LE (W/m²)", value=150.0, step=10.0)
            e_mm_day = (le_w / (CONSTANTS["rho_w"] * CONSTANTS["L_v"])) * 1000.0 * 86400.0
            st.metric("Equivalent Evaporation Rate", f"{e_mm_day:.2f} mm/day")
        with c2:
            depth_cm = st.number_input("Runoff Depth (cm)", value=2.0, step=0.5)
            area_km2 = st.number_input("Contributing Area (km²)", value=0.2, step=0.1)
            vol_m3 = (depth_cm / 100.0) * (area_km2 * 1e6)
            st.metric("Runoff Volume", f"{vol_m3:,.1f} m³")
        with c3:
            temp_c = st.number_input("Air / Surface Temp (°C)", value=20.0, step=1.0)
            T_k = temp_c + 273.15
            es_pa = CONSTANTS["e_s0"] * math.exp((CONSTANTS["L_v"] / CONSTANTS["R_v"]) * (1.0 / CONSTANTS["T_0"] - 1.0 / T_k))
            st.metric("Clausius-Clapeyron es(T)", f"{es_pa:.1f} Pa ({es_pa/100:.2f} mb)")

    st.divider()

    # STEP 1: Clausius-Clapeyron & Specific Humidity (Feeds Ch. 8 ET)
    st.markdown("<span class='step-badge'>STEP 1 OF 3 — CH. 2 → CH. 8 LINK</span>", unsafe_allow_html=True)
    st.subheader("Clausius-Clapeyron & Saturation Specific Humidity $q_s(T)$")
    st.markdown(
        "To compute evaporative flux in Ch. 8 ($LE = \\rho L_v \\frac{q_s(T_{\\text{surf}}) - q_a}{r_a}$), you need $e_s(T)$ and $q_s(T)$.\n\n"
        "**Mini-Drill:** A lake surface is at $T_{\\text{surf}} = 20^\\circ\\text{C}$ ($293.15\\text{ K}$) and atmospheric pressure is $p = 101,325\\text{ Pa}$. "
        "Compute the saturation specific humidity $q_s(T_{\\text{surf}})$ in **g/kg** (i.e., $1000 \\times q_s$)."
    )
    T_s = 293.15
    es_20 = CONSTANTS["e_s0"] * math.exp((CONSTANTS["L_v"] / CONSTANTS["R_v"]) * (1.0 / CONSTANTS["T_0"] - 1.0 / T_s))
    qs_kg = CONSTANTS["eps"] * es_20 / 101325.0
    qs_gkg = qs_kg * 1000.0

    numeric_gate(
        step_key="t0_s1",
        label="Saturation specific humidity qs",
        expected=qs_gkg,
        tol_rel=0.03,
        unit="g/kg",
        fmt="%.3f",
        traps=[
            (qs_kg, "You entered kg/kg instead of g/kg! Multiply by 1000."),
            (es_20, "That's saturation vapor pressure es in Pa — now apply qs ≈ ε · es / p and convert to g/kg."),
        ],
        hints=[
            r"First compute $e_s(T) = e_{s0}\exp\left[\frac{L_v}{R_v}\left(\frac{1}{T_0} - \frac{1}{T}\right)\right]$ with $T_0=273.15\text{ K}, e_{s0}=611\text{ Pa}, L_v/R_v = 2.5\times10^6/461 \approx 5423\text{ K}$.",
            f"$e_s(293.15\\text{{ K}}) = 611 \\exp(5423 \\times (1/273.15 - 1/293.15)) \\approx {es_20:.1f}\\text{{ Pa}}$.",
            f"Then $q_s \\approx \\frac{{\\epsilon e_s}}{{p}} = \\frac{{0.622 \\times {es_20:.1f}}}{{101325}} = {qs_kg:.5f}\\text{{ kg/kg}} = \\mathbf{{{qs_gkg:.2f}\\text{{ g/kg}}}}$.",
        ],
        success_msg=f"Correct! es ≈ {es_20:.1f} Pa → qs ≈ {qs_gkg:.2f} g/kg.",
    )

    st.divider()

    # STEP 2: Net Radiation (Feeds Ch. 6 Snowmelt & Ch. 8 SEB)
    st.markdown("<span class='step-badge'>STEP 2 OF 3 — CH. 3 → CH. 6 & 8 LINK</span>", unsafe_allow_html=True)
    st.subheader("Net Radiation $R_n$ & Energy-to-Evaporation Conversion")
    if not is_unlocked("t0_s1"):
        st.info("🔒 Complete Step 1 (or toggle Unlock All in sidebar) to open Step 2.")
    else:
        st.markdown(
            "Given incoming shortwave $R_s^\\downarrow = 600\\text{ W/m}^2$, surface albedo $\\alpha = 0.20$, "
            "incoming longwave $R_l^\\downarrow = 340\\text{ W/m}^2$, and outgoing longwave $R_l^\\uparrow = 420\\text{ W/m}^2$:\n\n"
            "**Mini-Drill:** Compute Net Radiation $R_n$ in **W/m²**."
        )
        Rn_ans = 600 * (1 - 0.20) + 340 - 420  # 400 W/m^2
        numeric_gate(
            step_key="t0_s2",
            label="Net Radiation Rn",
            expected=Rn_ans,
            tol_rel=0.02,
            unit="W/m²",
            fmt="%.1f",
            traps=[
                (600 * 0.20 + 340 - 420, "Albedo α is the REFLECTED fraction — absorbed shortwave is Rs↓(1 - α), not Rs↓·α!"),
                (600 * 0.8 + 340 + 420, "Outgoing longwave Rl↑ leaves the surface, so subtract it: Rn = Rs↓(1-α) + Rl↓ - Rl↑."),
            ],
            hints=[
                r"Use $R_n = R_s^\downarrow(1-\alpha) + R_l^\downarrow - R_l^\uparrow$.",
                r"$R_n = 600(1 - 0.20) + 340 - 420 = 480 + 340 - 420 = \mathbf{400\text{ W/m}^2}$.",
            ],
            success_msg="Correct! Rn = 400 W/m² — this is the energy available to partition into LE + H + G.",
        )

    st.divider()

    # STEP 3: Snowmelt Input to Infiltration/Runoff (Ch. 6 -> Ch. 7 & 10)
    st.markdown("<span class='step-badge'>STEP 3 OF 3 — CH. 6 → CH. 7 & 10 LINK</span>", unsafe_allow_html=True)
    st.subheader("Isothermal Snowpack Melt Rate $M$ (Runoff / Infiltration Driver)")
    if not is_unlocked("t0_s2"):
        st.info("🔒 Complete Step 2 to open Step 3.")
    else:
        st.markdown(
            "Study Tips note that snowmelt $M$ can replace rainfall $P$ as the surface water input for Ch. 7 TCA infiltration and Ch. 10 runoff.\n\n"
            "**Mini-Drill:** An isothermal snowpack ($T_{\\text{snow}} = 0^\\circ\\text{C}$) receives net energy flux $G = 185.6\\text{ W/m}^2$ into the snowpack. "
            "Compute the snowmelt rate $M$ in **cm/hr** (using $\\rho_w = 1000\\text{ kg/m}^3$, $L_f = 3.34\\times 10^5\\text{ J/kg}$)."
        )
        m_ms = 185.6 / (CONSTANTS["rho_w"] * CONSTANTS["L_f"])
        m_cm_hr = m_ms * 100.0 * 3600.0  # ~0.200 cm/hr
        numeric_gate(
            step_key="t0_s3",
            label="Snowmelt rate M",
            expected=m_cm_hr,
            tol_rel=0.03,
            unit="cm/hr",
            fmt="%.4f",
            traps=[
                (m_ms, "That's in m/s! Multiply by 100 (cm/m) and 3600 (s/hr) to get cm/hr."),
                (m_ms * 1000.0 * 3600.0, "You converted to mm/hr instead of cm/hr — divide by 10."),
                ((185.6 / (1000 * 2.5e6)) * 100 * 3600, "Use latent heat of FUSION Lf = 3.34e5 J/kg for melt, not vaporization Lv!"),
            ],
            hints=[
                r"For an isothermal snowpack ($T_{\text{snow}} = 0^\circ\text{C}$, $G>0$), melt rate is $M = \frac{G}{\rho_w L_f}$ in $\text{m/s}$.",
                f"$M = \\frac{{185.6}}{{1000 \\times 3.34\\times 10^5}} = {m_ms:.6e}\\text{{ m/s}}$.",
                f"Convert to cm/hr: $M \\times 100 \\times 3600 = \\mathbf{{{m_cm_hr:.3f}\\text{{ cm/hr}}}}$.",
            ],
            success_msg=f"Correct! M = {m_cm_hr:.3f} cm/hr (and if this were fed into Philip TCA, you'd first check M > Ks!).",
        )


# ==============================================================================
# PAGE 2: PROBLEM #1 (CH. 9 — THEIS, RADIUS OF INFLUENCE & METHOD OF IMAGES)
# ==============================================================================
def render_prob1():
    st.title("🕳️ Problem #1 (25% | ~45 min): Transient Confined Well & Method of Images")
    st.caption("Chapter 9: Theis solution, Table 9.1 linear interpolation, Radius of Influence check, and Superposition across a Fixed-Head (lake) boundary.")

    with st.container(border=True):
        st.markdown(
            "**Exam Problem Setup:** Homogeneous, isotropic confined aquifer with pumping well at **A**, "
            "a **fixed-head (lake) boundary** along the northern border at distance $L = 300\\text{ m}$ from A (point **B** sits on the boundary directly north of A). "
            "Parameters: $T = 0.6\\text{ m}^2/\\text{day}$, $S = 1\\times 10^{-2}$, $Q = 1\\text{ m}^3/\\text{day}$."
        )

    # Interactive Figure 1 Geometry Selector so user matches their printed diagram seamlessly
    T, S, Q, L = 0.6, 1e-2, 1.0, 300.0
    factor = Q / (4.0 * math.pi * T)  # 0.132629 m

    # STEP 1: [1.1] Drawdown at B at t = 100 days
    st.markdown("<span class='step-badge'>PART [1.1a] — INFINITE AQUIFER AT t = 100 DAYS</span>", unsafe_allow_html=True)
    st.subheader("Compute Predicted Drawdown at Point B ($r = L = 300\\text{ m}$) at $t = 100\\text{ days}$")
    st.markdown(
        "Ignoring the boundary (horizontally infinite aquifer), use the **Theis solution**:\n"
        "$$u = \\frac{S r^2}{4 T t}, \\qquad s(r,t) = \\frac{Q}{4\\pi T} W(u)$$\n"
        "Calculate $u$ at $t = 100\\text{ days}$, look up $W(u)$ via linear interpolation in **Table 9.1**, and compute $s_B(100)$ in **meters**."
    )

    u_b100 = (S * L**2) / (4.0 * T * 100.0)  # 3.75
    W_b100_tab, p0_100, p1_100 = well_function_table(u_b100)  # 0.0061
    W_b100_ex = float(exp1(u_b100))  # 0.005348
    s_b100_tab = factor * W_b100_tab  # 0.000809 m
    s_b100_ex = factor * W_b100_ex    # 0.000709 m

    numeric_gate(
        step_key="p1_s1",
        label="Predicted drawdown s_B at t = 100 days",
        expected=[s_b100_tab, s_b100_ex],
        tol_rel=0.05,
        tol_abs=5e-5,
        unit="m",
        fmt="%.5f",
        traps=[
            (u_b100, "That's the dimensionless argument u = 3.75! Now look up W(u) in Table 9.1 and multiply by Q/(4πT)."),
            (W_b100_tab, "That's W(3.75) = 0.0061 — don't forget to multiply by Q / (4πT) ≈ 0.13263 m!"),
        ],
        hints=[
            f"$u = \\frac{{(0.01)(300^2)}}{{4(0.6)(100)}} = \\frac{{900}}{{240}} = \\mathbf{{{u_b100:.2f}}}$.",
            f"Table 9.1 bounds for $u=3.75$: $W({p0_100[0]:.0f}) = {p0_100[1]}$ and $W({p1_100[0]:.0f}) = {p1_100[1]}$. Linear interpolation: $W(3.75) = 0.013 + \\frac{{0.0038 - 0.013}}{{4-3}}(3.75-3) = \\mathbf{{{W_b100_tab:.4f}}}$ (exact $E_1 = {W_b100_ex:.5f}$).",
            f"$s_B(100) = \\frac{{1}}{{4\\pi(0.6)}} \\times {W_b100_tab:.4f} = 0.13263 \\times {W_b100_tab:.4f} = \\mathbf{{{s_b100_tab:.5f}\\text{{ m}}}}$ (exact: {s_b100_ex:.5f} m).",
        ],
        success_msg=f"Correct! u = 3.75 → W(u) ≈ {W_b100_tab:.4f} → s_B(100) ≈ {s_b100_tab:.5f} m.",
    )

    st.divider()

    # STEP 2: [1.1b] Drawdown at B at t = 1000 days
    st.markdown("<span class='step-badge'>PART [1.1b] — INFINITE AQUIFER AT t = 1000 DAYS</span>", unsafe_allow_html=True)
    st.subheader("Compute Predicted Drawdown at Point B ($r = 300\\text{ m}$) at $t = 1000\\text{ days}$")
    if not is_unlocked("p1_s1"):
        st.info("🔒 Complete Part [1.1a] first.")
    else:
        u_b1000 = (S * L**2) / (4.0 * T * 1000.0)  # 0.375
        W_b1000_tab, p0_1k, p1_1k = well_function_table(u_b1000)  # 0.7525
        W_b1000_ex = float(exp1(u_b1000))  # 0.7465
        s_b1000_tab = factor * W_b1000_tab  # 0.09980 m
        s_b1000_ex = factor * W_b1000_ex    # 0.09901 m

        numeric_gate(
            step_key="p1_s2",
            label="Predicted drawdown s_B at t = 1000 days",
            expected=[s_b1000_tab, s_b1000_ex],
            tol_rel=0.04,
            tol_abs=1e-3,
            unit="m",
            fmt="%.4f",
            traps=[
                (u_b1000, "That's u = 0.375! Now interpolate W(0.375) in the ×10⁻¹ row of Table 9.1 and multiply by Q/(4πT)."),
                (W_b1000_tab, "That's W(0.375) = 0.7525 — multiply by Q / (4πT) ≈ 0.13263 m!"),
            ],
            hints=[
                f"$u = \\frac{{(0.01)(300^2)}}{{4(0.6)(1000)}} = \\mathbf{{{u_b1000:.3f}}} = 3.75 \\times 10^{{-1}}$.",
                f"Table 9.1 ($\\times 10^{{-1}}$ row): $W({p0_1k[0]:.1f}) = {p0_1k[1]}$ and $W({p1_1k[0]:.1f}) = {p1_1k[1]}$. Linear interpolation: $W(0.375) = 0.91 + \\frac{{0.70 - 0.91}}{{0.4 - 0.3}}(0.375 - 0.3) = \\mathbf{{{W_b1000_tab:.4f}}}$.",
                f"$s_B(1000) = 0.13263 \\times {W_b1000_tab:.4f} = \\mathbf{{{s_b1000_tab:.4f}\\text{{ m}}}}$ (exact: {s_b1000_ex:.4f} m).",
            ],
            success_msg=f"Correct! u = 0.375 → W(u) ≈ {W_b1000_tab:.4f} → s_B(1000) ≈ {s_b1000_tab:.4f} m.",
        )

    st.divider()

    # STEP 3: [1.2] Radius of Influence Decision
    st.markdown("<span class='step-badge'>PART [1.2] — RADIUS OF INFLUENCE ASSESSMENT</span>", unsafe_allow_html=True)
    st.subheader("Is the Fixed-Head Boundary Within the Radius of Influence ($s \\ge 0.01\\text{ m}$)?")
    if not is_unlocked("p1_s2"):
        st.info("🔒 Complete Part [1.1b] first.")
    else:
        mc_gate(
            step_key="p1_s3",
            prompt="Compare s_B(100) ≈ 0.00081 m and s_B(1000) ≈ 0.0998 m against the 0.01 m threshold:",
            options=[
                "Within ROI at BOTH 100 and 1000 days → use Method of Images for both.",
                "BEYOND ROI at 100 days (no image well needed); WITHIN ROI at 1000 days (must add a RECHARGE image well).",
                "BEYOND ROI at 100 days (no image well needed); WITHIN ROI at 1000 days (must add a PUMPING image well).",
                "BEYOND ROI at BOTH 100 and 1000 days → infinite aquifer solution valid for both.",
            ],
            correct_idx=1,
            explanation=(
                "At t = 100 days, s_B ≈ 0.00081 m < 0.01 m (cone of depression hasn't reached the lake yet → treat as infinite). "
                "At t = 1000 days, s_B ≈ 0.0998 m > 0.01 m (cone of depression reaches the lake → enforce fixed-head s = 0 along the boundary using a **recharge image well** with -Q mirrored at distance L north of the lake)."
            ),
            hints=[
                "Compare s_B directly to 0.01 m: 0.00081 < 0.01, while 0.0998 > 0.01.",
                "To force net drawdown s = 0 along a fixed-head (lake) boundary opposite a pumping well (+Q), the image well must have the OPPOSITE sign (-Q, i.e., recharge).",
            ],
        )

    st.divider()

    # STEP 4: [1.3] Drawdown at Point C using Method of Images
    st.markdown("<span class='step-badge'>PART [1.3] — DRAWDOWN AT C (INFINITE AT 100d, IMAGES AT 1000d)</span>", unsafe_allow_html=True)
    st.subheader("Compute Drawdown at Point C at $t = 100$ and $t = 1000\\text{ days}$")
    if not is_unlocked("p1_s3"):
        st.info("🔒 Complete Part [1.2] first.")
    else:
        st.markdown(
            "Place the origin $(0,0)$ at point **B** on the lake boundary, so the real pumping well **A** is at $(0, -L) = (0, -300\\text{ m})$ "
            "and the mirrored **recharge image well A'** is at $(0, +L) = (0, +300\\text{ m})$."
        )
        geom_mode = st.selectbox(
            "Verify Point C position from your printed Figure 1:",
            [
                "Layout A (Standard): C is at depth L south of lake & 0.5L west of A → (-150, -300) m",
                "Layout B (Alternate): C is at depth 0.5L south of lake & L west of A → (-300, -150) m",
                "Custom (x_C, y_C) coordinates",
            ],
        )
        if geom_mode.startswith("Layout A"):
            xc, yc = -0.5 * L, -L
        elif geom_mode.startswith("Layout B"):
            xc, yc = -L, -0.5 * L
        else:
            cc1, cc2 = st.columns(2)
            xc = cc1.number_input("x_C (m, west is negative)", value=-150.0)
            yc = cc2.number_input("y_C (m, south of lake is negative)", value=-300.0, max_value=-1.0)

        r_real = math.hypot(xc - 0.0, yc - (-L))
        r_imag = math.hypot(xc - 0.0, yc - (+L))

        # 100 days (infinite aquifer, no image well)
        u_c100 = (S * r_real**2) / (4.0 * T * 100.0)
        W_c100_tab, _, _ = well_function_table(u_c100)
        s_c100_tab = factor * W_c100_tab
        s_c100_ex = factor * float(exp1(u_c100))

        # 1000 days (with recharge image well!)
        u_c1000_r = (S * r_real**2) / (4.0 * T * 1000.0)
        u_c1000_i = (S * r_imag**2) / (4.0 * T * 1000.0)
        W_c1k_r_tab, _, _ = well_function_table(u_c1000_r)
        W_c1k_i_tab, _, _ = well_function_table(u_c1000_i)
        s_c1000_tab = factor * (W_c1k_r_tab - W_c1k_i_tab)
        s_c1000_ex = factor * (float(exp1(u_c1000_r)) - float(exp1(u_c1000_i)))

        st.markdown(
            f"**Distances for selected geometry:** $r_{{\\text{{real}}}} = \\sqrt{{({xc:.0f})^2 + ({yc + L:.0f})^2}} = \\mathbf{{{r_real:.2f}\\text{{ m}}}}$, "
            f"$r_{{\\text{{imag}}}} = \\sqrt{{({xc:.0f})^2 + ({yc - L:.0f})^2}} = \\mathbf{{{r_imag:.2f}\\text{{ m}}}}$.\n\n"
            f"Check your **t = 1000 days** net drawdown $s_C(1000) = s_{{\\text{{real}}}}(r_{{\\text{{real}}}}, 1000) - s_{{\\text{{imag}}}}(r_{{\\text{{imag}}}}, 1000)$:"
        )

        numeric_gate(
            step_key="p1_s4",
            label="Net drawdown s_C at t = 1000 days (with recharge image well)",
            expected=[s_c1000_tab, s_c1000_ex],
            tol_rel=0.05,
            tol_abs=2e-3,
            unit="m",
            fmt="%.4f",
            traps=[
                (factor * W_c1k_r_tab, "You forgot to subtract the recharge image well! At 1000 days, the lake reduces drawdown at C."),
                (factor * (W_c1k_r_tab + W_c1k_i_tab), "You ADDED the image well (that's for a no-flux boundary!). A fixed-head lake uses a RECHARGE (-Q) image well → subtract!"),
            ],
            hints=[
                f"At $t=100\\text{{ d}}$ (no boundary effect): $u = {u_c100:.4f}$, $W(u) \\approx {W_c100_tab:.4f} \\implies s_C(100) \\approx \\mathbf{{{s_c100_tab:.4f}\\text{{ m}}}}$.",
                f"At $t=1000\\text{{ d}}$: Real well $u_{{\\text{{real}}}} = {u_c1000_r:.5f} \\implies W_{{\\text{{real}}}} \\approx {W_c1k_r_tab:.4f} \\implies s_{{\\text{{real}}}} \\approx {factor*W_c1k_r_tab:.4f}\\text{{ m}}$.",
                f"Image recharge well at $(0,+300)$: $u_{{\\text{{imag}}}} = {u_c1000_i:.4f} \\implies W_{{\\text{{imag}}}} \\approx {W_c1k_i_tab:.4f} \\implies s_{{\\text{{imag}}}} \\approx -{factor*W_c1k_i_tab:.4f}\\text{{ m}}$.",
                f"Net $s_C(1000) = {factor*W_c1k_r_tab:.4f} - {factor*W_c1k_i_tab:.4f} = \\mathbf{{{s_c1000_tab:.4f}\\text{{ m}}}}$ (exact $E_1$: {s_c1000_ex:.4f} m).",
            ],
            success_msg=f"Mastered Problem #1! s_C(100d) ≈ {s_c100_tab:.4f} m; s_C(1000d) ≈ {s_c1000_tab:.4f} m.",
        )

        # Interactive 2D Plan-View Drawdown Contour Visualizer
        st.subheader("Interactive Visual: 2D Drawdown Contours & Image Well Superposition")
        vcol1, vcol2 = st.columns([1, 2])
        with vcol1:
            t_vis = st.slider("Pumping Time t (days)", 50, 2000, 1000, 50)
            bc_type = st.radio("Boundary Type", ["Fixed-Head (Lake): Recharge Image (-Q)", "No-Flux (Rock): Pumping Image (+Q)"])
            sign_img = -1.0 if bc_type.startswith("Fixed") else 1.0

            s_real_v = factor * float(exp1((S * r_real**2) / (4 * T * t_vis)))
            s_imag_v = sign_img * factor * float(exp1((S * r_imag**2) / (4 * T * t_vis)))
            st.metric("Real Well Drawdown at C", f"{s_real_v:.4f} m")
            st.metric("Image Well Effect at C", f"{s_imag_v:+.4f} m")
            st.metric("Net Drawdown at C", f"{s_real_v + s_imag_v:.4f} m")

        with vcol2:
            gx = np.linspace(-600, 600, 85)
            gy = np.linspace(-650, 0, 55)
            X, Y = np.meshgrid(gx, gy)
            R1 = np.maximum(np.hypot(X, Y + L), 5.0)
            R2 = np.maximum(np.hypot(X, Y - L), 5.0)
            U1 = (S * R1**2) / (4.0 * T * t_vis)
            U2 = (S * R2**2) / (4.0 * T * t_vis)
            Z = factor * (exp1(U1) + sign_img * exp1(U2))

            fig = go.Figure()
            fig.add_trace(go.Contour(x=gx, y=gy, z=Z, colorscale="Blues", colorbar_title="Drawdown s (m)", contours_coloring="heatmap"))
            fig.add_hline(y=0, line_width=4, line_color="#0ea5e9", annotation_text="Lake / Boundary (y=0)")
            fig.add_trace(go.Scatter(x=[0, 0, xc], y=[-L, 0, yc], mode="markers+text", text=["A (Pump)", "B", "C"],
                                     textposition="bottom center", marker=dict(size=11, color=["#ef4444", "#0284c7", "#16a34a"])))
            fig.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20), xaxis_title="x (m)", yaxis_title="y (m)",
                              title=f"Plan-View Drawdown Field at t = {t_vis} days")
            st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# PAGE 3: PROBLEM #2 (CH. 9 — 1D STEADY-STATE BVP & DARCY FLUX)
# ==============================================================================
def render_prob2():
    st.title("🧱 Problem #2 (25% | ~45 min): 1D Steady-State Confined Aquifer BVP")
    st.caption("Chapter 9: Solving the 1D Dupuit BVP with recharge R, computing boundary Darcy flux qx(0), and sketching piezometric head & flow directions.")

    with st.container(border=True):
        st.markdown(
            "**Exam Problem Setup:** Homogeneous, isotropic confined aquifer of conductivity $K$, thickness $b$ ($T = Kb$), and length $L$. "
            "Fixed head $h(0) = H_0$ at the left boundary and $h(L) = H_1$ at the right boundary, with uniform vertical recharge $R$ from a leaky upper confining layer."
        )

    # STEP 1: [2.1] Derivation of h(x)
    st.markdown("<span class='step-badge'>PART [2.1] — DERIVE STEADY-STATE PIEZOMETRIC HEAD h(x)</span>", unsafe_allow_html=True)
    st.subheader("Integrate the Governing ODE & Apply Fixed-Head Boundary Conditions")
    st.markdown(
        "Starting from the 2D confined equation $S\\frac{\\partial h}{\\partial t} = T\\left(\\frac{\\partial^2 h}{\\partial x^2} + \\frac{\\partial^2 h}{\\partial y^2}\\right) + R$:\n"
        "1. Steady state ($\\partial h/\\partial t = 0$) & 1D ($\\partial/\\partial y = 0$) $\\implies \\frac{d^2 h}{dx^2} = -\\frac{R}{Kb}$.\n"
        "2. Integrate twice: $h(x) = -\\frac{R}{2Kb}x^2 + a_0 x + a_1$.\n"
        "3. Apply $h(0) = H_0$ and $h(L) = H_1$."
    )
    mc_gate(
        step_key="p2_s1",
        prompt="Which expression gives the exact steady-state piezometric head h(x)?",
        options=[
            "h(x) = -(R / 2Kb) x² + [(H₁ - H₀)/L + RL / (2Kb)] x + H₀",
            "h(x) = +(R / 2Kb) x² + [(H₁ - H₀)/L - RL / (2Kb)] x + H₀",
            "h(x) = -(R / Kb) x² + [(H₁ - H₀)/L] x + H₀",
            "h(x) = H₀ + [(H₁ - H₀)/L] x  (independent of R)",
        ],
        correct_idx=0,
        explanation=(
            "At x = 0: a₁ = H₀. At x = L: H₁ = -(R/2Kb)L² + a₀L + H₀ → a₀ = (H₁ - H₀)/L + RL/(2Kb). "
            "Equivalently: h(x) = H₀ + [(H₁ - H₀)/L]x + (R/2Kb)(Lx - x²). Notice the recharge term (Lx - x²) is zero at both ends and forms an upward parabola in the interior when R > 0!"
        ),
        hints=[
            "Plug x = 0 into h(x) = -(R/2Kb)x² + a₀x + a₁ → immediately get a₁ = H₀.",
            "Plug x = L and solve for a₀: move -(R/2Kb)L² to the other side (it becomes POSITIVE +RL/(2Kb)).",
        ],
    )

    st.divider()

    # STEP 2: [2.2] Darcy Flux at Left Boundary x = 0
    st.markdown("<span class='step-badge'>PART [2.2] — DARCY FLUX AT LEFT BOUNDARY x = 0</span>", unsafe_allow_html=True)
    st.subheader("Compute $q_x(0) = -K \\left.\\frac{dh}{dx}\\right|_{x=0}$ With and Without Recharge")
    if not is_unlocked("p2_s1"):
        st.info("🔒 Complete Part [2.1] first.")
    else:
        st.markdown(
            "**Numerical Check to Lock In the Formula:** Suppose $K = 10\\text{ m/day}$, $b = 10\\text{ m}$ ($T=100\\text{ m}^2/\\text{day}$), "
            "$L = 500\\text{ m}$, $H_0 = 25\\text{ m}$, $H_1 = 20\\text{ m}$, and recharge $R = 0.004\\text{ m/day}$.\n\n"
            "First confirm the symbolic expressions:\n"
            "* **With recharge:** $q_x(0) = -K\\left(\\frac{H_1 - H_0}{L} + \\frac{RL}{2Kb}\\right) = K\\frac{H_0 - H_1}{L} - \\frac{RL}{2b}$\n"
            "* **No recharge ($R=0$):** $q_x(0) = K\\frac{H_0 - H_1}{L}$\n\n"
            "Now calculate $q_x(0)$ **with recharge** for the numbers above (watch the sign!)."
        )
        # q_x(0) = 10*(25-20)/500 - (0.004*500)/(2*10) = 0.10 - 0.10 = 0.0! Let's use R = 0.002 so it's nonzero (0.05) or R = 0.006 (-0.05) to show flow reversal!
        st.info("Use **$R = 0.006\\text{ m/day}$** so you can see how strong recharge actually REVERSES flow at the left boundary!")
        qx_0_ans = 10.0 * (25.0 - 20.0) / 500.0 - (0.006 * 500.0) / (2.0 * 10.0)  # 0.10 - 0.15 = -0.05 m/day

        numeric_gate(
            step_key="p2_s2",
            label="Darcy flux qx(0) at left boundary with R = 0.006 m/day",
            expected=qx_0_ans,
            tol_rel=0.03,
            tol_abs=1e-3,
            unit="m/day",
            fmt="%.4f",
            traps=[
                (0.10, "That's the NO-recharge flux K(H0-H1)/L = +0.10 m/day. Don't forget to subtract RL/(2b)!"),
                (0.25, "Sign error on the recharge term! Because qx = -K(dh/dx) and dh/dx has +RL/(2Kb), the recharge term is -RL/(2b)."),
                (0.05, "Check your sign! 0.10 - 0.15 = -0.05 m/day (water flows OUT the left boundary because the recharge mound rises above H0)."),
            ],
            hints=[
                r"Differentiate $h(x)$: $\frac{dh}{dx} = -\frac{R}{Kb}x + \frac{H_1 - H_0}{L} + \frac{RL}{2Kb}$.",
                r"At $x = 0$, the first term vanishes, leaving $q_x(0) = -K\left(\frac{H_1 - H_0}{L} + \frac{RL}{2Kb}\right) = K\frac{H_0 - H_1}{L} - \frac{RL}{2b}$.",
                r"Plug in: $10\frac{25-20}{500} - \frac{0.006(500)}{2(10)} = 0.10 - 0.15 = \mathbf{-0.05\text{ m/day}}$ (flow exits to the left!).",
            ],
            success_msg="Correct! qx(0) = -0.05 m/day — the recharge mound pushes water OUT of the left boundary despite H0 > H1!",
        )

    st.divider()

    # STEP 3: [2.3] Sketching No-Recharge Piezometric Surface & Flow Arrows
    st.markdown("<span class='step-badge'>PART [2.3] — SKETCH PIEZOMETRIC SURFACE (R = 0) & FLOW ARROWS</span>", unsafe_allow_html=True)
    st.subheader("Qualitative Sketch & Interactive BVP Explorer (Confined / Unconfined, Fixed-Head / No-Flux)")
    if not is_unlocked("p2_s2"):
        st.info("🔒 Complete Part [2.2] first.")
    else:
        mc_gate(
            step_key="p2_s3",
            prompt="For the confined aquifer with NO recharge (R = 0) and H₀ > H₁, what does the piezometric surface look like and where does water flow?",
            options=[
                "A straight line sloping downward from H₀ to H₁; uniform constant rightward flow at both boundaries and throughout the interior.",
                "A concave-down parabola peaking in the middle; flow exits both boundaries.",
                "A concave-up curve dipping below the confining layer; flow enters from both sides.",
                "A flat horizontal line at H₀; zero flow in the interior.",
            ],
            correct_idx=0,
            explanation=(
                "When R = 0, d²h/dx² = 0 → h(x) = H₀ + [(H₁ - H₀)/L]x is strictly linear. "
                "The gradient dh/dx is constant everywhere, so Darcy flux qx = K(H₀ - H₁)/L is uniform from left to right across the left boundary, interior, and right boundary. "
                "(Note: If H₁ > H₀, it slopes upward left-to-right and flows uniformly right-to-left.)"
            ),
        )

        # Interactive BVP Visualizer (also lets them test No-Flux BC from Study Tips!)
        st.subheader("Interactive 1D BVP Sandbox (Explore Fixed-Head vs. No-Flux BCs)")
        c1, c2 = st.columns([1, 2])
        with c1:
            bc_right = st.radio("Right Boundary (x = L)", ["Fixed Head h(L) = H₁", "No-Flux (dh/dx = 0)"])
            H0_v = st.slider("Left Head H₀ (m)", 10.0, 40.0, 25.0, 1.0)
            H1_v = st.slider("Right Head H₁ (m)", 10.0, 40.0, 20.0, 1.0, disabled=bc_right.startswith("No-Flux"))
            R_v = st.slider("Recharge R (mm/day)", 0.0, 12.0, 0.0, 0.5) / 1000.0
            K_v = 10.0
            b_v = 10.0
            L_v = 500.0
            T_v = K_v * b_v

        x_arr = np.linspace(0, L_v, 100)
        if bc_right.startswith("Fixed"):
            a0 = (H1_v - H0_v) / L_v + (R_v * L_v) / (2 * T_v)
            h_arr = -(R_v / (2 * T_v)) * x_arr**2 + a0 * x_arr + H0_v
            dhdx = -(R_v / T_v) * x_arr + a0
        else:
            # dh/dx(L) = 0 => -(R/T)*L + a0 = 0 => a0 = R*L/T
            a0 = (R_v * L_v) / T_v
            h_arr = -(R_v / (2 * T_v)) * x_arr**2 + a0 * x_arr + H0_v
            dhdx = -(R_v / T_v) * x_arr + a0

        qx_arr = -K_v * dhdx
        with c1:
            st.metric("Left Flux qx(0)", f"{qx_arr[0]:+.3f} m/day", "Rightward →" if qx_arr[0] > 0 else ("← Leftward" if qx_arr[0] < 0 else "Zero"))
            st.metric("Right Flux qx(L)", f"{qx_arr[-1]:+.3f} m/day", "Rightward →" if qx_arr[-1] > 0 else ("← Leftward" if qx_arr[-1] < 0 else "Zero"))

        with c2:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                                subplot_titles=("Piezometric Head h(x)", "Darcy Flux qx(x) (+ Rightward, - Leftward)"))
            fig.add_trace(go.Scatter(x=x_arr, y=h_arr, mode="lines", line=dict(color="#2563eb", width=3), name="h(x)"), row=1, col=1)
            fig.add_hline(y=b_v, line_dash="dash", line_color="gray", annotation_text="Top of confined aquifer (b)", row=1, col=1)
            fig.add_trace(go.Scatter(x=x_arr, y=qx_arr, mode="lines", line=dict(color="#16a34a", width=3), name="qx(x)"), row=2, col=1)
            fig.add_hline(y=0, line_dash="dot", line_color="red", row=2, col=1)
            fig.update_yaxes(title_text="h (m)", row=1, col=1)
            fig.update_yaxes(title_text="qx (m/day)", row=2, col=1)
            fig.update_xaxes(title_text="Distance x (m)", row=2, col=1)
            fig.update_layout(height=420, showlegend=False, margin=dict(l=20, r=20, t=35, b=20))
            st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# PAGE 4: PROBLEM #3 (CH. 7 & 10 — PHILIP TCA & WATERSHED RUNOFF FORENSICS)
# ==============================================================================
def render_prob3():
    st.title("🌊 Problem #3 (25% | ~45 min): Philip TCA & Forensic Flood Runoff Analysis")
    st.caption("Chapters 7 & 10: Comparing Saturation Excess (Dunne) vs. Infiltration Excess (Hortonian) runoff volumes across a 1 km² watershed.")

    with st.container(border=True):
        st.markdown(
            "**Exam Problem Setup:**\n"
            "* Watershed area $A = 1\\text{ km}^2 = 10^6\\text{ m}^2$: **20% saturated** ($0.2\\text{ km}^2$), **80% unsaturated** ($0.8\\text{ km}^2$).\n"
            "* Storm: $t_r = 1\\text{ hr}$, uniform rainfall intensity $P = 2\\text{ cm/hr}$.\n"
            "* Initial soil moisture in unsaturated area: $\\theta_0 = 0.2$.\n"
            "* Soil parameters: $\\theta_s = 0.4$, $K_s = 0.6\\text{ cm/hr}$, $\\psi_s = -12.1\\text{ cm}$, Brooks-Corey $b = 4$."
        )

    # Exact Physics Values
    A_tot = 1e6
    A_sat = 0.2 * A_tot       # 200,000 m^2
    A_unsat = 0.8 * A_tot     # 800,000 m^2
    P = 2.0                   # cm/hr
    t_r = 1.0                 # hr
    theta_s, theta_0 = 0.4, 0.2
    K_s, psi_s_abs, b = 0.6, 12.1, 4.0

    Q_se_cm = P * t_r  # 2.0 cm
    V_se = (Q_se_cm / 100.0) * A_sat  # 4000 m^3

    Sp_sq = (theta_s - theta_0) * K_s * psi_s_abs * ((2 * b + 3) / (b + 3))
    Sp = math.sqrt(Sp_sq)  # 1.51053 cm / hr^0.5
    tp = (Sp_sq / (2 * P * (P - K_s))) * (1.0 + K_s / (2 * (P - K_s)))  # 0.49476 hr
    tc = tp - (Sp / (2 * (P - K_s))) ** 2  # 0.20372 hr
    F_tr = Sp * math.sqrt(t_r - tc) + K_s * (t_r - tc)  # 1.82568 cm
    Q_ie_cm = P * t_r - F_tr  # 0.17432 cm
    V_ie = (Q_ie_cm / 100.0) * A_unsat  # 1394.6 m^3
    V_tot = V_se + V_ie  # 5394.6 m^3

    # [3.1] & [3.2] Saturation excess depth & timing
    st.markdown("<span class='step-badge'>PARTS [3.1] & [3.2] — SATURATION EXCESS DEPTH & ONSET TIME</span>", unsafe_allow_html=True)
    st.subheader("Saturation Excess (Dunne) Runoff Over the Saturated 20%")
    st.markdown("On already-saturated soil, infiltration rate $f(t) = 0$, so $q_{se}(t) = P$.")
    numeric_gate(
        step_key="p3_s1",
        label="[3.1] Cumulative saturation excess runoff depth over the saturated portion",
        expected=Q_se_cm,
        tol_rel=0.02,
        unit="cm",
        fmt="%.2f",
        traps=[(0.4, "Careful! [3.1] asks for the depth OVER the saturated portion (2 cm), not averaged over the whole watershed (0.4 cm).")],
        hints=[
            "Since the saturated zone cannot infiltrate any more water, 100% of rainfall becomes runoff immediately at t = 0.",
            "Depth = P × tr = 2 cm/hr × 1 hr = 2.0 cm (and onset time for [3.2] is t = 0 hr).",
        ],
        success_msg="Correct! [3.1] = 2.0 cm, and [3.2] onset time = 0 hr (starts immediately).",
    )

    st.divider()

    # [3.3] Saturation excess volume
    st.markdown("<span class='step-badge'>PART [3.3] — TOTAL SATURATION EXCESS VOLUME</span>", unsafe_allow_html=True)
    if not is_unlocked("p3_s1"):
        st.info("🔒 Complete Part [3.1] first.")
    else:
        numeric_gate(
            step_key="p3_s2",
            label="[3.3] Total volume of saturation excess runoff from the watershed",
            expected=V_se,
            tol_rel=0.02,
            unit="m³",
            fmt="%.1f",
            traps=[
                (20000.0, "You multiplied by the ENTIRE 1 km² watershed! Only 20% (200,000 m²) is saturated."),
                (400000.0, "Unit trap! Convert 2.0 cm to meters (0.02 m) before multiplying by m²."),
            ],
            hints=[
                "Convert depth to meters: 2.0 cm = 0.02 m.",
                "Saturated area = 0.20 × 1 km² = 0.20 × 10⁶ m² = 200,000 m².",
                "V_se = 0.02 m × 200,000 m² = 4,000 m³.",
            ],
            success_msg="Correct! V_se = 4,000 m³.",
        )

    st.divider()

    # [3.4a] Philip Sorptivity
    st.markdown("<span class='step-badge'>PART [3.4 — STEP A] — PHILIP SORPTIVITY Sp</span>", unsafe_allow_html=True)
    st.subheader("Infiltration Excess (Hortonian) via Philip + Time-Compression Approximation")
    if not is_unlocked("p3_s2"):
        st.info("🔒 Complete Part [3.3] first.")
    else:
        st.markdown(
            "First check the ponding condition: $P = 2.0\\text{ cm/hr} > K_s = 0.6\\text{ cm/hr} \\implies$ **ponding is possible!**\n\n"
            "Next compute Philip Sorptivity:\n"
            "$$S_p = \\left[(\\theta_s - \\theta_0)\\, K_s\\, |\\psi_s|\\left(\\frac{2b+3}{b+3}\\right)\\right]^{1/2}$$"
        )
        numeric_gate(
            step_key="p3_s3",
            label="Philip sorptivity Sp",
            expected=Sp,
            tol_rel=0.02,
            unit="cm / hr^(1/2)",
            fmt="%.4f",
            traps=[
                (Sp_sq, "Don't forget to take the SQUARE ROOT at the end!"),
                (math.sqrt(0.4 * 0.6 * 12.1 * (11 / 7)), "Use moisture DEFICIT (θs - θ0) = 0.4 - 0.2 = 0.2, not θs = 0.4!"),
            ],
            hints=[
                r"$\theta_s - \theta_0 = 0.4 - 0.2 = 0.2$, and $\frac{2b+3}{b+3} = \frac{11}{7} \approx 1.5714$.",
                f"$S_p^2 = 0.2 \\times 0.6 \\times 12.1 \\times (11/7) = {Sp_sq:.4f}\\text{{ cm}}^2/\\text{{hr}}$.",
                f"$S_p = \\sqrt{{{Sp_sq:.4f}}} = \\mathbf{{{Sp:.4f}\\text{{ cm/hr}}^{{1/2}}}}$.",
            ],
            success_msg=f"Correct! Sp = {Sp:.4f} cm/hr^(1/2).",
        )

    st.divider()

    # [3.5] Ponding Time tp & Compression Time tc
    st.markdown("<span class='step-badge'>PART [3.5] — PONDING TIME tp (WHEN RUNOFF STARTS)</span>", unsafe_allow_html=True)
    if not is_unlocked("p3_s3"):
        st.info("🔒 Complete Sorptivity Sp first.")
    else:
        st.markdown(
            "Apply the Philip TCA ponding time equation:\n"
            "$$t_p = \\frac{S_p^2}{2P(P - K_s)}\\left[1 + \\frac{K_s}{2(P - K_s)}\\right]$$"
        )
        numeric_gate(
            step_key="p3_s4",
            label="[3.5] Ponding time tp (when infiltration excess runoff begins)",
            expected=tp,
            tol_rel=0.03,
            unit="hr",
            fmt="%.4f",
            traps=[
                (tp * 60.0, "Enter your answer in HOURS (not minutes) — divide by 60."),
                (Sp_sq / (2 * P * (P - K_s)), "You dropped the bracket term [1 + Ks / (2(P - Ks))]!"),
            ],
            hints=[
                f"$P - K_s = 2.0 - 0.6 = 1.4\\text{{ cm/hr}}$.",
                f"$\\frac{{S_p^2}}{{2P(P-K_s)}} = \\frac{{{Sp_sq:.4f}}}{{2(2)(1.4)}} = \\frac{{{Sp_sq:.4f}}}{{5.6}} = {Sp_sq/5.6:.4f}\\text{{ hr}}$.",
                f"Bracket: $1 + \\frac{{0.6}}{{2(1.4)}} = 1.2143 \\implies t_p = {Sp_sq/5.6:.4f} \\times 1.2143 = \\mathbf{{{tp:.4f}\\text{{ hr}}}}$ (~{tp*60:.1f} min < 1 hr, so runoff occurs!).",
            ],
            success_msg=f"Correct! tp = {tp:.4f} hr (~29.7 min). Since tp < tr (1 hr), infiltration excess runoff DOES occur!",
        )

    st.divider()

    # [3.4b] Compression time tc -> F(tr) -> Q_ie depth
    st.markdown("<span class='step-badge'>PART [3.4 — STEP B] — COMPRESSION TIME tc & INFILTRATION EXCESS DEPTH</span>", unsafe_allow_html=True)
    if not is_unlocked("p3_s4"):
        st.info("🔒 Complete Ponding Time tp first.")
    else:
        st.markdown(
            "1. Compute compression time: $t_c = t_p - \\left[\\frac{S_p}{2(P - K_s)}\\right]^2$\n"
            "2. Compute cumulative actual infiltration at $t_r = 1\\text{ hr}$: $F(t_r) = F_c(t_r - t_c) = S_p(t_r - t_c)^{1/2} + K_s(t_r - t_c)$\n"
            "3. Subtract from total rainfall: $Q_{ie,\\text{depth}} = P t_r - F(t_r)$."
        )
        numeric_gate(
            step_key="p3_s5",
            label="[3.4] Cumulative infiltration excess runoff depth over unsaturated area",
            expected=Q_ie_cm,
            tol_rel=0.05,
            tol_abs=5e-3,
            unit="cm",
            fmt="%.4f",
            traps=[
                (F_tr, "That's cumulative INFILTRATION F(1 hr) = 1.826 cm! Runoff is P·tr - F(tr) = 2.0 - 1.826 cm."),
                (tc, "That's the compression time tc = 0.2037 hr — plug (tr - tc) into F(tr) and subtract from 2.0 cm!"),
            ],
            hints=[
                f"$t_c = {tp:.4f} - \\left[\\frac{{{Sp:.4f}}}{{2(1.4)}}\\right]^2 = {tp:.4f} - 0.2910 = \\mathbf{{{tc:.4f}\\text{{ hr}}}}$.",
                f"$t_r - t_c = 1.0 - {tc:.4f} = {1.0 - tc:.4f}\\text{{ hr}}$.",
                f"$F(1.0) = {Sp:.4f}\\sqrt{{{1.0 - tc:.4f}}} + 0.6({1.0 - tc:.4f}) = 1.3479 + 0.4778 = \\mathbf{{{F_tr:.4f}\\text{{ cm}}}}$.",
                f"$Q_{{ie,\\text{{depth}}}} = 2.0 - {F_tr:.4f} = \\mathbf{{{Q_ie_cm:.4f}\\text{{ cm}}}}$.",
            ],
            success_msg=f"Correct! F(1 hr) = {F_tr:.4f} cm → Infiltration excess depth = {Q_ie_cm:.4f} cm.",
        )

    st.divider()

    # [3.6] Infiltration excess volume
    st.markdown("<span class='step-badge'>PART [3.6] — TOTAL INFILTRATION EXCESS VOLUME</span>", unsafe_allow_html=True)
    if not is_unlocked("p3_s5"):
        st.info("🔒 Complete Part [3.4] first.")
    else:
        numeric_gate(
            step_key="p3_s6",
            label="[3.6] Total volume of infiltration excess runoff from the watershed",
            expected=V_ie,
            tol_rel=0.05,
            tol_abs=15.0,
            unit="m³",
            fmt="%.1f",
            traps=[
                ((Q_ie_cm / 100.0) * A_tot, "Only 80% of the watershed (800,000 m²) is unsaturated!"),
                (Q_ie_cm * A_unsat, "Convert cm to meters (divide by 100) before multiplying by m²!"),
            ],
            hints=[
                f"Convert depth: {Q_ie_cm:.4f} cm = {Q_ie_cm/100:.6f} m.",
                "Unsaturated area = 0.80 × 10⁶ m² = 800,000 m².",
                f"$V_{{ie}} = {Q_ie_cm/100:.6f} \\times 800,000 = \\mathbf{{{V_ie:.1f}\\text{{ m}}^3}}$.",
            ],
            success_msg=f"Correct! V_ie ≈ {V_ie:.1f} m³.",
        )

    st.divider()

    # [3.7] Total volume & forensic conclusion + Visual
    st.markdown("<span class='step-badge'>PART [3.7] — TOTAL FLOOD VOLUME & DOMINANT MECHANISM</span>", unsafe_allow_html=True)
    if not is_unlocked("p3_s6"):
        st.info("🔒 Complete Part [3.6] first.")
    else:
        mc_gate(
            step_key="p3_s7",
            prompt="What is the total predicted flood runoff volume and which mechanism dominated?",
            options=[
                f"Total ≈ {V_tot:,.1f} m³ — Saturation excess (Dunne) dominated (~74% of volume despite covering only 20% of area).",
                f"Total ≈ {V_tot:,.1f} m³ — Infiltration excess (Hortonian) dominated because it covered 80% of the watershed.",
                "Total ≈ 20,000 m³ — Both mechanisms contributed equally.",
            ],
            correct_idx=0,
            explanation=(
                f"V_total = 4,000 + {V_ie:.1f} ≈ {V_tot:,.1f} m³. Saturation excess generated 4,000 m³ (74.1%) vs. "
                f"infiltration excess {V_ie:.1f} m³ (25.9%). Even a small saturated riparian zone can dominate flood generation!"
            ),
        )

        # Interactive Storm Hydrograph & Volume Breakdown Visual
        st.subheader("Interactive Visual: Philip TCA Rate Curve & Runoff Mechanism Split")
        P_vis = st.slider("Explore Different Storm Intensities P (cm/hr)", 0.4, 5.0, 2.0, 0.2)
        t_grid = np.linspace(0.005, 1.0, 200)
        if P_vis <= K_s:
            f_act = np.full_like(t_grid, P_vis)
            tp_v = None
            Q_ie_v = 0.0
        else:
            tp_v = (Sp_sq / (2 * P_vis * (P_vis - K_s))) * (1.0 + K_s / (2 * (P_vis - K_s)))
            tc_v = tp_v - (Sp / (2 * (P_vis - K_s))) ** 2
            f_act = np.where(t_grid <= tp_v, P_vis, 0.5 * Sp * np.maximum(t_grid - tc_v, 1e-6) ** (-0.5) + K_s)
            if tp_v < 1.0:
                Q_ie_v = P_vis * 1.0 - (Sp * math.sqrt(1.0 - tc_v) + K_s * (1.0 - tc_v))
            else:
                Q_ie_v = 0.0

        V_se_v = (P_vis * 1.0 / 100.0) * A_sat
        V_ie_v = (Q_ie_v / 100.0) * A_unsat

        fig = make_subplots(rows=1, cols=2, subplot_titles=("Unsaturated Zone Infiltration f(t) vs. P", "Watershed Runoff Volume Split (m³)"))
        fig.add_trace(go.Scatter(x=t_grid, y=np.full_like(t_grid, P_vis), name="Rainfall P", line=dict(color="#0284c7", dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=t_grid, y=f_act, name="Actual Infiltration f(t)", line=dict(color="#16a34a", width=3), fill="tonexty", fillcolor="rgba(239,68,68,0.22)"), row=1, col=1)
        if tp_v is not None and tp_v <= 1.0:
            fig.add_vline(x=tp_v, line_dash="dot", line_color="#ef4444", annotation_text=f"tp={tp_v:.2f}h", row=1, col=1)
        fig.add_trace(go.Bar(x=["Saturation Excess (20% area)", "Infiltration Excess (80% area)"], y=[V_se_v, V_ie_v],
                             marker_color=["#2563eb", "#ef4444"], text=[f"{V_se_v:,.0f} m³", f"{V_ie_v:,.0f} m³"], textposition="auto"), row=1, col=2)
        fig.update_xaxes(title_text="Time t (hr)", row=1, col=1)
        fig.update_yaxes(title_text="Rate (cm/hr)", row=1, col=1)
        fig.update_yaxes(title_text="Volume (m³)", row=1, col=2)
        fig.update_layout(height=380, showlegend=True, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# PAGE 5: PROBLEM #4 (CH. 7 — UNSATURATED FLOW & MATRIC HEAD PROFILES)
# ==============================================================================
def render_prob4():
    st.title("💧 Problem #4 (15% | ~27 min): Unsaturated Matric Head Profiles & Flow Direction")
    st.caption("Chapter 7: Converting ψ(z) to piezometric head h(z) = ψ(z) + z, applying Darcy's sign rule, Brooks-Corey curves, and rootzone mass balance.")

    with st.container(border=True):
        st.markdown(
            "**The Golden Exam Rule for Problem #4 (with $z = 0$ at surface, negative downward):**\n"
            "$$h(z) = \\psi(z) + z, \\qquad q_z = -K(\\theta)\\frac{\\partial h}{\\partial z} = -K(\\theta)\\left(\\frac{\\partial \\psi}{\\partial z} + 1\\right)$$\n"
            "* **Hydrostatic Equilibrium (No Flow, $q_z = 0$):** $\\frac{\\partial \\psi}{\\partial z} = -1$ ($h$ is constant with depth; going down $20\\text{ cm}$ increases $\\psi$ by $+20\\text{ cm}$).\n"
            "* **Upward Flow (Exfiltration / Evaporation, $q_z > 0$):** $\\frac{\\partial \\psi}{\\partial z} < -1$ (surface is drier/more negative than hydrostatic; $h$ decreases upward).\n"
            "* **Downward Flow (Infiltration / Gravity Drainage, $q_z < 0$):** $\\frac{\\partial \\psi}{\\partial z} > -1$ ($h$ increases upward; includes uniform $\\psi$ where $\\partial \\psi/\\partial z = 0$!)."
        )

    # STEP 1: [4.3] Uniform Matric Head Profile (directly verified from exam page 10 axis -101 to -99 cm)
    st.markdown("<span class='step-badge'>STEP 1 OF 4 — EXAM PROFILE [4.3] (UNIFORM MATRIC HEAD)</span>", unsafe_allow_html=True)
    st.subheader("Uniform Matric Head Profile: $\\psi(z) = -100\\text{ cm}$ Everywhere")
    mc_gate(
        step_key="p4_s1",
        prompt="If ψ(z) = -100 cm is constant from z = 0 down to z = -120 cm (like Problem [4.3]), which way does water flow and why?",
        options=[
            "NO FLOW — because there is no matric head gradient (∂ψ/∂z = 0).",
            "DOWNWARD everywhere — because ∂ψ/∂z = 0 gives ∂h/∂z = +1 > 0, so qz = -K(θ) < 0 (pure gravity drainage).",
            "UPWARD everywhere — because ψ is negative (-100 cm) throughout the column.",
        ],
        correct_idx=1,
        explanation=(
            "Classic exam trap! Even when ψ is uniform (∂ψ/∂z = 0), gravity STILL acts: h(0) = -100 cm while h(-120) = -220 cm. "
            "Water flows from higher total head (-100 cm at top) to lower total head (-220 cm at bottom) → DOWNWARD at qz = -K(θ)."
        ),
        hints=[
            "Compute h = ψ + z at two depths: at z = 0, h = -100 + 0 = -100 cm; at z = -100, h = -100 + (-100) = -200 cm.",
            "Water always flows from HIGHER total head h to LOWER total head h!",
        ],
    )

    st.divider()

    # STEP 2: Upward vs Equilibrium Test
    st.markdown("<span class='step-badge'>STEP 2 OF 4 — EXAM PROFILES [4.1] & [4.2] (SLOPE COMPARISON)</span>", unsafe_allow_html=True)
    st.subheader("Comparing $\\partial \\psi / \\partial z$ Against the Hydrostatic Line ($-1$)")
    if not is_unlocked("p4_s1"):
        st.info("🔒 Complete Step 1 first.")
    else:
        mc_gate(
            step_key="p4_s2",
            prompt="Suppose a linear profile has ψ = -200 cm at the surface (z = 0) and ψ = 0 cm at the water table (z = -120 cm). What is ∂ψ/∂z and the flow direction?",
            options=[
                "∂ψ/∂z = (-200 - 0)/(0 - (-120)) = -1.67 < -1 → UPWARD flow (qz > 0) everywhere.",
                "∂ψ/∂z = -1.67 < -1 → DOWNWARD flow (qz < 0) everywhere.",
                "∂ψ/∂z = +1.67 > -1 → DOWNWARD flow everywhere.",
            ],
            correct_idx=0,
            explanation=(
                "Check total head directly: at z = 0, h = -200 + 0 = -200 cm. At z = -120, h = 0 + (-120) = -120 cm. "
                "Since h is HIGHER at the bottom (-120 > -200), water flows UPWARD (capillary rise / surface evaporation). "
                "Using the formula: ∂h/∂z = -1.67 + 1 = -0.67 < 0 → qz = -K(θ)(-0.67) > 0 (upward)."
            ),
        )

    st.divider()

    # STEP 3: Zero-Flux Plane (Curved Profile)
    st.markdown("<span class='step-badge'>STEP 3 OF 4 — CURVED PROFILE / ZERO-FLUX PLANE</span>", unsafe_allow_html=True)
    st.subheader("Handling Non-Linear Profiles (Flow Reversal at a Zero-Flux Plane)")
    if not is_unlocked("p4_s2"):
        st.info("🔒 Complete Step 2 first.")
    else:
        mc_gate(
            step_key="p4_s3",
            prompt="A soil profile has ψ(0) = -260 cm (very dry surface), ψ(-60) = -80 cm (moist middle), and ψ(-120) = -100 cm (drier below). How does flow behave?",
            options=[
                "Upward everywhere because surface ψ is very negative.",
                "Downward everywhere because gravity dominates.",
                "DIVERGING FLOW: Upward in the upper zone (z = 0 to -60 cm) and Downward in the lower zone (z = -60 to -120 cm), separated by a Zero-Flux Plane.",
            ],
            correct_idx=2,
            explanation=(
                "Compute total head h = ψ + z at each depth: h(0) = -260 cm, h(-60) = -80 + (-60) = -140 cm, h(-120) = -100 + (-120) = -220 cm! "
                "Total head PEAKS in the middle (-140 cm), so water flows UPWARD toward the surface (-140 → -260) AND DOWNWARD toward the bottom (-140 → -220)."
            ),
        )

    st.divider()

    # STEP 4: Interactive Profile Diagnostic Lab + Rootzone Bucket & Brooks-Corey Check
    st.markdown("<span class='step-badge'>STEP 4 OF 4 — CUSTOM PROFILE CHECKER & ROOTZONE BUCKET MODEL</span>", unsafe_allow_html=True)
    if not is_unlocked("p4_s3"):
        st.info("🔒 Complete Step 3 first.")
    else:
        st.subheader("Interactive $\\psi(z) \\to h(z)$ Exam Profile Checker")
        st.caption("Pick an archetype OR dial in the exact ψ values from your printed exam figures [4.1]–[4.3] to verify total head h(z) and flow arrows!")
        preset = st.selectbox(
            "Load Profile Preset",
            [
                "Exam [4.3]: Uniform ψ = -100 cm (Pure Gravity Downward)",
                "Upward Exfiltration: ψ(0) = -200 cm, ψ(-120) = 0 cm",
                "Hydrostatic Equilibrium: ψ(0) = -120 cm, ψ(-120) = 0 cm",
                "Zero-Flux Plane (Diverging): ψ(0) = -260, ψ(-60) = -80, ψ(-120) = -100 cm",
                "Custom 3-Point Profile",
            ],
        )
        defaults = {
            "Exam [4.3]: Uniform ψ = -100 cm (Pure Gravity Downward)": (-100.0, -100.0, -100.0),
            "Upward Exfiltration: ψ(0) = -200 cm, ψ(-120) = 0 cm": (-200.0, -100.0, 0.0),
            "Hydrostatic Equilibrium: ψ(0) = -120 cm, ψ(-120) = 0 cm": (-120.0, -60.0, 0.0),
            "Zero-Flux Plane (Diverging): ψ(0) = -260, ψ(-60) = -80, ψ(-120) = -100 cm": (-260.0, -80.0, -100.0),
            "Custom 3-Point Profile": (-180.0, -90.0, -40.0),
        }[preset]

        c1, c2, c3 = st.columns(3)
        p_top = c1.number_input("ψ at z = 0 cm", value=defaults[0], step=10.0)
        p_mid = c2.number_input("ψ at z = -60 cm", value=defaults[1], step=10.0)
        p_bot = c3.number_input("ψ at z = -120 cm", value=defaults[2], step=10.0)

        z_pts = np.array([0.0, -60.0, -120.0])
        psi_pts = np.array([p_top, p_mid, p_bot])
        h_pts = psi_pts + z_pts

        # Fit quadratic through 3 points for smooth plotting
        coeffs = np.polyfit(z_pts, psi_pts, 2)
        z_fine = np.linspace(0.0, -120.0, 100)
        psi_fine = np.polyval(coeffs, z_fine)
        h_fine = psi_fine + z_fine
        dh_dz = np.polyval(np.polyder(coeffs), z_fine) + 1.0  # >0 downward, <0 upward

        upper_dir = "UPWARD ↑" if (h_pts[0] < h_pts[1] - 1e-6) else ("DOWNWARD ↓" if (h_pts[0] > h_pts[1] + 1e-6) else "NO FLOW (Equilibrium)")
        lower_dir = "UPWARD ↑" if (h_pts[1] < h_pts[2] - 1e-6) else ("DOWNWARD ↓" if (h_pts[1] > h_pts[2] + 1e-6) else "NO FLOW (Equilibrium)")
        st.info(f"**Diagnosed Flow:** Upper Zone (0 to -60 cm): **{upper_dir}** | Lower Zone (-60 to -120 cm): **{lower_dir}**")

        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("Matric Head ψ(z) [Given]", "Total Head h(z) = ψ + z [Flow High → Low]"))
        fig.add_trace(go.Scatter(x=psi_fine, y=z_fine, name="ψ(z)", line=dict(color="#2563eb", width=3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=-z_fine - 120, y=z_fine, name="Hydrostatic Ref (slope -1)", line=dict(color="gray", dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=h_fine, y=z_fine, name="h(z) = ψ + z", line=dict(color="#dc2626", width=3)), row=1, col=2)
        fig.update_yaxes(title_text="Elevation z (cm)", row=1, col=1)
        fig.update_xaxes(title_text="ψ (cm)", row=1, col=1)
        fig.update_xaxes(title_text="h (cm)", row=1, col=2)
        fig.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

        # Study Tips Bonus Check: Rootzone bucket & Brooks-Corey
        st.subheader("Study Tips Check: Rootzone Mass Balance & Brooks-Corey")
        mc_gate(
            step_key="p4_s4",
            prompt="In the rootzone soil moisture bucket equation d_rz (dθ_rz / dt) = f - E_soil - q_drainage, what happens during a dry period (f = 0) when θ_rz drops below field capacity toward wilting point?",
            options=[
                "Both E_soil (via β(θ)) and q_drainage (via Brooks-Corey K(θ) = Ks(θ/θs)^(2b+3)) decrease nonlinearly as θ_rz drops.",
                "q_drainage stays constant at Ks while E_soil increases.",
                "θ_rz increases because matric suction pulls rain from the atmosphere.",
            ],
            correct_idx=0,
            explanation=(
                "Exactly! In the rootzone bucket: f is infiltration (+), E_soil = β(θ)Ep is soil evaporation (-, drops linearly to 0 at θ_wp), "
                "and q_drainage ≈ K(θ_rz) = Ks(θ_rz/θs)^(2b+3) is gravity drainage (-, plunges rapidly because 2b+3 is a large exponent)."
            ),
        )


# ==============================================================================
# PAGE 6: PROBLEM #5 (CH. 8 — EVAPOTRANSPIRATION & SURFACE ENERGY BALANCE)
# ==============================================================================
def render_prob5():
    st.title("☀️ Problem #5 (10% | ~18 min): Evapotranspiration, Roughness & Moisture Controls")
    st.caption("Chapter 8: Mass-transfer equations, aerodynamic resistance raN (wind & roughness), soil moisture factor β(θ), and Surface Energy Balance.")

    with st.container(border=True):
        st.markdown(
            "**Exam Governing Equations (All reference-level meteorological & surface conditions equal unless noted):**\n"
            "$$r_{aN} = \\frac{\\left(\\ln\\left[\\frac{z - d}{z_0}\\right]\\right)^2}{\\kappa^2 \\overline{V}} \\quad (z_0 \\approx 0.1h,\\; d \\approx 0.7h), \\qquad "
            "LE = \\beta(\\theta) \\, \\rho L_v \\frac{q_s(T_{\\text{surf}}) - q_a}{r_a}$$"
        )

    # [5.1] Calm vs Windy Lake
    st.markdown("<span class='step-badge'>PART [5.1] — CALM SMOOTH LAKE VS. WINDY WAVY LAKE</span>", unsafe_allow_html=True)
    st.subheader("Case 1 (Calm, Smooth Lake) vs. Case 2 (Windy, Higher Wave Height)")
    mc_gate(
        step_key="p5_s1",
        prompt="Which case has the larger instantaneous latent heat (evaporative) flux, and what are ALL relevant mechanisms?",
        options=[
            "Case 2 (Windy Lake) — ONLY because higher wind speed V̄ reduces ra.",
            "Case 2 (Windy Lake) — BOTH higher wind speed V̄ (larger denominator in raN) AND higher wave height h (larger z₀ & d → smaller ln[(z-d)/z₀] in numerator) reduce ra, increasing LE.",
            "Same flux — because both are open water with β = 1 and the same surface temperature.",
            "Case 1 (Calm Lake) — because smoother water has lower aerodynamic resistance.",
        ],
        correct_idx=1,
        explanation=(
            "To earn FULL credit on [5.1], you must cite BOTH mechanisms reducing aerodynamic resistance ra: "
            "(1) Higher wind speed V̄ directly increases turbulent transport (denominator of raN increases → ra drops). "
            "(2) Higher characteristic wave height h increases roughness length z₀ ≈ 0.1h and displacement height d ≈ 0.7h, decreasing ln[(z-d)/z₀] (numerator of raN drops → ra drops further). "
            "Lower ra with identical [qs(Tsurf) - qa] yields a strictly larger LE in Case 2."
        ),
    )

    st.divider()

    # [5.2] Lake vs Bare Soil at Field Capacity (same roughness)
    st.markdown("<span class='step-badge'>PART [5.2] — LAKE VS. BARE SOIL AT FIELD CAPACITY</span>", unsafe_allow_html=True)
    st.subheader("Case 1 (Lake) vs. Case 2 (Bare Soil at $\\theta = \\theta_{fc}$, Same Roughness Height $h$)")
    if not is_unlocked("p5_s1"):
        st.info("🔒 Complete Part [5.1] first.")
    else:
        mc_gate(
            step_key="p5_s2",
            prompt="Which case has the larger instantaneous latent heat flux?",
            options=[
                "Case 1 (Lake) — open water always evaporates faster than soil.",
                "Case 2 (Bare Soil) — soil holds more heat than water.",
                "THE SAME — identical roughness h & wind V̄ give identical ra and LEp, and at field capacity (θ = θ_fc) the soil moisture factor β(θ_fc) = 1, so LE_soil = 1 · LEp = LE_lake.",
            ],
            correct_idx=2,
            explanation=(
                "Exam favorite! With equal roughness h and wind V̄, ra is identical. With equal meteorological/surface conditions, potential flux LEp is identical. "
                "Because bare soil at field capacity satisfies θ ≥ θ_fc, β(θ) = 1 (energy-limited, not water-limited), so actual evaporation equals potential evaporation: LE_soil = LE_lake."
            ),
        )

    st.divider()

    # [5.3] Bare Soil at Wilting Point vs Field Capacity
    st.markdown("<span class='step-badge'>PART [5.3] — BARE SOIL AT WILTING POINT VS. FIELD CAPACITY</span>", unsafe_allow_html=True)
    st.subheader("Case 1 (Bare Soil at $\\theta = \\theta_{wp}$) vs. Case 2 (Same Soil at $\\theta = \\theta_{fc}$)")
    if not is_unlocked("p5_s2"):
        st.info("🔒 Complete Part [5.2] first.")
    else:
        mc_gate(
            step_key="p5_s3",
            prompt="Which case has the larger instantaneous latent heat flux and why?",
            options=[
                "Case 2 (Field Capacity) — ra and LEp are identical, but β(θ_wp) = 0 (LE₁ = 0, completely water-limited) while β(θ_fc) = 1 (LE₂ = LEp > 0).",
                "Case 1 (Wilting Point) — drier soil heats up more, driving faster evaporation.",
                "THE SAME — because soil roughness and atmospheric VPD are identical.",
            ],
            correct_idx=0,
            explanation=(
                "Same soil & meteorology → identical ra and LEp. However, at the wilting point (θ = θ_wp), β = 0 → LE₁ = 0 (all water is tightly bound in soil pores). "
                "At field capacity (θ = θ_fc), β = 1 → LE₂ = LEp. Bonus SEB link (Study Tips): because LE₁ = 0 on the dry soil, more of Rn must go into sensible heat H and ground heat G, causing surface temperature T_surf to rise!"
            ),
        )

        # Interactive ET & SEB Simulator
        st.subheader("Interactive Visual: Wind, Roughness & Soil Moisture Control on LE")
        c1, c2 = st.columns([1, 2])
        with c1:
            V_vis = st.slider("Wind Speed V̄ at z = 10 m (m/s)", 0.5, 15.0, 4.0, 0.5)
            h_vis = st.slider("Surface Roughness / Wave Height h (m)", 0.01, 1.0, 0.10, 0.01)
            theta_wp_v, theta_fc_v = 0.12, 0.32
            theta_vis = st.slider("Soil Moisture θ (θ_wp=0.12, θ_fc=0.32)", 0.08, 0.42, 0.25, 0.01)
            dq = 0.006  # kg/kg (qs - qa)
            rho_air = 1.2

            z_ref = 10.0
            z0 = 0.1 * h_vis
            d = 0.7 * h_vis
            ra = (math.log((z_ref - d) / z0) ** 2) / (CONSTANTS["kappa"] ** 2 * V_vis)
            LE_lake = rho_air * CONSTANTS["L_v"] * dq / ra
            beta = 0.0 if theta_vis <= theta_wp_v else (1.0 if theta_vis >= theta_fc_v else (theta_vis - theta_wp_v) / (theta_fc_v - theta_wp_v))
            LE_soil = beta * LE_lake

            st.metric("Aerodynamic Resistance raN", f"{ra:.1f} s/m")
            st.metric("Soil Moisture Factor β(θ)", f"{beta:.2f}")
            st.metric("Lake LEp vs. Bare Soil LE", f"{LE_lake:.0f} vs. {LE_soil:.0f} W/m²")

        with c2:
            th_grid = np.linspace(0.05, 0.45, 120)
            beta_grid = np.clip((th_grid - theta_wp_v) / (theta_fc_v - theta_wp_v), 0.0, 1.0)
            le_grid = beta_grid * LE_lake

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=th_grid, y=le_grid, mode="lines", name="Bare Soil Actual LE(θ)", line=dict(color="#16a34a", width=3)))
            fig.add_hline(y=LE_lake, line_dash="dash", line_color="#0284c7", annotation_text=f"Open Water / Potential LEp = {LE_lake:.0f} W/m²")
            fig.add_vline(x=theta_wp_v, line_dash="dot", line_color="#ef4444", annotation_text="θ_wp")
            fig.add_vline(x=theta_fc_v, line_dash="dot", line_color="#2563eb", annotation_text="θ_fc")
            fig.add_trace(go.Scatter(x=[theta_vis], y=[LE_soil], mode="markers", marker=dict(size=12, color="#dc2626"), name="Selected Soil State"))
            fig.update_layout(height=360, xaxis_title="Volumetric Soil Moisture θ", yaxis_title="Latent Heat Flux LE (W/m²)",
                              title="Water-Limited (θ < θ_fc) vs. Energy-Limited (θ ≥ θ_fc) Regimes",
                              margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# ROUTER
# ==============================================================================
ROUTER = {
    "home": render_home,
    "topic0": render_topic0,
    "prob1": render_prob1,
    "prob2": render_prob2,
    "prob3": render_prob3,
    "prob4": render_prob4,
    "prob5": render_prob5,
}
ROUTER[st.session_state.active_page]()
