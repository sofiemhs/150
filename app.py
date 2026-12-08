import json
import math
import numpy as np
import plotly.graph_objects as go
from scipy.special import exp1
import streamlit as st

# ==============================================================================
# 1. PAGE CONFIG & CONSTANTS (Margulis, 2017a / CEE 150)
# ==============================================================================
st.set_page_config(
    page_title="CEE 150 Interactive Hydrology Tutor",
    page_icon="💧",
    layout="wide",
)

CONST = {
    "g": 9.81,          # m/s^2
    "rho_w": 1000.0,    # kg/m^3
    "L_v": 2.5e6,       # J/kg
    "L_f": 3.34e5,      # J/kg
    "R_d": 287.0,       # J/(kg K)
    "R_v": 461.0,       # J/(kg K)
    "eps": 0.622,       # Rd / Rv
    "e_s0": 611.0,      # Pa
    "T_0": 273.15,      # K
    "sigma": 5.67e-8,   # W/(m^2 K^4)
    "Omega": 7.292e-5,  # rad/s
}

CHAPTERS = [
    ("ch0", "🏠 Dashboard & Formula Sheet"),
    ("ch1", "Ch 1: Hydrologic Cycle"),
    ("ch2", "Ch 2: Atmospheric Thermodynamics"),
    ("ch3", "Ch 3: Radiation Processes"),
    ("ch4", "Ch 4: Atmospheric Circulation"),
    ("ch5", "Ch 5: Precipitation Processes"),
    ("ch6", "Ch 6: Snow Processes"),
    ("ch7", "Ch 7: Unsaturated Flow & Infiltration"),
    ("ch8", "Ch 8: Evaporation Processes"),
    ("ch9", "Ch 9: Groundwater Flow"),
    ("ch10", "Ch 10: Runoff & Streamflow"),
]

# ==============================================================================
# 2. STATE MANAGER & GRADING ENGINE
# ==============================================================================
def init_state():
    if "progress" not in st.session_state:
        st.session_state.progress = {
            f"ch{i}": {"gate1": False, "gate2": False, "attempts": 0}
            for i in range(1, 11)
        }
    if "unlock_all" not in st.session_state:
        st.session_state.unlock_all = False


def is_chapter_unlocked(ch_num: int) -> bool:
    if ch_num == 1 or st.session_state.unlock_all:
        return True
    return st.session_state.progress[f"ch{ch_num - 1}"]["gate2"]


def render_gate1_concept(ch_key: str, question: str, options: list, correct_idx: int, explanation: str):
    st.subheader("Stage 2: Concept & Unit Check (Gate 1)")
    prog = st.session_state.progress[ch_key]

    choice = st.radio(question, options, key=f"{ch_key}_g1_radio")
    if st.button("Check Concept", key=f"{ch_key}_g1_btn"):
        if options.index(choice) == correct_idx:
            prog["gate1"] = True
            st.success(f"Correct! {explanation}")
            st.rerun()
        else:
            st.error("Not quite—review the Stage 1 visual/briefing and try again.")

    if prog["gate1"]:
        st.success(f"✅ Gate 1 Passed: {explanation}")


def render_gate2_calc(
    ch_key: str,
    prompt_md: str,
    exact_val: float,
    unit: str,
    hints: list,
    traps: list = None,
    tol: float = 0.02,
):
    st.subheader("Stage 3: Exam-Style Calculation (Chapter Unlock Gate)")
    prog = st.session_state.progress[ch_key]

    if not prog["gate1"] and not st.session_state.unlock_all:
        st.info("🔒 Complete **Stage 2 (Gate 1)** above to unlock the exam calculation.")
        return

    st.markdown(prompt_md)
    user_val = st.number_input(
        f"Your answer ({unit}):",
        value=0.0,
        step=0.1,
        format="%.3f",
        key=f"{ch_key}_g2_input",
    )

    if st.button("Submit Calculation", key=f"{ch_key}_g2_btn"):
        rel_err = abs(user_val - exact_val) / max(abs(exact_val), 1e-9)
        if rel_err <= tol:
            prog["gate2"] = True
            st.balloons()
            st.success(f"✅ Correct! Exact value: **{exact_val:.2f} {unit}**. Next chapter unlocked!")
            st.rerun()
        else:
            prog["attempts"] += 1
            trap_hit = False
            if traps:
                for trap_val, trap_msg in traps:
                    if abs(user_val - trap_val) / max(abs(trap_val), 1e-9) <= 0.05:
                        st.warning(f"⚠️ **Unit/Formula Trap Detected:** {trap_msg}")
                        trap_hit = True
                        break
            if not trap_hit:
                st.error(f"Incorrect (Attempt {prog['attempts']}). Check your units and intermediate steps.")

    # 3-Tier Hint Escalation
    attempts = prog["attempts"]
    if attempts >= 1 and not prog["gate2"]:
        with st.expander("💡 Hint 1: Governing Equation & Units", expanded=(attempts == 1)):
            st.markdown(hints[0])
    if attempts >= 2 and not prog["gate2"]:
        with st.expander("💡 Hint 2: Intermediate Step", expanded=(attempts == 2)):
            st.markdown(hints[1])
    if attempts >= 3 and not prog["gate2"]:
        with st.expander("📘 Full Worked Solution", expanded=True):
            st.markdown(hints[2])

    if prog["gate2"]:
        st.success(f"✅ Chapter Complete! (Verified answer: {exact_val:.2f} {unit})")


# ==============================================================================
# 3. CHAPTER RENDERERS
# ==============================================================================
def render_dashboard():
    st.title("💧 CEE 150: Interactive Hydrology Final Exam Tutor")
    st.markdown(
        "Work through Chapters 1–10 sequentially. Each chapter pairs an interactive "
        "physics simulator with a **Concept Gate** and an **Exam-Style Calculation Gate** "
        "that unlocks the next chapter."
    )

    completed = sum(1 for i in range(1, 11) if st.session_state.progress[f"ch{i}"]["gate2"])
    st.progress(completed / 10, text=f"Course Mastery: {completed} / 10 Chapters Completed")

    st.subheader("Quick-Reference Constants (Margulis, 2017a)")
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        "- $g = 9.81\\text{ m/s}^2$\n"
        "- $\\rho_w = 1000\\text{ kg/m}^3$\n"
        "- $L_v = 2.5 \\times 10^6\\text{ J/kg}$\n"
        "- $L_f = 3.34 \\times 10^5\\text{ J/kg}$"
    )
    c2.markdown(
        "- $R_d = 287\\text{ J kg}^{-1}\\text{ K}^{-1}$\n"
        "- $R_v = 461\\text{ J kg}^{-1}\\text{ K}^{-1}$\n"
        "- $\\epsilon = R_d / R_v = 0.622$\n"
        "- $e_{s0} = 611\\text{ Pa}$ at $273.15\\text{ K}$"
    )
    c3.markdown(
        "- $\\sigma = 5.67 \\times 10^{-8}\\text{ W m}^{-2}\\text{ K}^{-4}$\n"
        "- $\\Omega = 7.292 \\times 10^{-5}\\text{ rad/s}$\n"
        "- $1\\text{ day} = 86{,}400\\text{ s}$\n"
        "- $1\\text{ km}^2 = 10^6\\text{ m}^2$"
    )


def render_ch1():
    st.title("Chapter 1: The Hydrologic Cycle")
    st.markdown(
        "**Core Question:** Where is water stored and how does it move?  \n"
        "For a watershed control volume, $\\frac{dS}{dt} = P - E - Q$, and average residence time is $\\tau = S / \\bar{O}$."
    )

    st.subheader("Stage 1: Interactive Watershed Control Volume")
    col1, col2 = st.columns([1, 2])
    with col1:
        P = st.slider("Precipitation P (mm/yr)", 100, 2000, 900, key="c1_p")
        E = st.slider("Evapotranspiration E (mm/yr)", 100, 1500, 500, key="c1_e")
        Q = st.slider("Runoff Q (mm/yr)", 50, 1500, 350, key="c1_q")
        S = st.slider("Basin Storage S (mm)", 100, 3000, 1000, key="c1_s")
        dS = P - E - Q
        tau = S / max(E + Q, 1)
        st.metric("Storage Change (dS/dt)", f"{dS:+.0f} mm/yr")
        st.metric("Mean Residence Time (τ)", f"{tau:.2f} yr")
    with col2:
        fig = go.Figure(
            go.Bar(
                x=["P (In)", "E (Out)", "Q (Out)", "dS/dt (Net)"],
                y=[P, -E, -Q, dS],
                marker_color=["#2E86AB", "#F18F01", "#C73E1D", "#3B1F2B"],
            )
        )
        fig.update_layout(title="Annual Watershed Mass Balance (mm/yr)", height=340)
        st.plotly_chart(fig, use_container_width=True)

    render_gate1_concept(
        "ch1",
        "Which flux cancels out and does NOT appear in a whole-watershed control volume mass balance?",
        [
            "Precipitation falling on the watershed",
            "Infiltration moving from the surface into the vadose zone",
            "Streamflow exiting the basin outlet",
            "Evapotranspiration leaving the canopy",
        ],
        1,
        "Internal transfers inside the control volume cancel out; only boundary-crossing fluxes enter dS/dt = P - E - Q.",
    )

    q_depth = (0.65 / 50e6) * 86400 * 365 * 1000
    ans = 900.0 - q_depth
    render_gate2_calc(
        "ch1",
        "A watershed has area $A = 50\\text{ km}^2$, mean annual precipitation $P = 900\\text{ mm/yr}$, "
        "and steady-state ($dS/dt = 0$) mean outlet discharge $Q = 0.65\\text{ m}^3/\\text{s}$. "
        "Compute the annual evapotranspiration $E$ in **mm/yr** (use $365\\text{ days/yr}$).",
        ans,
        "mm/yr",
        hints=[
            "Convert volumetric discharge to depth: $Q_{\\text{depth}} = (Q / A) \\times 86{,}400 \\times 365 \\times 1000$. Then $E = P - Q_{\\text{depth}}$.",
            "$Q_{\\text{depth}} = (0.65 / 50\\times 10^6) \\times 3.1536\\times 10^7 \\times 1000 = 409.97\\text{ mm/yr}$.",
            "$E = 900 - 409.97 = 490.03\\text{ mm/yr}$.",
        ],
        traps=[(q_depth, "That is the runoff depth Q_depth—remember to subtract it from P = 900 mm/yr!")],
    )


def render_ch2():
    st.title("Chapter 2: Atmospheric Thermodynamics")
    st.markdown(
        "**Core Question:** How much water vapor can air hold?  \n"
        "Clausius-Clapeyron: $e_s(T) = e_{s0}\\exp\\left[\\frac{L_v}{R_v}\\left(\\frac{1}{T_0} - \\frac{1}{T}\\right)\\right]$ and $e \\approx \\frac{q\\,p}{\\epsilon}$."
    )

    st.subheader("Stage 1: Clausius-Clapeyron Explorer")
    col1, col2 = st.columns([1, 2])
    with col1:
        T_c = st.slider("Air Temperature T (°C)", -10.0, 40.0, 20.0, key="c2_t")
        e_act = st.slider("Actual Vapor Pressure e (Pa)", 100.0, 4000.0, 1200.0, key="c2_e")
        T_k = T_c + 273.15
        es = CONST["e_s0"] * np.exp((CONST["L_v"] / CONST["R_v"]) * (1 / CONST["T_0"] - 1 / T_k))
        rh = min(100.0 * e_act / es, 100.0)
        vpd = max(es - e_act, 0.0)
        Td_k = 1.0 / (1.0 / CONST["T_0"] - (CONST["R_v"] / CONST["L_v"]) * np.log(e_act / CONST["e_s0"]))
        st.metric("e_s(T)", f"{es:.0f} Pa")
        st.metric("RH / VPD", f"{rh:.1f}%  |  {vpd:.0f} Pa")
        st.metric("Dewpoint T_d", f"{Td_k - 273.15:.1f} °C")
    with col2:
        t_grid = np.linspace(-10, 40, 200)
        es_grid = CONST["e_s0"] * np.exp((CONST["L_v"] / CONST["R_v"]) * (1 / CONST["T_0"] - 1 / (t_grid + 273.15)))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t_grid, y=es_grid, name="Saturation Curve e_s(T)"))
        fig.add_trace(go.Scatter(x=[T_c], y=[e_act], mode="markers", marker=dict(size=12, color="red"), name="Air Parcel (T, e)"))
        fig.update_layout(xaxis_title="Temperature (°C)", yaxis_title="Vapor Pressure (Pa)", height=340)
        st.plotly_chart(fig, use_container_width=True)

    render_gate1_concept(
        "ch2",
        "If an unsaturated air parcel cools at constant pressure and constant specific humidity (q), which variables stay CONSTANT?",
        [
            "e_s and RH",
            "Actual vapor pressure (e) and dewpoint (T_d)",
            "VPD and moist-air density (ρ)",
            "All humidity variables change",
        ],
        1,
        "Since e ≈ qp/ε, constant p and q keep e and T_d fixed until cooling reaches T_d (saturation).",
    )

    e_val = (0.008 * 95000.0) / CONST["eps"]
    es_val = CONST["e_s0"] * math.exp((CONST["L_v"] / CONST["R_v"]) * (1 / CONST["T_0"] - 1 / 293.15))
    ans = 100.0 * e_val / es_val
    render_gate2_calc(
        "ch2",
        "An air parcel has $T = 20^\\circ\\text{C}$, $p = 95{,}000\\text{ Pa}$, and specific humidity $q = 8.0\\text{ g/kg}$. "
        "Compute the **Relative Humidity (RH)** in **%**.",
        ans,
        "%",
        hints=[
            "Convert $q$ to kg/kg ($0.008$) and $T$ to Kelvin ($293.15\\text{ K}$). Compute $e = qp/0.622$ and $e_s(T)$ via Clausius-Clapeyron.",
            "$e = 1221.9\\text{ Pa}$ and $e_s(293.15\\text{ K}) = 2367.5\\text{ Pa}$.",
            "$RH = 100 \\times (1221.9 / 2367.5) = 51.61\\%$.",
        ],
        traps=[
            (ans / 100.0, "You gave RH as a decimal—multiply by 100 to express in %."),
            (ans * 1000.0, "You forgot to convert q from g/kg to kg/kg (divide by 1000)."),
        ],
    )


def render_ch3():
    st.title("Chapter 3: Radiation Processes")
    st.markdown(
        "**Core Question:** How does radiative energy reach and leave the surface?  \n"
        "Net radiation: $R_n = (1 - \\alpha)R_s^\\downarrow + R_l^\\downarrow - \\epsilon_s \\sigma T_s^4$."
    )

    st.subheader("Stage 1: Diurnal Solar Radiation Simulator")
    col1, col2 = st.columns([1, 2])
    with col1:
        lat = st.slider("Latitude (°N)", 0, 65, 34, key="c3_lat")
        doy = st.slider("Day of Year (DOY)", 1, 365, 172, key="c3_doy")
        tau_atm = st.slider("Atmospheric Transmissivity", 0.3, 0.9, 0.75, key="c3_tau")
        decl = 23.45 * np.sin(np.radians(360 * (284 + doy) / 365))
        st.metric("Solar Declination δ", f"{decl:.1f}°")
    with col2:
        hrs = np.linspace(0, 24, 200)
        ha = np.radians(15 * (hrs - 12))
        cos_z = np.sin(np.radians(lat)) * np.sin(np.radians(decl)) + np.cos(np.radians(lat)) * np.cos(np.radians(decl)) * np.cos(ha)
        cos_z = np.maximum(cos_z, 0)
        rs0 = 1367 * cos_z
        rs_surf = rs0 * tau_atm
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hrs, y=rs0, name="TOA R_s0 (W/m²)"))
        fig.add_trace(go.Scatter(x=hrs, y=rs_surf, name="Surface R_s↓ (W/m²)", fill="tozeroy"))
        fig.update_layout(xaxis_title="Local Solar Time (hr)", yaxis_title="Shortwave Flux (W/m²)", height=340)
        st.plotly_chart(fig, use_container_width=True)

    render_gate1_concept(
        "ch3",
        "If surface albedo α rises from 0.20 (soil) to 0.80 (fresh snow) under identical incoming radiation, net absorbed shortwave radiation:",
        [
            "Increases by 4×",
            "Drops by 75%",
            "Stays the same",
            "Drops by 20%",
        ],
        1,
        "Absorbed shortwave is (1 - α)R_s↓. Going from 0.80 to 0.20 reduces absorbed shortwave by 75%.",
    )

    rl_up = 0.97 * CONST["sigma"] * (298.15 ** 4)
    ans = (1 - 0.25) * 600.0 + 320.0 - rl_up
    render_gate2_calc(
        "ch3",
        "Given $R_s^\\downarrow = 600\\text{ W/m}^2$, albedo $\\alpha = 0.25$, $R_l^\\downarrow = 320\\text{ W/m}^2$, "
        "surface emissivity $\\epsilon_s = 0.97$, and surface temperature $T_s = 25^\\circ\\text{C}$, compute **Net Radiation $R_n$** in **W/m²**.",
        ans,
        "W/m²",
        hints=[
            "Use $R_n = (1-\\alpha)R_s^\\downarrow + R_l^\\downarrow - \\epsilon_s \\sigma T_s^4$ with $T_s$ in Kelvin.",
            "$R_{s,\\text{net}} = 450\\text{ W/m}^2$ and $R_l^\\uparrow = 0.97(5.67\\times 10^{-8})(298.15^4) = 434.23\\text{ W/m}^2$.",
            "$R_n = 450 + 320 - 434.23 = 335.77\\text{ W/m}^2$.",
        ],
        traps=[(450.0 + 320.0, "You likely plugged T_s = 25 °C instead of 298.15 K into Stefan-Boltzmann!")],
    )


def render_ch4():
    st.title("Chapter 4: Atmospheric Circulation")
    st.markdown(
        "**Core Question:** How does the atmosphere redistribute energy?  \n"
        "Above the friction layer, Pressure Gradient Force balances Coriolis Force: $V_g = \\frac{1}{\\rho f}\\left|\\frac{\\partial p}{\\partial n}\\right|$ where $f = 2\\Omega\\sin\\phi$."
    )

    st.subheader("Stage 1: Geostrophic Wind Explorer")
    col1, col2 = st.columns([1, 2])
    with col1:
        dp_dn_hpa = st.slider("Pressure Gradient (hPa / 100 km)", 0.5, 4.0, 1.5, key="c4_dp")
        rho = st.slider("Air Density ρ (kg/m³)", 0.8, 1.3, 1.1, key="c4_rho")
        lat_sel = st.slider("Selected Latitude (°N)", 10, 75, 34, key="c4_lat")
        f_sel = 2 * CONST["Omega"] * np.sin(np.radians(lat_sel))
        vg_sel = (dp_dn_hpa * 100 / 1e5) / (rho * f_sel)
        st.metric("Coriolis Parameter f", f"{f_sel:.2e} s⁻¹")
        st.metric("Geostrophic Wind V_g", f"{vg_sel:.1f} m/s")
    with col2:
        lats = np.linspace(10, 80, 100)
        vg_curve = (dp_dn_hpa * 100 / 1e5) / (rho * 2 * CONST["Omega"] * np.sin(np.radians(lats)))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=lats, y=vg_curve, name="V_g(φ)"))
        fig.add_trace(go.Scatter(x=[lat_sel], y=[vg_sel], mode="markers", marker=dict(size=12, color="red"), name="Selected"))
        fig.update_layout(xaxis_title="Latitude (°N)", yaxis_title="Geostrophic Wind Speed (m/s)", height=340)
        st.plotly_chart(fig, use_container_width=True)

    render_gate1_concept(
        "ch4",
        "In the Northern Hemisphere (frictionless flow), the geostrophic wind blows:",
        [
            "Directly from high to low pressure",
            "90° to the right of the PGF (parallel to isobars, low pressure on the left)",
            "90° to the left of the PGF",
            "Directly opposite to the PGF",
        ],
        1,
        "Coriolis deflects moving air to the right in the Northern Hemisphere until it balances the PGF.",
    )

    f_34 = 2 * CONST["Omega"] * math.sin(math.radians(34.0))
    ans = 0.0015 / (1.1 * f_34)
    render_gate2_calc(
        "ch4",
        "At latitude $\\phi = 34^\\circ\\text{ N}$ (Los Angeles), air density is $\\rho = 1.1\\text{ kg/m}^3$ "
        "and the horizontal pressure gradient is $1.5\\text{ hPa}$ per $100\\text{ km}$. "
        "Compute the **geostrophic wind speed $V_g$** in **m/s**.",
        ans,
        "m/s",
        hints=[
            "Convert pressure gradient to Pa/m: $1.5\\text{ hPa}/100\\text{ km} = 150\\text{ Pa} / 10^5\\text{ m} = 0.0015\\text{ Pa/m}$.",
            "$f = 2(7.292\\times 10^{-5})\\sin(34^\\circ) = 8.155\\times 10^{-5}\\text{ s}^{-1}$.",
            "$V_g = 0.0015 / (1.1 \\times 8.155\\times 10^{-5}) = 16.72\\text{ m/s}$.",
        ],
        traps=[(ans / 100.0, "Check your hPa to Pa conversion (1 hPa = 100 Pa).")],
    )


def render_ch5():
    st.title("Chapter 5: Precipitation Processes")
    st.markdown(
        "**Core Question:** How does air cool to form clouds and rain/snow?  \n"
        "Lifted air cools at $\\Gamma_d \\approx 9.8^\\circ\\text{C/km}$ until the LCL, then at $\\Gamma_m \\approx 6.0^\\circ\\text{C/km}$. "
        "Basin Mean Areal Precipitation (MAP) weights gages by Thiessen polygon area."
    )

    st.subheader("Stage 1: Orographic Lifting & LCL Tracker")
    col1, col2 = st.columns([1, 2])
    with col1:
        t0 = st.slider("Surface Temp T₀ (°C)", 5.0, 35.0, 22.0, key="c5_t0")
        td0 = st.slider("Surface Dewpoint Td₀ (°C)", -5.0, float(t0), 12.0, key="c5_td0")
        z_lcl = 0.125 * (t0 - td0)  # km
        st.metric("Estimated LCL Elevation", f"{z_lcl:.2f} km ({z_lcl*1000:.0f} m)")
    with col2:
        z = np.linspace(0, 4.0, 200)
        t_parcel = np.where(z <= z_lcl, t0 - 9.8 * z, (t0 - 9.8 * z_lcl) - 6.0 * (z - z_lcl))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t_parcel, y=z, name="Parcel T(z)"))
        fig.add_hline(y=z_lcl, line_dash="dash", annotation_text=f"LCL = {z_lcl:.2f} km")
        fig.update_layout(xaxis_title="Temperature (°C)", yaxis_title="Elevation (km)", height=340)
        st.plotly_chart(fig, use_container_width=True)

    render_gate1_concept(
        "ch5",
        "Why is the moist adiabatic lapse rate (Γ_m) smaller than the dry adiabatic lapse rate (Γ_d)?",
        [
            "Moist air is denser than dry air",
            "Condensation releases latent heat, partially offsetting expansion cooling",
            "Solar radiation heats the cloud top",
            "Friction slows the rising parcel",
        ],
        1,
        "Latent heat release (L_v) warms the saturated parcel as water vapor condenses, reducing the net cooling rate.",
    )

    ans = (12 * 45 + 28 * 30 + 10 * 60) / 50.0
    render_gate2_calc(
        "ch5",
        "Compute the **Thiessen Polygon Mean Areal Precipitation (MAP)** in **mm** for a $50\\text{ km}^2$ basin with 3 gages:\n"
        "- Gage A: $A_1 = 12\\text{ km}^2$, $P_1 = 45\\text{ mm}$\n"
        "- Gage B: $A_2 = 28\\text{ km}^2$, $P_2 = 30\\text{ mm}$\n"
        "- Gage C: $A_3 = 10\\text{ km}^2$, $P_3 = 60\\text{ mm}$",
        ans,
        "mm",
        hints=[
            "Use $\\text{MAP} = \\sum (A_i / A_{\\text{total}}) P_i$.",
            "Numerator $= 12(45) + 28(30) + 10(60) = 540 + 840 + 600 = 1980$.",
            "$\\text{MAP} = 1980 / 50 = 39.60\\text{ mm}$.",
        ],
        traps=[(45.0, "You took the unweighted arithmetic average (45 mm). Weight each gage by its Thiessen area fraction!")],
    )


def render_ch6():
    st.title("Chapter 6: Snow Processes")
    st.markdown(
        "**Core Question:** How is snowpack stored, warmed, and melted?  \n"
        "Surface Energy Balance: $G = R_n - LE - H$. For an isothermal ($0^\\circ\\text{C}$) snowpack, melt rate $M = \\frac{G}{\\rho_w L_f}$ and $\\text{SWE} = d_s \\frac{\\rho_s}{\\rho_w}$."
    )

    st.subheader("Stage 1: Snowpack Energy & Melt Simulator")
    col1, col2 = st.columns([1, 2])
    with col1:
        rn = st.slider("Net Radiation R_n (W/m²)", -50, 400, 180, key="c6_rn")
        h_flux = st.slider("Sensible Heat H (W/m²)", -100, 150, 25, key="c6_h")
        le_flux = st.slider("Latent Heat LE (W/m²)", -50, 150, 15, key="c6_le")
        G = rn - h_flux - le_flux
        melt_mm_day = max(G, 0) / (CONST["rho_w"] * CONST["L_f"]) * 86400 * 1000
        st.metric("Net Snowpack Flux G", f"{G} W/m²")
        st.metric("Isothermal Melt Rate M", f"{melt_mm_day:.1f} mm/day")
    with col2:
        fig = go.Figure(
            go.Bar(
                x=["R_n", "-H", "-LE", "G (Net)"],
                y=[rn, -h_flux, -le_flux, G],
                marker_color=["#E9C46A", "#F4A261", "#2A9D8F", "#264653"],
            )
        )
        fig.update_layout(title="Snowpack Surface Energy Balance (W/m²)", height=340)
        st.plotly_chart(fig, use_container_width=True)

    render_gate1_concept(
        "ch6",
        "Before a sub-freezing snowpack (e.g., −6 °C) can release meltwater, positive energy input G must first:",
        [
            "Sublimate the top 10 cm of snow",
            "Satisfy the snowpack cold content to warm it to 0 °C (isothermal)",
            "Increase snow density to 917 kg/m³",
            "Reduce albedo to 0.20",
        ],
        1,
        "A sub-freezing pack must first absorb enough energy (its cold content) to reach 0 °C before phase-change melting begins.",
    )

    ans = (140.0 / (CONST["rho_w"] * CONST["L_f"])) * 86400 * 1000
    render_gate2_calc(
        "ch6",
        "An isothermal ($0^\\circ\\text{C}$) snowpack receives $R_n = 180\\text{ W/m}^2$ with turbulent fluxes "
        "$H = 25\\text{ W/m}^2$ and $LE = 15\\text{ W/m}^2$ (following $G = R_n - LE - H$). "
        "Compute the **snowmelt rate $M$** in **mm/day**.",
        ans,
        "mm/day",
        hints=[
            "First find $G = R_n - LE - H$, then $M = G / (\\rho_w L_f)$ in m/s, and convert to mm/day ($\\times 86{,}400 \\times 1000$).",
            "$G = 140\\text{ W/m}^2 \\Rightarrow M = 140 / (1000 \\times 3.34\\times 10^5) = 4.192\\times 10^{-7}\\text{ m/s}$.",
            "$M = 4.192\\times 10^{-7} \\times 8.64\\times 10^7 = 36.22\\text{ mm/day}$.",
        ],
        traps=[(220.0 / (CONST["rho_w"] * CONST["L_f"]) * 86400 * 1000, "Sign convention error: G = R_n - H - LE (subtract H and LE, don't add).")],
    )


def render_ch7():
    st.title("Chapter 7: Unsaturated Flow & Infiltration")
    st.markdown(
        "**Core Question:** How does water move into and through the vadose zone?  \n"
        "Philip's infiltration capacity equation: $f(t) = \\frac{1}{2} S t^{-1/2} + K_s$."
    )

    st.subheader("Stage 1: Philip Infiltration Capacity Curve")
    col1, col2 = st.columns([1, 2])
    with col1:
        S_sorp = st.slider("Sorptivity S (mm/hr^0.5)", 5.0, 50.0, 24.0, key="c7_s")
        Ks = st.slider("Saturated Conductivity K_s (mm/hr)", 1.0, 30.0, 6.0, key="c7_ks")
        P_rate = st.slider("Rainfall Intensity P (mm/hr)", 2.0, 40.0, 15.0, key="c7_p")
    with col2:
        t = np.linspace(0.1, 6.0, 200)
        f_t = 0.5 * S_sorp * (t ** -0.5) + Ks
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=f_t, name="Infiltration Capacity f(t)"))
        fig.add_hline(y=P_rate, line_dash="dash", line_color="red", annotation_text=f"Rainfall P = {P_rate} mm/hr")
        fig.add_hline(y=Ks, line_dash="dot", annotation_text=f"K_s = {Ks} mm/hr")
        fig.update_layout(xaxis_title="Time t (hr)", yaxis_title="Rate (mm/hr)", yaxis_range=[0, 50], height=340)
        st.plotly_chart(fig, use_container_width=True)

    render_gate1_concept(
        "ch7",
        "In Philip's equation f(t) = (1/2) S t^(-1/2) + K_s, what does infiltration capacity approach as t → ∞?",
        [
            "Zero",
            "Saturated hydraulic conductivity K_s",
            "Sorptivity S",
            "Rainfall intensity P",
        ],
        1,
        "As the soil wets, capillary suction gradients vanish and infiltration approaches gravity-driven K_s.",
    )

    ans = 0.5 * 24.0 * (4.0 ** -0.5) + 6.0
    render_gate2_calc(
        "ch7",
        "A soil has sorptivity $S = 24\\text{ mm/hr}^{1/2}$ and saturated hydraulic conductivity $K_s = 6\\text{ mm/hr}$. "
        "Compute the **infiltration capacity $f(t)$** in **mm/hr** at $t = 4\\text{ hr}$.",
        ans,
        "mm/hr",
        hints=[
            "Plug directly into Philip's equation: $f(t) = \\frac{1}{2} S t^{-1/2} + K_s$.",
            "At $t = 4$, $t^{-1/2} = 0.5$, so the capillary term is $0.5 \\times 24 \\times 0.5 = 6\\text{ mm/hr}$.",
            "$f(4) = 6 + 6 = 12.00\\text{ mm/hr}$.",
        ],
        traps=[(18.0, "Don't forget the 1/2 factor in front of S (derivative of S t^1/2)! ")],
    )


def render_ch8():
    st.title("Chapter 8: Evaporation Processes")
    st.markdown(
        "**Core Question:** How does water return to the atmosphere?  \n"
        "Using the Bowen ratio $B = H / LE$, surface energy partitions as $LE = \\frac{R_n - G}{1 + B}$ and $E = \\frac{LE}{\\rho_w L_v}$."
    )

    st.subheader("Stage 1: Bowen Ratio Surface Energy Partitioner")
    col1, col2 = st.columns([1, 2])
    with col1:
        avail = st.slider("Available Energy (R_n - G) (W/m²)", 50, 600, 360, key="c8_av")
        B = st.slider("Bowen Ratio B = H / LE", 0.1, 4.0, 0.5, key="c8_b")
        LE = avail / (1 + B)
        H = avail - LE
        E_mm = LE / (CONST["rho_w"] * CONST["L_v"]) * 86400 * 1000
        st.metric("Latent Heat Flux LE", f"{LE:.1f} W/m²")
        st.metric("Evaporation Rate E", f"{E_mm:.2f} mm/day")
    with col2:
        fig = go.Figure(
            go.Pie(labels=["Latent Heat (LE)", "Sensible Heat (H)"], values=[LE, H], hole=0.4)
        )
        fig.update_layout(title="Partitioning of Available Energy (R_n - G)", height=340)
        st.plotly_chart(fig, use_container_width=True)

    render_gate1_concept(
        "ch8",
        "Compared to a dry desert surface receiving the same (R_n - G), a well-watered irrigated crop has:",
        [
            "A much higher Bowen ratio B",
            "A much lower Bowen ratio B (more energy goes to LE)",
            "Zero latent heat flux",
            "The exact same Bowen ratio",
        ],
        1,
        "Ample water availability drives high evapotranspiration (large LE), keeping B = H/LE small.",
    )

    le_val = 360.0 / 1.5
    ans = le_val / (CONST["rho_w"] * CONST["L_v"]) * 86400 * 1000
    render_gate2_calc(
        "ch8",
        "Available surface energy is $R_n - G = 360\\text{ W/m}^2$ and the Bowen ratio is $B = 0.50$. "
        "Compute the **evaporation rate $E$** in **mm/day**.",
        ans,
        "mm/day",
        hints=[
            "Solve $LE = (R_n - G) / (1 + B)$, then $E = LE / (\\rho_w L_v) \\times 86{,}400 \\times 1000$.",
            "$LE = 360 / 1.5 = 240\\text{ W/m}^2$.",
            "$E = (240 / 2.5\\times 10^9) \\times 8.64\\times 10^7 = 8.29\\text{ mm/day}$.",
        ],
        traps=[(240.0, "240 is LE in W/m²—divide by (ρ_w * L_v) and convert to mm/day!")],
    )


def render_ch9():
    st.title("Chapter 9: Groundwater Flow")
    st.markdown(
        "**Core Question:** How does saturated water move and respond to pumping?  \n"
        "Theis transient drawdown in a confined aquifer: $s(r,t) = \\frac{Q}{4\\pi T} W(u)$ with $u = \\frac{r^2 S}{4 T t}$."
    )

    st.subheader("Stage 1: Theis Cone of Depression Simulator")
    col1, col2 = st.columns([1, 2])
    with col1:
        Q_p = st.slider("Pumping Rate Q (m³/day)", 200, 3000, 1200, key="c9_q")
        T_aq = st.slider("Transmissivity T (m²/day)", 50, 600, 250, key="c9_t")
        S_aq = st.select_slider("Storativity S", options=[1e-5, 1e-4, 2e-4, 5e-4, 1e-3], value=2e-4, key="c9_s")
        t_days = st.slider("Pumping Time t (days)", 0.5, 30.0, 2.0, key="c9_time")
    with col2:
        r = np.linspace(5, 500, 200)
        u = (r ** 2 * S_aq) / (4 * T_aq * t_days)
        s = (Q_p / (4 * np.pi * T_aq)) * exp1(u)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r, y=-s, fill="tozeroy", name="Hydraulic Head Drop (-s)"))
        fig.update_layout(xaxis_title="Radial Distance r (m)", yaxis_title="Drawdown -s (m)", height=340)
        st.plotly_chart(fig, use_container_width=True)

    render_gate1_concept(
        "ch9",
        "Why is the actual seepage velocity v_s = q / n_e always greater than the Darcy flux q?",
        [
            "Gravity accelerates groundwater downward",
            "Flow only moves through the interconnected pore fraction (n_e < 1)",
            "Darcy's law ignores hydraulic gradient",
            "Aquifers are always pressurized",
        ],
        1,
        "Dividing bulk flux q by effective porosity n_e (< 1) gives the true velocity through open pores.",
    )

    u_val = (100.0 ** 2 * 2e-4) / (4 * 250.0 * 2.0)
    ans = (1200.0 / (4 * math.pi * 250.0)) * float(exp1(u_val))
    render_gate2_calc(
        "ch9",
        "A confined aquifer ($T = 250\\text{ m}^2/\\text{day}$, $S = 2\\times 10^{-4}$) is pumped at $Q = 1200\\text{ m}^3/\\text{day}$. "
        "Compute the **Theis drawdown $s$** in **m** at $r = 100\\text{ m}$ after $t = 2\\text{ days}$ "
        "(note: $W(0.001) \\approx 6.3315$).",
        ans,
        "m",
        hints=[
            "Compute $u = r^2 S / (4 T t)$, look up $W(u)$, and evaluate $s = \\frac{Q}{4\\pi T} W(u)$.",
            "$u = (100^2 \\times 2\\times 10^{-4}) / (4 \\times 250 \\times 2) = 0.001$, so $W(u) = 6.3315$.",
            "$s = [1200 / (4\\pi \\times 250)] \\times 6.3315 = 2.42\\text{ m}$.",
        ],
        traps=[(ans * 2.0, "Check the denominator: Theis uses 4πT, not 2πT!")],
    )


def render_ch10():
    st.title("Chapter 10: Runoff & Streamflow")
    st.markdown(
        "**Core Question:** How does excess rainfall become streamflow?  \n"
        "Discrete Unit Hydrograph convolution: $Q_n = \\sum_{m=1}^{n} P_m U_{n-m+1} + Q_{\\text{baseflow}}$."
    )

    st.subheader("Stage 1: Interactive Unit Hydrograph Convolver")
    col1, col2 = st.columns([1, 2])
    U = np.array([0, 10, 25, 15, 5, 0], dtype=float)
    with col1:
        p1 = st.slider("Hour 1 Excess Rain P₁ (cm)", 0.0, 5.0, 2.0, key="c10_p1")
        p2 = st.slider("Hour 2 Excess Rain P₂ (cm)", 0.0, 5.0, 3.0, key="c10_p2")
        p3 = st.slider("Hour 3 Excess Rain P₃ (cm)", 0.0, 5.0, 0.0, key="c10_p3")
        qb = st.slider("Constant Baseflow Q_b (m³/s)", 0.0, 40.0, 15.0, key="c10_qb")
    with col2:
        P_vec = np.array([p1, p2, p3])
        Q_direct = np.convolve(P_vec, U)
        Q_total = Q_direct + qb
        t_hrs = np.arange(len(Q_total))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t_hrs, y=Q_total, mode="lines+markers", name="Total Streamflow Q(t)"))
        fig.add_trace(go.Scatter(x=t_hrs, y=Q_direct, mode="lines+markers", line=dict(dash="dash"), name="Direct Runoff"))
        fig.update_layout(xaxis_title="Time (hr)", yaxis_title="Discharge (m³/s)", height=340)
        st.plotly_chart(fig, use_container_width=True)

    render_gate1_concept(
        "ch10",
        "Which runoff mechanism occurs when rainfall intensity exceeds soil infiltration capacity (P > f) even when the water table is deep?",
        [
            "Saturation-excess (Dunne) overland flow",
            "Infiltration-excess (Hortonian) overland flow",
            "Subsurface stormflow",
            "Groundwater baseflow",
        ],
        1,
        "Hortonian (infiltration-excess) overland flow occurs whenever P > f regardless of water table depth.",
    )

    ans = 120.0
    render_gate2_calc(
        "ch10",
        "A 1-hr Unit Hydrograph has ordinates $U = [0, 10, 25, 15, 5, 0]\\text{ m}^3/\\text{s per cm}$ at $t = 0\\text{–}5\\text{ hr}$. "
        "A storm produces excess rainfall $P_1 = 2.0\\text{ cm}$ (Hour 1) and $P_2 = 3.0\\text{ cm}$ (Hour 2) over a constant baseflow $Q_b = 15\\text{ m}^3/\\text{s}$. "
        "Compute the **peak total streamflow $Q_{\\text{peak}}$** in **m³/s**.",
        ans,
        "m³/s",
        hints=[
            "Convolve $P = [2, 3]$ with $U = [0, 10, 25, 15, 5, 0]$, find the maximum direct runoff, and add $Q_b = 15$.",
            "At $t=2\\text{ hr}$: $2(25)+3(10)=80$. At $t=3\\text{ hr}$: $2(15)+3(25)=105\\text{ m}^3/\\text{s}$ (peak direct runoff).",
            "$Q_{\\text{peak}} = 105 + 15 = 120.0\\text{ m}^3/\\text{s}$.",
        ],
        traps=[(105.0, "105 m³/s is peak direct runoff—don't forget to add the 15 m³/s baseflow!")],
    )


# ==============================================================================
# 4. MAIN NAVIGATION & SIDEBAR
# ==============================================================================
init_state()

with st.sidebar:
    st.header("📚 CEE 150 Chapters")
    nav_labels = []
    for key, label in CHAPTERS:
        if key == "ch0":
            nav_labels.append(label)
        else:
            num = int(key.replace("ch", ""))
            if st.session_state.progress[key]["gate2"]:
                nav_labels.append(f"✅ {label}")
            elif is_chapter_unlocked(num):
                nav_labels.append(f"🔓 {label}")
            else:
                nav_labels.append(f"🔒 {label}")

    selected_idx = st.radio("Navigate:", range(len(CHAPTERS)), format_func=lambda i: nav_labels[i])
    selected_key = CHAPTERS[selected_idx][0]

    st.divider()
    with st.expander("⚙️ Save / Load & Exam Mode"):
        st.session_state.unlock_all = st.checkbox("Unlock All Chapters (Cram Mode)", value=st.session_state.unlock_all)
        st.download_button(
            "Download Progress (.json)",
            data=json.dumps(st.session_state.progress),
            file_name="cee150_progress.json",
            mime="application/json",
        )
        uploaded = st.file_uploader("Upload Progress (.json)", type="json")
        if uploaded is not None:
            st.session_state.progress = json.load(uploaded)
            st.success("Progress restored!")

# Route to selected page
RENDERERS = {
    "ch0": render_dashboard,
    "ch1": render_ch1,
    "ch2": render_ch2,
    "ch3": render_ch3,
    "ch4": render_ch4,
    "ch5": render_ch5,
    "ch6": render_ch6,
    "ch7": render_ch7,
    "ch8": render_ch8,
    "ch9": render_ch9,
    "ch10": render_ch10,
}

if selected_key == "ch0":
    render_dashboard()
else:
    ch_num = int(selected_key.replace("ch", ""))
    if is_chapter_unlocked(ch_num):
        RENDERERS[selected_key]()
    else:
        st.warning(f"🔒 **Chapter {ch_num} is locked.**")
        st.markdown(
            f"Complete the **Stage 3 Exam Calculation** in **Chapter {ch_num - 1}** to unlock this chapter, "
            "or enable **Unlock All Chapters (Cram Mode)** in the sidebar."
        )
