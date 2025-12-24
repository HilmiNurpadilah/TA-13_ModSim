import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# -----------------------------
# Page Config (UX first)
# -----------------------------
st.set_page_config(
    page_title="Predator–Prey Simulation",
    page_icon="🦊",
    layout="centered"
)

# -----------------------------
# Header
# -----------------------------
st.title("🦊🐇 Predator–Prey Simulation")
st.subheader("Model Lotka–Volterra: Snowshoe Hare & Canadian Lynx")

st.markdown(
    """
    Aplikasi ini menampilkan hasil simulasi dinamika populasi **predator–prey**
    menggunakan **model Lotka–Volterra**, serta perbandingannya dengan data historis.
    """
)

st.divider()

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("Leigh1968_harelynx.csv")
    return data

data = load_data()

hare = data['hare'] / 1000
lynx = data['lynx'] / 1000

# -----------------------------
# Model Lotka–Volterra
# -----------------------------
def lotka_volterra(t, z, alpha, beta, delta, gamma):
    x, y = z
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]

# -----------------------------
# Parameter Final (HASIL TUNING)
# -----------------------------
alpha = 0.5
beta  = 0.7
delta = 0.3
gamma = 0.8

initial_state = [hare.iloc[0], lynx.iloc[0]]
t_data = np.arange(len(hare))

# -----------------------------
# Simulasi
# -----------------------------
sol = solve_ivp(
    lotka_volterra,
    (t_data[0], t_data[-1]),
    initial_state,
    args=(alpha, beta, delta, gamma),
    t_eval=t_data
)

x_sim = sol.y[0]
y_sim = sol.y[1]

# -----------------------------
# Sidebar (Info)
# -----------------------------
with st.sidebar:
    st.header("📌 Model Info")
    st.markdown(
        f"""
        **Model:** Lotka–Volterra  
        **α (Hare Growth):** {alpha}  
        **β (Predation):** {beta}  
        **δ (Lynx Growth):** {delta}  
        **γ (Lynx Death):** {gamma}  

        Parameter dikunci berdasarkan hasil tuning manual.
        """
    )

# -----------------------------
# Visualisasi 1: Data Asli
# -----------------------------
st.subheader("📊 Data Historis")

fig1, ax1 = plt.subplots()
ax1.plot(data['year'], hare, label="Hare")
ax1.plot(data['year'], lynx, label="Lynx")
ax1.set_xlabel("Tahun")
ax1.set_ylabel("Populasi (Scaled)")
ax1.legend()
ax1.grid(True)

st.pyplot(fig1)

# -----------------------------
# Visualisasi 2: Overlay Simulasi
# -----------------------------
st.subheader("📈 Simulasi vs Data Asli")

fig2, ax2 = plt.subplots()
ax2.plot(t_data, hare, 'k--', label="Hare (Data)")
ax2.plot(t_data, x_sim, 'b', label="Hare (Sim)")
ax2.plot(t_data, lynx, 'r--', label="Lynx (Data)")
ax2.plot(t_data, y_sim, 'g', label="Lynx (Sim)")
ax2.set_xlabel("Waktu")
ax2.set_ylabel("Populasi (Scaled)")
ax2.legend()
ax2.grid(True)

st.pyplot(fig2)

# -----------------------------
# Visualisasi 3: Phase Portrait
# -----------------------------
st.subheader("🌀 Phase Portrait")

fig3, ax3 = plt.subplots()
ax3.plot(x_sim, y_sim)
ax3.set_xlabel("Hare")
ax3.set_ylabel("Lynx")
ax3.grid(True)

st.pyplot(fig3)

st.markdown(
    """
    **Interpretasi:**  
    Bentuk lintasan tertutup (loop) menunjukkan osilasi populasi yang stabil,
    karakteristik utama sistem predator–prey klasik.
    """
)

# -----------------------------
# Footer
# -----------------------------
st.divider()
st.caption("TA-13 | Praktikum Pemodelan dan Simulasi — Hilmi Nurpadilah")