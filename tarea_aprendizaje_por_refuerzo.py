# %% [markdown]
# # Tarea Complementaria · Aprendizaje por Refuerzo
# **Estructura del notebook (3 partes claramente separadas)**
# - **PARTE A** – Diagnóstico del agente roto (CartPole): 4 errores, versión corregida, curvas y evaluación.
# - **PARTE B** – MountainCar-v0: exploración del entorno, discretización, Q-Learning, 8000 episodios.
# - **PARTE C** – Entorno propio en Python puro: *agente de inventario* (MDP completo, Q-Learning, baselines).
#
# Todos los gráficos se guardan en la carpeta `graficos/` junto a este archivo.

# %%
# ============================================================
# 0. IMPORTS, INSTALACIÓN DE GYMNASIUM Y CONFIGURACIÓN
# ============================================================
import subprocess
import sys

try:
    import gymnasium as gym
except ImportError:                       # instala gymnasium automáticamente si no está
    subprocess.check_call([sys.executable, "-m", "pip", "install", "gymnasium"])
    import gymnasium as gym

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

# Si NO estamos en un notebook (python archivo.py) usamos un backend sin ventanas
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")
pd.set_option("display.width", 200)

SEED = 42
np.random.seed(SEED)

try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd()
CARPETA_GRAFICOS = BASE / "graficos"
CARPETA_GRAFICOS.mkdir(exist_ok=True)


def guardar_figura(nombre):
    """Guarda la figura actual en /graficos y la muestra."""
    plt.tight_layout()
    plt.savefig(CARPETA_GRAFICOS / nombre, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


def media_movil(x, ventana=100):
    """Media móvil simple (el resultado tiene len(x)-ventana+1 puntos)."""
    x = np.asarray(x, dtype=float)
    return np.convolve(x, np.ones(ventana) / ventana, mode="valid")


print("Gymnasium", gym.__version__, "| carpeta de trabajo:", BASE)

# %% [markdown]
# ---
# # PARTE A — DIAGNÓSTICO DEL AGENTE ROTO (CartPole-v1)
#
# ### Código entregado (con 4 errores deliberados), copiado tal cual
# ```python
# import gymnasium as gym, numpy as np
# env = gym.make('CartPole-v1')
# N_BINS = 10
# limites = [(-2.4,2.4),(-3.0,3.0),(-0.3,0.3),(-3.0,3.0)]
# bins = [np.linspace(l,h,N_BINS-1) for l,h in limites]
# def disc(obs): return tuple(int(np.digitize(obs[i],bins[i])) for i in range(4))
# Q = np.zeros([N_BINS]*4+[2])
# ALPHA=0.1; GAMMA=0.0; EPSILON=1.0; EPS_MIN=0.01; EPS_DECAY=1.0
# for ep in range(3000):
#  obs,_=env.reset(); s=disc(obs); total=0; done=False
#  while not done:
#   a = np.argmax(Q[s])                                  # siempre explotar
#   obs2,r,done,trunc,_=env.step(a)
#   s2=disc(obs2); done=done or trunc
#   Q[s][a] = ALPHA*(r + GAMMA*np.max(Q[s2]) - Q[s][a])  # error aqui
#   s=s2; total+=r
# env.close()
# ```
#
# ### Los 4 errores
# | # | Línea | Qué está mal | Elemento del MDP / RL que viola | Corrección |
# |---|-------|--------------|----------------------------------|------------|
# | 1 | `a = np.argmax(Q[s])` | Siempre explota (greedy puro). Nunca usa `EPSILON`: no hay política ε-greedy. Con Q inicializada en 0 elige siempre la acción 0 y jamás descubre si la otra es mejor. | **Política / exploración**: una política puramente greedy sobre una Q vacía no tiene cómo mejorar. | `a = aleatoria si rand() < EPSILON, si no argmax(Q[s])` |
# | 2 | `GAMMA=0.0` | Con γ = 0 el retorno Gₜ = Σ γᵏ rₜ₊ₖ se reduce a rₜ: el agente es completamente miope. En CartPole r = +1 siempre, así que todas las acciones valen lo mismo. | **Retorno**: el valor de una acción depende de las recompensas futuras; con γ=0 se ignoran. | `GAMMA = 0.99` |
# | 3 | `Q[s][a] = ALPHA*(...)` | Falta `Q[s][a] +` : se SOBRESCRIBE el valor con el error TD escalado, en vez de moverlo un paso α hacia el objetivo. Q nunca acumula información. | **Función Q**: regla de actualización de Bellman (TD) incorrecta. | `Q[s][a] += ALPHA*(r + GAMMA*max Q[s2] - Q[s][a])` |
# | 4 | `EPS_DECAY=1.0` (y `EPSILON` nunca se actualiza) | Epsilon se queda en 1.0 para siempre: nunca pasa de explorar a explotar. (Incluso si se arreglara el error 1, el agente actuaría 100 % al azar.) | **Exploración (calendario ε)**: falta el balance exploración→explotación. | `EPS_DECAY = 0.998` por episodio y `EPSILON = max(EPS_MIN, EPSILON*EPS_DECAY)` |
#
# **Observación adicional (no cuenta entre los 4):** el código usa `done = done or trunc` y luego hace bootstrap con
# `max Q[s2]` también en estados terminales. En un estado terminal el valor futuro es 0; solo en un *truncamiento por
# tiempo* conviene seguir haciendo bootstrap. La versión corregida distingue `terminated` de `truncated`.

# %%
# ============================================================
# A.1 AGENTE ROTO — código original (solo se añade el registro de recompensas y la semilla)
# ============================================================
import gymnasium as gym, numpy as np
env = gym.make('CartPole-v1')
N_BINS = 10
limites = [(-2.4,2.4),(-3.0,3.0),(-0.3,0.3),(-3.0,3.0)]
bins = [np.linspace(l,h,N_BINS-1) for l,h in limites]
def disc(obs): return tuple(int(np.digitize(obs[i],bins[i])) for i in range(4))
Q = np.zeros([N_BINS]*4+[2])
ALPHA=0.1; GAMMA=0.0; EPSILON=1.0; EPS_MIN=0.01; EPS_DECAY=1.0
env.reset(seed=SEED)                       # (añadido) semilla para reproducibilidad
recompensas_roto = []                      # (añadido) registro para graficar
for ep in range(3000):
 obs,_=env.reset(); s=disc(obs); total=0; done=False
 while not done:
  a = np.argmax(Q[s]) # siempre explotar
  obs2,r,done,trunc,_=env.step(a)
  s2=disc(obs2); done=done or trunc
  Q[s][a] = ALPHA*(r + GAMMA*np.max(Q[s2]) - Q[s][a]) # error aqui
  s=s2; total+=r
 recompensas_roto.append(total)            # (añadido)
env.close()
Q_roto = Q.copy()
print(f"Agente ROTO: recompensa media últimos 500 episodios = {np.mean(recompensas_roto[-500:]):.1f}")

# %%
# ============================================================
# A.2 AGENTE CORREGIDO — versión completa (los 4 arreglos están marcados con  ### FIX n)
# ============================================================
env = gym.make('CartPole-v1')
N_BINS = 10
limites = [(-2.4,2.4),(-3.0,3.0),(-0.3,0.3),(-3.0,3.0)]
bins = [np.linspace(l,h,N_BINS-1) for l,h in limites]
def disc(obs): return tuple(int(np.digitize(obs[i],bins[i])) for i in range(4))
Q = np.zeros([N_BINS]*4+[2])
ALPHA = 0.1
GAMMA = 0.99                  ### FIX 2: retorno con visión de futuro (antes 0.0)
EPSILON = 1.0
EPS_MIN = 0.01
EPS_DECAY = 0.998             ### FIX 4: epsilon decae por episodio (antes 1.0)
rng = np.random.default_rng(SEED)
env.reset(seed=SEED)
recompensas_corr, epsilon_hist = [], []
for ep in range(3000):
    obs, _ = env.reset(); s = disc(obs); total = 0; done = False
    while not done:
        # FIX 1: política ε-greedy (antes: siempre argmax)
        if rng.random() < EPSILON:
            a = int(rng.integers(2))
        else:
            a = int(np.argmax(Q[s]))
        obs2, r, terminated, truncated, _ = env.step(a)
        s2 = disc(obs2); done = terminated or truncated
        # (mejora adicional) en un estado terminal el valor futuro es 0; en truncamiento sí se hace bootstrap
        objetivo = r + (0.0 if terminated else GAMMA * np.max(Q[s2]))
        Q[s][a] += ALPHA * (objetivo - Q[s][a])      ### FIX 3: actualización TD incremental (antes: "=" )
        s = s2; total += r
    epsilon_hist.append(EPSILON)
    EPSILON = max(EPS_MIN, EPSILON * EPS_DECAY)      ### FIX 4: aplicar el decaimiento
    recompensas_corr.append(total)
env.close()
Q_corr = Q.copy()
print(f"Agente CORREGIDO: recompensa media últimos 500 episodios = {np.mean(recompensas_corr[-500:]):.1f}")

# %%
# ============================================================
# A.3 GRÁFICO: ROTO vs CORREGIDO (media móvil de 100 episodios) + epsilon
# ============================================================
mm_roto = media_movil(recompensas_roto, 100)
mm_corr = media_movil(recompensas_corr, 100)
x_mm = np.arange(100, 3001)

# Punto donde el agente corregido "empieza a aprender": la media móvil supera 2x su nivel inicial
nivel_inicial = mm_corr[0]
ep_inicio = int(x_mm[np.argmax(mm_corr > 2 * nivel_inicial)])
eps_inicio = epsilon_hist[ep_inicio - 1]
ep_100 = int(x_mm[np.argmax(mm_corr >= 100)]) if (mm_corr >= 100).any() else None

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(x_mm, mm_roto, color="#d62728", lw=2.5, label="Agente ROTO")
ax.plot(x_mm, mm_corr, color="#2ca02c", lw=2.5, label="Agente CORREGIDO")
ax.axvline(ep_inicio, color="k", ls="--", lw=1.2)
ax.annotate(f"empieza a aprender\n(episodio {ep_inicio}, ε ≈ {eps_inicio:.2f})", xy=(ep_inicio, mm_corr[ep_inicio - 100]),
            xytext=(ep_inicio + 150, 15), arrowprops=dict(arrowstyle="->"), fontsize=10)
ax.set_xlabel("Episodio")
ax.set_ylabel("Recompensa (media móvil de 100 episodios)")
ax.set_title("CartPole: agente roto vs. agente corregido")
ax2 = ax.twinx()
ax2.plot(np.arange(1, 3001), epsilon_hist, color="#1f77b4", ls=":", lw=1.5, label="ε (agente corregido)")
ax2.set_ylabel("Epsilon")
ax2.set_ylim(0, 1.05)
ax2.grid(False)
l1, n1 = ax.get_legend_handles_labels()
l2, n2 = ax2.get_legend_handles_labels()
ax.legend(l1 + l2, n1 + n2, loc="center right")
guardar_figura("01_parteA_roto_vs_corregido.png")

print(f"El agente corregido empieza a aprender hacia el episodio {ep_inicio}, cuando ε ≈ {eps_inicio:.2f}.")
if ep_100:
    print(f"Alcanza una media móvil ≥ 100 en el episodio {ep_100} (ε ≈ {epsilon_hist[ep_100 - 1]:.2f}).")
print(f"ε llega a su mínimo (0.01) en el episodio {int(np.argmax(np.array(epsilon_hist) <= 0.0101)) + 1}.")

# %%
# ============================================================
# A.4 EVALUACIÓN SIN EXPLORACIÓN: 20 episodios (política greedy pura) de cada agente
# ============================================================
def evaluar_cartpole(Q_tabla, n_episodios=20, seed=123):
    env_ev = gym.make('CartPole-v1')
    resultados = []
    for i in range(n_episodios):
        obs, _ = env_ev.reset(seed=seed + i)
        s = disc(obs); total = 0; done = False
        while not done:
            a = int(np.argmax(Q_tabla[s]))                  # sin exploración (ε = 0)
            obs, r, term, trunc, _ = env_ev.step(a)
            s = disc(obs); done = term or trunc; total += r
        resultados.append(total)
    env_ev.close()
    return np.array(resultados)

eval_roto = evaluar_cartpole(Q_roto)
eval_corr = evaluar_cartpole(Q_corr)
tabla_eval_a = pd.DataFrame({
    "Agente roto": [eval_roto.mean(), eval_roto.max(), eval_roto.min()],
    "Agente corregido": [eval_corr.mean(), eval_corr.max(), eval_corr.min()],
}, index=["Recompensa promedio", "Recompensa máxima", "Recompensa mínima"]).round(1)
print(tabla_eval_a)
tabla_eval_a.to_csv(BASE / "parteA_evaluacion_20_episodios.csv", encoding="utf-8-sig")

# %%
# ============================================================
# A.5 (EXTRA) ¿HACEN FALTA LOS 4 ARREGLOS? Se re-introduce cada error por separado
#     en la versión corregida y se mide la recompensa media de los últimos 500 episodios.
# ============================================================
def entrenar_cartpole(gamma=0.99, eps_greedy=True, eps_decay=0.998, incremental=True,
                      n_episodios=3000, seed=SEED):
    e = gym.make('CartPole-v1'); Qx = np.zeros([N_BINS] * 4 + [2]); eps = 1.0
    g = np.random.default_rng(seed); e.reset(seed=seed); rec = []
    for _ in range(n_episodios):
        o, _ = e.reset(); st = disc(o); tot = 0; fin = False
        while not fin:
            if eps_greedy and g.random() < eps:
                ac = int(g.integers(2))
            else:
                ac = int(np.argmax(Qx[st]))
            o2, r, term, trunc, _ = e.step(ac); st2 = disc(o2); fin = term or trunc
            obj = r + (0.0 if term else gamma * np.max(Qx[st2]))
            if incremental:
                Qx[st][ac] += 0.1 * (obj - Qx[st][ac])
            else:
                Qx[st][ac] = 0.1 * (obj - Qx[st][ac])
            st = st2; tot += r
        eps = max(0.01, eps * eps_decay); rec.append(tot)
    e.close()
    return np.mean(rec[-500:])

variantes = {
    "Todo corregido": dict(),
    "Con error 1 (sin ε-greedy)": dict(eps_greedy=False),
    "Con error 2 (γ = 0)": dict(gamma=0.0),
    "Con error 3 (Q = en vez de +=)": dict(incremental=False),
    "Con error 4 (ε sin decaimiento)": dict(eps_decay=1.0),
}
ablacion = {nombre: entrenar_cartpole(**kw) for nombre, kw in variantes.items()}
ablacion["Agente roto (los 4 errores)"] = np.mean(recompensas_roto[-500:])
tabla_abl = pd.Series(ablacion, name="Recompensa media (últimos 500 ep.)").round(1)
print(tabla_abl.to_string())
print("\nNota: el error 3 (usar '=' en vez de '+=') daña menos que los demás porque Q converge a una versión")
print("reescalada de los valores (punto fijo distinto al de Bellman) que conserva en parte el orden entre acciones;")
print("aun así distorsiona los valores y rinde peor que la regla TD correcta.")

plt.figure(figsize=(10, 4.8))
colores = ["#2ca02c"] + ["#ff7f0e"] * 4 + ["#d62728"]
plt.barh(tabla_abl.index[::-1], tabla_abl.values[::-1], color=colores[::-1])
for i, v in enumerate(tabla_abl.values[::-1]):
    plt.text(v + 1, i, f"{v:.1f}", va="center")
plt.xlabel("Recompensa media (últimos 500 episodios)")
plt.title("Re-introducir cada error (uno a la vez) degrada el aprendizaje")
guardar_figura("02_parteA_ablacion_errores.png")

# %% [markdown]
# ---
# # PARTE B — NUEVO ENTORNO: MountainCar-v0

# %%
# ============================================================
# B.1 EXPLORACIÓN DEL ENTORNO + 5 EPISODIOS ALEATORIOS
# ============================================================
env_mc = gym.make("MountainCar-v0")
print("Espacio de observaciones:", env_mc.observation_space)
print("   posición ∈ [-1.2, 0.6]  (la meta está en 0.5)  |  velocidad ∈ [-0.07, 0.07]")
print("Espacio de acciones     :", env_mc.action_space, " → 0 = empujar izquierda, 1 = no hacer nada, 2 = empujar derecha")
print("Máximo de pasos por episodio:", env_mc.spec.max_episode_steps)
print("Recompensa: -1 en CADA paso hasta llegar a la meta (o hasta truncar a los 200 pasos)\n")

filas = []
for ep in range(5):
    obs, _ = env_mc.reset(seed=SEED + ep)
    total, pasos, pos_max, done = 0, 0, obs[0], False
    while not done:
        obs, r, term, trunc, _ = env_mc.step(env_mc.action_space.sample())
        total += r; pasos += 1; pos_max = max(pos_max, obs[0]); done = term or trunc
    filas.append({"episodio": ep + 1, "recompensa": total, "pasos": pasos,
                  "posición máxima": round(float(pos_max), 3), "llegó a la meta": bool(term)})
print(pd.DataFrame(filas).to_string(index=False))
print("\n→ La recompensa típica del agente aleatorio es -200 (no llega a la meta en 200 pasos).")

# Referencia para comparar con CartPole: agente aleatorio
env_cp = gym.make("CartPole-v1")
rand_cp = []
for ep in range(100):
    env_cp.reset(seed=SEED + ep); t, d = 0, False
    while not d:
        _, r, te, tr, _ = env_cp.step(env_cp.action_space.sample()); t += r; d = te or tr
    rand_cp.append(t)
print(f"Referencia: agente aleatorio en CartPole obtiene ≈ {np.mean(rand_cp):.1f} de un máximo de 500.")

# %%
# ============================================================
# B.2 DISCRETIZACIÓN DEL ESTADO + FUNCIÓN DE ENTRENAMIENTO
#     Q-table = N_BINS x N_BINS x 3 acciones
# ============================================================
MC_LOW = np.array([-1.2, -0.07])
MC_HIGH = np.array([0.6, 0.07])


def crear_discretizador_mc(n_bins):
    ancho = (MC_HIGH - MC_LOW) / n_bins

    def disc_mc(obs):
        idx = ((obs - MC_LOW) / ancho).astype(int)
        return (int(np.clip(idx[0], 0, n_bins - 1)), int(np.clip(idx[1], 0, n_bins - 1)))
    return disc_mc


def entrenar_mountaincar(n_bins=20, alpha=0.1, gamma=0.995, eps_decay=0.9992, eps_min=0.01,
                         n_episodios=8000, seed=SEED):
    """Q-Learning tabular para MountainCar. Devuelve Q, recompensas, éxitos y epsilon por episodio."""
    e = gym.make("MountainCar-v0")
    disc_mc = crear_discretizador_mc(n_bins)
    Qm = np.zeros((n_bins, n_bins, 3))          # Q=0 es OPTIMISTA: toda recompensa real es negativa
    g = np.random.default_rng(seed); eps = 1.0
    e.reset(seed=seed)
    recs, exitos, eps_hist = [], [], []
    for _ in range(n_episodios):
        o, _ = e.reset(); st = disc_mc(o); tot = 0; fin = False
        while not fin:
            ac = int(g.integers(3)) if g.random() < eps else int(np.argmax(Qm[st]))
            o2, r, term, trunc, _ = e.step(ac); st2 = disc_mc(o2); fin = term or trunc
            obj = r + (0.0 if term else gamma * np.max(Qm[st2]))
            Qm[st][ac] += alpha * (obj - Qm[st][ac])
            st = st2; tot += r
        eps_hist.append(eps); eps = max(eps_min, eps * eps_decay)
        recs.append(tot); exitos.append(bool(term))
    e.close()
    return Qm, np.array(recs), np.array(exitos), np.array(eps_hist)


# --- Justificación del nº de bins y de gamma con experimentos cortos (4000 episodios) ---
print("Experimentos de diseño (4000 episodios, ε-decay 0.9985, mismas semillas):")
filas_exp = []
for nb in [10, 20, 40]:
    _, rr, ee, _ = entrenar_mountaincar(n_bins=nb, n_episodios=4000, eps_decay=0.9985)
    filas_exp.append({"experimento": f"bins = {nb} (γ=0.995)", "entradas Q-table": nb * nb * 3,
                      "tasa de éxito (últimos 1000 ep.)": ee[-1000:].mean(), "recompensa media (últimos 1000)": rr[-1000:].mean()})
for g_ in [0.9, 0.999]:
    _, rr, ee, _ = entrenar_mountaincar(n_bins=20, gamma=g_, n_episodios=4000, eps_decay=0.9985)
    filas_exp.append({"experimento": f"γ = {g_} (bins=20)", "entradas Q-table": 20 * 20 * 3,
                      "tasa de éxito (últimos 1000 ep.)": ee[-1000:].mean(), "recompensa media (últimos 1000)": rr[-1000:].mean()})
tabla_exp = pd.DataFrame(filas_exp).round(3)
# la configuración de referencia (bins=20, γ=0.995) aparece en la 2ª fila
print(tabla_exp.to_string(index=False))
tabla_exp.to_csv(BASE / "parteB_experimentos_bins_gamma.csv", index=False, encoding="utf-8-sig")

# %% [markdown]
# **Justificación de la discretización y los hiperparámetros**
#
# | Hiperparámetro | CartPole (Parte A) | MountainCar | Razón |
# |---|---|---|---|
# | Bins | 10 por variable (4 variables → 10⁴ = 10 000 estados) | **20 por variable** (2 variables → 400 estados) | Con solo 2 variables podemos ser más finos sin explotar la tabla: 20×20×3 = **1 200 entradas**. 10 bins (300 entradas) mezcla posiciones y velocidades distintas; 40 bins (4 800 entradas) tarda mucho más en visitar cada celda. |
# | γ | 0.99 | **0.995** (alto) | Cada paso cuesta −1 y la meta puede estar a 100–200 pasos. Con γ bajo el retorno de "llegar rápido" y de "llegar lento" casi no se distinguen y la señal de la meta se desvanece. |
# | Exploración | ε: 1→0.01 con decay 0.998/episodio | ε: 1→0.01 con decay **0.9992**/episodio y 8000 episodios | La recompensa es −1 siempre hasta la meta: hay que explorar mucho más tiempo hasta alcanzarla por primera vez. Además `Q=0` actúa como **inicialización optimista** (toda recompensa real es negativa), lo que empuja al agente a probar acciones nuevas. |
# | Episodios | 3 000 | **8 000** | Problema de exploración difícil. |
# | α | 0.1 | 0.1 | Entorno determinista: α moderado es suficiente. |

# %%
# ============================================================
# B.3 ENTRENAMIENTO FINAL (8000 episodios) Y CURVA DE APRENDIZAJE
# ============================================================
N_BINS_MC = 20
Q_mc, rec_mc, exitos_mc, eps_mc = entrenar_mountaincar(n_bins=N_BINS_MC, n_episodios=8000)
disc_mc = crear_discretizador_mc(N_BINS_MC)

mm_rec = media_movil(rec_mc, 100)
mm_exito = media_movil(exitos_mc.astype(float), 100)
x_mc = np.arange(100, len(rec_mc) + 1)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
axes[0].plot(rec_mc, color="lightsteelblue", alpha=0.5, lw=0.6, label="recompensa por episodio")
axes[0].plot(x_mc, mm_rec, color="#1f4e79", lw=2.5, label="media móvil (100 ep.)")
axes[0].axhline(-200, color="red", ls="--", label="agente aleatorio (-200)")
axes[0].set_xlabel("Episodio"); axes[0].set_ylabel("Recompensa")
axes[0].set_title("MountainCar: curva de aprendizaje (Q-Learning)")
axa = axes[0].twinx(); axa.plot(eps_mc, color="#2ca02c", ls=":", label="ε"); axa.set_ylabel("Epsilon"); axa.set_ylim(0, 1.05); axa.grid(False)
h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = axa.get_legend_handles_labels()
axes[0].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
axes[1].plot(x_mc, mm_exito * 100, color="#d95f02", lw=2.5)
axes[1].set_xlabel("Episodio"); axes[1].set_ylabel("% de episodios que llegan a la meta (media móvil 100)")
axes[1].set_title("MountainCar: tasa de éxito durante el entrenamiento")
axes[1].set_ylim(0, 102)
guardar_figura("03_parteB_curva_mountaincar.png")

primer_exito = int(np.argmax(exitos_mc)) + 1 if exitos_mc.any() else None
ep_50 = int(x_mc[np.argmax(mm_exito >= 0.5)]) if (mm_exito >= 0.5).any() else None
print(f"Primera vez que llega a la meta: episodio {primer_exito}")
print(f"Tasa de éxito ≥ 50 % (media móvil) desde el episodio {ep_50}")
print(f"Últimos 1000 episodios (con ε≈0.01): éxito = {exitos_mc[-1000:].mean():.1%}, recompensa media = {rec_mc[-1000:].mean():.1f}")

# %%
# ============================================================
# B.4 LA Q-TABLE: forma, tamaño y mapas de valor / política
# ============================================================
print("Forma de la Q-table:", Q_mc.shape, "= (bins posición, bins velocidad, acciones)")
print(f"Número total de entradas: {Q_mc.size}  ({N_BINS_MC} x {N_BINS_MC} x 3)")
print(f"Estados (celdas) = {N_BINS_MC * N_BINS_MC}")
print(f"Celdas visitadas (con algún Q ≠ 0): {int((np.abs(Q_mc).sum(axis=2) > 0).sum())} de {N_BINS_MC * N_BINS_MC}")

obs_demo, _ = env_mc.reset(seed=SEED)
s_demo = disc_mc(obs_demo)
print(f"\nEjemplo: estado inicial {obs_demo.round(3)} → celda {s_demo}")
print("Q[s] = [Q(izquierda), Q(nada), Q(derecha)] =", Q_mc[s_demo].round(2))
print("Acción greedy:", ["izquierda", "nada", "derecha"][int(np.argmax(Q_mc[s_demo]))])

visitadas = np.abs(Q_mc).sum(axis=2) > 0
V = np.where(visitadas, Q_mc.max(axis=2), np.nan)
politica = np.where(visitadas, Q_mc.argmax(axis=2), np.nan)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
ext = [MC_LOW[0], MC_HIGH[0], MC_LOW[1], MC_HIGH[1]]
im = axes[0].imshow(V.T, origin="lower", extent=ext, aspect="auto", cmap="viridis")
plt.colorbar(im, ax=axes[0], label="max Q(s, a)  (≈ –pasos restantes)")
axes[0].set_title("Valor aprendido por estado: V(s) = max_a Q(s,a)")
im2 = axes[1].imshow(politica.T, origin="lower", extent=ext, aspect="auto", cmap="coolwarm", vmin=0, vmax=2)
cb = plt.colorbar(im2, ax=axes[1], ticks=[0, 1, 2]); cb.ax.set_yticklabels(["izquierda", "nada", "derecha"])
axes[1].set_title("Política greedy aprendida")
for ax in axes:
    ax.set_xlabel("Posición"); ax.set_ylabel("Velocidad"); ax.axvline(0.5, color="gold", lw=2)
guardar_figura("04_parteB_qtable_valor_politica.png")

# %%
# ============================================================
# B.5 EVALUACIÓN SIN EXPLORACIÓN (100 episodios) Y COMPARACIÓN CON CARTPOLE
# ============================================================
def evaluar_mc(Qm, discretizador, n=100, seed=1000):
    e = gym.make("MountainCar-v0"); recs, pasos_l, exitos = [], [], []
    for i in range(n):
        o, _ = e.reset(seed=seed + i); st = discretizador(o); tot = 0; fin = False; pasos = 0
        while not fin:
            o, r, term, trunc, _ = e.step(int(np.argmax(Qm[st]))); st = discretizador(o)
            tot += r; pasos += 1; fin = term or trunc
        recs.append(tot); pasos_l.append(pasos); exitos.append(term)
    e.close()
    return np.array(recs), np.array(pasos_l), np.array(exitos)

ev_rec, ev_pasos, ev_ok = evaluar_mc(Q_mc, disc_mc)
tabla_eval_b = pd.Series({
    "Tasa de éxito (llega a la meta)": f"{ev_ok.mean():.0%}",
    "Recompensa promedio": round(ev_rec.mean(), 1),
    "Mejor episodio": int(ev_rec.max()),
    "Peor episodio": int(ev_rec.min()),
    "Pasos promedio (solo exitosos)": round(ev_pasos[ev_ok].mean(), 1) if ev_ok.any() else None,
}, name="MountainCar (greedy, 100 episodios)")
print(tabla_eval_b.to_string())
tabla_eval_b.to_csv(BASE / "parteB_evaluacion_100_episodios.csv", encoding="utf-8-sig")

print("\n--- ¿Es MountainCar más difícil que CartPole? ---")
print(f"Agente aleatorio:  CartPole ≈ {np.mean(rand_cp):.0f}/500 (sobrevive varios pasos)  |  MountainCar = -200 (nunca llega a la meta)")
print(f"Primer éxito de MountainCar: episodio {primer_exito}; éxito ≥ 50 %: episodio {ep_50}")
print(f"CartPole corregido: media móvil ≥ 100 en el episodio {ep_100}")
print("Un solo valor de recompensa (-200) durante cientos de episodios = sin gradiente que seguir.")

# %% [markdown]
# ---
# # PARTE C — ENTORNO PROPIO (Python puro, sin Gymnasium): AGENTE DE INVENTARIO
#
# Una tienda vende un producto. Cada día el agente decide **cuántas unidades pedir** al proveedor.
# El pedido llega **al día siguiente** (lead time = 1 día). La demanda diaria es aleatoria (Poisson) y
# depende del día de la semana (más alta el fin de semana). Un episodio dura 4 semanas (28 días).
#
# ### MDP formal
# | Elemento | Definición |
# |---|---|
# | **S** (estado) | `(stock, pedido_en_camino, día_semana)`; `stock ∈ {0..30}` unidades, `pedido_en_camino ∈ {0..4}` (índice de la acción tomada ayer, que llega mañana), `día_semana ∈ {0..6}` (lun..dom). Total: 31 × 5 × 7 = **1 085 estados**. |
# | **A** (acciones) | 5 acciones discretas: pedir **{0, 4, 8, 12, 16}** unidades. |
# | **P** (transición) | Estocástica: llega el pedido de ayer (stock ≤ 30, el exceso se desperdicia), ocurre la demanda `D ~ Poisson(μ_día)` con μ = [5,5,5,5,7,10,8], se venden `min(stock, D)` unidades, se coloca el nuevo pedido y avanza el día. |
# | **R** (recompensa) | **Ganancia diaria** = 10·ventas − (6·unidades pedidas + 8 si se hace pedido) − 0.5·stock final − 3·unidades de demanda perdida. |
# | **γ** | 0.95 |
# | **Horizonte** | 28 días (truncamiento por tiempo, no hay estado terminal). |
#
# ### Justificación de la función de recompensa
# Es el **beneficio económico real** del negocio, desglosado en: ingreso por ventas (+), costo de compra variable y fijo (−),
# costo de almacenamiento (−) y penalización por quiebre de stock (−, representa venta perdida y clientes molestos).
# Cada término empuja al agente en una dirección opuesta (pedir mucho evita quiebres pero encarece; pedir poco ahorra pero pierde ventas),
# por lo que la política óptima debe **equilibrar** y no tiene soluciones triviales.

# %%
# ============================================================
# C.1 ENTORNO: clase con reset() y step(action) -> (estado, recompensa, done)
# ============================================================
class EntornoInventario:
    """Agente de inventario (MDP discreto). API: reset() -> estado ; step(a) -> (estado, recompensa, done)."""
    ACCIONES = [0, 4, 8, 12, 16]                      # unidades a pedir
    MAX_STOCK = 30
    HORIZONTE = 28                                    # días por episodio
    DEMANDA_MEDIA = [5, 5, 5, 5, 7, 10, 8]            # lun..dom
    DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
    PRECIO, COSTO_UNIT, COSTO_FIJO = 10.0, 6.0, 8.0
    COSTO_ALM, PENAL_QUIEBRE = 0.5, 3.0

    def __init__(self, version="completa", seed=None):
        """version='completa': recompensa = ganancia total (la correcta).
           version='solo_ventas': recompensa = solo ingresos (versión defectuosa, para el experimento de la pregunta 18)."""
        self.rng = np.random.default_rng(seed)
        self.version = version
        self.n_acciones = len(self.ACCIONES)
        self.info = {}

    def reset(self):
        self.stock, self.pedido_camino, self.dia, self.t = 10, 0, 0, 0
        return self._estado()

    def _estado(self):
        return (self.stock, self.pedido_camino, self.dia % 7)

    def step(self, accion):
        q = self.ACCIONES[accion]
        # 1) llega el pedido de ayer (lo que excede la capacidad se desperdicia)
        self.stock = min(self.stock + self.ACCIONES[self.pedido_camino], self.MAX_STOCK)
        # 2) ocurre la demanda aleatoria del día
        demanda = int(self.rng.poisson(self.DEMANDA_MEDIA[self.dia % 7]))
        vendidas = min(self.stock, demanda)
        perdidas = demanda - vendidas
        self.stock -= vendidas
        # 3) costos y recompensa
        ingreso = self.PRECIO * vendidas
        compra = self.COSTO_UNIT * q + (self.COSTO_FIJO if q > 0 else 0.0)
        almacen = self.COSTO_ALM * self.stock
        quiebre = self.PENAL_QUIEBRE * perdidas
        ganancia = ingreso - compra - almacen - quiebre
        recompensa = ganancia if self.version == "completa" else ingreso
        # 4) nuevo estado
        self.pedido_camino = accion
        self.dia += 1
        self.t += 1
        done = self.t >= self.HORIZONTE
        self.info = dict(pedido=q, demanda=demanda, vendidas=vendidas, perdidas=perdidas, ganancia=ganancia)
        return self._estado(), recompensa, done


# Prueba rápida del contrato reset/step
_e = EntornoInventario(seed=0)
print("reset() ->", _e.reset())
print("step(2) ->", _e.step(2), "| info:", _e.info)

# %%
# ============================================================
# C.2 Q-LEARNING / SARSA GENÉRICOS + POLÍTICAS DE REFERENCIA (baselines)
# ============================================================
def entrenar_inventario(env, n_episodios=30000, alpha=0.1, gamma=0.95, eps_decay=0.9998, eps_min=0.02,
                        algoritmo="q", seed=0):
    """Q-Learning (off-policy) o SARSA (on-policy). La ganancia real se mide con env.info['ganancia']."""
    g = np.random.default_rng(seed)
    Qi = np.zeros((env.MAX_STOCK + 1, env.n_acciones, 7, env.n_acciones))
    eps = 1.0; ganancias, eps_hist = [], []
    for _ in range(n_episodios):
        s = env.reset(); total = 0.0; done = False
        a = int(g.integers(env.n_acciones)) if g.random() < eps else int(np.argmax(Qi[s]))
        while not done:
            s2, r, done = env.step(a); total += env.info["ganancia"]
            a2 = int(g.integers(env.n_acciones)) if g.random() < eps else int(np.argmax(Qi[s2]))
            # No hay estado terminal (el episodio termina por tiempo) -> siempre se hace bootstrap
            siguiente = np.max(Qi[s2]) if algoritmo == "q" else Qi[s2][a2]
            Qi[s][a] += alpha * (r + gamma * siguiente - Qi[s][a])
            s, a = s2, a2
        eps_hist.append(eps); eps = max(eps_min, eps * eps_decay); ganancias.append(total)
    return Qi, np.array(ganancias), np.array(eps_hist)


def evaluar_politica(politica, n=500, seed=123, version="completa"):
    """Ganancia total media por episodio. Misma semilla para todas las políticas (comparación justa)."""
    e = EntornoInventario(version=version, seed=seed); out = []
    for _ in range(n):
        s = e.reset(); tot = 0.0; done = False
        while not done:
            s, r, done = e.step(politica(s)); tot += e.info["ganancia"]
        out.append(tot)
    return float(np.mean(out)), float(np.std(out))


rng_rand = np.random.default_rng(5)
pol_aleatoria = lambda s: int(rng_rand.integers(5))
res_base = {"Aleatoria": evaluar_politica(pol_aleatoria)}
mejor_fija = max(range(5), key=lambda a: evaluar_politica(lambda s, a=a: a)[0])
res_base[f"Fija (pedir {EntornoInventario.ACCIONES[mejor_fija]} siempre)"] = evaluar_politica(lambda s: mejor_fija)

# Heurística clásica de reposición: si (stock + en camino) < umbral, pedir una cantidad fija
mejor_h = None
for umbral in range(0, 22, 2):
    for qa in range(1, 5):
        v = evaluar_politica(lambda s, u=umbral, qa=qa: qa if s[0] + EntornoInventario.ACCIONES[s[1]] < u else 0, n=200)[0]
        if mejor_h is None or v > mejor_h[0]:
            mejor_h = (v, umbral, qa)
_, UMBRAL, QA = mejor_h
pol_heur = lambda s: QA if s[0] + EntornoInventario.ACCIONES[s[1]] < UMBRAL else 0
res_base[f"Heurística (si stock+camino<{UMBRAL}, pedir {EntornoInventario.ACCIONES[QA]})"] = evaluar_politica(pol_heur)
for k, v in res_base.items():
    print(f"{k:55s} ganancia media por episodio = {v[0]:8.1f}")

# %%
# ============================================================
# C.3 ENTRENAMIENTO DE Q-LEARNING Y CURVA DE APRENDIZAJE
# ============================================================
Q_inv, gan_q, eps_q = entrenar_inventario(EntornoInventario(seed=2), algoritmo="q")
pol_q = lambda s: int(np.argmax(Q_inv[s]))
res_q = evaluar_politica(pol_q)
print(f"Q-Learning (greedy, 500 episodios): ganancia media = {res_q[0]:.1f} ± {res_q[1]:.1f}")

mm_inv = media_movil(gan_q, 200)
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(gan_q, color="lightsteelblue", alpha=0.3, lw=0.4, label="ganancia por episodio")
ax.plot(np.arange(200, len(gan_q) + 1), mm_inv, color="#1f4e79", lw=2.5, label="media móvil (200 ep.)")
ax.axhline(res_base["Aleatoria"][0], color="red", ls="--", label="política aleatoria")
ax.axhline(res_base[list(res_base)[2]][0], color="orange", ls="--", label="heurística de reposición")
ax.set_ylim(-250, 600)
ax.set_xlabel("Episodio (28 días cada uno)"); ax.set_ylabel("Ganancia total del episodio (USD)")
ax.set_title("Agente de inventario: la ganancia sube con el entrenamiento")
axb = ax.twinx(); axb.plot(eps_q, color="#2ca02c", ls=":", label="ε"); axb.set_ylim(0, 1.05); axb.set_ylabel("Epsilon"); axb.grid(False)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = axb.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower right")
guardar_figura("05_parteC_curva_inventario.png")

for i in range(0, len(gan_q), 5000):
    print(f"Episodios {i + 1:5d}-{i + 5000:5d}: ganancia media = {gan_q[i:i + 5000].mean():7.1f}")
print(f"\nMejora: {gan_q[:500].mean():.1f} (primeros 500 ep.) → {gan_q[-500:].mean():.1f} (últimos 500 ep.)")

# %%
# ============================================================
# C.4 EJECUCIÓN EN VIVO: UN EPISODIO PASO A PASO (estado y recompensa en cada paso)
# ============================================================
def episodio_verbose(politica, semilla=7, max_pasos=14):
    e = EntornoInventario(seed=semilla)
    s = e.reset(); done = False; total = 0.0; paso = 0
    print(f"{'día':>4} {'stock':>5} {'en camino':>9} | {'acción (pedir)':>14} | {'demanda':>7} {'vendidas':>8} {'perdidas':>8} | {'recompensa':>10}")
    print("-" * 88)
    while not done and paso < max_pasos:
        a = politica(s)
        s_prev = s
        s, r, done = e.step(a); total += r; paso += 1
        print(f"{EntornoInventario.DIAS[s_prev[2]]:>4} {s_prev[0]:>5} {EntornoInventario.ACCIONES[s_prev[1]]:>9} | "
              f"{EntornoInventario.ACCIONES[a]:>14} | {e.info['demanda']:>7} {e.info['vendidas']:>8} {e.info['perdidas']:>8} | {r:>10.1f}")
    print("-" * 88)
    print(f"Ganancia acumulada tras {paso} días: {total:.1f}")

print("EPISODIO CON EL AGENTE ENTRENADO (política greedy), primeros 14 días:\n")
episodio_verbose(pol_q)

# %%
# ============================================================
# C.5 POLÍTICA APRENDIDA (qué pide el agente según stock y día) + COMPARACIÓN FINAL
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
for ax, (dia_idx, dia_nombre) in zip(axes, [(1, "Martes (demanda ≈ 5)"), (4, "Viernes (demanda ≈ 7)"), (5, "Sábado (demanda ≈ 10)")]):
    mapa = np.array([[EntornoInventario.ACCIONES[int(np.argmax(Q_inv[st, pc, dia_idx]))] for st in range(31)]
                     for pc in range(5)])
    im = ax.imshow(mapa, origin="lower", aspect="auto", cmap="YlOrRd", vmin=0, vmax=16)
    ax.set_title(dia_nombre); ax.set_xlabel("Stock actual")
    ax.set_yticks(range(5)); ax.set_yticklabels([f"{u} u." for u in EntornoInventario.ACCIONES])
axes[0].set_ylabel("Pedido en camino")
fig.colorbar(im, ax=axes, label="Unidades que pide el agente", shrink=0.9)
fig.suptitle("Política aprendida por Q-Learning (qué ordena según stock, pedido en camino y día)")
guardar_figura("06_parteC_politica_aprendida.png")

# %%
# ============================================================
# C.6 EXPERIMENTOS DE DISEÑO: recompensa defectuosa (pregunta 18) y SARSA vs Q-Learning (pregunta 19)
# ============================================================
# (a) Versión 1 de la recompensa: SOLO ingresos por ventas (sin costos). El agente se entrena con ella
#     pero se evalúa con la ganancia REAL.
Q_v1, gan_v1, _ = entrenar_inventario(EntornoInventario(version="solo_ventas", seed=2), algoritmo="q")
res_v1 = evaluar_politica(lambda s: int(np.argmax(Q_v1[s])))
acciones_v1 = pd.Series([EntornoInventario.ACCIONES[int(np.argmax(Q_v1[s]))] for s in
                         [(st, pc, d) for st in range(31) for pc in range(5) for d in range(7)]]).value_counts(normalize=True)
print(f"Recompensa v1 'solo ventas': ganancia REAL = {res_v1[0]:.1f}  (la v2 'ganancia completa' logra {res_q[0]:.1f})")
print("Cantidad que pide la política v1 (% de los estados):")
print(acciones_v1.round(2).to_string())

# (b) SARSA (on-policy) vs Q-Learning (off-policy) con los mismos hiperparámetros
Q_sarsa, gan_sarsa, _ = entrenar_inventario(EntornoInventario(seed=2), algoritmo="sarsa")
res_sarsa = evaluar_politica(lambda s: int(np.argmax(Q_sarsa[s])))
print(f"\nSARSA (greedy):       ganancia media = {res_sarsa[0]:.1f}")
print(f"Q-Learning (greedy):  ganancia media = {res_q[0]:.1f}")
print(f"Durante el entrenamiento (últimos 2000 ep., con ε≈0.02): Q-Learning {gan_q[-2000:].mean():.1f} | SARSA {gan_sarsa[-2000:].mean():.1f}")

# (c) Tabla y gráfico comparativo final
comparacion = {"Aleatoria": res_base["Aleatoria"][0]}
for k in list(res_base)[1:]:
    comparacion[k.split(" (")[0] + " (" + k.split(" (")[1] if " (" in k else k] = res_base[k][0]
comparacion["Q-Learning (recompensa completa)"] = res_q[0]
comparacion["SARSA (recompensa completa)"] = res_sarsa[0]
comparacion["Q-Learning con recompensa 'solo ventas'"] = res_v1[0]
tabla_comp = pd.Series(comparacion, name="Ganancia media por episodio (USD)").round(1)
print("\n" + tabla_comp.to_string())
tabla_comp.to_csv(BASE / "parteC_comparacion_politicas.csv", encoding="utf-8-sig")

plt.figure(figsize=(11, 5))
col = ["#999999", "#bbbbbb", "#ff7f0e", "#2ca02c", "#17becf", "#d62728"]
plt.barh(tabla_comp.index[::-1], tabla_comp.values[::-1], color=col[::-1])
for i, v in enumerate(tabla_comp.values[::-1]):
    plt.text(v + (8 if v >= 0 else -8), i, f"{v:.0f}", va="center", ha="left" if v >= 0 else "right")
plt.axvline(0, color="k", lw=0.8)
plt.xlabel("Ganancia media por episodio de 28 días (USD, 500 episodios de prueba)")
plt.title("Entorno de inventario: comparación de políticas")
guardar_figura("07_parteC_comparacion_politicas.png")

# %%
# ============================================================
# RESUMEN FINAL
# ============================================================
print("=" * 72)
print("RESUMEN FINAL")
print("=" * 72)
print("PARTE A  (evaluación greedy, 20 episodios):")
print(tabla_eval_a.to_string())
print(f"   El agente corregido empieza a aprender en el episodio {ep_inicio} (ε ≈ {eps_inicio:.2f}).")
print("\nPARTE B  MountainCar:")
print(tabla_eval_b.to_string())
print(f"   Q-table: {Q_mc.shape} = {Q_mc.size} entradas")
print("\nPARTE C  Inventario:")
print(tabla_comp.to_string())
print(f"\nGráficos guardados en: {CARPETA_GRAFICOS}")
for f in sorted(CARPETA_GRAFICOS.glob("*.png")):
    print("   -", f.name)
