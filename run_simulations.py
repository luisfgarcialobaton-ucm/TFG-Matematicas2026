"""
run_simulations.py
==================
Script principal que genera las 8 figuras del Capítulo 4 del TFG.

Ejecutar con:
    python run_simulations.py

Las figuras se guardan en la carpeta 'figures/' (creada automáticamente).
Los parámetros por defecto reproducen exactamente las figuras del TFG.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')   # backend sin interfaz gráfica (compatible con servidores)
import matplotlib.pyplot as plt

from optimal_control import forward_backward_sweep, free_dynamics

# ─── Estilo visual ────────────────────────────────────────────────────────────

plt.rcParams.update({
    'font.family':     'serif',
    'font.size':       11,
    'axes.titlesize':  11,
    'axes.labelsize':  11,
    'legend.fontsize': 9.5,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'lines.linewidth': 1.9,
    'axes.grid':       True,
    'grid.alpha':      0.30,
    'grid.linestyle':  ':',
    'figure.dpi':      160,
})

BLUE   = '#2166ac'
RED    = '#d6604d'
GREEN  = '#4dac26'
GRAY   = '#888888'

os.makedirs('figures', exist_ok=True)

# ─── Parámetros del modelo ────────────────────────────────────────────────────

PARAMS = {
    'beta':  0.35,              # Tasa de transmisión (día⁻¹)
    'gamma': 0.10,              # Tasa de recuperación natural (día⁻¹)
    'mu':    1.0 / (70 * 365),  # Tasa de mortalidad/natalidad (día⁻¹)
    'omega': 1.0 / 120,         # Tasa de pérdida de inmunidad (día⁻¹)
}

# Parámetros base de control y coste
BASE = {
    'A':      3.0,   # Peso sanitario (coste por infectado)
    'B1':     30.0,  # Coste cuadrático de vacunación
    'B2':     30.0,  # Coste cuadrático de tratamiento
    'u1_max': 0.30,  # Capacidad máxima de vacunación
    'u2_max': 0.30,  # Capacidad máxima de tratamiento
}

# Condición inicial y horizonte temporal
X0 = np.array([0.990, 0.008, 0.002])   # (s0, i0, r0)
TF = 200                                 # Días
N  = 500                                 # Nodos de discretización
ALPHA = 0.08                             # Factor de relajación del sweep

R0 = PARAMS['beta'] / (PARAMS['gamma'] + PARAMS['mu'])
print(f"R0 = {R0:.3f}")

# ─── Simulaciones base ────────────────────────────────────────────────────────

print("\nDinámica libre...")
free = free_dynamics(PARAMS, X0, TF, N)
tf_arr = free['t']
xf     = free['x']

print("Control óptimo base (A=3, B=30)...")
opt = forward_backward_sweep(PARAMS, BASE, X0, TF, N, alpha=ALPHA)
tc   = opt['t']
xc   = opt['x']
lamc = opt['lam']
u1c  = opt['u1']
u2c  = opt['u2']

# Métricas clave
i_free_peak = xf[:, 1].max()
t_free_peak = tf_arr[np.argmax(xf[:, 1])]
i_ctrl_peak = xc[:, 1].max()
t_ctrl_peak = tc[np.argmax(xc[:, 1])]
peak_reduction = (1.0 - i_ctrl_peak / i_free_peak) * 100.0

print(f"\n--- Métricas base ---")
print(f"Pico libre:     {i_free_peak*100:.2f}%  en el día {t_free_peak:.1f}")
print(f"Pico ctrl.:     {i_ctrl_peak*100:.2f}%  en el día {t_ctrl_peak:.1f}")
print(f"Reducción pico: {peak_reduction:.1f}%")

# ─── Análisis de sensibilidad ─────────────────────────────────────────────────

print("\nSensibilidad respecto a B = B1 = B2 (A=3 fijo)...")
B_vals = [5, 30, 100, 300]
results_B = {}
for B in B_vals:
    ctrl_b = {**BASE, 'B1': float(B), 'B2': float(B)}
    res = forward_backward_sweep(PARAMS, ctrl_b, X0, TF, N, alpha=ALPHA, verbose=False)
    results_B[B] = res
    idx = np.argmax(res['x'][:, 1])
    print(f"  B={B:4d}: pico={res['x'][idx,1]*100:.2f}%  día={res['t'][idx]:.1f}  "
          f"u1_max={res['u1'].max():.4f}  iters={res['iters']}")

print("\nSensibilidad respecto a A (B=30 fijo)...")
A_vals = [0.5, 3, 10, 30]
results_A = {}
for A in A_vals:
    ctrl_a = {**BASE, 'A': float(A)}
    res = forward_backward_sweep(PARAMS, ctrl_a, X0, TF, N, alpha=ALPHA, verbose=False)
    results_A[A] = res
    idx = np.argmax(res['x'][:, 1])
    print(f"  A={A:4.1f}: pico={res['x'][idx,1]*100:.2f}%  día={res['t'][idx]:.1f}  "
          f"u1_max={res['u1'].max():.4f}  iters={res['iters']}")

# =============================================================================
# FIGURA 1: Dinámica libre vs. dinámica controlada
# =============================================================================

fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
comps  = [0, 1, 2]
titles = [r'Susceptibles $s(t)$', r'Infecciosos $i(t)$', r'Recuperados $r(t)$']
cols   = [BLUE, RED, GREEN]

for j, (ax, title, col) in enumerate(zip(axes, titles, cols)):
    ax.plot(tf_arr, xf[:, j], '--', color=GRAY, lw=2.0, label='Sin control')
    ax.plot(tc,     xc[:, j], '-',  color=col,  lw=2.0, label='Con control')
    if j == 1:   # Marcar picos en el panel de infecciosos
        ax.axvline(t_free_peak, color=GRAY, ls=':', lw=1.2, alpha=0.8)
        ax.axvline(t_ctrl_peak, color=RED,  ls=':', lw=1.2, alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel('Tiempo (días)')
    ax.set_ylabel('Proporción de la población')
    ax.legend()
    ax.set_xlim(0, TF)
    ax.set_ylim(0, 1)

fig.suptitle(
    f'Dinámica libre vs. controlada  ($\\mathcal{{R}}_0={R0:.2f}$, '
    f'$A={BASE["A"]}$, $B={BASE["B1"]}$)',
    fontsize=12, y=1.01
)
fig.tight_layout()
fig.savefig('figures/fig1_libre_vs_ctrl.pdf', bbox_inches='tight')
plt.close(fig)
print("\nFig. 1 guardada.")

# =============================================================================
# FIGURA 2: Controles óptimos u1*(t) y u2*(t)
# =============================================================================

fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))

for ax, u, col, title, u_max in zip(
    axes,
    [u1c, u2c],
    [BLUE, RED],
    [r'Vacunación $u_1^*(t)$', r'Tratamiento $u_2^*(t)$'],
    [BASE['u1_max'], BASE['u2_max']]
):
    ax.plot(tc, u, color=col, lw=2.0)
    ax.axhline(u_max, color=col, lw=1.0, ls='--', alpha=0.6,
               label=f'$u^{{\\max}} = {u_max}$')
    ax.fill_between(tc, u, alpha=0.15, color=col)
    ax.set_title(title)
    ax.set_xlabel('Tiempo (días)')
    ax.set_ylabel('Intensidad del control')
    ax.set_xlim(0, TF)
    ax.set_ylim(0, u_max * 1.20)
    ax.legend()

fig.suptitle('Controles óptimos en función del tiempo', fontsize=12, y=1.01)
fig.tight_layout()
fig.savefig('figures/fig2_controles.pdf', bbox_inches='tight')
plt.close(fig)
print("Fig. 2 guardada.")

# =============================================================================
# FIGURA 3: Variables adjuntas p1, p2, p3
# =============================================================================

adj_labels = [
    r'$p_1(t)$: precio sombra de $s$',
    r'$p_2(t)$: precio sombra de $i$',
    r'$p_3(t)$: precio sombra de $r$',
]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))

for j, (ax, label, col) in enumerate(zip(axes, adj_labels, [BLUE, RED, GREEN])):
    ax.plot(tc, lamc[:, j], color=col, lw=2.0)
    ax.axhline(0, color='k', lw=0.8, alpha=0.5)
    ax.fill_between(tc, lamc[:, j], 0,
                    where=(lamc[:, j] < 0), alpha=0.12, color=col)
    ax.set_title(label)
    ax.set_xlabel('Tiempo (días)')
    ax.set_ylabel('Valor')
    ax.set_xlim(0, TF)

fig.suptitle(
    r'Variables adjuntas ($p_j = -\partial V/\partial x_j$, condición terminal $p(t_f)=0$)',
    fontsize=12, y=1.01
)
fig.tight_layout()
fig.savefig('figures/fig3_adjuntas.pdf', bbox_inches='tight')
plt.close(fig)
print("Fig. 3 guardada.")

# =============================================================================
# FIGURA 4: Sensibilidad respecto a B
# =============================================================================

B_cols  = ['#a50026', '#d73027', '#4575b4', '#313695']
B_names = ['$B=5$', '$B=30$', '$B=100$', '$B=300$']

fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))

# Infecciosos
ax = axes[0]
ax.plot(tf_arr, xf[:, 1], '--', color=GRAY, lw=1.8, label='Sin control', zorder=1)
for B, col, name in zip(B_vals, B_cols, B_names):
    res = results_B[B]
    ax.plot(res['t'], res['x'][:, 1], color=col, lw=1.8, label=name)
ax.set_title(r'Infecciosos $i(t)$')
ax.set_xlabel('Tiempo (días)')
ax.set_ylabel('Proporción de la población')
ax.set_xlim(0, TF)
ax.legend(fontsize=9.0)

# Vacunación
ax = axes[1]
for B, col, name in zip(B_vals, B_cols, B_names):
    res = results_B[B]
    ax.plot(res['t'], res['u1'], color=col, lw=1.8, label=name)
ax.set_title(r'Control de vacunación $u_1^*(t)$')
ax.set_xlabel('Tiempo (días)')
ax.set_ylabel('Intensidad del control')
ax.set_xlim(0, TF)
ax.legend(fontsize=9.0)

# Tratamiento
ax = axes[2]
for B, col, name in zip(B_vals, B_cols, B_names):
    res = results_B[B]
    ax.plot(res['t'], res['u2'], color=col, lw=1.8, label=name)
ax.set_title(r'Control de tratamiento $u_2^*(t)$')
ax.set_xlabel('Tiempo (días)')
ax.set_ylabel('Intensidad del control')
ax.set_xlim(0, TF)
ax.legend(fontsize=9.0)

fig.suptitle(
    r'Sensibilidad respecto al coste de control $B_1 = B_2$  ($A=3$ fijo)',
    fontsize=12, y=1.01
)
fig.tight_layout()
fig.savefig('figures/fig4_sensib_B.pdf', bbox_inches='tight')
plt.close(fig)
print("Fig. 4 guardada.")

# =============================================================================
# FIGURA 5: Sensibilidad respecto a A
# =============================================================================

A_cols  = ['#313695', '#4575b4', '#d73027', '#a50026']
A_names = ['$A=0.5$', '$A=3$', '$A=10$', '$A=30$']

fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))

ax = axes[0]
ax.plot(tf_arr, xf[:, 1], '--', color=GRAY, lw=1.8, label='Sin control', zorder=1)
for A, col, name in zip(A_vals, A_cols, A_names):
    res = results_A[A]
    ax.plot(res['t'], res['x'][:, 1], color=col, lw=1.8, label=name)
ax.set_title(r'Infecciosos $i(t)$')
ax.set_xlabel('Tiempo (días)')
ax.set_ylabel('Proporción de la población')
ax.set_xlim(0, TF)
ax.legend(fontsize=9.0)

ax = axes[1]
for A, col, name in zip(A_vals, A_cols, A_names):
    res = results_A[A]
    ax.plot(res['t'], res['u1'], color=col, lw=1.8, label=name)
ax.set_title(r'Control de vacunación $u_1^*(t)$')
ax.set_xlabel('Tiempo (días)')
ax.set_ylabel('Intensidad del control')
ax.set_xlim(0, TF)
ax.legend(fontsize=9.0)

ax = axes[2]
for A, col, name in zip(A_vals, A_cols, A_names):
    res = results_A[A]
    ax.plot(res['t'], res['u2'], color=col, lw=1.8, label=name)
ax.set_title(r'Control de tratamiento $u_2^*(t)$')
ax.set_xlabel('Tiempo (días)')
ax.set_ylabel('Intensidad del control')
ax.set_xlim(0, TF)
ax.legend(fontsize=9.0)

fig.suptitle(
    r'Sensibilidad respecto al peso sanitario $A$  ($B_1=B_2=30$ fijo)',
    fontsize=12, y=1.01
)
fig.tight_layout()
fig.savefig('figures/fig5_sensib_A.pdf', bbox_inches='tight')
plt.close(fig)
print("Fig. 5 guardada.")

# =============================================================================
# FIGURA 6: Retrato de fase en el plano (s, i)
# =============================================================================

fig, ax = plt.subplots(figsize=(5.5, 5.0))

ax.plot(xf[:, 0], xf[:, 1], '--', color=GRAY, lw=2.0, label='Sin control')
ax.plot(xc[:, 0], xc[:, 1], '-',  color=RED,  lw=2.0, label='Con control')

# Marcadores de condición inicial y final
ax.plot(X0[0], X0[1], 'o', color='k', ms=7, zorder=5, label='Cond. inicial')
ax.plot(xf[-1, 0], xf[-1, 1], 's', color=GRAY, ms=7, zorder=5, label='Final libre')
ax.plot(xc[-1, 0], xc[-1, 1], 's', color=RED,  ms=7, zorder=5, label='Final ctrl.')

# Nulclina di/dt = 0: s = (gamma+mu)/beta = 1/R0
s_null = (PARAMS['gamma'] + PARAMS['mu']) / PARAMS['beta']
ax.axvline(s_null, color='purple', lw=1.2, ls=':',
           alpha=0.7, label=r'$s^* = 1/\mathcal{R}_0$')

# Flechas de dirección en la trayectoria
for traj, col, k1, k2 in [(xf, GRAY, 50, 65), (xc, RED, 10, 18)]:
    ax.annotate(
        '', xy=(traj[k2, 0], traj[k2, 1]), xytext=(traj[k1, 0], traj[k1, 1]),
        arrowprops=dict(arrowstyle='->', color=col, lw=1.5)
    )

ax.set_xlabel(r'Susceptibles $s(t)$')
ax.set_ylabel(r'Infecciosos $i(t)$')
ax.set_title(r'Retrato de fase en el plano $(s,\, i)$')
ax.set_xlim(0, 1)
ax.set_ylim(0, 0.42)
ax.legend(fontsize=9.0)
fig.tight_layout()
fig.savefig('figures/fig6_fase.pdf', bbox_inches='tight')
plt.close(fig)
print("Fig. 6 guardada.")

# =============================================================================
# FIGURA 7: Número básico de reproducción efectivo R_ef(t)
# =============================================================================

beta  = PARAMS['beta']
gamma = PARAMS['gamma']
mu    = PARAMS['mu']

R_free = beta * xf[:, 0] / (gamma + mu)
R_ctrl = beta * xc[:, 0] / (gamma + mu + u2c)

fig, ax = plt.subplots(figsize=(7.5, 4.0))

ax.plot(tf_arr, R_free, '--', color=GRAY, lw=2.0,
        label=r'$\mathcal{R}_{\mathrm{ef}}(t)$ libre')
ax.plot(tc,     R_ctrl, '-',  color=BLUE, lw=2.0,
        label=r'$\mathcal{R}_{\mathrm{ef}}(t)$ con control')
ax.axhline(1.0, color='k', lw=1.2, ls='-.', alpha=0.7,
           label=r'Umbral $\mathcal{R}_{\mathrm{ef}} = 1$')

# Zonas coloreadas
ax.fill_between(tc, R_ctrl, 1.0, where=(R_ctrl < 1.0),
                alpha=0.15, color='green', label='Régimen de extinción')
ax.fill_between(tc, R_ctrl, 1.0, where=(R_ctrl > 1.0),
                alpha=0.10, color='red',   label='Régimen de crecimiento')

ax.set_xlabel('Tiempo (días)')
ax.set_ylabel(r'$\mathcal{R}_{\mathrm{ef}}(t)$')
ax.set_title(
    r'Número básico de reproducción efectivo '
    r'$\mathcal{R}_{\mathrm{ef}}(t) = \beta s(t) / (\gamma + \mu + u_2^*(t))$'
)
ax.set_xlim(0, TF)
ax.legend(fontsize=9.0)
fig.tight_layout()
fig.savefig('figures/fig7_Reff.pdf', bbox_inches='tight')
plt.close(fig)
print("Fig. 7 guardada.")

# =============================================================================
# FIGURA 8: Coste acumulado y reducción relativa de infectados
# =============================================================================

dt_f = tf_arr[1] - tf_arr[0]
dt_c = tc[1] - tc[0]

# Coste sin control: solo término sanitario (u = 0 => cuadráticos = 0)
J_free = np.cumsum(BASE['A'] * xf[:, 1]) * dt_f

# Coste con control: término sanitario + cuadráticos
J_ctrl = np.cumsum(
    BASE['A'] * xc[:, 1]
    + 0.5 * BASE['B1'] * u1c ** 2
    + 0.5 * BASE['B2'] * u2c ** 2
) * dt_c

cost_saving = (1.0 - J_ctrl[-1] / J_free[-1]) * 100.0
print(f"\nAhorro en coste acumulado: {cost_saving:.1f}%")

# Reducción relativa de infecciosos
reduction = 100.0 * (xf[:, 1] - xc[:, 1]) / (xf[:, 1] + 1e-14)
reduction  = np.clip(reduction, 0.0, 100.0)

fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))

ax = axes[0]
ax.plot(tf_arr, J_free, '--', color=GRAY, lw=2.0, label='Sin control')
ax.plot(tc,     J_ctrl, '-',  color=BLUE, lw=2.0, label='Con control')
ax.fill_between(tc, J_ctrl, J_free[: len(J_ctrl)],
                alpha=0.13, color=BLUE, label='Ahorro acumulado')
ax.set_title('Coste acumulado $J(t)$')
ax.set_xlabel('Tiempo (días)')
ax.set_ylabel('Coste acumulado')
ax.set_xlim(0, TF)
ax.legend()

ax = axes[1]
ax.plot(tc, reduction, color=RED, lw=2.0)
ax.fill_between(tc, reduction, alpha=0.15, color=RED)
ax.set_title(r'Reducción relativa de infectados (%)')
ax.set_xlabel('Tiempo (días)')
ax.set_ylabel(r'$(i_{\rm libre} - i_{\rm ctrl}) / i_{\rm libre}$ (%)')
ax.set_xlim(0, TF)
ax.set_ylim(0, 105)

fig.suptitle(
    f'Rendimiento del control óptimo  (ahorro en J = {cost_saving:.1f}%)',
    fontsize=12, y=1.01
)
fig.tight_layout()
fig.savefig('figures/fig8_coste.pdf', bbox_inches='tight')
plt.close(fig)
print("Fig. 8 guardada.")

print("\n✓ Todas las figuras guardadas en la carpeta 'figures/'.")
