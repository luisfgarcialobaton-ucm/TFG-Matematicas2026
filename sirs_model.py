"""
sirs_model.py
=============
Ecuaciones del modelo SIRS controlado y de su sistema adjunto.

Modelo SIRS con dos controles (Capítulo 3 del TFG):
  - u1(t): tasa de vacunación  (flujo S -> R)
  - u2(t): tasa de tratamiento adicional (flujo acelerado I -> R)

Sistema de estado controlado:
  ds/dt = mu - (beta*i + mu + u1)*s + omega*r
  di/dt = beta*s*i - (gamma + mu + u2)*i
  dr/dt = (gamma + u2)*i - (mu + omega)*r + u1*s

Funcional de coste (forma de Lagrange, sin coste terminal):
  J(u1, u2) = integral_0^{tf} [ A*i + B1/2 * u1^2 + B2/2 * u2^2 ] dt

Hamiltoniano (convención H = -L + p^T f, maximización):
  H = -A*i - B1/2*u1^2 - B2/2*u2^2
      + p1 * [mu - (beta*i + mu + u1)*s + omega*r]
      + p2 * [beta*s*i - (gamma + mu + u2)*i]
      + p3 * [(gamma + u2)*i - (mu + omega)*r + u1*s]

Controles óptimos (condición dH/du_j = 0, proyectada sobre el admisible):
  u1* = clip( (p3 - p1)*s / B1 , 0, u1_max )
  u2* = clip( (p3 - p2)*i / B2 , 0, u2_max )

Sistema adjunto (dp/dt = -dH/dx, integrado hacia atrás desde p(tf)=0):
  dp1/dt =  p1*(beta*i + mu + u1) - p2*beta*i - p3*u1
  dp2/dt =  A + p1*beta*s - p2*(beta*s - gamma - mu - u2) - p3*(gamma + u2)
  dp3/dt = -p1*omega + p3*(mu + omega)
"""

import numpy as np


# ---------------------------------------------------------------------------
# Sistema de estado
# ---------------------------------------------------------------------------

def state_rhs(x: np.ndarray, u1: float, u2: float, p: dict) -> np.ndarray:
    """
    Campo vectorial del sistema SIRS controlado.

    Parámetros
    ----------
    x : array de forma (3,)
        Estado del sistema (s, i, r).
    u1 : float
        Control de vacunación en el instante actual.
    u2 : float
        Control de tratamiento en el instante actual.
    p : dict
        Diccionario de parámetros con claves 'beta', 'gamma', 'mu', 'omega'.

    Devuelve
    --------
    array de forma (3,)
        (ds/dt, di/dt, dr/dt).
    """
    s, i, r = x
    beta, gamma, mu, omega = p['beta'], p['gamma'], p['mu'], p['omega']

    ds = mu - (beta * i + mu + u1) * s + omega * r
    di = beta * s * i - (gamma + mu + u2) * i
    dr = (gamma + u2) * i - (mu + omega) * r + u1 * s

    return np.array([ds, di, dr])


def free_state_rhs(x: np.ndarray, p: dict) -> np.ndarray:
    """Campo vectorial del sistema SIRS libre (u1 = u2 = 0)."""
    return state_rhs(x, 0.0, 0.0, p)


# ---------------------------------------------------------------------------
# Sistema adjunto
# ---------------------------------------------------------------------------

def adjoint_rhs(
    lam: np.ndarray,
    s: float, i: float, r: float,
    u1: float, u2: float,
    p: dict,
    A: float
) -> np.ndarray:
    """
    Campo vectorial del sistema adjunto: dp/dt = -dH/dx.

    Con la convención H = -L + p^T f (maximización), se tiene
    p_j(t) = -dV/dx_j, donde V es la función de valor (coste óptimo restante).
    Todas las variables adjuntas son no positivas.

    Parámetros
    ----------
    lam : array de forma (3,)
        Variables adjuntas (p1, p2, p3) en el instante actual.
    s, i, r : float
        Estado en el instante actual.
    u1, u2 : float
        Controles en el instante actual.
    p : dict
        Parámetros del modelo.
    A : float
        Peso sanitario del funcional de coste.

    Devuelve
    --------
    array de forma (3,)
        (dp1/dt, dp2/dt, dp3/dt).
    """
    l1, l2, l3 = lam
    beta, gamma, mu, omega = p['beta'], p['gamma'], p['mu'], p['omega']

    dl1 = l1 * (beta * i + mu + u1) - l2 * beta * i - l3 * u1
    dl2 = (A
           + l1 * beta * s
           - l2 * (beta * s - gamma - mu - u2)
           - l3 * (gamma + u2))
    dl3 = -l1 * omega + l3 * (mu + omega)

    return np.array([dl1, dl2, dl3])


# ---------------------------------------------------------------------------
# Controles óptimos
# ---------------------------------------------------------------------------

def optimal_controls(
    s: np.ndarray, i: np.ndarray,
    lam: np.ndarray,
    ctrl: dict
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula los controles óptimos en un array de instantes de tiempo.

    Aplica la condición de optimalidad dH/du_j = 0 y proyecta sobre el
    conjunto admisible [0, u_j^max] mediante la función clip.

    Parámetros
    ----------
    s : array de forma (N,)
        Fracción de susceptibles en cada instante.
    i : array de forma (N,)
        Fracción de infecciosos en cada instante.
    lam : array de forma (N, 3)
        Variables adjuntas en cada instante.
    ctrl : dict
        Diccionario con claves 'B1', 'B2', 'u1_max', 'u2_max'.

    Devuelve
    --------
    u1, u2 : arrays de forma (N,)
        Controles óptimos proyectados sobre el conjunto admisible.
    """
    B1, B2 = ctrl['B1'], ctrl['B2']
    u1_max, u2_max = ctrl['u1_max'], ctrl['u2_max']

    # Fórmula sin restricción: vértice de la parábola cóncava en u_j
    u1_raw = (lam[:, 2] - lam[:, 0]) * s / B1
    u2_raw = (lam[:, 2] - lam[:, 1]) * i / B2

    # Proyección sobre [0, u_j^max]
    u1 = np.clip(u1_raw, 0.0, u1_max)
    u2 = np.clip(u2_raw, 0.0, u2_max)

    return u1, u2


# ---------------------------------------------------------------------------
# Integrador RK4 vectorizado
# ---------------------------------------------------------------------------

def rk4_step(
    f,
    x: np.ndarray,
    dt: float,
    *args
) -> np.ndarray:
    """
    Un paso del método de Runge-Kutta de orden 4.

    Parámetros
    ----------
    f : callable
        Campo vectorial f(x, *args).
    x : array
        Estado actual.
    dt : float
        Paso de tiempo.
    *args :
        Argumentos adicionales para f.

    Devuelve
    --------
    array
        Estado en el instante siguiente x + dt/6*(k1 + 2k2 + 2k3 + k4).
    """
    k1 = f(x, *args)
    k2 = f(x + 0.5 * dt * k1, *args)
    k3 = f(x + 0.5 * dt * k2, *args)
    k4 = f(x + dt * k3, *args)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
