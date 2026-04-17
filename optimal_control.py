"""
optimal_control.py
==================
Implementación del algoritmo progresivo-regresivo (forward-backward sweep)
para resolver el problema de control óptimo sobre el modelo SIRS.

El algoritmo resuelve el problema de contorno de dos puntos (TPBVP) formado por:
  - Sistema de estado: condición inicial x(0) = x0
  - Sistema adjunto:   condición terminal p(tf) = 0
  - Controles óptimos: u_j* = clip( (p3-p_j)*x_j / B_j , 0, u_j^max )

Referencia: Lenhart & Workman (2007), Cap. 3-4.
"""

import numpy as np
from sirs_model import state_rhs, adjoint_rhs, optimal_controls, rk4_step


def forward_sweep(
    t: np.ndarray,
    x0: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    params: dict
) -> np.ndarray:
    """
    Integración progresiva de las ecuaciones de estado mediante RK4.

    Integra el sistema SIRS controlado hacia adelante desde t=0 hasta t=tf,
    usando los controles actuales u1, u2 (arrays discretizados en los mismos
    nodos que t).

    Parámetros
    ----------
    t : array de forma (N,)
        Nodos de discretización temporal.
    x0 : array de forma (3,)
        Condición inicial (s0, i0, r0).
    u1, u2 : arrays de forma (N,)
        Controles actuales en cada nodo.
    params : dict
        Parámetros del modelo (beta, gamma, mu, omega).

    Devuelve
    --------
    x : array de forma (N, 3)
        Trayectoria de estado (s, i, r) en cada nodo.
    """
    N = len(t)
    dt = t[1] - t[0]
    x = np.zeros((N, 3))
    x[0] = x0

    for k in range(N - 1):
        # Usamos la media de los controles en los dos extremos del intervalo
        # para mejorar la precisión (trapezoidal en la aproximación de u)
        u1_mid = 0.5 * (u1[k] + u1[k + 1])
        u2_mid = 0.5 * (u2[k] + u2[k + 1])

        def f(xv):
            return state_rhs(xv, u1_mid, u2_mid, params)

        x[k + 1] = np.clip(rk4_step(f, x[k], dt), 0.0, 1.0)

    return x


def backward_sweep(
    t: np.ndarray,
    x: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    params: dict,
    A: float
) -> np.ndarray:
    """
    Integración regresiva de las ecuaciones adjuntas mediante RK4.

    Integra el sistema adjunto hacia atrás desde t=tf (con lam(tf)=0)
    hasta t=0, usando la trayectoria de estado y los controles actuales.

    Parámetros
    ----------
    t : array de forma (N,)
        Nodos de discretización temporal.
    x : array de forma (N, 3)
        Trayectoria de estado obtenida en el paso progresivo.
    u1, u2 : arrays de forma (N,)
        Controles actuales.
    params : dict
        Parámetros del modelo.
    A : float
        Peso sanitario del funcional de coste.

    Devuelve
    --------
    lam : array de forma (N, 3)
        Variables adjuntas (p1, p2, p3) en cada nodo.
        Todas son no positivas con la convención H = -L + p^T f.
    """
    N = len(t)
    dt = t[1] - t[0]
    lam = np.zeros((N, 3))
    # Condición de transversalidad: lam(tf) = nabla_x Phi(x(tf)) = 0
    # (no hay coste terminal en el funcional)

    for k in range(N - 2, -1, -1):
        # Estado y control promediados entre nodos k y k+1
        sm = 0.5 * (x[k, 0] + x[k + 1, 0])
        im = 0.5 * (x[k, 1] + x[k + 1, 1])
        rm = 0.5 * (x[k, 2] + x[k + 1, 2])
        u1m = 0.5 * (u1[k] + u1[k + 1])
        u2m = 0.5 * (u2[k] + u2[k + 1])

        # RK4 hacia atrás: el signo del paso es -dt
        def g(lv):
            return adjoint_rhs(lv, sm, im, rm, u1m, u2m, params, A)

        lam[k] = rk4_step(g, lam[k + 1], -dt)

    return lam


def forward_backward_sweep(
    params: dict,
    ctrl: dict,
    x0: np.ndarray,
    tf: float,
    N: int = 500,
    tol: float = 5e-6,
    max_iter: int = 2000,
    alpha: float = 0.08,
    verbose: bool = True
) -> dict:
    """
    Algoritmo progresivo-regresivo para el control óptimo del modelo SIRS.

    En cada iteración:
      1. Integra el sistema de estado hacia adelante con los controles actuales.
      2. Integra el sistema adjunto hacia atrás con el estado y controles actuales.
      3. Calcula los nuevos controles óptimos u^{k+1}_raw mediante las fórmulas
         de caracterización y los proyecta sobre el conjunto admisible.
      4. Convexifica: u^{k+1} = (1-alpha)*u^k + alpha*u^{k+1}_raw.
      5. Comprueba la convergencia.

    El factor de relajación alpha < 1 garantiza la estabilidad del esquema
    iterativo amortiguando las oscilaciones del punto fijo. Valores pequeños
    (0.05-0.15) son necesarios para sistemas fuertemente no lineales.

    Parámetros
    ----------
    params : dict
        Parámetros del modelo: 'beta', 'gamma', 'mu', 'omega'.
    ctrl : dict
        Parámetros de control: 'A', 'B1', 'B2', 'u1_max', 'u2_max'.
    x0 : array de forma (3,)
        Condición inicial (s0, i0, r0). Debe satisfacer s0+i0+r0=1, x0 >= 0.
    tf : float
        Horizonte temporal (días).
    N : int
        Número de nodos de discretización temporal.
    tol : float
        Tolerancia de convergencia (norma sup del cambio de control).
    max_iter : int
        Número máximo de iteraciones.
    alpha : float
        Factor de relajación en (0, 1]. Valores pequeños dan más estabilidad.
    verbose : bool
        Si True, imprime información de convergencia.

    Devuelve
    --------
    dict con claves:
        't'    : array (N,) — nodos temporales
        'x'    : array (N,3) — trayectoria óptima (s*, i*, r*)
        'lam'  : array (N,3) — variables adjuntas (p1, p2, p3)
        'u1'   : array (N,) — control óptimo de vacunación
        'u2'   : array (N,) — control óptimo de tratamiento
        'iters': int — número de iteraciones hasta convergencia
        'conv' : float — error de convergencia final
    """
    t = np.linspace(0.0, tf, N)

    # Inicialización: controles nulos
    u1 = np.zeros(N)
    u2 = np.zeros(N)

    # Mejor solución encontrada hasta ahora (por si no converge)
    best_conv = np.inf
    best_x = np.zeros((N, 3))
    best_lam = np.zeros((N, 3))
    best_u1 = u1.copy()
    best_u2 = u2.copy()

    for it in range(max_iter):
        u1_old = u1.copy()
        u2_old = u2.copy()

        # ── Paso progresivo ───────────────────────────────────────────────
        x = forward_sweep(t, x0, u1, u2, params)

        # ── Paso regresivo ────────────────────────────────────────────────
        lam = backward_sweep(t, x, u1, u2, params, ctrl['A'])

        # ── Nuevos controles (fórmula de caracterización + proyección) ────
        u1_new, u2_new = optimal_controls(x[:, 0], x[:, 1], lam, ctrl)

        # ── Convexificación ───────────────────────────────────────────────
        u1 = (1.0 - alpha) * u1_old + alpha * u1_new
        u2 = (1.0 - alpha) * u2_old + alpha * u2_new

        # ── Criterio de convergencia ──────────────────────────────────────
        conv = max(
            np.max(np.abs(u1 - u1_old)),
            np.max(np.abs(u2 - u2_old))
        )

        # Guardar mejor solución
        if conv < best_conv:
            best_conv = conv
            best_x   = x.copy()
            best_lam = lam.copy()
            best_u1  = u1.copy()
            best_u2  = u2.copy()

        if conv < tol:
            if verbose:
                print(f"  Convergencia alcanzada en iteración {it + 1}  "
                      f"(error = {conv:.2e})")
            return {
                't': t, 'x': x, 'lam': lam, 'u1': u1, 'u2': u2,
                'iters': it + 1, 'conv': conv
            }

    # Si no converge, devolvemos la mejor solución encontrada
    if verbose:
        print(f"  Máximo de iteraciones ({max_iter}) alcanzado.  "
              f"Mejor error = {best_conv:.2e}")
    return {
        't': t, 'x': best_x, 'lam': best_lam, 'u1': best_u1, 'u2': best_u2,
        'iters': max_iter, 'conv': best_conv
    }


def free_dynamics(
    params: dict,
    x0: np.ndarray,
    tf: float,
    N: int = 500
) -> dict:
    """
    Integra la dinámica libre del modelo SIRS (u1 = u2 = 0) mediante RK4.

    Parámetros
    ----------
    params : dict
        Parámetros del modelo.
    x0 : array de forma (3,)
        Condición inicial.
    tf : float
        Horizonte temporal.
    N : int
        Número de nodos.

    Devuelve
    --------
    dict con claves 't' y 'x'.
    """
    t = np.linspace(0.0, tf, N)
    dt = t[1] - t[0]
    x = np.zeros((N, 3))
    x[0] = x0

    for k in range(N - 1):
        def f(xv):
            return state_rhs(xv, 0.0, 0.0, params)
        x[k + 1] = np.clip(rk4_step(f, x[k], dt), 0.0, 1.0)

    return {'t': t, 'x': x}
