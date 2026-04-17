# Simulación numérica del control óptimo sobre el modelo SIRS

Código Python asociado al Capítulo 4 del TFG:
**"Modelización matemática y control de enfermedades infecciosas"**
(Luis Fernando García Lobatón, UCM 2026)

## Descripción

Este repositorio implementa el **algoritmo progresivo-regresivo** (*forward-backward sweep*)
para resolver el problema de control óptimo sobre el modelo SIRS con vacunación y
tratamiento, derivado teóricamente en el Capítulo 3 del TFG mediante el Principio del
Máximo de Pontryagin.

### Modelo SIRS controlado

```
ds/dt = mu - (beta*i + mu + u1)*s + omega*r
di/dt = beta*s*i - (gamma + mu + u2)*i
dr/dt = (gamma + u2)*i - (mu + omega)*r + u1*s
```

### Funcional de coste

```
J(u1, u2) = integral_0^tf [ A*i(t) + B1/2 * u1(t)^2 + B2/2 * u2(t)^2 ] dt
```

### Controles óptimos (condición de optimalidad del PMP)

```
u1*(t) = clip( (p3(t) - p1(t)) * s*(t) / B1 ,  0, u1_max )
u2*(t) = clip( (p3(t) - p2(t)) * i*(t) / B2 ,  0, u2_max )
```

### Ecuaciones adjuntas (integradas hacia atrás desde p(tf) = 0)

```
dp1/dt =  p1*(beta*i + mu + u1) - p2*beta*i - p3*u1
dp2/dt =  A + p1*beta*s - p2*(beta*s - gamma - mu - u2) - p3*(gamma + u2)
dp3/dt = -p1*omega + p3*(mu + omega)
```

## Estructura del repositorio

```
.
├── README.md
├── requirements.txt
├── sirs_model.py          # Ecuaciones del sistema y del sistema adjunto
├── optimal_control.py     # Algoritmo forward-backward sweep
├── run_simulations.py     # Script principal: genera todas las figuras
└── figures/               # Carpeta de salida de figuras (creada automáticamente)
    ├── fig1_libre_vs_ctrl.pdf
    ├── fig2_controles.pdf
    ├── fig3_adjuntas.pdf
    ├── fig4_sensib_B.pdf
    ├── fig5_sensib_A.pdf
    ├── fig6_fase.pdf
    ├── fig7_Reff.pdf
    └── fig8_coste.pdf
```

## Instalación

```bash
pip install numpy matplotlib
```

O con el fichero de requisitos:

```bash
pip install -r requirements.txt
```

## Uso

```bash
python run_simulations.py
```

Esto genera las 8 figuras en la carpeta `figures/`. Los parámetros por defecto
reproducen exactamente las figuras del TFG. Para modificarlos, editar el
diccionario `PARAMS` y `BASE` en `run_simulations.py`.

## Parámetros por defecto

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `beta` | 0.35 día⁻¹ | Tasa de transmisión (R₀ ≈ 3.5) |
| `gamma` | 0.10 día⁻¹ | Tasa de recuperación natural |
| `mu` | 1/(70·365) día⁻¹ | Tasa de mortalidad/natalidad |
| `omega` | 1/120 día⁻¹ | Tasa de pérdida de inmunidad |
| `A` | 3.0 | Peso sanitario (coste por infectado) |
| `B1 = B2` | 30.0 | Coste cuadrático de los controles |
| `u1_max` | 0.30 | Capacidad máxima de vacunación |
| `u2_max` | 0.30 | Capacidad máxima de tratamiento |
| `tf` | 200 días | Horizonte temporal |
| `(s0, i0, r0)` | (0.990, 0.008, 0.002) | Condición inicial |

## Referencia bibliográfica

- Lenhart, S. & Workman, J.T. (2007). *Optimal Control Applied to Biological Models*.
  Chapman & Hall/CRC. — Descripción del algoritmo forward-backward sweep.
- Seck, R., Ngom, D., Ivorra, B. & Ramos, A.M. (2022). An optimal control model to
  design strategies for reducing the spread of the Ebola virus disease.
  *Mathematical Biosciences and Engineering*, 19(2), 1746–1774.
