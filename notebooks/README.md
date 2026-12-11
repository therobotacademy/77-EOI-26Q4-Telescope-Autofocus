# Notebooks por hito

Tres notebooks independientes, uno por hito (gate) de las semanas 1–3. Cada uno se abre y ejecuta por separado: busca el repositorio desde la carpeta actual (o desde la variable `TELESCOPE_REPO`) y no depende de los otros.

| Notebook | Hito | Pregunta | Necesita el dataset | Tiempo en 2 núcleos de CPU |
|---|---|---|---|---|
| [`hito1_signo_visible.ipynb`](hito1_signo_visible.ipynb) | 1 | ¿Una sola imagen contiene el signo del desenfoque? | No | unos 10 s |
| [`hito2_baseline_hfr.ipynb`](hito2_baseline_hfr.ipynb) | 2 | ¿Cuánto acierta el método clásico (HFR) en \|Δz\|? | Sí | unos 20 s |
| [`hito3_cnn_vs_hfr.ipynb`](hito3_cnn_vs_hfr.ipynb) | 3 | ¿Una CNN pequeña mide \|Δz\| mejor que el HFR? | Sí, y `weights/` | unos 2,5 min |

## Cómo se trabajan

- Las celdas marcadas con `# TODO` las completa el alumno. Después de cada una hay una celda de comprobación: si no da error, se sigue.
- Cada notebook termina con una celda que indica si el hito está superado y una lista de lo que hay que entregar.
- El hito 2 calcula `HFR_REF`; cópialo en la celda de configuración del hito 3 (por defecto vale 64,9 µm, el valor del [informe 04](../REPORTS/04-hfr-baseline.md)).

## Requisitos

- Python 3 con `numpy`, `matplotlib`, `torch` (basta la versión para CPU) y Jupyter.
- Git LFS con los datos descargados: `git lfs install` y `git lfs pull`. Si `Fourier-optics simulator/defocus_stars_v1.npz` pesa unos 130 bytes, es un puntero y no el dataset; los hitos 2 y 3 se detienen con un aviso.
