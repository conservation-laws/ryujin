Barotropic Euler equations at all Mach numbers: reproducibility
==============================================================

Parameter files for the numerical results of

> [2026-PGM] D. C. Pecoraro, J.-L. Guermond, M. Maier. An asymptotic
> preserving IMEX finite element method for the barotropic Euler equations
> at all Mach numbers. Preprint, 2026.
> [arXiv:2612.29640](https://arxiv.org/abs/2612.29640)

Each file is named after the section of the paper. Its header names the
figure or table and lists the parameters to change for the other variants.
Run a single configuration with

```
ryujin 2026-PGM-5.4-degond_riemann.prm
```

Use a build with `NUMBER=double`. Section, figure and table numbers refer to
version 1 of the arXiv preprint.

Contents
--------

| File                                              | Paper                     | Problem                                                  |
| ------------------------------------------------- | ------------------------- | -------------------------------------------------------- |
| `2026-PGM-5.1-isentropic_vortex.prm`              | [2026-PGM] Fig. 5.1       | Isentropic vortex, a_max study                           |
| `2026-PGM-5.2-riemann_problem.prm`                | [2026-PGM] Fig. 5.2       | Compressible Riemann problem, epsilon = 1                |
| `2026-PGM-5.2-riemann_problem-reference.prm`      | [2026-PGM] Fig. 5.2       | Same, fully explicit reference                           |
| `2026-PGM-5.3-2d_riemann_problem.prm`             | [2026-PGM] Fig. 5.3       | 2D Compressible Riemann problem, epsilon = 1             |
| `2026-PGM-5.3-2d_riemann_problem-reference.prm`   | [2026-PGM] Fig. 5.3       | Same, fully explicit reference                           |
| `2026-PGM-5.4-degond_riemann.prm`                 | [2026-PGM] Fig. 5.4       | Riemann problem of Degond and Tang                       |
| `2026-PGM-5.4-degond_riemann-reference.prm`       | [2026-PGM] Fig. 5.4       | Same, fully explicit reference                           |
| `2026-PGM-5.4-degond_riemann-time_step.prm`       | [2026-PGM] Table 5.2      | Initial time step sizes against the explicit scheme      |
| `2026-PGM-5.5-acoustic_vortex.prm`                | [2026-PGM] Table 5.3, Fig. 5.5 | Acoustic pulse crossing a Gresho vortex             |
| `2026-PGM-5.6-radial_implosion.prm`               | [2026-PGM] Fig. 5.6       | Radial implosion at various Mach numbers                 |
| `2026-PGM-5.6-radial_implosion-reference.prm`     | [2026-PGM] Fig. 5.6       | Same, fully explicit reference. Fine mesh.               |
| `2026-PGM-5.6-radial_implosion-reference-time_steps.prm` | [2026-PGM] Sec. 5.6 | Same, number of time steps of the explicit scheme |
| `2026-PGM-run.py`                                 | all                       | Runs all variants and writes the data files of the figures |

Running all variants
--------------------

`2026-PGM-run.py` runs all variants and writes the data files of the figures
and tables:

```
python3 2026-PGM-run.py --ryujin /path/to/ryujin --cores 256 \
    --rundir runs --output results all
```

Replace `all` by one or more of `vortex`, `riemann`, `2d_riemann`, `degond`,
`time_step`, `acoustic`, `implosion` to run a subset. Finished runs are
skipped on restart. `--dry-run` lists the runs, `--postprocess` only rewrites
the data files. See `--help` for all options and the output files.
