# Joint inversion

`coupled_solve_timing.py` times the linear algebra of a joint inversion whose wavelength bands are coupled by a colour
regularization, against the same bands solved independently. Run it from the root of the repository:

```bash
python joint_inversion/coupled_solve_timing.py --bands 2 4 --pixels 300 600 --backend numpy jax
```

Results are written to `joint_inversion/results/<label>.json`. Its docstring says what is and is not timed.

## Laptop, 2026-12-22

Median seconds per call in NumPy on one core, with the slowdown against independent bands. The colour coefficient is 1.

| Bands x pixels | Independent | Coupled | Slowdown |
|---|---|---|---|
| 2 x 315 | 0.017 | 0.091 | 5 |
| 4 x 315 | 0.055 | 0.61 | 11 |
| 2 x 599 | 0.079 | 0.39 | 5 |
| 4 x 599 | 0.29 | 6.2 | 22 |

JAX on the CPU took 1.4 to 6 times as long as NumPy for the coupled solve. The laptop was busy with other work, so single numbers are uncertain by a factor of two or so; the growth with the number of bands is not in doubt. Extrapolated with the cube of the size, 9 bands of 1250 pixels would take about ten minutes per call on one core. This has not been run, nor has a GPU.
