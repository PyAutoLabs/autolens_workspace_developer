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

# Mesh adapted to one band or to every band

`combined_mesh_comparison.py` compares joint fits whose mesh adapts to the source in the reference band (today's default) with fits whose mesh adapts to the source in every band (`adapt_images_list_from(combine_bands=True)`, PyAutoGalaxy#911). Its docstring describes the data, arms and method.

```bash
python joint_inversion/combined_mesh_comparison.py --seeds 1 2 3 4 5 6 7 8 --processes 4
python joint_inversion/combined_mesh_comparison.py --seeds 1 2 3 --processes 4 --coupled --label coupled
python joint_inversion/combined_mesh_comparison.py --summary main coupled
```

Each command takes three to four minutes on 4 cores.

## Results, 2026-12-23

Simulated F814W (reference) and F160W, 500 mesh pixels, 8 noise seeds, bands independent, `AdaptSplit` optimized in every fit, at the true lens model. Differences in log evidence are against the reference mesh of the same seed: the mean, with the range over seeds in brackets.

| Source | Arm | F814W | F160W |
|---|---|---|---|
| `profiling`: F160W a smaller copy of F814W | control: reference mesh redrawn from new noise | -8 (-65 to 97) | -16 (-73 to 29) |
| | combined mesh | -7 (-61 to 130) | -2 (-30 to 22) |
| | combined mesh and regularization images | -7 (-61 to 130) | -2 (-30 to 22) |
| `red_clump`: a clump only F160W sees | control: reference mesh redrawn from new noise | -8 (-65 to 97) | 149 (-565 to 990) |
| | combined mesh | 1 (-56 to 108) | 1843 (1203 to 2379) |
| | combined mesh and regularization images | -11 (-69 to 96) | 1698 (1065 to 2246) |

- **Red clump.** The combined mesh puts 18 to 25 mesh points on light only F160W sees, instead of 0 or 1. In the F160W pixels there, the median chi-squared per pixel falls from 120 to 2.2. That is still above 1, so the clump is not fully resolved with 500 pixels.
- **Similar sources.** No loss or gain is seen beyond the scatter of redrawing the mesh.
- **Regularization images.** Adapting each band's regularization to both bands is worse than to its own image on the red clump, in both bands and every seed (by 107 to 196 in F160W and 11 to 15 in F814W). It makes no difference on the other source.
- **Colour regularization** (3 seeds). The gain of the combined mesh is within 20 of its value for independent bands.

What this does not test: a lens model which is being fitted, more than two bands, other mesh sizes, or other bands with residual lens light, which would attract mesh points. The best `signal_scale` is at its lower limit of 0.001 in 126 of the 128 fits of a band, where the regularization depends only weakly on its image. The F814W data of the two sources are the same, so their F814W rows are not independent.
