# Phase-field fracture of curved unidirectional composite shells

This code computes crack growth in thin, flat or curved plies of a unidirectional fibre composite. It accompanies the
paper "Mechanism-resolved cohesive phase-field fracture of curved unidirectional composite shells" (see
[CITATION.cff](CITATION.cff)). Equation and section numbers in the code refer to that paper.

- The shell is geometrically exact: large displacements and rotations, with the metric through the thickness.
- Three crack fields describe fibre fracture (`f`), matrix opening (`n`) and matrix sliding (`s`). Each has its own
  strength and toughness and a linear cohesive law. Each field varies through the thickness.
- The opening of the notch is prescribed and the load is computed, so that the load may rise and fall.
- Displacements and crack fields are found in turn, with step control, restarts and adaptive choice of the increments.

## Installation

Linux with conda (or mamba):

```
conda env create -f environment.yml
conda activate plyshell
```

`environment.yml` holds the versions that were used for the fracture runs (DOLFINx 0.10, PETSc 3.25.6, MUMPS 5.8.2,
Gmsh 4.15.2). A C compiler is part of the environment, because DOLFINx compiles the equations at the first start.

Run the tests with `python -m pytest tests`. They take about 10 minutes on one core, mostly for this compilation.

## Example

A bar with the fibre strength and toughness of IM7/8552 is pulled until its crack is open (Section 6.2):

```
python run.py cases/bar_im7_f_20.yaml
```

The run takes about 20 seconds on one core. It ends after 237 increments with the message `The stress fell to 0.1 of the strength`
in `results/bar_im7_f_20/status.json`. `results/bar_im7_f_20/cohesive_law.json` compares the computed law with the exact
one: the largest stress is 0.99902 of the strength, the opening differs by at most 0.0092 of the critical opening and
the crack energy by at most 0.0025 of the toughness. `history.csv` agrees with `data/histories/bar_im7_f_20.csv`.

## Use

```
python run.py cases/NAME.yaml [--output DIR] [--mesh FILE]
mpirun -n 10 python run.py cases/NAME.yaml
```

The results go to `results/NAME`: `history.csv` (one row for each accepted increment), `alternations.csv`, the fields
for ParaView (`fields_*.xdmf`), `params.json` and `status.json`. A run that was interrupted continues from its last
accepted increment when it is started again with the same number of processes. `--repartition` prepares it for another number.

**Run time.** The benchmarks, bars and elastic tubes take seconds to minutes. The fracture runs of plies, panels and tubes took
between 1 and 85 hours on 10 to 40 cores. The column `wall_seconds` in `data/histories`
gives the time of each increment.

**Meshes.** The meshes of the fracture runs are in `meshes.zip`, which is attached to the release. Unpack it in this folder and
check it with `sha256sum -c data/meshes.sha256`. `run.py` then uses the stored mesh of a case (`data/meshes.csv`).
Without it the mesh is generated. Gmsh gives the same mesh for the same version and machine; between machines, meshes
with wide bands differed by less than 0.1 % in the number of nodes.

## Contents

| Folder | Content |
|---|---|
| `plyshell/` | the shell model: `kinematics`, `charts` (Section 2), `constitutive`, `material`, `crack_energy`, `forms` (Section 3), `motion`, `damage`, `steps`, `refinement`, `meshing` (Section 4), `fibre_laws` (Section 8.5) |
| `plyshell/problems/` | the studies: benchmarks, bar, strip, tube with a through crack, and the fracture runs |
| `reference3d/` | three-dimensional solid model of the cracked tube (Section 6.3) |
| `cases/` | one file for each run of the paper |
| `data/histories/` | the history of each run |
| `data/cases.csv` | results of the fracture runs of Sections 6.4 to 8.5 |
| `data/figures/` | data of the figures |
| `data/replay/`, `data/openings/` | openings that some runs repeat |
| `figures/` | figure scripts; `python figures/fig03_benchmarks.py` writes to `figures/output/` |
| `tests/` | kinematics, constitutive law, cohesive law, fibre laws, step control, refinement |

## Figures and tables of the paper

The command for a run is `python run.py cases/NAME.yaml`, under `mpirun` for the fracture runs. The history of a run is
`data/histories/NAME.csv`. In the names, `*` stands for all cases that fit.

| Figure or table | Case files | Command | Data file |
|---|---|---|---|
| Fig. 1, model | none | `python figures/fig01_model.py` | none |
| Fig. 2, procedure | none | `python figures/fig02_flowchart.py` | none |
| Fig. 3, benchmarks | `roof_*`, `cylinder_*`, `hemisphere_*`, `cantilever_p2`, `cantilever_p3` | `python figures/fig03_benchmarks.py` | `fig03_shapes.npz`, `fig03_convergence.csv`, `fig03_cantilever.csv` |
| Fig. 4, cohesive law | `bar_*`, `strip_fibre*`, `strip_opening*` | `python figures/fig04_cohesive.py` | `fig04_cohesive.csv`, `fig04_convergence.csv`, `fig04_reference.csv` |
| Section 6.2, crack through the thickness | `uniform_crack` | `python run.py cases/uniform_crack.yaml` | `histories/uniform_crack.csv` |
| Fig. 5, cracked tube | `bulging_*`, `tube_isotropic` | `python figures/fig05_cracktube.py` | `fig05_bulging.csv`, `fig05_growth.csv`, `fig05_reference.csv` |
| Fig. 6, mesh and length | `sen_im7_0`, `sen_im7_45` and their variants `_d2`, `_d3`, `_d6`, `_lengths0.75`; `sen_im7_90`, `sen_im7_90_fibre_length0.75`, `cnt_45_half_steps` | `python figures/fig07_convergence.py` | `fig07_curves.csv`, `cases.csv` |
| Fig. 7, crack paths | `sen_hta_*`, `cnt_0` to `cnt_90` | `python figures/fig08_paths.py` | `fig08_paths.npz` |
| Fig. 8, loads | `cnt_45`, `cnt_45_high_gn`, `cnt_90` | `python figures/fig09_loads.py` | `fig09_cnt45.csv`, `fig09_cnt45_high_gn.csv`, `fig09_cnt90.csv` |
| Fig. 9, fibre angle | `sen_im7_0`, `_15`, `_30`, `_45`, `_60`, `_75`, `_90` | `python figures/fig10_angle.py` | `fig10_curves.csv`, `cases.csv` |
| Fig. 10, bending | `bending_*` | `python figures/fig12_bending.py` | `fig12_history.csv`, `fig12_front.csv`, `fig12_shape.npz` |
| Fig. 11, curvature | `panel_*` | `python figures/fig13_curvature.py` | `fig13_history.csv`, `fig13_shapes.npz` |
| Fig. 12, tube | `tube_r50_*`, `tube_flat_*` | `python figures/fig14_cylinder.py` | `fig14_history.csv`, `fig14_shapes.npz` |
| Fig. 13, fibre laws | `strip_flat_*`, `strip_curved_*`, `sen_im7_90_stiffening` | `python figures/fig15_exchange.py` | `fig15_history.csv` |
| Fig. 14, meshes | the meshes of `sen_im7_45`, `cnt_45`, `bending_h2`, `panel_r25_circumferential`, `tube_r50_90`, `strip_curved_quadratic` | `python figures/figE_meshes.py` | `figE_meshes.npz`, `figE_strip.npz` |
| Table 2, settings | default values of `plyshell/` | none | none |
| Table 3, plies | `plyshell/material.py` | none | none |
| Tables of the loads (Sections 7 and 8.1), of the released shear (Appendix D) and of the runs (Appendix E) | `sen_*`, `cnt_*` and all other fracture runs | the runs above | `cases.csv` |

## Options of the case files

Besides geometry, material and mesh size, the case files use these options. The list of the runs that use an option is
found with `grep -l OPTION cases/*`.

| Option | Meaning |
|---|---|
| `shifter: false` | metric and curvature of the mid-surface at all points through the thickness |
| `stations: 9` | nine Gauss points for each segment through the thickness instead of five |
| `split_thickness_integrals` | one compiled kernel for each segment through the thickness; needed for many levels |
| `lengths` | regularisation lengths of `f`, `n`, `s` in mm, instead of those of the ply |
| `elements_per_length` | elements for each length `min(l_n, l_s)` in the matrix band, instead of 4 |
| `ply_constants` | replaces elastic constants, strengths or toughnesses |
| `uniform_damage_through_thickness` | crack fields that are constant through the thickness |
| `inexact_newton` | loose displacement solves while the crack fields still change; the final solve has the full tolerance |
| `growth_extrapolation` | extrapolates the crack fields along the last change while a crack advances (Section 4.4); `guarded` also resumes it in slow stages and undoes it after a failed displacement solve, `plain` does not |
| `regrow_steps` | lets the increment grow again after a rejected one |
| `first_increment_factor` | multiplies the first increment |
| `load_fraction` | largest change of the load in an increment that is always carried to convergence, instead of 0.005 |
| `crack_advance` | intended crack advance in one increment in mm, instead of 1; values above 1 hold until the load is below 0.35 of its maximum |
| `coarse_steps` | load changes of 2 % while the load rises steadily; the first fall of the load is then repeated with 0.5 % |
| `write_every` | writes the fields for ParaView after this number of increments; every new maximum of the load is always written |
| `max_steps` | ends the run after this number of increments |
| `end_load_drop` | ends the run when the load is below its maximum by this fraction |
| `end_tip_growth` | ends the run after this crack growth in mm |
| `band_scales` | width of the refined bands relative to the standard one. A run restarts from zero with a band twice as wide when a crack leaves the refined zone. The case files start with the bands of the last attempt |
| `replay_openings`, `replay_after_restart` | a restarted run repeats the openings that the first attempt had accepted |
| `opening_history` | takes the openings of another run |
| `newton_fallback` | repeats a failed displacement solve with a Newton method that may let the residual grow for up to eight steps |
| `repeat_with_held_plate` | repeats a failed displacement solve of a flat ply without deflection |
| `save_failed_states` | stores the state of a failed displacement solve |
| `tab_width` | width in mm of the clamped strips in which the crack fields stay zero |
| `extensometer` | records the displacement between two heights of the ply |
| `fibre_law` | `quadratic`, `stiffening` or `network` (Section 8.5) |
| `calibration_factor` | size of the opening in the linear solve that estimates the first increment |
| `curved` | strip with a radius of 100 mm |
| `band_refinement` | elements in the cohesive zone of a strip that are 2 or 4 times smaller |
| `base_increment` | first increment of a strip in mm |
| `fixed_increment_after_peak` | increments of 0.001 mm once the stress of a strip has fallen by 2 % |
| `tolerance: absolute` | tolerance of the displacement solve that is not relative to the internal forces |
| `shifted_hessian` | adds a small shift to the matrix of the crack problem of a bar with very small elements |

## Remarks on the stored results

- `data/cases.csv`: `P1` is the load at the first local maximum, `release1` and `release2` are the two versions of
  Appendix D. The column `criteria_not_met` names the checks that a run does not pass, and `end_reason` the reason why it ended.
- The histories of `strip_curved_quadratic_fine` and `strip_curved_stiffening_fine` were computed with smaller increments
  before the fracture (5304 and 4970 increments). With the case files given here the strips need a few hundred.
- In a curved strip, `load_factor` is the displacement between the ends in mm, and `load` the opening over the crack.
- The unit of `load` in `history.csv` is mm for a prescribed opening. `load_factor` is the computed load or displacement and
  `reaction` the force in N, or the pressure in MPa for the tubes.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
