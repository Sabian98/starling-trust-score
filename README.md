# A free trust score for generated ensembles of disordered proteins

Code and per-region tables for the KDD 2027 paper (draft title: A Free Trust Score for Generated Ensembles of Disordered
Proteins, Validated Against Simulations and Mapped Across the Human Proteome).

Code is released under the MIT license (see `LICENSE`). The tables are derived from public sequences (UniProt, CC BY 4.0)
and from simulations and samples generated for this work.

## Files

| File | What it is |
|---|---|
| `human_regions.csv` | 21,826 unique human disordered regions (metapredict version 3 on UniProt UP000005640, 30 to 380 residues): sequence, overlap with the public ALBATROSS library, and for STARLING's samples the free (cap) and exact (relaxation) temperature responses, crossing margins and labels |
| `human_regions_features.csv` | the 39 sequence features of those regions (composition, charge, hydropathy, proline patterning, Mpipi-GG residue size, length and position) |
| `heldout_validation.csv` | the 1,007 regions with Mpipi-GG simulations, 772 of them with a clear simulated response (`simulated_response_clear`): simulated and generated responses, scores and labels |
| `code/` | scripts, configs and the `sresp` modules as used. Paths in the configs are those of our cluster and NAS and must be changed |

## Columns

- `response_*_pct_per_K`: temperature response of the radius of gyration, percent of its mean per kelvin. Raw is
  Cov(Rg, H) / RT^2 from the generated samples with the full Mpipi-GG energy H. Capped uses each pair's steric
  repulsion limited to 1 kT. Relaxed responses (`response_relaxed_raw_units`) are in nm per K and only their sign and
  crossing margin are comparable.
- `crossing_margin_free` and `crossing_margin_exact`: m = -sign(raw response) x (capped or relaxed response) / its
  jackknife standard error. Labels: trusted for m < -2, distrusted for m > 2, uncertain otherwise.
- `sign_flip_*`: the raw and the capped or relaxed response have opposite signs.
- `*_ree` and `*_asphericity`: the same margins for the end-to-end distance and the asphericity.

## Requirements

STARLING 2.0.2 (sampling), LAMMPS 22 July 2025 with the `wf/cut` pair style (relaxation), NumPy, SciPy, pandas and
scikit-learn. The Mpipi-GGv23 parameters are in the public file `lammps_Mpipi_GGv23.in` of
github.com/holehouse-lab/supportingdata (2024/albatross_2024/simulations); place a copy at
`code/src/sresp/forcefield/data/mpipi_gg_v23.in`.
