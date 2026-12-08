# Excitonic Supersolidity Driven by Quantum Geometry: figure data and plotting scripts

This repository holds the numerical data and the Python scripts behind every figure of the main text and the
Supplemental Material (SM) of

> W. Miao, M.-Y. Chen, A. Jain, B. Yan, and C.-X. Liu, *Excitonic Supersolidity Driven by Quantum Geometry*.

The data are outputs of the Hartree-Fock-Bogoliubov (HFB) and time-dependent HFB (TDHFB) calculations described
in the SM. The data files are the computed quantities that the figures plot (energies, spectra, bands, Fourier
coefficients of real-space fields, mode weights). The solver itself is not part of this repository.

## Quick start

```bash
python -m pip install -r requirements.txt
python make_all.py              # all 13 figures -> output/Fig1.pdf ... output/FigS8.pdf
python make_all.py Fig2 FigS4   # selected figures
```

Each figure can also be made on its own, e.g. `python main/Fig2_texture/plot_fig2.py`.
The scripts need only `numpy` and `matplotlib` (tested with Python 3.13, numpy 2.1, matplotlib 3.10).
The figures use Arial. Without Arial, matplotlib falls back to another sans-serif font, so the text metrics
change slightly.

## Layout

```
common/            shared style (fonts, palette), drawing helpers, Fourier-series evaluation, Brillouin-zone path
main/FigN_*/       plot_figN.py and data/ for main-text Fig. N
SM/FigSN_*/        plot_figSN.py and data/ for SM Fig. SN
output/            generated PDFs
```

Every script starts with a docstring listing what each panel shows and what each data file contains.

## Figures

| Figure | Folder | Content | Data |
|---|---|---|---|
| Fig. 1 | `main/Fig1_setup` | (a) bilayer schematic; (b,c) phase diagrams at λ=1.5 and d/a=0.365 | `phase_diagram_points.csv`: phase at each of the 287 computed points |
| Fig. 2 | `main/Fig2_texture` | SS(K): energy vs ν, twist energy, densities, pair-field phase and magnitude | HFB energies, twist scan, Fourier coefficients of the ν=0.79 SS(K) fields, winding numbers |
| Fig. 3 | `main/Fig3_criterion` | thermodynamic criterion Δ_X vs d/a; dWC pair-removal spectra | TDHFB pair spectra of the dWC, HFB Δ_X |
| Fig. 4 | `main/Fig4_states` | quasiparticle bands of SS(K), dWC, EC, mdWC; Tr g of the mdWC | 60×60 band files, mdWC bands, quantum metric |
| Fig. 5 | `main/Fig5_modes` | TDHFB collective modes of EC, SS(K), dWC; probe-resolved SS(K) weights | poles and gapless branches, per-q probe weights |
| Fig. S1 | `SM/FigS1_phase_atlas` | phase atlas: phases with Hessian stability, C², ρ_s, energy margin | point table, TDHFB stability table, stiffness, branch energies |
| Fig. S2 | `SM/FigS2_criterion_boundary` | criterion boundary vs energy boundary near the dWC edge | dWC HFB and TDHFB scans, HFB SS energies vs vacancy fraction |
| Fig. S3 | `SM/FigS3_dWC_phonons` | acoustic phonons of the dWC for six d/a | density-block TDHFB modes per (d/a, q) |
| Fig. S4 | `SM/FigS4_bilocal_pairing` | bilocal pair amplitude of SS(K) and chiral EC | reconstructed fields F_α(R, ρ) on a 241×241 grid |
| Fig. S5 | `SM/FigS5_handedness` | phase pattern of the SS at P=K vs P=K′ | pair-field maps, winding numbers |
| Fig. S6 | `SM/FigS6_ssgamma_states` | as Fig. 4 at the SS(Γ) point | as Fig. 4 |
| Fig. S7 | `SM/FigS7_ssgamma_texture` | as Fig. 2 for the SS(Γ) | energies vs ν, twist scan, Fourier coefficients, winding numbers |
| Fig. S8 | `SM/FigS8_berry_convergence` | mdWC Berry curvature; Hessian s_min over the BZ; k-mesh convergence | Berry curvature per mesh triangle, Hessian map, convergence table |

## Conventions

* Energies are in mRy (Ry in the raw files where the key says so), lengths in units of a, real-space maps in
  units of the crystal constant a_c, momenta in units of 1/a.
* Unless a docstring says otherwise: m_h/m_e = 0.5, d/a = 0.365, factorized gate kernel tanh(qD) e^{-qd} with
  D/a = 20, N_G = 37 plane waves.
* Phase classes in Figs. 1 and S1: SS(K) and SS(Γ) by the pair momentum of the SS; EC(c) (chiral, pair angular
  momentum J = −1) and EC(n) (normal, J = 0) by the dominant J of the EC. The two SS points with pair momentum M
  on the λ = 1.5 cut are drawn as SS(K). The column `phase` of `phase_diagram_points.csv` keeps the computed
  phase and `pair_momentum`; `figure_class` is the drawn class.
* Real-space fields in Figs. 2 and S7 are evaluated exactly from the stored Fourier coefficients
  (`common/realspace.py`); no interpolation or smoothing is applied anywhere.
* Fig. 1(a) is a schematic and contains no data. The script draws it with flat wave packets; the published
  panel uses a separately finalized rendering of the same schematic. Panels (b,c) are identical to the paper.

## License

Code: MIT License (see `LICENSE`). Data: Creative Commons Attribution 4.0 International (CC BY 4.0).
Please cite the paper when using the data.
