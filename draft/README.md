# Draft: What Do Visual-Head Discovery Scores Actually Find?

ICLR 2027 submission draft (official template from github.com/ICLR/Master-Template, `iclr2027/`).
Build with `make` (pdflatex + bibtex, three passes) → `main.pdf`. The main text must end by
page 9 (it ends with the Conclusion); the AI use (required), ethics and reproducibility
statements follow and do not count toward the limit; then references and the appendix.

`fancyhdr.sty` is the template's bundled copy: with the system fancyhdr v5.2 the running header
("Under review as a conference paper at ICLR 2027") is silently dropped.

## Layout

| File | Content |
|---|---|
| `main.tex` | Preamble, macros, float spacing, and `\input` of every section |
| `sections/00_abstract.tex` | Abstract |
| `sections/01_introduction.tex` | Figure 1 (overview) and Introduction with the four contributions |
| `sections/02_related_work.tex` | Related work |
| `sections/03_method.tex` | §3 Discovery scores, CERS, NCS, benchmark conversion |
| `sections/04_setup.tex` | §4 Models, discovery, controls, statistics |
| `sections/05_results_discovery.tex` | §5.1 Figure 2, Tables 1–2 |
| `sections/05_results_necessity_steering.tex` | §5.2 Table 3, Figure 3, Table 4 + Figure 4, Tables 5–6 |
| `sections/05_results_pointing_ood.tex` | §5.3 Table 7 + Figure 5, Table 8 |
| `sections/06_discussion.tex` | §6 Discussion and recommendations |
| `sections/07_limitations_conclusion.tex` | Limitations and conclusion |
| `sections/08_statements.tex` | AI use statement (required by ICLR 2027), ethics and reproducibility statements |
| `appendix/00_overview.tex` | Appendix overview |
| `appendix/A_twelve_setting_design.tex` | A: settings, random controls, NCS arms, generic damage, masked rows, head-set size, shared heads, clean grid, image attention, strength pilot, second model |
| `appendix/B_discovery_overlap.tex` | B: noise ceiling, crossover, overlap on other models |
| `appendix/C_out_of_domain.tex` | C: out-of-domain audit and results, five further models |
| `appendix/D_pointing_suite.tex` | D: 14-task pointing suite, eight further models |
| `appendix/E_method_details.tex` | E: CERS/NCS illustration, per-layer algorithm, protocol table, benchmark conversion |
| `figures/` | The eight figures the draft uses (nothing else) |
| `scripts/` | Generators for figures and table values (paths point to `draft/figures`) |
| `legacy/` | Everything older; not used by the build |

## Figures and their generators

| Figure | File | Script |
|---|---|---|
| Fig. 1 | `figures/fig1_overview.pdf` | `figures/src/fig1_overview.tex` (raster base `fig1_base_raster.pdf` + vector text; `cd figures/src && pdflatex fig1_overview.tex && mv fig1_overview.pdf ..`) |
| Fig. 2 | `figures/fig_12cell_overlap_heatmap_main.pdf` | `scripts/build_12cell_overlap_heatmap_paper.py` |
| Fig. 3 | `figures/fig_main_12setting_controls.pdf` | `scripts/plot_main_12setting.py` |
| Fig. 4 | `figures/fig_mass_vs_scores.pdf` | `scripts/plot_mass_vs_scores.py` (data: `scripts/mass_vs_cers.py`) |
| Fig. 5 | `figures/fig_ksweep_ncs.pdf` | `scripts/plot_ksweep.py` (data: `scripts/app_tables.py`) |
| App. E | `figures/appendix/fig_cers_ncs_diagram.pdf` | `scripts/build_cers_ncs_diagram.py` |
| App. A | `figures/appendix/fig_overlap_vs_k.pdf` | `scripts/plot_overlap_vs_k.py` |
| App. B | `figures/appendix/fig_head_overlap_all_models.pdf` | `scripts/build_overlap_figs_current_naming.py` |

Table 3 rows: `scripts/table3_ci.py`. Appendix tables for masked rows, head-set size and the
strength pilot: `scripts/app_tables.py`. The scripts read results from `../logs/` and some
intermediate files from the session's job directory; see `../HANDOFF_STATUS.md`.

## Legacy

- `legacy/paper_single_file_2026-09-26/`: the single-file draft this project was split from
  (identical PDF text), with its `.bak` versions, the ICLR 2025 style files, and all 68 figures
  made for earlier versions.
- `legacy/pre_prune_2026-09-26/`: main and appendix before the appendix was cut to the current
  evidence (61-page version).
- `legacy/iclr2026_template/`: the ICLR 2026 style files the draft used before.
- `legacy/root_drafts/`: an early abstract and experiments section that used to sit in the repo
  root.
