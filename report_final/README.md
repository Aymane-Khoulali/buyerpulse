# BuyerPulse academic report

Academic year 2026–2027 • Aymane Khoulali and Ghizlane Chahid • Supervised by Dr. Youness Moukafih.

## Compile locally (MacTeX or TeX Live)

```bash
./compile.sh
```

This builds the comprehensive 12-chapter report into `build/main.pdf`. To compile the six-page submission version:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build submission.tex
```

Both sources were compiled with pdfLaTeX/latexmk in a local TeX Live environment. The comprehensive version uses Biber for its bibliography. No network downloads are required if the stated LaTeX packages are installed. No model training or held-out evaluation is performed by compilation.

## Overleaf

Upload this ZIP as a new project. Select `main.tex` as the main document for the comprehensive report, or `submission.tex` for the concise version. Select pdfLaTeX. If Overleaf's time limit is reached, compile locally.

## Contents

- `main.tex`: cover, abstract, summary, contents, figures/tables and chapter includes.
- `chapters/01.tex`–`chapters/12.tex`: comprehensive report.
- `appendices.tex`: configurations, supporting metrics and evidence inventory.
- `references.bib`: scientific bibliography.
- `submission.tex`: independent, six-page academic submission version.
- `figures/`: supplied cover logos, 21 original EDA/diagnostic plots, four robustness plots and an explicitly identified development-stage dashboard screenshot.
- `tables/`: all 16 original aggregate CSV tables, with original numeric precision.
- `evidence/`: project documentation and configuration collected from the supplied evidence ZIP, anchored to commit `cf59c0c`.

The comprehensive source was reconstructed from the approved cover and report foundation in the conversation because the existing Overleaf source ZIP was not attached. It is a separate source project and does not overwrite an existing local report. The six-page version is provided because earlier written course guidelines specify 5–6 pages; confirm whether the professor has waived that limit before submission. The dashboard screenshot predates the final spacing refinements; replace it with a current capture if desired. Independent saved-model inference and a single training entry point were not verified from this evidence package; check those course requirements in the repository. The 805-test count is the recorded development result, not a new test run during report compilation.
