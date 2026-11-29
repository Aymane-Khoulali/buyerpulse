#!/usr/bin/env bash
set -euo pipefail
export PATH="/Library/TeX/texbin:$PATH"
cd "$(dirname "$0")"
mkdir -p build
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex
test -s build/main.pdf
printf '\nCompiled report: %s/build/main.pdf\n' "$PWD"
if [[ $(uname) == Darwin ]]; then open build/main.pdf; fi
