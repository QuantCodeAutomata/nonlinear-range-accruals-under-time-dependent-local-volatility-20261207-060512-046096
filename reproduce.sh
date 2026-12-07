#!/usr/bin/env bash
# Runs the tests and every experiment (paper configuration); outputs overwrite results/*.csv.
set -e
pip install -r requirements.txt
python -m pytest -m "not market_data"
for e in exp1 exp2 exp3 exp4 exp5 exp6 exp7; do
  python -m exp.$e
done
