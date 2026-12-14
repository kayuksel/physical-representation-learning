#!/bin/bash
source "$(dirname "$0")/../env_setup.sh"

# The formula world model has no pretrained checkpoint: its formulas are fixed.
python -m physics_jepa.finetune \
    configs/train_activematter_formula_wm.yaml "$@"
