#!/usr/bin/env bash
# Re-runs the two experiments reported in the paper with the exact arguments stored in
# results/*/RUN_SUMMARY*.json and config_*.json. Needs a CUDA GPU (Driving_Code's Seq2Seq calls .cuda()).
# Set APOLLO_DIR to the folder of ApolloScape trajectory *.txt files and place the four kinase files in data/bio/ (see DATA.md).
set -e
python check_env.py
python data_prep.py --dataset apolloscape --out cache
python -u run_experiment.py --datasets apolloscape --seeds 0 1 2 3 4 --cache cache --out results_full \
  --variants dense sparse cdl_sparse --batch 16 --lr 1e-3 --base_epochs 30 --game_iters 3 \
  --sa_dims_eval_windows 128 --sa_maxiter 5 --secure_epochs 10 --latent 16 --vae_epochs 30 \
  --budget_frac 0.25 --n_random 5 --budget_minutes 150 --max_minutes_per_variant 20
python aggregate.py results_full
cd bio_kinase
python prep_bio.py
python check_bio.py --cache bio_cache
python run_bio.py --cache bio_cache --out results_bio --seeds 0 1 2 3 4 --game_model 4 --game_eval tg \
  --game_iters 3 --sa_maxiter 5 --latent 16 --vae_epochs 60 --budget_frac 0.25 --n_random 10 \
  --budget_minutes 75 --max_minutes_per_variant 8
python aggregate_bio.py --dir results_bio
