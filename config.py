"""Per-dataset configuration. Edit paths here or override with CLI flags / env vars.
Nothing in this file touches data; it only defines settings."""
import os

OBS, PRED = 6, 6            # 6 observed + 6 predicted frames (3 s + 3 s at 0.5 s), as in Driving_Code
SEQ = OBS + PRED

DATASETS = {
    "apolloscape": dict(
        # folder that contains the ApolloScape trajectory *.txt files
        # (columns: frame, id, type, x, y, z, length, width, height, heading)
        raw_dir=os.environ.get("APOLLO_DIR", "data/apolloscape/prediction_train"),
        num_node=60,             # max agents kept per window (nearest to scene centre)
        neighbor_dist=10.0,      # metres; same constant as Driving_Code GRIPDataLoader
        max_train=3000, max_test=600,
        win_stride=3,            # hop between consecutive windows of the same file (frames)
    ),
    "highd": dict(
        # folder with NN_tracks.csv, NN_tracksMeta.csv, NN_recordingMeta.csv
        raw_dir=os.environ.get("HIGHD_DIR", "data/highD/data"),
        train_recordings=["01", "02", "03", "04", "05"],
        test_recordings=["06", "07"],
        num_node=24,
        neighbor_dist=30.0,      # highway spacing is larger than urban spacing
        max_train=3000, max_test=600,
        sub_step=12,             # 25 Hz / 12 = 2.08 Hz  (~0.48 s per step; documented approximation of 0.5 s)
        win_hop=25,              # frames between window starts inside one recording (1 s)
    ),
}

# Game / runtime budget (laptop RTX 4050, 6 GB). All are caps, tune in run_experiment.py CLI.
DEFAULTS = dict(
    batch=16, lr=1e-3,
    base_epochs=8,           # supervised GRIP++ training on clean data
    game_iters=3,            # Stackelberg rounds (adversary best response -> defender retrain)
    sa_dims_eval_windows=192,# windows used when scoring one SA candidate
    sa_maxiter=5,            # SA steps per latent coordinate
    secure_epochs=2,
    latent=16, vae_epochs=15,
    budget_frac=0.25,        # sparse budget: fraction of latent coordinates the adversary may touch
    n_random=5,              # random-attack control draws per adversary variant
    budget_minutes=140.0,    # GLOBAL wall-clock budget for the whole run (all datasets/seeds)
    cost_C=0.09,             # same constant as calculate_payoffs() in Driving_Code
)
