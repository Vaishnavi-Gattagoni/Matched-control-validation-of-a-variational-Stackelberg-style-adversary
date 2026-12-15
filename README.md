# Variational Stackelberg-style adversarial game: trajectory prediction and kinase classification

Code, configuration and result files for the manuscript submitted to *Frontiers in Artificial Intelligence*
(see the paper for the title and authors). The framework is a variational-autoencoder adversary that shifts the latent mean
and log-variance of an input, a search routine (annealing-inspired coordinate ascent), and a defender that is retrained on clean plus generated data.
It is applied to (i) GRIP++ trajectory prediction on ApolloScape and (ii) cost-sensitive boosting for kinase classification
in *T. gondii* and *P. falciparum*.

The method is described in the paper as an alternating adversarial-training heuristic. The code makes no convergence or equilibrium claim.

## Layout
| Path | Role |
|---|---|
| `config.py` | per-dataset settings and game/runtime defaults |
| `data_prep.py` | ApolloScape (and a HighD loader, see below) to unified window files |
| `common.py` | tensors, GRIP++ wrapper, training, ADE/FDE |
| `adversary.py` | VAE adversary, CDL-VAE, annealing-inspired coordinate ascent, low-rank-plus-sparse detector |
| `run_experiment.py` | game loop, evaluation, matched random control, constant-velocity baseline |
| `aggregate.py` | per-seed to summary tables |
| `autonomous_driving.py` | GRIP++ model code copied unchanged from Driving_Code |
| `bio_kinase/` | kinase module: `prep_bio.py` (FASTA to 79 features), `cost_boost.py`, `run_bio.py`, `aggregate_bio.py`, `check_bio.py` |
| `results/` | the result files behind the paper's tables (per-seed JSON, configs, run summaries, CSV summaries) |
| `reproduce_paper_results.sh` | the exact arguments used for the reported runs |
| `DATA.md` | dataset sources and file hashes |

## Reproduce
```
pip install -r requirements.txt            # plus a CUDA build of PyTorch
export APOLLO_DIR=/path/to/apolloscape/prediction_train
# kinase files go in data/bio/ (see DATA.md)
./reproduce_paper_results.sh
```
A CUDA GPU is required (the original Seq2Seq code calls `.cuda()`). The reported runs used an NVIDIA RTX 4050 Laptop GPU (6 GB), Windows 11,
Python 3.12.10, PyTorch 2.6.0+cu124, NumPy 2.5.5, pandas 3.1.2; the trajectory run took about 60 min and the kinase run about 18 min.
Re-running resumes from checkpoints; each checkpoint carries a fingerprint of the arguments and data hashes.
Results from a new run will differ slightly from the stored ones because GPU kernels and a resumed search are not bit-identical.

## Scope notes
* The HighD loader and configuration in `data_prep.py` / `config.py` were written but not evaluated; no result in the paper or in `results/` uses HighD (the dataset needs a licence).
* The CDL-VAE and the low-rank-plus-sparse detector are adaptations, not faithful re-implementations of the cited methods (gradient descent instead of ADMM/IRLS; per-scene matrix decomposition instead of the symmetric tensor method).
* Kinase perturbations are applied to standardised feature vectors and clipped to the training range; they are not realisable amino-acid edits.
* `autonomous_driving.py` is copied unchanged from Driving_Code; its terms are those of that project.
