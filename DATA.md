# Data sources

None of the datasets is redistributed in this repository. Download them from the providers and place them as described.

## Trajectory prediction (ApolloScape)
ApolloScape trajectory dataset, Baidu Apollo (`prediction_train` folder of per-file `*.txt`, columns: frame, id, type, x, y, z, length, width, height, heading).
Set `APOLLO_DIR` to that folder. Windows: 12 frames at 0.5 s (6 observed, 6 predicted), at most 60 agents, complete trajectories only, agent type 5 ("others") dropped, split by file.
The split that produced the paper's results (43 train / 10 test files, 1,022 / 273 windows) is stored in `results/trajectory_apolloscape/config_apolloscape_seed0.json` (`data_meta.split_files`), together with the SHA-256 of the train and test window arrays.

## Kinase classification (*T. gondii*, *P. falciparum*, human)
| File (as used) | Source | Release |
|---|---|---|
| `ToxoDB-24_TgondiiME49_AnnotatedProteins.fasta` | ToxoDB / VEuPathDB, *T. gondii* ME49, annotated proteins | ToxoDB-24 |
| `PlasmoDB-71_Pfalciparum3D7_AnnotatedProteins.fasta` | PlasmoDB / VEuPathDB, *P. falciparum* 3D7, annotated proteins | PlasmoDB-71 |
| `uniprot_human_reviewed.fasta` | UniProt reviewed (Swiss-Prot) human proteins | download date: see paper |
| `Kincat_Hsap.08.02.xls` | kinase.com human kinome list (Manning et al., 2002) | 08.02 |

SHA-256 of the files used (computed on the copies kept with the experiment):
```
c71e021fcf398706e5877581b76a96a28b3ef43409ed42d6157333976ffa1547  PlasmoDB-71_Pfalciparum3D7_AnnotatedProteins.fasta
e8a0f0665e250d443c0a6c054e68095941e1dbcdf653667839f7d5224cf1f972  ToxoDB-24_TgondiiME49_AnnotatedProteins.fasta
0444b7cf4f4ddca5467aee7e2d86d45fcf440a9a879c791ecfc4cc186ac0b3d7  uniprot_human_reviewed.fasta
109684fa81aab72f5b12bf4818ced6af2330d9c5a1377023d1075ed81ee5cb46  Kincat_Hsap.08.02.xls
```
Place them in `data/bio/` (or set `TOXODB_FASTA`, `PLASMODB_FASTA`, `UNIPROT_HUMAN_FASTA`, `KINOME_LIST`). `bio_kinase/prep_bio.py` turns them into 79-feature tables; SHA-256 of the resulting feature tables are in `results/kinase/config_bio_seed0.json`.
