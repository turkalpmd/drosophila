# Fly connectome routing for chest radiograph interpretation: analysis code

Analysis code for a study of a fruit fly (*Drosophila*) connectome used as the wiring of a deep learning model for
chest radiographs, compared with randomly rewired networks. The study routes DenseNet-121 features of chest radiographs through a sampled subgraph
of the BANC *Drosophila* connectome and compares it with rewired null graphs (compartment-preserving,
degree-preserving and Erdős–Rényi) in end-to-end training, in adjacency substitution at inference and in an
echo-state reservoir whose weights are the synapse table, for the detection of severe left ventricular hypertrophy
and dilated left ventricle.

This repository holds code only: no data, model weights, results, figures or manuscript text. The one image in it
(`assets/illustrative_radiograph/`) is a public-domain radiograph used as an illustration in figures; it is not study
data.

An archived copy of this code is at https://doi.org/10.5281/zenodo.25137433. The code is released under the MIT
license (`LICENSE`); the image in `assets/illustrative_radiograph/` is in the public domain.

## Data

Neither dataset is included, and CheXchoNet may not be redistributed.

- **CheXchoNet** (chest radiographs with echocardiographic labels), credentialed access on PhysioNet under a data
  use agreement: https://doi.org/10.13026/kp08-ws25. Place the images in `data/chexchonet/images/` and the
  metadata in `data/chexchonet/metadata.csv`.
- **BANC connectome** (brain and nerve cord), public: https://doi.org/10.7910/DVN/7WTH1N. Place the neuron
  metadata and edge list in `data/connectome/banc/`.

All paths are resolved from the repository root in `src/paths.py`. Outputs go to `runs/`, `checkpoints/` and
`reports/`.

## Layout

| Path | Contents |
|---|---|
| `src/` | Data loading (`dataset_v2.py`, with CLAHE), the model (`model_v2.py`: DenseNet-121 encoder, connectome message passing, Gaussian regression head), graph utilities and pruning (`graph_utils.py`), plotting style (`figstyle.py`). `dataset.py`, `ultra_2026_*` and `random_graph_builder.py` are the first-round implementation described in the paper. |
| `experiments/` | `train_v2.py` (end-to-end training of every arm), the reservoir analyses (`connectome_reservoir*.py`: fixed setting, learning curve, temporal hold-out), frozen-feature probes, and the first-round training script. |
| `scripts/make_null_graphs.py`, `scripts/make_control_graphs.py` | Rewired graphs and the positive-control graphs (thinned or input-severed connectome). |
| `scripts/analysis/` | Statistics: prespecified contrasts (`revision_stats.py`), run-inclusive intervals, budget-matched no-graph contrasts, positive controls and temporal hold-out (`seed_sensitivity.py`), AUPRC, calibration and subgroups (`manuscript_metrics.py`), adjacency substitution (`lesion_matched.py`, `lesion_test.py`), graph composition and reach, cohort tables, test-set usage. |
| `scripts/make_*figure*.py` | Figures. They need the data and trained models. The radiograph in Figure 4 and in the graphical abstract (`make_decision_process_figure.py`, `make_hero_figure.py`) is the public-domain image in `assets/illustrative_radiograph/` (source in `SOURCE.md` there), not a study image. Other scripts that draw a radiograph, and the animations, use study images; their output may not be distributed. |
| `scripts/run_*.sh` | The run queues as they were executed (training runs, probes, review runs). |
| `tests/test_pipeline.py` | Correctness checks of the data pipeline, graph pruning and model. |
| `archive/v1_code/` | The two animation scripts cited in the paper: `src/generate_synaptic_firing_animations_en.py` draws the hand-authored animation (synthetic graph and hand-written envelopes; no model, no image), and `scripts/generate_real_model_firing_animations.py` the animations of the first, miswired model (needs the data and that model). |

## Reproducing the analyses

```bash
pip install -r requirements.txt          # Python 3.12; CUDA GPU for training (one RTX 3090 was used)
python tests/test_pipeline.py

# graphs and training (see scripts/run_*.sh for every run with its arguments)
python scripts/make_null_graphs.py
python scripts/make_control_graphs.py
python experiments/train_v2.py --help

# statistics (CPU)
python scripts/analysis/revision_stats.py
python scripts/analysis/seed_sensitivity.py
python scripts/analysis/manuscript_metrics.py
python scripts/analysis/graph_composition.py
python scripts/analysis/cohort_summary.py
python scripts/analysis/test_set_usage.py
python scripts/analysis/lesion_matched.py                  # GPU

# reservoir
python experiments/connectome_reservoir_revision.py
python experiments/connectome_reservoir_learning_curve.py
python experiments/connectome_reservoir_temporal.py

# figures
python scripts/make_manuscript_figures.py
```

The last step of `scripts/run_review_queue.sh` calls a manuscript build script that is not part of this
repository.
