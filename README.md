# BLS — Broad Learning System and Variant Comparison Framework

A PyTorch / NumPy implementation of the Broad Learning System (BLS) with a
unified, extensible framework for comparing BLS variants and baselines under the
same feature pipeline, evaluation protocol and statistical reporting.

## Supported Models

| Registry name | Class | Description |
| --- | --- | --- |
| `bls` | `BLS` | Standard Broad Learning System with random mapping / enhancement nodes and a closed-form ridge readout |
| `trbls` | `TRBLS` | Transductive Refined BLS: class-quota readout plus optional graph (Sinkhorn) refinement |
| `attnbls` | `AttnBLS` | Attention-gated BLS: static Fisher/variance priors plus dynamic feature-dependent gates |
| `attnmapbls` | `AttnMapBLS` | Nonlinear attention-map BLS: anchor-based attention maps as additional features |
| `ffn` | `FFN` | Feed-forward network baseline trained with iterative AdamW |
| `elm` | `ELM` | Extreme Learning Machine baseline with closed-form ridge readout |

All BLS-family models share the same estimator interface (`fit`, `predict`,
`predict_proba`, `score`, `transform` for BLS, incremental
`add_enhancement_nodes`) and the same optional feature pipeline.

## Core Architecture

```
BLS = mapping nodes (X -> H_m) + enhancement nodes (H_m -> H_e)
      -> concatenated node features [H_m, H_e]
      -> closed-form ridge readout W (primal/dual Cholesky with SVD fallback)
```

Key design points:

- `src/model/solvers.py`: stateless numerical core (ridge solve, primal/dual
  Cholesky, SVD fallback, incremental Schur updates).
- `src/model/node_generator.py`: node generation lifecycle (activation registry,
  weight whitening, pre-activation normalization, optional output ZCA
  whitening, incremental append).
- `src/model/bls.py`: `BLS` implementation with small hooks so variants can
  extend feature construction, node learning and readout without duplicating
  the core.
- `src/model/factory.py`: single place that maps CLI options to constructor
  arguments for every registered model.

### Optional Feature Pipeline (BLS Family)

- `input_preprocess`: `none`, `center`, `center_l2`.
- `input_representation`: `none` or `fisher_residual_pca` (within-class Fisher
  residual PCA with `fisher_reg`, `residual_components`,
  `residual_energy_ratio`).
- `supervised_features > 0`: adds a label-aware MLP feature branch trained with
  Adam (`supervised_epochs`, `supervised_batch_size`,
  `supervised_learning_rate`, `supervised_weight_decay`,
  `supervised_preprocess`).
- `node_mode="learn"` (alias `learnable_nodes=True`): fine-tunes the random node
  projection weights before the final closed-form ridge solve.
- `use_sparse=True` / `--sparse`: sparse autoencoder shortcut.
- `add_enhancement_nodes(X, y, num_nodes)`: incremental enhancement nodes.

### Variants

- **TRBLS** (`trbls`): class-quota / transductive refinement with
  `transductive_rounds`, `transductive_neighbors`,
  `transductive_bandwidth`, `transductive_temperature`,
  `transductive_damping`, `transductive_sinkhorn_steps`,
  `transductive_class_prior`.
- **AttnBLS** (`attnbls`): attention gating at `attention_stages` (`both`,
  `mapping`, `enhancement`, `none`) with `attention_query`
  (`fisher`, `variance`, `random`), `attention_scale`, `attention_prior`,
  `attention_temperature`.
- **AttnMapBLS** (`attnmapbls`): anchor-based attention maps with
  `attention_anchor_mode` (`prototype`, `kmeans`, `both`),
  `attention_n_anchors`, `attention_rank`, `attention_value_dim`,
  `attention_map_temperature`, `attention_whiten`,
  `attention_kmeans_iters`, `attention_projection` (`pca`, `fisher`),
  `attention_fisher_reg`, and optional Fisher input calibration
  (`attention_input_calibration`, `attention_input_scale`,
  `attention_input_reg`).
- **FFN** (`ffn`): hidden widths `ffn_hidden_dims` (`256,256`; a single `0` or
  linear probe can be configured), activation, AdamW learning rate, epochs,
  batch size, weight decay and dropout.
- **ELM** (`elm`): `elm_hidden` random hidden nodes, activation, ridge
  regularization, optional QR orthogonalization and class-frequency weighting
  via `class_weight_beta`.

## Quick Start

```bash
# Standard BLS on MNIST
python main.py --model bls --dataset MNIST --seed 42

# AttnMapBLS with small attention maps
python main.py --model attnmapbls --dataset CIFAR10 \
  --attention_n_anchors 32 --attention_rank 64 --attention_value_dim 64

# Compare all models on shared features (multi-seed, paired deltas vs BLS)
python scripts/compare.py \
  --datasets synthetic \
  --models bls trbls attnbls attnmapbls ffn elm \
  --seeds 0 1 2 3 4 \
  --synthetic_train 600 --synthetic_test 300

# Compare on real datasets with a pretrained backbone
python scripts/compare.py --datasets CIFAR10 CIFAR100 --backbones clip \
  --models bls attnbls attnmapbls --seeds 0 1 2

# Run tests
python -m pytest -q tests/
```

## Comparison Framework (`scripts/compare.py`)

The comparison harness is designed as the single source of truth for
variant-vs-variant experiments:

- **Unified model construction**: both `src/trainer` and `scripts/compare.py`
  build every model through `src.model.build_configured_model` +
  `src.model.options_from_args`, so all variants receive identical shared
  options and model-specific options never leak through `**kwargs`.
- **Dynamic model choices**: `--model` (training CLI) and `--models`
  (comparison CLI) are validated against `src.model.MODEL_ORDER`, which is
  asserted in tests to cover every registered model.
- **Datasets & backbones**: built-in `MNIST`, `FashionMNIST`, `CIFAR10`,
  `CIFAR100`, plus `synthetic` (no torch download needed for smoke tests);
  backbones `none` and `clip`, with reusable feature caching.
- **Metrics**: accuracy, balanced accuracy, macro/micro/weighted precision,
  recall and F1, top-5 accuracy, and per-run timing.
- **Statistical aggregation**: `summary.csv` reports per-model mean/std over
  seeds and paired differences `delta_<model>_<metric>_mean` against `bls`.
- **Failure isolation**: an exception for one model/seed configuration is
  recorded in `config.json` and the report, and remaining configurations still
  run (unless `--fail-fast`); a run fails with exit code 1 only when no
  configuration succeeds.
- **Artifacts**: per `(dataset, backbone)` output directory with
  `report.md`, `results.csv`, `summary.csv`, `config.json`.

### Key CLI Options

| Option | Description | Default |
| --- | --- | --- |
| `--datasets` | Dataset names (`MNIST`, `FashionMNIST`, `CIFAR10`, `CIFAR100`, `synthetic`) | `synthetic` |
| `--backbones` | Feature backbone (`none`, `clip`) | `none` |
| `--models` | Models from `bls trbls attnbls attnmapbls ffn elm` | `bls attnbls` |
| `--seeds` | Random seeds | `0 1 2 3 4` |
| `--feature_times` / `--enhance_times` | Mapping / enhancement groups | `10` |
| `--feature_size` / `--enhance_size` | Nodes per group (`auto` supported for feature size) | `1024` / `None` |
| `--reg` | Ridge regularization | `10.0` |
| `--input_preprocess` | `none`, `center`, `center_l2` | `none` |
| `--input_representation` | `none` or `fisher_residual_pca` | `none` |
| `--node_mode` | `fix` or `learn` | `fix` |
| `--attention_stages` | AttnBLS / AttnMapBLS attention stages | `both` |
| `--attention_anchor_mode` | AttnMapBLS anchor mode | `both` |
| `--attention_n_anchors` / `--attention_rank` / `--attention_value_dim` | AttnMapBLS map size | `32` / `64` / `64` |
| `--attention_map_temperature` | AttnMapBLS softmax temperature | `1.0` |
| `--attention_projection` | AttnMapBLS projection (`pca`, `fisher`) | `pca` |
| `--transductive_rounds` / `--transductive_neighbors` / `--transductive_sinkhorn_steps` | TRBLS refinement | `1` / `20` / `100` |
| `--ffn_hidden_dims` / `--ffn_epochs` | FFN baseline | `256,256` / `60` |
| `--elm_hidden` / `--class_weight_beta` | ELM baseline | `1024` / `0.5` |

The full option list is available via `python scripts/compare.py --help`.

## Python API

```python
import numpy as np
from src.model import BLS, AttnMapBLS, build_configured_model

X = np.random.randn(200, 16).astype(np.float32)
y = np.random.randint(0, 3, size=200).astype(np.int64)

# Standard BLS
model = BLS(
    feature_times=5, enhance_times=5, feature_size=128,
    n_classes=3, reg=0.1, random_state=0,
)
model.fit(X, y)
proba = model.predict_proba(X)
pred = model.predict(X)

# Variant with attention maps
attnmap = AttnMapBLS(
    feature_times=5, enhance_times=5, feature_size=64,
    n_classes=3, attention_n_anchors=8, attention_rank=8,
    attention_value_dim=8, attention_stages="both", random_state=0,
)
attnmap.fit(X, y)

# Unified factory used by CLI and comparison harness
configured = build_configured_model(
    "attnmapbls", n_classes=3, seed=0,
    options={
        "feature_times": 5, "enhance_times": 5, "feature_size": 64,
        "attention_n_anchors": 8, "attention_rank": 8,
        "attention_value_dim": 8,
    },
)
```

## Testing Framework

- `tests/test_framework.py`: registry coverage, unified factory parameter
  isolation, uniform estimator interface across all models, optional
  `fisher_residual_pca` representation, trainer CLI construction for every
  model, and parity between trainer CLI and comparison options.
- `tests/test_compare.py`: end-to-end synthetic comparison over all registered
  models, report/summary/config artifact checks, paired delta presence, and
  per-model failure isolation.
- `tests/test_bls.py`, `test_trbls.py`, `test_attnbls.py`,
  `test_attnmapbls.py`: variant accuracy, behavior and edge cases.
- `tests/test_node_generator.py`: node generation lifecycle and whitening.
- `tests/test_consistency.py`: incremental enhancement-node consistency.
- `tests/test_serialization.py`: model save/load roundtrip.
- `tests/test_utils.py`, `test_ffn.py`, `test_elm.py`: metrics, registry,
  baselines.

## Project Structure

```
BLS/
├── main.py                     # training / evaluation entry point
├── scripts/
│   ├── compare.py              # multi-model comparison harness
│   └── research_attnmap.py     # attention-map diagnostics
├── src/
│   ├── backbone/               # ResNet / CLIP feature extractors
│   ├── dataset/                # dataset loaders
│   ├── model/
│   │   ├── factory.py          # unified model construction
│   │   ├── bls.py              # BLS and extension hooks
│   │   ├── trbls.py            # transductive variant
│   │   ├── attnbls.py          # attention-gated variant
│   │   ├── attnmapbls.py       # attention-map variant
│   │   ├── ffn.py / elm.py     # baselines
│   │   ├── node_generator.py   # node lifecycle
│   │   └── solvers.py          # numerical solvers
│   ├── trainer/                # training loop and CLI
│   └── utils/                  # metrics/logger/serialization entry points
├── utils/                      # core utility implementations
├── tests/                      # unit, contract and end-to-end tests
└── result/                     # comparison outputs and feature cache
```

## Dependencies

`numpy>=1.24`, `scipy>=1.10`, `scikit-learn>=1.3`, `torch>=2.0`,
`torchvision>=0.15`, `matplotlib>=3.7`.

## References

- G.-B. Huang et al., *Broad Learning System: An Effective and Efficient
  Incremental Learning System Without the Need for Deep Architecture*, 2018.
- Chen & Liu, *Broad Learning System: A New Learning Paradigm*, 2017.
- Attention-gated / attention-map and transductive variants as implemented in
  this repository.
