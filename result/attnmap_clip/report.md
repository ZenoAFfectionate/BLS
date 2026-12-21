# AttnMapBLS Research Report (seed 0, exploration)

- Feature cache: `result/feature_cache/cifar10_clip_cf170b1b89b3.npz`
- Train/test: 50000 / 10000, dim=512, classes=10
- Stage: exploration (single seed), not final multi-seed

## 1. Static column-gate absorbability (defect D3)

| metric | value |
|:---|---:|
| accuracy_plain | 94.2800 |
| accuracy_static_gated | 94.2800 |
| prediction_diff_pct | 0.0000 |

A static Fisher column gate is essentially absorbed by the ridge readout: with matched feature rescaling on train/test, predictions and accuracy are nearly unchanged because diagonal column scaling can be compensated by the linear readout weights.

## 2. Comparison [small]

| model | acc (%) | fit (s) | predict (s) | dim |
|:---|---:|---:|---:|---:|
| BLS [small] | 94.28 | 2.3 | 0.34 | 1024 |
| AttnBLS [small] | 94.04 | 4.0 | 0.60 | 1024 |
| AttnMapBLS pca/prototype [small] | 94.24 | 4.4 | 0.34 | 1300 |
| AttnMapBLS fisher/prototype [small] | 94.55 | 4.5 | 0.34 | 1080 |
| AttnMapBLS fisher/kmeans [small] | 94.50 | 5.3 | 0.39 | 1124 |
| AttnMapBLS fisher/both [small] | 94.55 | 5.1 | 0.34 | 1124 |
| AttnMapBLS fisher/proto mapping-only [small] | 94.56 | 3.5 | 0.33 | 1052 |
| AttnMapBLS fisher/proto enhancement-only [small] | 94.39 | 3.5 | 0.33 | 1052 |
| AttnMapBLS fisher/proto tau=0.3 [small] | 94.10 | 4.5 | 0.34 | 1080 |
| AttnMapBLS fisher/proto value_dim=128 [small] | 94.55 | 5.2 | 0.44 | 1336 |
| AttnMapBLS fisher-input only [small] | 94.80 | 4.2 | 0.38 | 1024 |
| AttnMapBLS pca/proto + fisher-input [small] | 94.81 | 4.6 | 0.34 | 1162 |
| AttnMapBLS fisher/proto + fisher-input [small] | 94.78 | 4.6 | 0.40 | 1052 |

## 2. Comparison [full]

| model | acc (%) | fit (s) | predict (s) | dim |
|:---|---:|---:|---:|---:|
| BLS [full] | 94.81 | 4.0 | 0.28 | 2560 |
| AttnBLS [full] | 94.76 | 7.6 | 0.75 | 2560 |
| AttnMapBLS pca/prototype [full] | 94.69 | 8.4 | 0.39 | 2836 |
| AttnMapBLS fisher/prototype [full] | 94.93 | 8.6 | 0.29 | 2616 |
| AttnMapBLS fisher/kmeans [full] | 94.83 | 9.3 | 0.29 | 2660 |
| AttnMapBLS fisher/both [full] | 94.80 | 9.7 | 0.33 | 2660 |
| AttnMapBLS fisher/proto mapping-only [full] | 94.73 | 5.7 | 0.23 | 2588 |
| AttnMapBLS fisher/proto enhancement-only [full] | 94.86 | 7.5 | 0.26 | 2588 |
| AttnMapBLS fisher/proto tau=0.3 [full] | 94.39 | 8.4 | 0.28 | 2616 |
| AttnMapBLS fisher/proto value_dim=128 [full] | 94.93 | 8.9 | 0.29 | 2872 |
| AttnMapBLS fisher-input only [full] | 94.97 | 5.5 | 0.24 | 2560 |
| AttnMapBLS pca/proto + fisher-input [full] | 94.98 | 6.4 | 0.27 | 2698 |
| AttnMapBLS fisher/proto + fisher-input [full] | 94.93 | 6.3 | 0.27 | 2588 |
