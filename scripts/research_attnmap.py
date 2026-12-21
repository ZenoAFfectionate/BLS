"""Reproducible diagnostics and comparisons for AttnMapBLS.

Run from the project root, e.g.::

    python scripts/research_attnmap.py

By default this loads the cached CIFAR-10 CLIP features produced by
``scripts/compare.py`` and runs a seed-0 screening (exploration stage).
It reports:

1. A static column-gating absorbability check (why AttnBLS's calibrated
   column gate is mostly absorbed by the closed-form ridge readout);
2. Small- and full-node-budget comparisons of BLS, AttnBLS, and
   AttnMapBLS variants (PCA vs Fisher attention projections, anchor
   sources, and ablations);
3. Fisher input-calibration comparison (appending supervised Fisher
   coordinates to the random-mapping input without widening the readout).
"""

import argparse
import glob
import json
import os
import time

import numpy as np

from src.model import AttnBLS, AttnMapBLS, BLS


def load_feature_cache(path=None):
    if path is None:
        matches = sorted(glob.glob("result/feature_cache/cifar10_clip_*.npz"))
        if not matches:
            raise FileNotFoundError(
                "No cached CIFAR-10 CLIP features found. Generate them with "
                "scripts/compare.py first or pass --feature-cache."
            )
        path = matches[0]
    data = np.load(path, allow_pickle=False)
    return {
        "path": path,
        "X_train": data["X_train"],
        "y_train": data["y_train"],
        "X_test": data["X_test"],
        "y_test": data["y_test"],
        "n_classes": int(data["n_classes"]) if "n_classes" in data else (
            int(np.max(data["y_train"])) + 1
        ),
    }


def evaluate_model(
    name, model, Xtr, ytr, Xte, yte, details=None,
):
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = model.predict(Xte)
    pred_time = time.perf_counter() - t0
    acc = float(np.mean(pred == yte) * 100.0)
    row = {
        "name": name,
        "accuracy": acc,
        "fit_time_s": fit_time,
        "predict_time_s": pred_time,
        "feature_dim": int(model.feature_dim_),
    }
    if details:
        row.update(details)
    print(
        f"{name:42s} acc={acc:6.2f}% dim={row['feature_dim']:5d} "
        f"fit={fit_time:5.1f}s pred={pred_time:4.2f}s",
        flush=True,
    )
    return row


def static_gate_absorbability(data, reg=0.01):
    """Quantify that static column scaling is absorbed by ridge readout."""
    Xtr, ytr = data["X_train"], data["y_train"]
    Xte, yte = data["X_test"], data["y_test"]
    params = dict(
        feature_times=2, enhance_times=2, n_classes=data["n_classes"],
        feature_size=256, reg=reg, mapping_function="gelu",
        enhance_function="gelu", random_state=0,
    )
    base = BLS(**params).fit(Xtr, ytr)
    Xtr_pre = base._apply_input_preprocess(Xtr)
    Xte_pre = base._apply_input_preprocess(Xte)
    Ztr = base.mapping_generator.transform(Xtr_pre)
    Zte = base.mapping_generator.transform(Xte_pre)
    Htr = base.enhance_generator.transform(Ztr)
    Hte = base.enhance_generator.transform(Zte)
    Atr = np.hstack([Ztr, Htr]).astype(np.float64)
    Ate = np.hstack([Zte, Hte]).astype(np.float64)
    Ytr, _ = base._prepare_targets(ytr, len(ytr))
    Ytr = np.asarray(Ytr, dtype=np.float64)

    # Fisher-ratio static prior used by AttnBLS's column gate.
    q = []
    for A in (Atr,):
        labels = np.asarray(ytr)
        total_var = np.var(A, axis=0)
        between = np.zeros(A.shape[1], dtype=np.float64)
        for c in np.unique(labels):
            mask = labels == c
            diff = A[mask].mean(axis=0) - A.mean(axis=0)
            between += mask.mean() * diff * diff
        q.append(between / np.maximum(total_var, 1e-12))
    q = q[0]
    q = np.clip(q, 0.0, np.percentile(q, 99.0))
    q = (q - q.mean()) / max(q.std(), 1e-12)
    static_scale = 1.0 + 0.2 * q  # attention_scale=0.2, prior dominated

    def solve(Atr_in, Ate_in):
        W = np.linalg.solve(
            Atr_in.T @ Atr_in + reg * np.eye(Atr_in.shape[1]),
            Atr_in.T @ Ytr,
        )
        return np.argmax(Ate_in @ W, axis=1)

    pred_plain = solve(Atr, Ate)
    pred_scaled = solve(Atr * static_scale[None, :],
                        Ate * static_scale[None, :])
    acc_plain = float(np.mean(pred_plain == yte) * 100.0)
    acc_scaled = float(np.mean(pred_scaled == yte) * 100.0)
    diff_rate = float(np.mean(pred_plain != pred_scaled) * 100.0)
    result = {
        "accuracy_plain": acc_plain,
        "accuracy_static_gated": acc_scaled,
        "prediction_diff_pct": diff_rate,
    }
    print(
        "static-gate absorbability: "
        f"plain={acc_plain:.2f}% static_gated={acc_scaled:.2f}% "
        f"pred_diff={diff_rate:.2f}%",
        flush=True,
    )
    return result


def run_benchmarks(data, seed=0):
    Xtr, ytr = data["X_train"], data["y_train"]
    Xte, yte = data["X_test"], data["y_test"]
    n_classes = data["n_classes"]
    results = {}

    budgets = {
        "small": dict(
            feature_times=2, enhance_times=2, feature_size=256,
            mapping_function="gelu", enhance_function="gelu",
        ),
        "full": dict(
            feature_times=10, enhance_times=10, feature_size=128,
            mapping_function="tanh", enhance_function="tanh",
        ),
    }
    for budget_name, cfg in budgets.items():
        common = dict(
            n_classes=n_classes, reg=0.01, random_state=seed, **cfg
        )
        rows = []

        rows.append(evaluate_model(
            f"BLS [{budget_name}]",
            BLS(**common), Xtr, ytr, Xte, yte,
        ))
        rows.append(evaluate_model(
            f"AttnBLS [{budget_name}]",
            AttnBLS(**common), Xtr, ytr, Xte, yte,
        ))
        rows.append(evaluate_model(
            f"AttnMapBLS pca/prototype [{budget_name}]",
            AttnMapBLS(
                **common, attention_stages="both",
                attention_projection="pca", attention_anchor_mode="prototype",
                attention_n_anchors=32, attention_rank=64,
                attention_value_dim=0, attention_temperature=1.0,
            ),
            Xtr, ytr, Xte, yte,
        ))
        for mode in ("prototype", "kmeans", "both"):
            details = {"anchor_mode": mode}
            model = AttnMapBLS(
                **common, attention_stages="both",
                attention_projection="fisher", attention_anchor_mode=mode,
                attention_n_anchors=32, attention_rank=64,
                attention_value_dim=0, attention_temperature=1.0,
            )
            rows.append(evaluate_model(
                f"AttnMapBLS fisher/{mode} [{budget_name}]",
                model, Xtr, ytr, Xte, yte, details,
            ))
        # Ablations on Fisher attention.
        ablation_specs = [
            (
                "AttnMapBLS fisher/proto mapping-only",
                dict(attention_stages="mapping"),
            ),
            (
                "AttnMapBLS fisher/proto enhancement-only",
                dict(attention_stages="enhancement"),
            ),
            (
                "AttnMapBLS fisher/proto tau=0.3",
                dict(attention_temperature=0.3),
            ),
            (
                "AttnMapBLS fisher/proto value_dim=128",
                dict(attention_value_dim=128),
            ),
            (
                "AttnMapBLS fisher-input only",
                dict(
                    attention_stages="none",
                    attention_input_calibration="fisher",
                    attention_input_scale=0.5,
                    attention_input_reg=0.01,
                ),
            ),
            (
                "AttnMapBLS pca/proto + fisher-input",
                dict(
                    attention_stages="mapping",
                    attention_projection="pca",
                    attention_anchor_mode="prototype",
                    attention_input_calibration="fisher",
                    attention_input_scale=0.5,
                    attention_input_reg=0.01,
                ),
            ),
            (
                "AttnMapBLS fisher/proto + fisher-input",
                dict(
                    attention_stages="mapping",
                    attention_projection="fisher",
                    attention_anchor_mode="prototype",
                    attention_input_calibration="fisher",
                    attention_input_scale=0.5,
                    attention_input_reg=0.01,
                ),
            ),
        ]
        for label, override in ablation_specs:
            kw = dict(
                attention_stages="both", attention_projection="fisher",
                attention_anchor_mode="prototype", attention_n_anchors=32,
                attention_rank=64, attention_value_dim=0,
                attention_temperature=1.0,
            )
            kw.update(override)
            rows.append(evaluate_model(
                f"{label} [{budget_name}]",
                AttnMapBLS(**common, **kw), Xtr, ytr, Xte, yte,
            ))
        results[budget_name] = rows
    return results


def write_report(path, cache, absorb, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = []
    lines.append("# AttnMapBLS Research Report (seed 0, exploration)\n")
    lines.append(f"- Feature cache: `{cache['path']}`")
    lines.append(
        f"- Train/test: {cache['X_train'].shape[0]} / "
        f"{cache['X_test'].shape[0]}, dim={cache['X_train'].shape[1]}, "
        f"classes={cache['n_classes']}"
    )
    lines.append("- Stage: exploration (single seed), not final multi-seed\n")
    lines.append("## 1. Static column-gate absorbability (defect D3)\n")
    lines.append("| metric | value |")
    lines.append("|:---|---:|")
    for k, v in absorb.items():
        lines.append(f"| {k} | {v:.4f} |")
    lines.append(
        "\nA static Fisher column gate is essentially absorbed by the ridge "
        "readout: with matched feature rescaling on train/test, predictions "
        "and accuracy are nearly unchanged because diagonal column scaling "
        "can be compensated by the linear readout weights.\n"
    )
    for budget_name, rows in results.items():
        lines.append(f"## 2. Comparison [{budget_name}]\n")
        lines.append(
            "| model | acc (%) | fit (s) | predict (s) | dim |"
        )
        lines.append("|:---|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| {r['name']} | {r['accuracy']:.2f} | "
                f"{r['fit_time_s']:.1f} | {r['predict_time_s']:.2f} | "
                f"{r['feature_dim']} |"
            )
        lines.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-cache", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir", default="result/attnmap_clip"
    )
    args = parser.parse_args()

    data = load_feature_cache(args.feature_cache)
    print(f"Loaded {data['path']}: train={data['X_train'].shape} "
          f"test={data['X_test'].shape}", flush=True)

    absorb = static_gate_absorbability(data)
    results = run_benchmarks(data, seed=args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, "report.md")
    write_report(report_path, data, absorb, results)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as fh:
        json.dump(
            {"feature_cache": data["path"], "seed": args.seed,
             "static_gate_absorbability": absorb, "benchmarks": results},
            fh, indent=2,
        )
    print(f"Wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
