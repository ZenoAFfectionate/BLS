"""End-to-end and contract tests for the comparison harness."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from src.model import (
    AttnBLS,
    AttnMapBLS,
    MODEL_ORDER,
    available_models,
)


def _load_compare():
    path = Path(__file__).resolve().parents[1] / "scripts" / "compare.py"
    spec = importlib.util.spec_from_file_location("bls_compare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load_compare()


def _parse_compare(argv):
    return compare.build_parser().parse_args(argv)


def test_compare_model_order_covers_registry():
    assert set(compare.MODEL_ORDER) == set(available_models())
    assert compare.MODEL_ORDER == list(MODEL_ORDER)


def test_compare_parser_accepts_all_models():
    args = _parse_compare(
        ["--models", *available_models(), "--datasets", "synthetic"]
    )
    assert args.models == list(available_models())


def test_build_model_instance_applies_variant_specific_options():
    args = _parse_compare(
        [
            "--datasets", "synthetic",
            "--input_representation", "fisher_residual_pca",
            "--fisher_reg", "0.02",
            "--residual_components", "4",
            "--residual_energy_ratio", "0.2",
            "--attention_stages", "mapping",
            "--attention_anchor_mode", "kmeans",
            "--attention_n_anchors", "6",
            "--attention_rank", "4",
            "--attention_value_dim", "5",
            "--attention_map_temperature", "0.7",
            "--no-attention_whiten",
            "--attention_kmeans_iters", "4",
            "--attention_projection", "fisher",
            "--attention_fisher_reg", "0.2",
            "--attention_input_calibration", "fisher",
            "--attention_input_scale", "0.3",
            "--attention_input_reg", "0.02",
            "--attention_query", "variance",
            "--attention_scale", "0.2",
            "--attention_prior", "0.3",
            "--attention_temperature", "1.5",
            "--transductive_rounds", "2",
            "--transductive_neighbors", "5",
            "--transductive_sinkhorn_steps", "10",
            "--ffn_hidden_dims", "16",
            "--ffn_epochs", "1",
            "--elm_hidden", "16",
            "--feature_times", "2",
            "--enhance_times", "2",
            "--feature_size", "8",
            "--enhance_size", "8",
            "--reg", "0.1",
        ]
    )
    attnmap = compare.build_model_instance("attnmapbls", 3, args, seed=1)
    assert isinstance(attnmap, AttnMapBLS)
    assert attnmap.feature_size == 8
    assert attnmap.input_representation == "fisher_residual_pca"
    assert attnmap.fisher_reg == 0.02
    assert attnmap.residual_components == 4
    assert attnmap.residual_energy_ratio == 0.2
    assert attnmap.attention_stages == "mapping"
    assert attnmap.attention_anchor_mode == "kmeans"
    assert attnmap.attention_n_anchors == 6
    assert attnmap.attention_rank == 4
    assert attnmap.attention_value_dim == 5
    assert attnmap.attention_temperature == 0.7
    assert attnmap.attention_whiten is False
    assert attnmap.attention_projection == "fisher"
    assert attnmap.attention_input_calibration == "fisher"
    assert attnmap.random_state == 1

    attnbls = compare.build_model_instance("attnbls", 3, args, seed=2)
    assert isinstance(attnbls, AttnBLS)
    assert attnbls.attention_temperature == 1.5
    assert attnbls.attention_query == "variance"
    assert attnbls.attention_scale == 0.2
    assert attnbls.input_representation == "fisher_residual_pca"
    assert "attention_anchor_mode" not in attnbls.get_params()

    bls = compare.build_model_instance("bls", 3, args, seed=3)
    assert "attention_stages" not in bls.get_params()
    assert "transductive_rounds" not in bls.get_params()
    assert bls.input_representation == "fisher_residual_pca"


def test_compare_end_to_end_synthetic_all_models(tmp_path):
    models = list(available_models())
    argv = [
        "--datasets", "synthetic",
        "--backbones", "none",
        "--models", *models,
        "--seeds", "0",
        "--output_dir", str(tmp_path),
        "--feature_cache_dir", "",
        "--synthetic_train", "180",
        "--synthetic_test", "90",
        "--synthetic_features", "8",
        "--synthetic_informative", "4",
        "--synthetic_redundant", "0",
        "--synthetic_classes", "3",
        "--synthetic_clusters", "1",
        "--feature_times", "2",
        "--enhance_times", "2",
        "--feature_size", "8",
        "--enhance_size", "8",
        "--reg", "0.1",
        "--attention_stages", "both",
        "--attention_n_anchors", "4",
        "--attention_rank", "4",
        "--attention_value_dim", "4",
        "--attention_kmeans_iters", "4",
        "--transductive_rounds", "1",
        "--transductive_neighbors", "5",
        "--transductive_sinkhorn_steps", "10",
        "--ffn_hidden_dims", "16",
        "--ffn_epochs", "1",
        "--elm_hidden", "16",
    ]
    code = compare.main(argv)
    assert code == 0

    out = tmp_path / "synthetic_none"
    report_path = out / "report.md"
    results_path = out / "results.csv"
    summary_path = out / "summary.csv"
    config_path = out / "config.json"
    for path in (report_path, results_path, summary_path, config_path):
        assert path.exists() and path.stat().st_size > 0

    report = report_path.read_text(encoding="utf-8")
    assert "核心指标对比" in report
    assert "详细指标对比" in report
    for label in ("BLS", "TRBLS", "AttnBLS", "AttnMapBLS", "FFN", "ELM"):
        assert label in report
    assert "Δ (AttnMapBLS − BLS)" in report
    assert "Δ (TRBLS − BLS)" in report

    with results_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(models)
    assert {row["model"] for row in rows} == set(models)

    with summary_path.open(encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == 1
    summary = summary_rows[0]
    for model_name in models:
        assert summary[f"{model_name}_n_runs"] == "1"
        assert summary[f"{model_name}_accuracy_mean"] != ""
        if model_name != "bls":
            assert summary[f"delta_{model_name}_accuracy_mean"] != ""

    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    saved_args = config["args"]
    assert saved_args["models"] == models
    assert saved_args["input_representation"] == "none"
    assert "attention_anchor_mode" in saved_args
    assert config["failures"] == []


def test_compare_failure_is_reported_and_nonzero(tmp_path, capsys):
    argv = [
        "--datasets", "synthetic",
        "--backbones", "none",
        "--models", "bls",
        "--seeds", "0",
        "--output_dir", str(tmp_path),
        "--feature_cache_dir", "",
        "--synthetic_train", "60",
        "--synthetic_test", "30",
        "--synthetic_features", "4",
        "--synthetic_informative", "2",
        "--synthetic_redundant", "0",
        "--synthetic_classes", "2",
        "--synthetic_clusters", "1",
        "--feature_times", "1",
        "--enhance_times", "1",
        "--feature_size", "8",
        "--enhance_size", "8",
        "--reg", "0.1",
        "--mapping_func", "definitely_not_an_activation",
    ]
    code = compare.main(argv)
    assert code == 1
    failure_stderr = capsys.readouterr().err
    assert "No experiments succeeded" in failure_stderr
    assert "definitely_not_an_activation" in failure_stderr
    assert not (tmp_path / "synthetic_none" / "report.md").exists()


def test_compare_records_model_failure_and_continues(tmp_path, capsys):
    argv = [
        "--datasets", "synthetic",
        "--backbones", "none",
        "--models", "bls", "attnbls",
        "--seeds", "0",
        "--output_dir", str(tmp_path),
        "--feature_cache_dir", "",
        "--synthetic_train", "120",
        "--synthetic_test", "60",
        "--synthetic_features", "6",
        "--synthetic_informative", "4",
        "--synthetic_redundant", "0",
        "--synthetic_classes", "3",
        "--synthetic_clusters", "1",
        "--feature_times", "1",
        "--enhance_times", "1",
        "--feature_size", "8",
        "--enhance_size", "8",
        "--reg", "0.1",
        # BLS ignores this option; AttnBLS rejects the unknown stage.  The
        # harness must record the failure and still report the BLS run.
        "--attention_stages", "definitely_invalid",
    ]
    code = compare.main(argv)
    assert code == 0
    out = tmp_path / "synthetic_none"
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "失败配置" in report
    assert "attnbls" in report.lower()
    assert "BLS" in report
    with (out / "results.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["model"] for row in rows} == {"bls"}
    with (out / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    assert len(config["failures"]) == 1
    assert "attnbls" in config["failures"][0]
    assert "definitely_invalid" in config["failures"][0]

