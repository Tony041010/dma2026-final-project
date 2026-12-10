import json

import numpy as np
import pytest

from block_repair.cli import main
from block_repair.evaluation import features, summarize


def test_metrics_duplicates_failures_and_missing_reference():
    grids = np.array([[[1, 1], [0, 0]], [[1, 1], [0, 0]],
                      [[0, 0], [1, 1]], [[1, 0], [0, 1]]], dtype=np.uint8)
    report, valid = summarize(grids, 2, 2)
    assert valid.tolist() == [True, True, True, False]
    assert report["joint_validity"] == 0.75
    assert report["unique_valid_outputs"] == 2
    assert report["unique_valid_per_second"] == 1
    assert report["valid_hamming_diversity"] == pytest.approx(2 / 3)
    assert report["feature_mean_delta"] is None
    no_success, _ = summarize(grids[-1:], 2, 1)
    assert no_success["valid_hamming_diversity"] is None
    assert no_success["joint_validity"] == 0
    assert features(grids[:1])[0, -2] == 6  # Two adjacent cells expose six edges.
    same_reference, _ = summarize(grids[:1], 2, 1, grids[:1], grids[:1])
    assert same_reference["feature_mean_delta"] == 0
    assert same_reference["nearest_training_distance_mean"] == 0


def test_cli_smoke_writes_consistent_artifacts(tmp_path):
    destination = tmp_path / "smoke"
    main(["smoke", "--output", str(destination)])
    assert json.loads((destination / "smoke.json").read_text())["optimizer_steps"] == 2
    metrics = json.loads((destination / "evaluation/metrics.json").read_text())["by_seed"]
    with np.load(destination / "evaluation/samples.npz", allow_pickle=False) as samples:
        for method in ("count_only", "independent", "weighted_free", "count_preserving"):
            assert (samples[f"{method}_seed_123"].sum(axis=(1, 2)) == 24).all()
            assert metrics[f"{method}_seed_123"]["attempts"] == 4
    records = [json.loads(line) for line in (destination / "evaluation/attempts.jsonl").read_text().splitlines()]
    assert len(records) == 20
    assert all(record["repair_rounds"] <= 2 for record in records)
    with pytest.raises(SystemExit) as error:
        main(["smoke", "--output", str(destination)])
    assert error.value.code == 2


def test_individual_cli_commands_configs_and_test_split(tmp_path):
    config = tmp_path / "tiny.toml"
    config.write_text('''
[data]
height = 4
width = 4
samples = 30
seed = 4
[model]
height = 4
width = 4
hidden = 16
layers = 1
heads = 2
dropout = 0.0
[training]
steps = 5
batch_size = 4
validation_interval = 1
[sampling]
drafts = 3
steps = 2
batch_size = 2
[evaluation]
target = 4
rounds = 1
block_size = 4
seeds = [0, 1]
methods = ["independent", "weighted_free", "count_preserving", "uniform_weights", "random_blocks"]
''')
    data, training, drafts, evaluation = [tmp_path / name for name in ("data", "train", "drafts", "eval")]
    main(["generate-data", "--config", str(config), "--output", str(data), "--samples", "40"])
    main(["train", "--config", str(config), "--data", str(data), "--output", str(training), "--steps", "1"])
    checkpoint = str(training / "best.pt")
    main(["sample-drafts", "--config", str(config), "--checkpoint", checkpoint, "--output", str(drafts)])
    main(["evaluate", "--config", str(config), "--checkpoint", checkpoint, "--drafts", str(drafts),
          "--data", str(data), "--output", str(evaluation), "--split", "test"])
    metadata = json.loads((evaluation / "metadata.json").read_text())
    assert metadata["config"]["evaluation"]["split"] == "test"
    assert json.loads((data / "manifest.json").read_text())["config"]["samples"] == 40
    metrics = json.loads((evaluation / "metrics.json").read_text())
    assert len(metrics["by_seed"]) == 10
    for report in metrics["by_seed"].values():
        assert report["area_validity"] == 1
    # A modified draft artifact must be rejected before creating an output run.
    with (drafts / "drafts.npz").open("ab") as handle:
        handle.write(b"changed")
    rejected_output = tmp_path / "rejected"
    with pytest.raises(SystemExit):
        main(["evaluate", "--config", str(config), "--checkpoint", checkpoint, "--drafts", str(drafts),
              "--data", str(data), "--output", str(rejected_output)])
    assert not rejected_output.exists()


def test_connected_cli_and_calibrated_metrics_end_to_end(tmp_path):
    config = tmp_path / "connected.toml"
    config.write_text('''
[connected_data]
height = 4
width = 4
occupied_counts = [1]
train_per_count = 8
validation_per_count = 4
test_per_count = 4
burnin_sweeps = 2
spacing_sweeps = 1
[model]
height = 4
width = 4
hidden = 8
layers = 1
heads = 2
dropout = 0.0
[training]
steps = 1
batch_size = 4
validation_interval = 1
[sampling]
drafts = 4
steps = 2
batch_size = 4
[evaluation]
target = 1
rounds = 1
block_size = 4
seeds = [0]
methods = ["count_preserving", "independent"]
diversity_sample_size = 2
''')
    data, training, drafts, evaluation = [tmp_path / name for name in ("data", "train", "drafts", "eval")]
    main(["generate-data", "--config", str(config), "--output", str(data), "--per-count", "8", "--occupied-counts", "1"])
    main(["train", "--config", str(config), "--data", str(data), "--output", str(training)])
    checkpoint = str(training / "best.pt")
    main(["sample-drafts", "--config", str(config), "--checkpoint", checkpoint, "--output", str(drafts)])
    main(["evaluate", "--config", str(config), "--checkpoint", checkpoint, "--drafts", str(drafts),
          "--data", str(data), "--output", str(evaluation), "--split", "test"])
    reports = json.loads((evaluation / "metrics.json").read_text())["by_seed"]
    for report in reports.values():
        assert report["joint_validity"] == 1
        assert report["distribution_comparison"]["status"] == "available"
        assert report["distribution_comparison"]["shape"]["vendi"] == pytest.approx(1)
    assert json.loads((evaluation / "diversity_calibration.json").read_text())["area"] == 1
