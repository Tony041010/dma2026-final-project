"""Reproducible fixed-box sampler, diversity, and reference-calibration study."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np

from .connected import ConnectedChain, GridSpace, enumerate_states, initial_state, transition_matrix
from .data import DataConfig, diverse_layout, load_dataset
from .diversity import Calibration, compare_sets, hamming_diversity, shape_vectors
from .grid import components
from .mixing import diagnose
from .utils import metadata, new_run, write_json

OBSERVABLES = ("perimeter_per_area", "holes", "thin_cell_fraction", "bottleneck_severity", "centroid_row", "centroid_col")


def observables(grids: np.ndarray) -> np.ndarray:
    shapes = shape_vectors(grids)
    result = shapes[:, [0, 6, 2, 5]].copy()
    result[:, 1] *= grids.sum((1, 2))
    centroids = []
    for grid in grids:
        row, col = np.nonzero(grid)
        centroids.append([row.mean() / (grid.shape[0] - 1), col.mean() / (grid.shape[1] - 1)])
    return np.column_stack((result, centroids))


def collect_chain(space: GridSpace, area: int, kind: str, draws: int,
                  burnin: int, spacing: int, seed: list[int]) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    chain = ConnectedChain(space, initial_state(space, area, kind, rng), rng)
    warmup_grids, warmup_sweeps = [space.array(chain.state)], [0]
    previous = 0
    for sweep in range(32, burnin + 32, 32):
        sweep = min(sweep, burnin)
        chain.advance((sweep - previous) * area)
        previous = sweep
        warmup_grids.append(space.array(chain.state))
        warmup_sweeps.append(sweep)
        if sweep == burnin:
            break
    grids = []
    for _ in range(draws):
        chain.advance(spacing * area)
        grids.append(space.array(chain.state))
    return np.stack(grids), {"initialization": kind, "warmup_sweeps": warmup_sweeps,
                            "warmup_observables": observables(np.stack(warmup_grids)).tolist(), **chain.counts}


def exact_validation() -> tuple[dict, dict[str, np.ndarray]]:
    summaries, artifacts = {}, {}
    for height, width, area in ((3, 3, 4), (3, 4, 5)):
        space = GridSpace(height, width)
        states = enumerate_states(space, area)
        matrix = transition_matrix(space, states)
        uniform = np.ones(len(states)) / len(states)
        reached = {0}
        while True:
            expanded = reached | set(np.flatnonzero(matrix[list(reached)].sum(0) > 0))
            if expanded == reached:
                break
            reached = expanded
        key = f"{height}x{width}_m{area}"
        mass = np.zeros(len(states))
        mass[0] = 1
        trace = []
        for step in range(257):
            if step in (0, 1, 4, 16, 64, 256):
                trace.append({"steps": step, "total_variation_to_uniform": float(.5 * np.abs(mass - uniform).sum())})
            mass = mass @ matrix
        summaries[key] = {"states": len(states), "uniform_probability": 1 / len(states),
                          "row_sum_error": float(np.max(np.abs(matrix.sum(1) - 1))),
                          "detailed_balance_error": float(np.max(np.abs(matrix - matrix.T))),
                          "stationarity_error": float(np.max(np.abs(uniform @ matrix - uniform))),
                          "reachable_states": len(reached), "exact_distribution_trace": trace}
        artifacts[f"{key}_grids"] = np.stack([space.array(state) for state in states])
        artifacts[f"{key}_transition"] = matrix
        assert summaries[key]["row_sum_error"] < 1e-12 and summaries[key]["detailed_balance_error"] < 1e-12
        assert len(reached) == len(states)
    return summaries, artifacts


def translated_shape(space: GridSpace, area: int, count: int, rng: np.random.Generator) -> np.ndarray:
    base = space.array(initial_state(space, area, "compact", rng))
    grids = []
    for _ in range(count):
        transformed = np.rot90(base, int(rng.integers(4)))
        if rng.random() < .5:
            transformed = np.fliplr(transformed)
        row, col = np.nonzero(transformed)
        crop = transformed[row.min():row.max() + 1, col.min():col.max() + 1]
        target = np.zeros_like(base)
        top = int(rng.integers(space.height - crop.shape[0] + 1))
        left = int(rng.integers(space.width - crop.shape[1] + 1))
        target[top:top+crop.shape[0], left:left+crop.shape[1]] = crop
        grids.append(target)
    return np.stack(grids)


def condition(size: int, area: int, output: Path, seed: int, draws: int,
              burnin: int, spacing: int, sample_size: int) -> dict:
    start = perf_counter()
    space = GridSpace(size, size)
    chains, provenance = [], []
    for index, kind in enumerate(("scan", "compact", "snake", "growth")):
        values, chain_info = collect_chain(space, area, kind, draws, burnin, spacing, [seed, size, area, index])
        chains.append(values)
        provenance.append(chain_info)
    arrays = np.stack(chains)
    observed = np.stack([observables(values) for values in arrays])
    mixing = {name: diagnose(observed[:, :, index]) for index, name in enumerate(OBSERVABLES)}
    # Calibration has its own independent chain seed and is not an evaluation pool.
    fit, fit_info = collect_chain(space, area, "growth", sample_size, burnin, spacing, [seed, size, area, 999])
    calibration = Calibration.fit(fit)
    reference = np.concatenate(chains[2:])
    sample = np.concatenate(chains[:2])
    rng = np.random.default_rng(np.random.SeedSequence([seed, size, area, 1000]))
    growth = np.stack([space.array(initial_state(space, area, "growth", rng)) for _ in range(sample_size)])
    config = DataConfig(height=size, width=size, generator="diverse", occupancy_fractions=[area / space.length])
    old = np.stack([diverse_layout(config, rng, ("growth", "walk")[int(rng.integers(2))], area) for _ in range(sample_size)])
    controls = {"mcmc_independent_ensemble": sample, "frontier_growth": growth,
                "growth_walk_v2": old, "repeat_one": np.repeat(sample[:1], sample_size, axis=0),
                "same_shape_repositioned": translated_shape(space, area, sample_size, rng)}
    reports = {name: compare_sets(values, reference, calibration, sample_size, seed)
               for name, values in controls.items()}
    connected = all(space.connected(space.bits(grid)) and int(grid.sum()) == area
                    for values in (sample, reference, fit, *controls.values()) for grid in values)
    assert connected
    pixel_marginal = np.concatenate(chains).mean(0)
    summary = {"size": size, "area": area, "density": area / space.length,
               "chains": 4, "draws_per_chain": draws, "burnin_sweeps": burnin, "spacing_sweeps": spacing,
               "all_retained_grids_valid": connected, "mixing": mixing,
               "comparisons": reports, "calibration": calibration.as_dict(),
               "provenance": provenance, "calibration_chain": fit_info,
               "hamming_all": hamming_diversity(np.concatenate(chains)),
               "marginal_rotation_gap": float(np.mean(np.abs(pixel_marginal - np.rot90(pixel_marginal, 2)))),
               "wall_seconds": perf_counter() - start,
               "warning": "Finite MCMC and observable diagnostics do not certify uniformity or independence"}
    np.savez_compressed(output / f"samples_{size}_m{area}.npz", chains=arrays, calibration=fit,
                        observables=observed, **controls)
    write_json(output / f"summary_{size}_m{area}.json", summary)
    return summary


def plot_results(output: Path, results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    conditions = results["conditions"]
    for size in (8, 16):
        rows = [r for r in conditions if r["size"] == size and r["density"] <= .5]
        fig, axes = plt.subplots(len(rows), 6, figsize=(12, 2.05 * len(rows) + 1.1), facecolor="#f6f8fb")
        for row_index, row in enumerate(rows):
            with np.load(output / f"samples_{size}_m{row['area']}.npz") as archive:
                # First retained samples across different chains; not cherry-picked.
                values = archive["chains"]
                selected = [values[index % 4, index // 4] for index in range(6)]
            for column, grid in enumerate(selected):
                axis = axes[row_index, column]
                axis.imshow(grid, cmap=ListedColormap(["white", "#243746"]), vmin=0, vmax=1)
                axis.set(xticks=[], yticks=[])
                axis.set_xticks(np.arange(-.5, size, 1), minor=True)
                axis.set_yticks(np.arange(-.5, size, 1), minor=True)
                axis.grid(which="minor", color="#dfe6ed", linewidth=.3)
                axis.tick_params(which="both", bottom=False, left=False)
                if column == 0:
                    axis.set_ylabel(f"m={row['area']}\n{100*row['density']:g}%", fontsize=11)
        fig.suptitle(f"{size}×{size}: connected fixed-count MCMC samples\nUniform is the stationary target; finite-run samples are approximate", fontsize=16)
        fig.subplots_adjust(left=.08, right=.98, top=.90, bottom=.03, hspace=.20, wspace=.15)
        fig.savefig(output / f"connected_{size}_examples.png", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), facecolor="#f6f8fb")
    names = ("mcmc_independent_ensemble", "frontier_growth", "growth_walk_v2", "repeat_one", "same_shape_repositioned")
    colors = ("#147d92", "#da785c", "#8264bc", "#a04a65", "#809742")
    for row_index, size in enumerate((8, 16)):
        rows = [r for r in conditions if r["size"] == size and r["density"] <= .5]
        density = [r["density"] * 100 for r in rows]
        for name, color in zip(names, colors):
            for col, key in enumerate(("vendi", "mmd_squared_unbiased", "coverage_knn_closed")):
                values = []
                for row in rows:
                    score = row["comparisons"][name]["shape"]
                    values.append(score[key] / score["reference_vendi"] if key == "vendi" else score[key])
                axes[row_index, col].plot(density, values, marker="o", color=color, label=name)
                axes[row_index, col].set(xlabel="Occupied fraction (%)", ylabel=f"{size}×{size}", title=("Shape Vendi / reference", "Shape MMD² (unbiased)", "Shape reference coverage")[col])
        axes[row_index, 2].set_ylim(-.03, 1.03)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Matched-size diversity and reference-distribution checks", fontsize=17)
    fig.tight_layout(rect=(0, .12, 1, .94))
    fig.savefig(output / "diversity_comparison.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="#f6f8fb")
    for size, color in ((8, "#8264bc"), (16, "#147d92")):
        rows = [r for r in conditions if r["size"] == size and r["density"] <= .5]
        worst = [max(d["rank_split_rhat"] for d in r["mixing"].values() if d["rank_split_rhat"] is not None) for r in rows]
        ess = [min(d["bulk_ess"] for d in r["mixing"].values() if d["bulk_ess"] is not None) for r in rows]
        axes[0].plot([r["density"]*100 for r in rows], worst, marker="o", color=color, label=f"{size}×{size}")
        axes[1].plot([r["density"]*100 for r in rows], ess, marker="o", color=color, label=f"{size}×{size}")
    axes[0].axhline(1.01, color="#da785c", linestyle="--", label="1.01 preferred diagnostic guide")
    axes[0].set(title="Worst rank-normalized split-Rhat", xlabel="Occupied fraction (%)", ylabel="Rhat")
    axes[1].set(title="Minimum observable bulk ESS", xlabel="Occupied fraction (%)", ylabel="Effective retained draws")
    for axis in axes:
        axis.legend(fontsize=9)
    fig.suptitle("Sampler checks — observable agreement is not a proof of uniformity", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(output / "mixing_diagnostics.png", dpi=150)
    plt.close(fig)


def plot_traces(output: Path, rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(rows), 2, figsize=(12, 3 * len(rows)), squeeze=False, facecolor="#f6f8fb")
    for index, row in enumerate(rows):
        with np.load(output / f"samples_{row['size']}_m{row['area']}.npz") as archive:
            observed = archive["observables"]
        for column, metric_index in enumerate((0, 1)):
            axis = axes[index, column]
            for chain, provenance in enumerate(row["provenance"]):
                warmup = np.array(provenance["warmup_observables"])
                axis.plot(provenance["warmup_sweeps"], warmup[:, metric_index], alpha=.7)
                sweeps = row["burnin_sweeps"] + (np.arange(row["draws_per_chain"]) + 1) * row["spacing_sweeps"]
                axis.plot(sweeps, observed[chain, :, metric_index], alpha=.45, linewidth=.8, label=provenance["initialization"])
            axis.axvline(row["burnin_sweeps"], color="black", linestyle="--", linewidth=.8)
            axis.set(title=f"{row['size']}×{row['size']} m={row['area']} · {OBSERVABLES[metric_index]}", xlabel="Sweeps (m proposals each)")
            if index == 0:
                axis.legend(fontsize=8, ncol=2)
    fig.suptitle("Independent starts: warm-up and retained-chain traces", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(output / "chain_traces.png", dpi=150)
    plt.close(fig)


def run(output: str | Path, seed: int = 2026, draws: int = 128, burnin: int = 256,
        spacing: int = 4, sample_size: int = 128, plots: bool = False) -> Path:
    if draws < 8 or sample_size < 2 or sample_size > 2 * draws or min(burnin, spacing) < 1:
        raise ValueError("Use draws>=8, 2<=sample_size<=2*draws, and positive burn-in/spacing")
    output = new_run(output)
    exact, arrays = exact_validation()
    np.savez_compressed(output / "exact_tiny_validation.npz", **arrays)
    results = {"exact_validation": exact, "conditions": [],
               "settings": {"seed": seed, "draws": draws, "burnin_sweeps": burnin,
                            "spacing_sweeps": spacing, "metric_sample_size": sample_size}}
    for size in (8, 16):
        for fraction in (.25, .3125, .375, .4375, .5, .9375):
            area = round(size * size * fraction)
            print(f"Starting {size}x{size}, m={area}", flush=True)
            report = condition(size, area, output, seed, draws, burnin, spacing, sample_size)
            results["conditions"].append(report)
            write_json(output / "results.json", results)
            print(f"Finished {size}x{size}, m={area}, {report['wall_seconds']:.1f}s", flush=True)
    write_json(output / "metadata.json", metadata(results["settings"]))
    if plots:
        plot_results(output, results)
    return output


def rescore(source: str | Path, output: str | Path, plots: bool = False) -> Path:
    """Reuse saved chain draws; recompute metrics with a paired reference subset."""
    source, output = Path(source), new_run(output)
    results = json.loads((source / "results.json").read_text())
    seed = results["settings"]["seed"]
    sample_size = results["settings"]["metric_sample_size"]
    for row in results["conditions"]:
        filename = f"samples_{row['size']}_m{row['area']}.npz"
        shutil.copy2(source / filename, output / filename)
        with np.load(source / filename, allow_pickle=False) as arrays:
            calibration = Calibration.fit(arrays["calibration"])
            reference = np.concatenate(arrays["chains"][2:])
            row["comparisons"] = {name: compare_sets(arrays[name], reference, calibration, sample_size, seed)
                                  for name in row["comparisons"]}
        write_json(output / f"summary_{row['size']}_m{row['area']}.json", row)
    shutil.copy2(source / "exact_tiny_validation.npz", output / "exact_tiny_validation.npz")
    write_json(output / "results.json", results)
    write_json(output / "metadata.json", metadata({**results["settings"], "rescore_source": str(source.resolve()),
                                                   "change": "Independent RNG streams preserve one reference subset across all compared generators"}))
    if plots:
        plot_results(output, results)
    return output


def production_audit(datasets: list[str], output: str | Path, plots: bool = False) -> Path:
    """Check final corpora and compare training/validation at every occupied count.

    Test data receives only binary/count/connectivity integrity checks. Descriptor
    and diversity analysis uses training and validation, never final-test shapes.
    """
    output = new_run(output)
    reports = {}
    for dataset in datasets:
        splits, manifest = load_dataset(dataset)
        size = splits["train"].shape[1]
        targets = sorted(np.unique(splits["train"].sum((1, 2))).tolist())
        report = {"dataset": str(Path(dataset).resolve()), "size": size, "split_overlap": manifest["split_overlap"],
                  "splits": {}, "by_count": {}}
        for split, values in splits.items():
            counts, frequencies = np.unique(values.sum((1, 2)), return_counts=True)
            valid = all(len(components(grid)) == 1 for grid in values)
            assert valid and np.isin(values, (0, 1)).all()
            report["splits"][split] = {"samples": len(values), "counts": counts.tolist(),
                                       "draws_per_count": frequencies.tolist(), "all_connected": valid,
                                       "unique": len({grid.tobytes() for grid in values})}
        for area in targets:
            train = splits["train"][splits["train"].sum((1, 2)) == area]
            validation = splits["validation"][splits["validation"].sum((1, 2)) == area]
            comparison = compare_sets(train, validation, Calibration.fit(validation), 32, 100)
            report["by_count"][str(area)] = comparison
        reports[str(size)] = report
        print(f"Validated and scored all {len(targets)} counts at {size}x{size}", flush=True)
        if plots:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.colors import ListedColormap
            shown = [round(size * size * f) for f in (.25, .3125, .375, .4375, .5)]
            fig, axes = plt.subplots(5, 6, figsize=(12, 11.3), facecolor="#f6f8fb")
            for row, area in enumerate(shown):
                selected = splits["train"][splits["train"].sum((1, 2)) == area][:6]
                for col, grid in enumerate(selected):
                    axis = axes[row, col]
                    axis.imshow(grid, cmap=ListedColormap(["white", "#243746"]), vmin=0, vmax=1)
                    axis.set(xticks=[], yticks=[])
                    axis.set_xticks(np.arange(-.5, size, 1), minor=True)
                    axis.set_yticks(np.arange(-.5, size, 1), minor=True)
                    axis.grid(which="minor", color="#dfe6ed", linewidth=.3)
                    axis.tick_params(which="both", bottom=False, left=False)
                    if col == 0:
                        axis.set_ylabel(f"m={area}\n{100*area/(size*size):g}%")
            fig.suptitle(f"Actual {size}×{size} training dataset\nFirst six saved examples per displayed count; connected MCMC target", fontsize=16)
            fig.subplots_adjust(left=.08, right=.98, top=.90, bottom=.03, hspace=.20, wspace=.15)
            fig.savefig(output / f"production_{size}_examples.png", dpi=150)
            plt.close(fig)
    write_json(output / "results.json", reports)
    write_json(output / "metadata.json", metadata({"datasets": datasets, "metric_sample_size": 32,
                                                   "scope": "train/validation diversity; test integrity only"}))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--burnin-sweeps", type=int, default=256)
    parser.add_argument("--spacing-sweeps", type=int, default=4)
    parser.add_argument("--metric-samples", type=int, default=128)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--rescore-from", help="Reuse saved study arrays and recompute matched-reference metrics")
    parser.add_argument("--audit-datasets", nargs="+", help="Audit final datasets at every count instead of resampling")
    args = parser.parse_args()
    if args.audit_datasets:
        print(production_audit(args.audit_datasets, args.output, args.plots))
    elif args.rescore_from:
        print(rescore(args.rescore_from, args.output, args.plots))
    else:
        print(run(args.output, args.seed, args.draws, args.burnin_sweeps, args.spacing_sweeps, args.metric_samples, args.plots))
