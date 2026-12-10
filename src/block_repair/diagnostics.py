"""Small data-design studies; these never train or evaluate a learned FM model.

Run with ``python -m block_repair.diagnostics --output ... --plots``.
All design diagnostics use training/validation subsets, never final test layouts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import DataConfig, load_dataset, save_dataset, symmetry_key
from .grid_features import features
from .grid import Checker, components, neighbors
from .model import MaskedTransformer, ModelConfig
from .sampling import adjust_count, candidate_distribution, repair, select_block
from .utils import metadata, new_run, write_json


def dataset_statistics(grids: np.ndarray) -> dict:
    """Coverage metrics describe data; Hamming distance alone does not mean quality."""
    values = features(grids)
    count = grids.sum(axis=(1, 2))
    component_counts = np.array([len(components(grid)) for grid in grids])
    marginal = grids.mean(axis=0)
    densities = count / grids[0].size
    occupied = np.sum(grids, axis=0).astype(float).reshape(-1)
    hamming = float(2 * (occupied * (len(grids) - occupied)).sum() /
                    (len(grids) * (len(grids) - 1) * grids[0].size)) if len(grids) > 1 else None
    by_count = {}
    for target in np.unique(count):
        subset = grids[count == target]
        ones = subset.sum(axis=0).astype(float)
        distance = float(2 * (ones * (len(subset) - ones)).sum() /
                         (len(subset) * (len(subset) - 1) * grids[0].size)) if len(subset) > 1 else None
        by_count[str(int(target))] = {
            "samples": len(subset), "connected_fraction": float(np.mean(component_counts[count == target] == 1)),
            "mean_components": float(component_counts[count == target].mean()),
            "pairwise_hamming": distance,
        }
    return {
        "samples": len(grids), "shape": list(grids.shape[1:]),
        "density_min": float(densities.min()), "density_max": float(densities.max()),
        "connected_fraction": float(np.mean(component_counts == 1)),
        "mean_components": float(component_counts.mean()),
        "unique_fraction": len({grid.tobytes() for grid in grids}) / len(grids),
        "symmetry_unique_fraction": len({symmetry_key(grid) for grid in grids}) / len(grids),
        "pairwise_hamming": hamming,
        "mean_exposed_edge_fraction": float(np.mean(values[:, -2] / (4 * count))),
        "mean_compactness": float(values[:, -1].mean()),
        "marginal_rotation_gap": float(np.mean(np.abs(marginal - np.rot90(marginal, 2)))),
        "by_count": by_count,
    }


def connectivity_controls(training: np.ndarray, draws: int, seed: int) -> list[dict]:
    """Uniform exact-count and empirical marginal + count-correction controls."""
    rng = np.random.default_rng(seed)
    shape, length = training.shape[1:], training[0].size
    scores = np.clip(training.mean(axis=0), 1e-8, 1 - 1e-8)
    rows = []
    for fraction in (0.25, 0.375, 0.5, 0.75, 0.9375):
        target = round(length * fraction)
        for method in ("uniform_exact_count", "empirical_marginals_then_count_correction"):
            successes = 0
            groups = []
            for _ in range(draws):
                if method == "uniform_exact_count":
                    grid = np.zeros(length, dtype=np.uint8)
                    grid[rng.choice(length, target, replace=False)] = 1
                    grid = grid.reshape(shape)
                else:
                    draft = (rng.random(shape) < scores).astype(np.uint8)
                    grid = adjust_count(draft, scores, target, rng)
                number = len(components(grid))
                successes += number == 1
                groups.append(number)
            rows.append({"size": shape[0], "density": target / length, "target": target,
                         "method": method, "draws": draws, "connected": successes,
                         "connected_fraction": successes / draws, "mean_components": float(np.mean(groups))})
    return rows


def corrupt_connected(grid: np.ndarray, swaps: int, rng: np.random.Generator) -> np.ndarray | None:
    """Relocate cells to isolated positions while keeping the remaining body connected.

    Returns None if the requested corruption cannot be constructed. This is a
    controlled repair diagnostic, not a replacement for unconditional generation.
    """
    if len(components(grid)) != 1:
        raise ValueError("Corruption source must be connected")
    result = grid.copy()
    flat = result.reshape(-1)
    for _ in range(swaps):
        removed = False
        for index in rng.permutation(np.flatnonzero(flat)):
            flat[index] = 0
            if len(components(result)) == 1:
                removed = True
                break
            flat[index] = 1
        if not removed:
            return None
    adjacency = neighbors(*grid.shape)
    for _ in range(swaps):
        available = [i for i in np.flatnonzero(flat == 0) if all(flat[n] == 0 for n in adjacency[i])]
        if not available:
            return None
        flat[int(rng.choice(available))] = 1
    assert result.sum() == grid.sum() and len(components(result)) == swaps + 1
    return result


def local_potential(grid: np.ndarray, block_size: int, rng: np.random.Generator) -> dict:
    """Enumerate one selected block to ask if ANY improving move is available."""
    checker = Checker()
    original_penalty = checker.penalty(grid)
    block = select_block(grid, block_size, rng, checker)
    assignments, weights = candidate_distribution(grid, block, np.full((len(block), 2), 0.5), 1, True, checker)
    unchanged = np.all(assignments == grid.reshape(-1)[block], axis=1)
    original_weight = float(weights[unchanged][0])
    improvement = int(round(np.log(weights.max() / original_weight)))
    return {"block_size": block_size, "selected_cells": len(block), "candidates": len(assignments),
            "initial_components": original_penalty + 1, "best_component_reduction": improvement,
            "has_improvement": improvement > 0,
            "uniform_support_improvement_fraction": float(np.mean(weights > original_weight * (1 + 1e-9))),
            "checker_calls": checker.calls}


def repair_diagnostics(validation: np.ndarray, seed: int, limit: int) -> tuple[dict, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    # This model is an interface holder only: uniform_weights makes ZERO calls.
    model = MaskedTransformer(ModelConfig(height=validation.shape[1], width=validation.shape[2],
                                         hidden=8, layers=1, heads=2, dropout=0))
    disconnected = [grid for grid in validation if len(components(grid)) > 1][:limit]
    cases = {"natural_disconnected_validation": disconnected}
    artifacts = {}
    connected = [grid for grid in validation if len(components(grid)) == 1]
    corruption_attempts = {}
    for swaps in (1, 4):
        originals, damaged = [], []
        attempts = 0
        for grid in connected:
            if len(damaged) == limit:
                break
            attempts += 1
            corrupted = corrupt_connected(grid, swaps, rng)
            if corrupted is not None:
                originals.append(grid)
                damaged.append(corrupted)
        name = f"isolated_relocations_{swaps}"
        cases[name] = damaged
        corruption_attempts[name] = {"sources_tried": attempts, "constructed": len(damaged)}
        if damaged:
            artifacts[f"{name}_original"] = np.stack(originals)
            artifacts[f"{name}_damaged"] = np.stack(damaged)
    results = {}
    for name, grids in cases.items():
        if not grids:
            results[name] = {"samples": 0}
            continue
        rows = []
        for index, grid in enumerate(grids):
            for block in (8, 12):
                # The same tie-breaking stream makes the larger block contain
                # the smaller block, isolating block capacity from localization.
                rows.append(local_potential(grid, block, np.random.default_rng(np.random.SeedSequence([seed, index]))))
        control_results = []
        artifacts[f"{name}_inputs"] = np.stack(grids)
        for beta in (1.0, 4.0):
            success = 0
            used_rounds = []
            successes_by_budget = {str(budget): 0 for budget in (0, 4, 8, 16, 32)}
            final_grids = []
            edit_distances = []
            for index, grid in enumerate(grids):
                final, report = repair(model, grid, np.full(grid.shape, 0.5), int(grid.sum()),
                                       "uniform_weights", 32, 8, beta,
                                       np.random.default_rng(np.random.SeedSequence([seed, index])))
                assert int(final.sum()) == int(grid.sum()) and report["model_calls"] == 0
                success += report["success"]
                used_rounds.append(report["repair_rounds"])
                final_grids.append(final)
                edit_distances.append(float(np.mean(final != grid)))
                for budget in successes_by_budget:
                    successes_by_budget[budget] += any(step["success"] for step in report["trace"][:int(budget)])
            artifacts[f"{name}_repaired_beta_{int(beta)}"] = np.stack(final_grids)
            control_results.append({"beta": beta, "block_size": 8, "max_rounds": 32,
                                    "successes": success, "attempts": len(grids),
                                    "success_fraction": success / len(grids),
                                    "successes_by_budget": successes_by_budget,
                                    "mean_input_hamming_distance": float(np.mean(edit_distances)),
                                    "mean_rounds": float(np.mean(used_rounds)), "model_calls": 0})
        results[name] = {"samples": len(grids), "one_block_potential": rows, "constraint_only_repair": control_results}
        print(f"  {validation.shape[1]}x{validation.shape[2]} {name}: {len(grids)} cases", flush=True)
    return {"cases": results, "corruption_construction": corruption_attempts}, artifacts


def plot_study(output: Path, datasets: dict[str, tuple[dict, dict]], results: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError as error:
        raise RuntimeError("Plots require the optional extra: pip install -e '.[plots]'") from error
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    for size in (8, 16):
        key = f"diverse{size}"
        splits, manifest = datasets[key]
        train = splits["train"]
        names = np.array(manifest["splits"]["train"]["families"])
        counts = train.sum(axis=(1, 2))
        fig, axes = plt.subplots(3, 9, figsize=(17, 8), facecolor="#f6f8fb")
        for row, family in enumerate(("growth", "walk", "field")):
            for col, target in enumerate((size * size // 4, 3 * size * size // 8, size * size // 2)):
                selected = train[(names == family) & (counts == target)][:3]
                for sample, grid in enumerate(selected):
                    axis = axes[row, col * 3 + sample]
                    count = len(components(grid))
                    axis.imshow(grid, cmap=ListedColormap(["white", "#147d92" if count == 1 else "#da785c"]), vmin=0, vmax=1)
                    axis.set_xticks([])
                    axis.set_yticks([])
                    axis.set_title(f"{target} cells · {count} comp.", fontsize=8)
                    axis.set_xticks(np.arange(-0.5, size, 1), minor=True)
                    axis.set_yticks(np.arange(-0.5, size, 1), minor=True)
                    axis.grid(which="minor", color="#dfe6ed", linewidth=0.25)
                    axis.tick_params(which="both", bottom=False, left=False)
                    for spine in axis.spines.values():
                        spine.set_visible(False)
                    if col == sample == 0:
                        axis.set_ylabel(family.upper(), fontweight="bold")
        fig.suptitle(f"New generator · {size}×{size} · 25%, 37.5%, 50% occupancy\nTeal = connected; orange = disconnected; first examples in each family/count stratum", fontsize=15)
        fig.subplots_adjust(left=0.04, right=0.99, bottom=0.04, top=0.83, wspace=0.15, hspace=0.38)
        fig.savefig(output / f"diverse{size}_examples.png", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5), facecolor="#f6f8fb")
    for column, name in enumerate(("legacy8", "diverse8", "legacy16", "diverse16")):
        train, _ = datasets[name]
        grids = train["train"]
        axes[0, column].hist(grids.sum((1, 2)) / grids[0].size, bins=np.linspace(0, 1, 17), color="#147d92")
        axes[0, column].set(title=name, xlabel="Occupied fraction", ylabel="Training examples")
        image = axes[1, column].imshow(grids.mean(0), vmin=0, vmax=1, cmap="viridis")
        axes[1, column].set(xticks=[], yticks=[], xlabel="Mean occupied-cell map")
    colorbar_axis = fig.add_axes([0.94, 0.12, 0.012, 0.30])
    fig.colorbar(image, cax=colorbar_axis, label="Occupation probability")
    fig.suptitle("Generator design check — train splits only", fontsize=17)
    fig.subplots_adjust(top=0.88, bottom=0.08, left=0.06, right=0.91, hspace=0.4, wspace=0.45)
    fig.savefig(output / "generator_comparison.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#f6f8fb")
    for size, color in ((8, "#8264bc"), (16, "#147d92")):
        for method, style in (("uniform_exact_count", "--"), ("empirical_marginals_then_count_correction", "-")):
            rows = [r for r in results["connectivity_controls"] if r["size"] == size and r["method"] == method]
            label = f"{size}×{size} · " + ("uniform" if method == "uniform_exact_count" else "cell marginals")
            # Pool equal-sized runs across data seeds at each density.
            densities = sorted({r["density"] for r in rows})
            rates = [np.mean([r["connected_fraction"] for r in rows if r["density"] == density]) for density in densities]
            axes[0].plot(np.array(densities) * 100, np.array(rates) * 100, style, color=color, marker="o", label=label)
    axes[0].set(xlabel="Occupied fraction (%)", ylabel="Connected outputs (%)", ylim=(-3, 103), title="Simple sampler controls — no FM training")
    axes[0].legend(fontsize=8)
    rows = []
    for size in (8, 16):
        for name, case in results["repair_diagnostics"][str(size)]["cases"].items():
            control = case.get("constraint_only_repair", [])
            if control:
                rows.append((f"{size}×{size}\n" + name.replace("natural_disconnected_validation", "natural").replace("isolated_relocations_", "relocate "), control))
    x = np.arange(len(rows))
    for offset, beta, color in ((-0.18, 1.0, "#da785c"), (0.18, 4.0, "#147d92")):
        axes[1].bar(x + offset, [100 * next(c["successes_by_budget"]["16"] / c["attempts"] for c in controls if c["beta"] == beta) for _, controls in rows], width=0.35, color=color, label=f"beta={beta:g}")
    axes[1].set(xticks=x, xticklabels=[label for label, _ in rows], ylim=(0, 105), ylabel="Repair success (%)", title="Constraint-only control · block 8 · 16 rounds")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].legend(fontsize=8)
    fig.suptitle("Difficulty checks are diagnostics, not learned FM performance", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(output / "difficulty_controls.png", dpi=150)
    plt.close(fig)


def run_study(output: str | Path, samples: int = 900, seeds: tuple[int, ...] = (27, 28, 29),
              draws: int = 300, repair_cases: int = 8, plots: bool = False) -> Path:
    output = new_run(output)
    results = {"dataset_statistics": {}, "connectivity_controls": [], "repair_diagnostics": {},
               "settings": {"samples_per_dataset": samples, "seeds": list(seeds), "control_draws_per_seed": draws,
                            "repair_cases_per_type": repair_cases},
               "warning": "Exploratory data/constraint checks only. No learned FM model is trained; prototype test splits are not analyzed."}
    datasets = {}
    for seed in seeds:
        for size in (8, 16):
            for kind in ("legacy", "diverse"):
                name = f"{kind}{size}"
                config = DataConfig(height=size, width=size, samples=samples, seed=seed,
                                    generator=kind, symmetry_unique=kind == "diverse")
                location = output / f"{name}_seed_{seed}"
                save_dataset(config, location)
                splits, manifest = load_dataset(location)
                results["dataset_statistics"][f"{name}_seed_{seed}"] = {
                    split: dataset_statistics(splits[split]) for split in ("train", "validation")}
                if seed == seeds[0]:
                    datasets[name] = (splits, manifest)
                if kind == "diverse":
                    results["connectivity_controls"].extend(connectivity_controls(splits["train"], draws, seed))
                print(f"Generated and checked {name}, seed {seed}", flush=True)
    for size in (8, 16):
        diagnostic, arrays = repair_diagnostics(datasets[f"diverse{size}"][0]["validation"], seeds[0], repair_cases)
        results["repair_diagnostics"][str(size)] = diagnostic
        np.savez_compressed(output / f"controlled_corruptions_{size}.npz", **arrays)
        print(f"Checked local repairability for {size}x{size}", flush=True)
    write_json(output / "results.json", results)
    write_json(output / "metadata.json", metadata(results["settings"]))
    if plots:
        plot_study(output, datasets, results)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=900)
    parser.add_argument("--seeds", type=int, nargs="+", default=[27, 28, 29])
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--repair-cases", type=int, default=8)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if args.samples < 90 or args.draws < 1 or args.repair_cases < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use >=90 samples, positive draws/cases, and distinct seeds")
    print(run_study(args.output, args.samples, tuple(args.seeds), args.draws, args.repair_cases, args.plots))
