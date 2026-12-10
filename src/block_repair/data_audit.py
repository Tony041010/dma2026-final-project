"""Audit valid-shape coverage in an existing dataset, without training a model.

Uses training and validation only. Geometry descriptors are coverage diagnostics,
not a universal definition of a good shape. Background holes use 8-connectivity
to complement the foreground's 4-connectivity.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .data import load_dataset
from .grid_features import features
from .grid import components, neighbors
from .utils import fingerprint, metadata, new_run, write_json


def hole_sizes(grid: np.ndarray) -> list[int]:
    """Areas of enclosed 8-connected empty regions; padded exterior is excluded."""
    background = np.pad(grid == 0, 1, constant_values=True)
    height, width = background.shape
    unseen = set(np.flatnonzero(background).tolist())
    sizes = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        stack = [start]
        size = 0
        while stack:
            index = stack.pop()
            size += 1
            row, col = divmod(index, width)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    r, c = row + dr, col + dc
                    nxt = r * width + c
                    if 0 <= r < height and 0 <= c < width and nxt in unseen:
                        unseen.remove(nxt)
                        stack.append(nxt)
        sizes.append(size)
    # Padding guarantees index zero belongs to the first, exterior component.
    return sorted(sizes[1:], reverse=True)


def hole_count(grid: np.ndarray) -> int:
    return len(hole_sizes(grid))


def articulation_metrics(grid: np.ndarray) -> tuple[int, float]:
    """Tarjan traversal: articulation count and worst fraction separated from main body.

    For each occupied cell's deletion, split sizes are computed from DFS subtrees.
    Severity is (remaining area - largest remaining component) / remaining area.
    Defined here for a connected, nonempty foreground only.
    """
    flat = grid.reshape(-1)
    occupied = np.flatnonzero(flat)
    if len(occupied) <= 2:
        return 0, 0.0
    adjacency = neighbors(*grid.shape)
    discovered = np.full(grid.size, -1, dtype=int)
    low = np.zeros(grid.size, dtype=int)
    subtree = np.ones(grid.size, dtype=int)
    clock = 0
    cuts = 0
    worst = 0.0

    def visit(index: int, parent: int) -> None:
        nonlocal clock, cuts, worst
        discovered[index] = low[index] = clock
        clock += 1
        separated = []
        children = 0
        for nxt in adjacency[index]:
            if not flat[nxt] or nxt == parent:
                continue
            if discovered[nxt] < 0:
                children += 1
                visit(nxt, index)
                subtree[index] += subtree[nxt]
                low[index] = min(low[index], low[nxt])
                if low[nxt] >= discovered[index]:
                    separated.append(int(subtree[nxt]))
            else:
                low[index] = min(low[index], discovered[nxt])
        is_cut = children > 1 if parent == -1 else bool(separated)
        if is_cut:
            cuts += 1
            remainder = len(occupied) - 1 - sum(separated)
            largest = max([remainder, *separated])
            worst = max(worst, (len(occupied) - 1 - largest) / (len(occupied) - 1))

    visit(int(occupied[0]), -1)
    if np.any(discovered[occupied] < 0):
        raise ValueError("Articulation metrics require a connected grid")
    return cuts, worst


def translation_symmetry_key(grid: np.ndarray) -> bytes:
    """Exact shape identity up to translation and square-grid D4 operations."""
    variants = []
    for rotation in range(4):
        transformed = np.rot90(grid, rotation)
        for value in (transformed, np.fliplr(transformed)):
            rows, cols = np.nonzero(value)
            cropped = value[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
            dimensions = b"".join(int(size).to_bytes(4, "little") for size in cropped.shape)
            variants.append(dimensions + cropped.tobytes())
    return min(variants)


def describe(grid: np.ndarray) -> dict:
    groups = components(grid)
    area = int(grid.sum())
    row, col = np.nonzero(grid)
    height, width = grid.shape
    bbox_height, bbox_width = int(np.ptp(row)) + 1, int(np.ptp(col)) + 1
    coordinates = np.column_stack((row, col)).astype(float)
    covariance = np.cov(coordinates, rowvar=False) if area > 1 else np.zeros((2, 2))
    eigenvalues = np.linalg.eigvalsh(covariance)
    degree = np.array([sum(grid.reshape(-1)[n] for n in neighbors(height, width)[i])
                       for i in np.flatnonzero(grid)])
    perimeter, compactness = features(grid[None])[0, -2:]
    cuts, bottleneck = articulation_metrics(grid) if len(groups) == 1 else (None, None)
    holes = hole_sizes(grid)
    return {
        "area": area, "components": len(groups), "connected": len(groups) == 1,
        "perimeter": float(perimeter), "compactness": float(compactness),
        "holes": len(holes), "largest_hole_area": max(holes, default=0),
        "total_hole_area": sum(holes), "single_cell_holes": sum(area == 1 for area in holes),
        "thin_cell_fraction": float(np.mean(degree <= 2)),
        "interior_cell_fraction": float(np.mean(degree == 4)),
        "articulation_cells": cuts, "articulation_fraction": None if cuts is None else cuts / area,
        "bottleneck_severity": bottleneck,
        "covariance_aspect_ratio": float(np.sqrt(eigenvalues[-1] / max(eigenvalues[0], 1e-8))) if eigenvalues[-1] > 0 else 1.0,
        "bbox_fill": area / (bbox_height * bbox_width),
        "bbox_height": bbox_height, "bbox_width": bbox_width,
        "touched_borders": int(np.any(grid[0])) + int(np.any(grid[-1])) + int(np.any(grid[:, 0])) + int(np.any(grid[:, -1])),
        "centroid_row": float(row.mean() / (height - 1)),
        "centroid_col": float(col.mean() / (width - 1)),
    }


def group_summary(rows: list[dict]) -> dict:
    connected = [row for row in rows if row["connected"]]
    result = {"samples": len(rows), "connected": len(connected),
              "connected_fraction": len(connected) / len(rows) if rows else None,
              "connected_metrics": {}}
    for name in ("compactness", "holes", "largest_hole_area", "total_hole_area", "single_cell_holes",
                 "thin_cell_fraction", "interior_cell_fraction", "articulation_fraction",
                 "bottleneck_severity", "covariance_aspect_ratio", "bbox_fill", "touched_borders"):
        values = np.array([row[name] for row in connected], dtype=float)
        result["connected_metrics"][name] = {
            "mean": float(values.mean()) if len(values) else None,
            "p10": float(np.quantile(values, 0.1)) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
            "p90": float(np.quantile(values, 0.9)) if len(values) else None,
        }
    if connected:
        # Thresholds define explicit descriptive buckets, not acceptance criteria.
        result["connected_coverage"] = {
            "has_holes": float(np.mean([r["holes"] >= 1 for r in connected])),
            "has_hole_area_ge_16": float(np.mean([r["largest_hole_area"] >= 16 for r in connected])),
            "elongated_aspect_ge_3": float(np.mean([r["covariance_aspect_ratio"] >= 3 for r in connected])),
            "mostly_thin_degree_le_2_ge_75pct": float(np.mean([r["thin_cell_fraction"] >= .75 for r in connected])),
            "severe_bottleneck_ge_20pct": float(np.mean([r["bottleneck_severity"] >= .2 for r in connected])),
            "touches_any_border": float(np.mean([r["touched_borders"] > 0 for r in connected])),
            "touches_all_borders": float(np.mean([r["touched_borders"] == 4 for r in connected])),
            "bbox_fill_ge_75pct": float(np.mean([r["bbox_fill"] >= .75 for r in connected])),
        }
    return result


def coverage_probes() -> dict[str, np.ndarray]:
    """Illustrative valid 96-cell shapes; probes are not an evaluation target bank."""
    compact = np.zeros((16, 16), dtype=np.uint8)
    compact[4:12, 2:14] = 1
    ring = np.zeros_like(compact)
    ring[2:14, 2:14] = 1
    ring[5:11, 4:12] = 0
    snake = np.zeros_like(compact)
    for index, row in enumerate(range(2, 14, 2)):
        snake[row, 1:15] = 1
        snake[row + 1, 14 if index % 2 == 0 else 1] = 1
    snake[14, 1:7] = 1
    lobes = np.zeros_like(compact)
    lobes[4:11, :6] = 1
    lobes[4:11, 10:] = 1
    lobes[7, 6:10] = 1
    lobes[11, 1:5] = 1
    lobes[11, 11:15] = 1
    probes = {"interior_compact": compact, "large_hole_ring": ring,
              "thin_serpentine": snake, "two_lobes_bridge": lobes}
    for grid in probes.values():
        assert int(grid.sum()) == 96 and len(components(grid)) == 1
    return probes


def nearest_training_shapes(training: np.ndarray, queries: np.ndarray) -> list[dict]:
    """Exact minimum Hamming over D4 transforms, matching area, occupied layout frame.

    This does not optimize over translations. D4 operations transform the query;
    its matched training grid is left in its stored orientation.
    """
    lookup = np.array([int(value).bit_count() for value in range(256)], dtype=np.uint8)
    packed = np.packbits(training.reshape(len(training), -1), axis=1)
    train_counts = training.sum((1, 2))
    results = []
    for index, grid in enumerate(queries):
        target = int(grid.sum())
        eligible = np.flatnonzero(train_counts == target)
        if not len(eligible):
            raise ValueError("No matching-count training reference")
        variants = np.stack([value for rotation in range(4)
                             for value in (np.rot90(grid, rotation), np.fliplr(np.rot90(grid, rotation)))])
        encoded = np.packbits(variants.reshape(8, -1), axis=1)
        distances = lookup[np.bitwise_xor(encoded[:, None, :], packed[eligible][None, :, :])].sum(axis=-1)
        transform, match = np.unravel_index(np.argmin(distances), distances.shape)
        changed_cells = int(distances[transform, match])
        results.append({"query_index": index, "training_index": int(eligible[match]),
                        "transform": int(transform), "area": target, "changed_cells": changed_cells,
                        "grid_hamming": changed_cells / grid.size,
                        "occupied_relocation_fraction": changed_cells / (2 * target)})
    return results


def plot_audit(output: Path, splits: dict, rows: list[dict], summary: dict, nearest: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    train_rows = [r for r in rows if r["split"] == "train"]
    families = sorted({row["family"] for row in train_rows})
    colors = {"growth": "#147d92", "walk": "#8264bc", "field": "#da785c"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), facecolor="#f6f8fb")
    connected = [sum(r["connected"] for r in train_rows if r["family"] == family) for family in families]
    sizes = [sum(r["family"] == family for r in train_rows) for family in families]
    positions = np.arange(len(families))
    axes[0, 0].bar(positions, connected, color="#147d92", label="Connected")
    axes[0, 0].bar(positions, np.array(sizes) - connected, bottom=connected, color="#da785c", label="Disconnected")
    for index, value in enumerate(connected):
        axes[0, 0].text(index, sizes[index] + 30, f"{value}/{sizes[index]}", ha="center", fontsize=9)
    axes[0, 0].set(xticks=positions, xticklabels=families, title="Connected training examples by source", ylabel="Layouts")
    axes[0, 0].set_ylim(0, max(sizes) * 1.15)
    axes[0, 0].legend(fontsize=8)
    for axis, metric, title in ((axes[0, 1], "compactness", "Compactness of connected layouts"),
                                (axes[0, 2], "thin_cell_fraction", "Fraction of occupied cells with degree ≤2"),
                                (axes[1, 0], "bottleneck_severity", "Worst single-cell bottleneck severity")):
        for family in families:
            values = [r[metric] for r in train_rows if r["connected"] and r["family"] == family]
            if len(values) >= 10:
                axis.hist(values, bins=20, density=True, histtype="step", linewidth=2,
                          label=f"{family} (n={len(values)})", color=colors.get(family))
        axis.set(title=title, xlabel=metric.replace("_", " "), ylabel="Density")
        axis.legend(fontsize=8)
    counts = sorted({r["area"] for r in train_rows})
    for family in families:
        fractions = [np.mean([r["holes"] >= 1 for r in train_rows
                             if r["connected"] and r["family"] == family and r["area"] == target]) for target in counts]
        axes[1, 1].plot(counts, np.array(fractions) * 100, marker="o", label=family, color=colors.get(family))
    axes[1, 1].set(title="Connected layouts containing holes", xlabel="Occupied cells", ylabel="Layouts (%)", ylim=(-3, 103))
    axes[1, 1].legend(fontsize=8)
    for target in counts:
        distances = [r["occupied_relocation_fraction"] for r in nearest if r["area"] == target]
        axes[1, 2].hist(distances, bins=20, density=True, histtype="step", linewidth=2, label=f"m={target}")
    axes[1, 2].set(title="Validation → training nearest shape (D4)", xlabel="Fraction of occupied cells relocated", ylabel="Density")
    axes[1, 2].legend(fontsize=8)
    fig.suptitle("Current data audit — connected shapes, not just unique arrays", fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(output / "coverage_dashboard.png", dpi=150)
    plt.close(fig)

    # Within a fixed count, show actual coverage buckets and sample diversity.
    selected_rows = [r for r in train_rows if r["connected"] and r["area"] == 96]
    if selected_rows:
        groups = [
            ("Most compact", sorted(selected_rows, key=lambda r: -r["compactness"])[:6]),
            ("Most elongated", sorted(selected_rows, key=lambda r: -r["covariance_aspect_ratio"])[:6]),
            ("Most holes", sorted(selected_rows, key=lambda r: -r["holes"])[:6]),
            ("Largest bottlenecks", sorted(selected_rows, key=lambda r: -r["bottleneck_severity"])[:6]),
        ]
        fig, axes = plt.subplots(4, 6, figsize=(13, 11), facecolor="#f6f8fb")
        for row_index, (name, examples) in enumerate(groups):
            for col, record in enumerate(examples):
                grid = splits["train"][record["index"]]
                axis = axes[row_index, col]
                axis.imshow(grid, cmap=ListedColormap(["white", "#243746"]), vmin=0, vmax=1)
                axis.set(xticks=[], yticks=[])
                axis.set_title(f"{record['family']} · holes {record['holes']}\naspect {record['covariance_aspect_ratio']:.1f} · cut {record['bottleneck_severity']:.2f}", fontsize=8)
                if col == 0:
                    axis.set_ylabel(name, fontsize=11)
        fig.suptitle("What the current connected subset actually covers\nAll examples have 96 occupied cells; extreme examples by stated descriptor, not random samples", fontsize=15)
        fig.subplots_adjust(left=.08, right=.98, top=.87, bottom=.03, wspace=.15, hspace=.4)
        fig.savefig(output / "coverage_examples.png", dpi=150)
        plt.close(fig)

    if "coverage_probes" in summary:
        probes = coverage_probes()
        fig, axes = plt.subplots(1, 4, figsize=(12, 4), facecolor="#f6f8fb")
        for axis, (name, grid) in zip(axes, probes.items()):
            descriptor = describe(grid)
            axis.imshow(grid, cmap=ListedColormap(["white", "#243746"]), vmin=0, vmax=1)
            axis.set(xticks=[], yticks=[], title=name.replace("_", " "))
            axis.set_xlabel(f"thin cells {descriptor['thin_cell_fraction']:.0%}\nlargest hole {descriptor['largest_hole_area']} · borders {descriptor['touched_borders']}", fontsize=9)
        fig.suptitle("Coverage probes — all connected, all 96 cells\nHand-constructed examples to expose support gaps; not samples from the generator", fontsize=14)
        fig.subplots_adjust(top=.73, bottom=.16, left=.03, right=.98, wspace=.1)
        fig.savefig(output / "coverage_probes.png", dpi=160)
        plt.close(fig)


def audit(dataset: str | Path, output: str | Path, plots: bool = False) -> Path:
    splits, manifest = load_dataset(dataset)
    output = new_run(output)
    rows = []
    for split in ("train", "validation"):
        names = manifest["splits"][split].get("families", ["unknown"] * len(splits[split]))
        for index, (grid, family) in enumerate(zip(splits[split], names)):
            rows.append({"split": split, "index": index, "family": family, **describe(grid)})
        print(f"Described {len(splits[split])} {split} layouts", flush=True)
    groups = {}
    for split in ("train", "validation"):
        selected = [row for row in rows if row["split"] == split]
        groups[split] = {"all": group_summary(selected), "by_family": {}, "by_count": {}, "by_family_count": {}}
        for family in sorted({row["family"] for row in selected}):
            groups[split]["by_family"][family] = group_summary([r for r in selected if r["family"] == family])
            for target in sorted({row["area"] for row in selected}):
                subset = [r for r in selected if r["family"] == family and r["area"] == target]
                groups[split]["by_family_count"][f"{family}_{target}"] = group_summary(subset)
        for target in sorted({row["area"] for row in selected}):
            groups[split]["by_count"][str(target)] = group_summary([r for r in selected if r["area"] == target])
    train_connected = [row["index"] for row in rows if row["split"] == "train" and row["connected"]]
    validation_connected = [row["index"] for row in rows if row["split"] == "validation" and row["connected"]]
    train = splits["train"][train_connected]
    validation = splits["validation"][validation_connected]
    nearest = nearest_training_shapes(train, validation)
    for row in nearest:
        row["query_index"] = validation_connected[row["query_index"]]
        row["training_index"] = train_connected[row["training_index"]]
    translated_train = {translation_symmetry_key(grid) for grid in train}
    translated_validation = [translation_symmetry_key(grid) for grid in validation]
    distances = np.array([row["occupied_relocation_fraction"] for row in nearest])
    summary = {
        "groups": groups,
        "connected_identity": {
            "training_examples": len(train), "training_translation_D4_unique": len(translated_train),
            "validation_examples": len(validation),
            "validation_exact_translation_D4_matches_to_training": sum(key in translated_train for key in translated_validation),
        },
        "nearest_connected_training_shape": {
            "distance": "Same-area minimum over D4, without translation optimization; changed_cells/(2*area)",
            "mean_relocation_fraction": float(distances.mean()),
            "p10": float(np.quantile(distances, .1)), "median": float(np.median(distances)), "p90": float(np.quantile(distances, .9)),
            "within_1_relocated_cell": sum(r["changed_cells"] <= 2 for r in nearest),
            "within_2_relocated_cells": sum(r["changed_cells"] <= 4 for r in nearest),
            "within_4_relocated_cells": sum(r["changed_cells"] <= 8 for r in nearest),
            "queries": len(nearest),
        },
        "definitions": {
            "holes": "Enclosed 8-connected background regions; occupied foreground uses 4-connectivity",
            "thin_cell_fraction": "Occupied cells with occupied-neighbor degree <=2; not a skeleton or branch count",
            "bottleneck_severity": "Largest fraction of remaining occupied area outside the main component after any one-cell deletion",
            "coverage_thresholds": "Descriptive, not validated quality acceptance thresholds",
            "scope": "Training and validation only; no final-test descriptor analysis or FM training",
        },
    }
    if splits["train"].shape[1:] == (16, 16) and any(row["area"] == 96 for row in rows):
        eligible = [row for row in rows if row["split"] == "train" and row["connected"] and row["area"] == 96]
        probe_report = {}
        for name, grid in coverage_probes().items():
            descriptor = describe(grid)
            percentiles = {}
            for key in ("compactness", "thin_cell_fraction", "largest_hole_area", "touched_borders", "bottleneck_severity"):
                values = np.array([r[key] for r in eligible])
                percentiles[key] = {"probe": descriptor[key],
                                    "training_fraction_strictly_below": float(np.mean(values < descriptor[key])),
                                    "training_fraction_equal": float(np.mean(values == descriptor[key])),
                                    "training_fraction_strictly_above": float(np.mean(values > descriptor[key]))}
            probe_report[name] = {"descriptor": descriptor, "same_count_connected_train_comparison": percentiles}
        summary["coverage_probes"] = probe_report
        np.savez_compressed(output / "coverage_probes.npz", **coverage_probes())
    write_json(output / "summary.json", summary)
    write_json(output / "nearest_shapes.json", nearest)
    with (output / "descriptors.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    info = metadata({"dataset": str(Path(dataset).resolve()), "plots": plots})
    info["dataset_manifest_sha256"] = fingerprint(Path(dataset) / "manifest.json")
    write_json(output / "metadata.json", info)
    if plots:
        plot_audit(output, splits, rows, summary, nearest)
    print(f"Audit artifacts: {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    audit(args.data, args.output, args.plots)
