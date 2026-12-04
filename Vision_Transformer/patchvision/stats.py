"""Statistics for the final comparison in docs/PROTOCOL.md, sections 3 and 6.

A run is one finished training with a test evaluation: a folder holding test_predictions.csv (image_id, label, pred)
and test_confusion_matrix.npy. A configuration is the same experiment over several seeds.
"""
from __future__ import annotations

from math import comb
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .metrics import look_alike_metrics


def load_correct(run_dir) -> pd.Series:
    """1.0 where the test image was classified correctly, indexed by image_id."""
    p = pd.read_csv(Path(run_dir) / "test_predictions.csv")
    return (p["pred"] == p["label"]).astype(float).set_axis(p["image_id"]).sort_index()


def seed_matrix(run_dirs: Sequence) -> pd.DataFrame:
    """Correctness of every test image (rows) in every seed (columns). All seeds must cover the same images."""
    columns = [load_correct(d) for d in run_dirs]
    for c in columns[1:]:
        if not c.index.equals(columns[0].index):
            raise ValueError("the runs were tested on different images")
    return pd.concat(columns, axis=1, keys=range(len(columns)))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_resamples: int = 10_000, seed: int = 0) -> Dict[str, float]:
    """Difference in accuracy, a minus b, in points. `a` and `b` hold each test image's accuracy averaged over seeds,
    in the same image order. Images are resampled with replacement; the p-value is two-sided, from the share of
    resampled differences on the other side of zero."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must cover the same images")
    diff = 100.0 * (a - b)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, 500):                      # in blocks, to bound memory
        stop = min(start + 500, n_resamples)
        means[start:stop] = diff[rng.integers(0, n, size=(stop - start, n))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    tail = min((means <= 0).mean(), (means >= 0).mean())
    return {"difference": float(diff.mean()), "ci_low": float(low), "ci_high": float(high),
            "p_value": float(min(1.0, max(2 * tail, 1.0 / n_resamples)))}


def holm(p_values: Sequence[float]) -> List[float]:
    """Holm-adjusted p-values, in the order given."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted, running = [0.0] * m, 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def exact_mcnemar(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Exact two-sided paired test for one seed. only_a = images only `a` gets right."""
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"only_a": only_a, "only_b": only_b, "p_value": p}


def compare(a_dirs: Sequence, b_dirs: Sequence, n_resamples: int = 10_000, seed: int = 0) -> Dict:
    """One comparison of configuration a against b, seed by seed (a_dirs[i] and b_dirs[i] share a seed)."""
    if len(a_dirs) != len(b_dirs):
        raise ValueError("both configurations need the same seeds")
    a, b = seed_matrix(a_dirs), seed_matrix(b_dirs)
    if not a.index.equals(b.index):
        raise ValueError("the configurations were tested on different images")
    per_seed = [100.0 * float(a[i].mean() - b[i].mean()) for i in range(len(a_dirs))]
    result = paired_bootstrap(a.mean(axis=1).to_numpy(), b.mean(axis=1).to_numpy(), n_resamples, seed)
    result.update(per_seed=per_seed, same_direction=bool(all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)),
                  mcnemar=[exact_mcnemar(a[i].to_numpy(), b[i].to_numpy()) for i in range(len(a_dirs))])
    return result


def apply_claim_rule(comparisons: Dict[str, Dict], alpha: float = 0.05) -> Dict[str, Dict]:
    """Adds the Holm-adjusted p-value across the given (primary) comparisons, and whether each one counts as a claim:
    the same direction in every seed and an adjusted p-value below alpha."""
    names = list(comparisons)
    adjusted = holm([comparisons[n]["p_value"] for n in names])
    for name, p in zip(names, adjusted):
        comparisons[name]["p_holm"] = p
        comparisons[name]["claim"] = bool(comparisons[name]["same_direction"] and p < alpha)
    return comparisons


def accuracy_summary(run_dirs: Sequence) -> Dict[str, float]:
    """Test top-1 of one configuration: mean and standard deviation over its seeds."""
    acc = [100.0 * float(load_correct(d).mean()) for d in run_dirs]
    return {"mean": float(np.mean(acc)), "std": float(np.std(acc, ddof=1)) if len(acc) > 1 else float("nan"),
            "per_seed": acc}


def look_alike_summary(run_dirs: Sequence, class_names: Sequence[str]) -> Dict[str, float]:
    """Within-group accuracy and confusion on the test set, averaged over seeds."""
    rows = [look_alike_metrics(np.load(Path(d) / "test_confusion_matrix.npy"), class_names) for d in run_dirs]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def freeze_confused_pairs(confusions: Sequence[np.ndarray], count: int) -> List[Tuple[int, int]]:
    """The `count` most confused species pairs, from validation confusion matrices summed over seeds. A pair's score
    is the number of images of either species predicted as the other. Ties go to the lower species indices."""
    total = np.sum([np.asarray(c, dtype=float) for c in confusions], axis=0)
    both = total + total.T
    pairs = [(float(both[i, j]), i, j) for i in range(len(both)) for j in range(i + 1, len(both)) if both[i, j] > 0]
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [(i, j) for _, i, j in pairs[:count]]


def confused_pair_rate(confusion: np.ndarray, pairs: Sequence[Tuple[int, int]]) -> float:
    """Share (%) of the test images of the species in `pairs` that are predicted as their partner species."""
    conf = np.asarray(confusion, dtype=float)
    partner = sum(conf[i, j] + conf[j, i] for i, j in pairs)
    species = sorted({s for pair in pairs for s in pair})
    return 100.0 * partner / max(conf[species].sum(), 1.0)
