"""Checks for the ablation, depth, recipe and data-size trials, CNN box guidance, and the final statistics.

Run from inside Vision_Transformer/:  python -m pytest tests
"""
import dataclasses
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

os.environ.setdefault("MPLBACKEND", "Agg")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "Vision_Transformer"))
sys.path.insert(0, str(REPO / "CNN_Baseline" / "03_protocol_references"))

from cnn.config import CNN_SUITE, CNNConfig
from cnn.config import get_experiment as get_cnn_experiment
from cnn.engine import CNNTrainer
from cnn.model import build_model as build_cnn
from patchvision import stats
from patchvision.config import (all_trials, component_trials, data_trials, depth_trials, get_trial, recipe_trials)
from patchvision.data import build_loaders, load_data_info, make_synthetic_dataset, select_per_class
from patchvision.losses import BBoxAttentionLoss
from patchvision.metrics import box_to_patch_mask

CPU = torch.device("cpu")
TRAIN = dict(epochs=2, warmup_epochs=1, batch_size=8, weights_every=0, clean_eval_every=1, clean_eval_size=8)


def changed_fields(a, b):
    out = {}
    for part in ("model", "train"):
        x, y = dataclasses.asdict(getattr(a, part)), dataclasses.asdict(getattr(b, part))
        out.update({f"{part}.{k}": (x[k], y[k]) for k in x if x[k] != y[k]})
    return out


# ---------------------------------------------------------------- trial definitions
def test_each_component_trial_changes_one_setting_of_g_box():
    base = get_trial("g_box")
    expected = {"g_box-lfe": "model.use_lfe", "g_box-multiscale": "model.use_multiscale",
                "g_box-gate": "model.use_sparse_gate", "g_box-bbox": "train.use_bbox_loss",
                "g_box-boxcrop": "train.use_box_crop", "g_box-cons": "train.use_consistency",
                "g_box-ema": "train.use_ema", "g_box+abspos": "model.keep_abs_pos"}
    assert set(component_trials()) == set(expected)
    for name, field in expected.items():
        assert list(changed_fields(base, get_trial(name))) == [field], name


def test_depth_trials_change_only_depth():
    base = get_trial("g_box")
    for name in depth_trials():
        diff = changed_fields(base, get_trial(name))
        assert list(diff) == ["model.depth"] and diff["model.depth"][1] in (2, 4, 6)


def test_recipe_trials_change_only_the_three_regularizers():
    for name in recipe_trials():
        diff = changed_fields(get_trial(name[:-3]), get_trial(name))
        assert diff == {"model.drop_path": (0.3, 0.4), "train.label_smoothing": (0.1, 0.2),
                        "train.weight_decay": (0.05, 0.2)}, name


def test_data_trials_change_only_the_number_of_images():
    for name in data_trials():
        base_name, count = name.rsplit("_n", 1)
        assert changed_fields(get_trial(base_name), get_trial(name)) == {"train.images_per_class": (None, int(count))}


def test_every_trial_name_is_unique_and_builds():
    names = list(all_trials())
    assert len(names) == len(set(names))
    for name in names:
        get_trial(name)


# ---------------------------------------------------------------- data-size sweep
def test_select_per_class_keeps_the_requested_number():
    records = [{"image_id": i, "label": i % 4} for i in range(40)]
    kept = select_per_class(records, 3, seed=1)
    assert pd.Series([r["label"] for r in kept]).value_counts().tolist() == [3, 3, 3, 3]
    assert kept == select_per_class(records, 3, seed=1)
    assert kept != select_per_class(records, 3, seed=2)
    assert [r["image_id"] for r in kept] == sorted(r["image_id"] for r in kept)
    assert len(select_per_class(records, 99, seed=1)) == 40


def test_fewer_images_keep_the_steps_per_epoch(tmp_path):
    paths = make_synthetic_dataset(tmp_path, n_classes=4, n_train=6, n_val=2, n_test=2, batch_size=8)
    info = load_data_info(paths)
    full = get_trial("g_none").train
    small = get_trial("g_none_n5").train
    small.images_per_class = 2
    for tc in (full, small):
        tc.batch_size, tc.clean_eval_size, tc.track_part_localization = 8, 100, False   # no part files here
    ds_full, dl_full = build_loaders(info, full, 42, 0, False)
    ds_small, dl_small = build_loaders(info, small, 42, 0, False)
    assert len(dl_small["train"]) == len(dl_full["train"])
    ids = [r["image_id"] for r in ds_small["train"].records]
    assert len(set(ids)) == 8 and len(ids) == len(ds_full["train"])
    assert pd.Series(ids).value_counts().max() - pd.Series(ids).value_counts().min() <= 1
    clean_ids = {ds_small["train_clean"].dataset.records[i]["image_id"] for i in ds_small["train_clean"].indices}
    assert clean_ids == set(ids)
    assert len(ds_small["val"]) == len(ds_full["val"]) and len(ds_small["test"]) == len(ds_full["test"])


# ---------------------------------------------------------------- CNN box guidance
def test_class_activation_map_explains_the_logit():
    torch.manual_seed(0)
    model = build_cnn(CNNConfig(num_classes=5)).eval()
    for block in model.modules():                                  # zero-initialised residual branches would hide the map
        if hasattr(block, "bn2"):
            torch.nn.init.ones_(block.bn2.weight)
    x = torch.randn(3, 3, 224, 224)
    labels = torch.tensor([0, 2, 4])
    feats = model.features(x)
    logits = model.classify(feats)
    assert torch.allclose(logits, model(x), atol=1e-6)
    raw = (feats * model.head.weight[labels][:, :, None, None]).sum(1)
    assert torch.allclose(raw.flatten(1).mean(1) + model.head.bias[labels], logits[torch.arange(3), labels], atol=1e-4)
    cam = model.class_activation(feats, labels)
    assert cam.shape == (3, 49) and torch.allclose(cam.sum(1), torch.ones(3), atol=1e-5)
    assert torch.equal(cam.argmax(1), raw.flatten(1).argmax(1))


def test_box_loss_moves_the_class_activation_into_the_box():
    torch.manual_seed(0)
    model = build_cnn(CNNConfig(num_classes=4))
    for block in model.modules():
        if hasattr(block, "bn2"):
            torch.nn.init.ones_(block.bn2.weight)
    x = torch.randn(4, 3, 224, 224)
    labels = torch.arange(4)
    mask = torch.zeros(4, 1, 224, 224)
    mask[:, :, :96, :96] = 1
    loss_fn, opt = BBoxAttentionLoss(), torch.optim.SGD(model.parameters(), lr=0.05)

    def mass():
        feats = model.features(x)
        return loss_fn([model.class_activation(feats, labels)], box_to_patch_mask(mask, feats.shape[-1]))

    before = mass()[1].mean().item()
    for _ in range(15):
        opt.zero_grad()
        mass()[0].backward()
        opt.step()
    assert mass()[1].mean().item() > before + 0.1


def test_guided_cnn_trains_and_records_attention_in_the_box(tmp_path):
    paths = make_synthetic_dataset(tmp_path, n_classes=4, n_train=6, n_val=2, n_test=2, batch_size=8)
    exp = get_cnn_experiment("cnn_small_guided", 42, None, TRAIN, run_name="guided")
    row = CNNTrainer(exp, paths, device=CPU, num_workers=0, quiet=True).run()
    history = pd.read_csv(Path(row["run_dir"]) / "history.csv")
    assert history["train_attn_in_box"].between(0, 1).all() and (history["train_attn"] > 0).all()
    assert not list(Path(row["run_dir"]).glob("test_*"))


def test_unguided_cnn_history_has_no_box_columns(tmp_path):
    paths = make_synthetic_dataset(tmp_path, n_classes=4, n_train=6, n_val=2, n_test=2, batch_size=8)
    exp = get_cnn_experiment("cnn_small", 42, None, TRAIN, run_name="plain")
    row = CNNTrainer(exp, paths, device=CPU, num_workers=0, quiet=True).run()
    assert "train_attn_in_box" not in pd.read_csv(Path(row["run_dir"]) / "history.csv").columns


def test_box_guidance_is_refused_for_models_without_activation_maps(tmp_path):
    paths = make_synthetic_dataset(tmp_path, n_classes=4, n_train=6, n_val=2, n_test=2, batch_size=8)
    exp = get_cnn_experiment("pvtv2_b0", 42, None, {**TRAIN, "use_bbox_loss": True}, run_name="refused")
    with pytest.raises(ValueError, match="class activation"):
        CNNTrainer(exp, paths, device=CPU, num_workers=0, quiet=True).run()


def test_cnn_suite_recipes():
    r2, guided = CNN_SUITE["cnn_small_r2"], CNN_SUITE["cnn_small_r2_guided"]
    assert r2["model"]["resnet_drop_path"] == 0.2 and r2["train"]["use_mixup_cutmix"] is False
    assert (r2["train"]["weight_decay"], r2["train"]["label_smoothing"], r2["train"]["aug_tier"]) == (0.2, 0.2, "auto")
    assert {k: v for k, v in guided["train"].items() if r2["train"].get(k) != v} == {"use_bbox_loss": True,
                                                                                     "use_box_crop": True}
    assert CNN_SUITE["cnn_small_guided_n5"]["train"]["images_per_class"] == 5


# ---------------------------------------------------------------- final statistics
def write_run(folder, correct, n_classes=4):
    folder.mkdir(parents=True)
    labels = np.arange(len(correct)) % n_classes
    preds = np.where(correct, labels, (labels + 1) % n_classes)
    pd.DataFrame({"image_id": np.arange(len(correct))[::-1], "label": labels[::-1], "pred": preds[::-1]}).to_csv(
        folder / "test_predictions.csv", index=False)
    conf = np.zeros((n_classes, n_classes))
    np.add.at(conf, (labels, preds), 1)
    np.save(folder / "test_confusion_matrix.npy", conf)
    return folder


def test_holm_matches_a_worked_example():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert stats.holm([]) == []


def test_exact_mcnemar_matches_the_binomial():
    a = np.array([1] * 8 + [0] * 2 + [1] * 5, dtype=bool)
    b = np.array([0] * 8 + [1] * 2 + [1] * 5, dtype=bool)
    result = stats.exact_mcnemar(a, b)
    assert (result["only_a"], result["only_b"]) == (8, 2)
    assert result["p_value"] == pytest.approx(2 * (1 + 10 + 45) / 1024)
    assert stats.exact_mcnemar(a, a)["p_value"] == 1.0


def test_paired_bootstrap_finds_a_real_difference_and_not_a_missing_one():
    rng = np.random.default_rng(0)
    b = (rng.random(2000) < 0.5).astype(float)
    better = np.where(rng.random(2000) < 0.2, 1.0, b)
    found = stats.paired_bootstrap(better, b, n_resamples=2000)
    assert found["difference"] == pytest.approx(100 * (better - b).mean())
    assert found["ci_low"] > 0 and found["p_value"] < 0.01
    same = stats.paired_bootstrap(b, rng.permutation(b), n_resamples=2000)
    assert same["ci_low"] < 0 < same["ci_high"] and same["p_value"] > 0.05
    assert stats.paired_bootstrap(better, b, 500, seed=3) == stats.paired_bootstrap(better, b, 500, seed=3)


def test_compare_and_claim_rule(tmp_path):
    rng = np.random.default_rng(1)
    base = [rng.random(400) < 0.5 for _ in range(3)]
    strong = [c | (rng.random(400) < 0.3) for c in base]
    mixed = [base[0] | (rng.random(400) < 0.3), base[1] | (rng.random(400) < 0.3), base[2] & (rng.random(400) < 0.7)]
    dirs = {name: [write_run(tmp_path / name / f"seed{i}", c) for i, c in enumerate(runs)]
            for name, runs in (("base", base), ("strong", strong), ("mixed", mixed))}
    result = stats.apply_claim_rule({"strong": stats.compare(dirs["strong"], dirs["base"], 2000),
                                     "mixed": stats.compare(dirs["mixed"], dirs["base"], 2000)})
    assert result["strong"]["same_direction"] and result["strong"]["claim"]
    assert len(result["strong"]["per_seed"]) == 3 and len(result["strong"]["mcnemar"]) == 3
    assert not result["mixed"]["same_direction"] and not result["mixed"]["claim"]
    assert result["strong"]["p_holm"] >= result["strong"]["p_value"]
    summary = stats.accuracy_summary(dirs["base"])
    assert summary["mean"] == pytest.approx(100 * np.mean([c.mean() for c in base]))
    assert summary["std"] == pytest.approx(np.std([100 * c.mean() for c in base], ddof=1))


def test_compare_refuses_runs_tested_on_different_images(tmp_path):
    a = write_run(tmp_path / "a", np.ones(10, dtype=bool))
    b = write_run(tmp_path / "b", np.ones(12, dtype=bool))
    with pytest.raises(ValueError, match="different images"):
        stats.compare([a], [b], 100)


def test_confused_pairs_are_frozen_from_validation_and_scored_on_test():
    val = np.zeros((4, 4))
    val[0, 1], val[1, 0], val[2, 3], val[0, 2] = 3, 2, 4, 1
    pairs = stats.freeze_confused_pairs([val, val], count=2)
    assert pairs == [(0, 1), (2, 3)]
    test = np.array([[6, 4, 0, 0], [2, 8, 0, 0], [0, 0, 9, 1], [0, 0, 0, 10]], dtype=float)
    assert stats.confused_pair_rate(test, pairs) == pytest.approx(100 * 7 / 40)
    assert stats.confused_pair_rate(test, [(0, 1)]) == pytest.approx(100 * 6 / 20)
