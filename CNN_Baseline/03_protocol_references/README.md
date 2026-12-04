# CNN round 03: reference models under the validation-only protocol

These runs are the reference models for the annotation study in [`ViT_PatchVisionX/05_annotation_guidance`](../../ViT_PatchVisionX/05_annotation_guidance). They use the same rules ([`docs/PROTOCOL.md`](../../docs/PROTOCOL.md)): 300 epochs, early stopping off, best epoch chosen on the 600 validation photos, test set not read.

> **These are validation results.** They cannot be compared directly with the test numbers of rounds 01 and 02.

| Run | Model | Parameters | Seed | Score | Best validation top-1 (epoch) |
|---|---|---|---|---|---|
| `cnn_small` | ResNet-style CNN, round 01 recipe | 4.22 M | 42 | 45.05 | 45.33 (154) |
| `cnn_large` | ResNet-style CNN, round 01 recipe | 11.28 M | 42 | 45.85 | 46.00 (140) |
| `cnn_small_dp0.3_auto` | CNN small with the ViT's best recipe (drop-path 0.3, `auto` augmentation) | 4.22 M | 42 | 42.87 | 43.17 (231) |
| `cnn_small_dp0.3_auto` | same | 4.22 M | 43 | 42.37 | 42.50 (250) |
| `pvtv2_b0` | Pyramid Vision Transformer v2 B0, from scratch | 3.46 M | 42 | 40.18 | 40.33 (221) |
| `plain_vit` | textbook ViT from the proposal (6 blocks, 384 dimensions, class token) | 11.10 M | 42 | 14.73 | 15.33 (137) |

The score is the best 10-epoch rolling mean of validation top-1.

- **The ViT's recipe does not transfer to the CNN.** Drop-path 0.3 with `auto` augmentation is about 2.4 points below the round 01 recipe, in both seeds. Round 02 found a recipe that does help CNN small (weight decay 0.2, label smoothing 0.2, drop-path 0.2, no Mixup/CutMix).
- **PVTv2-B0 trails the CNN of similar size** by about 5 points, with no tuning of its own.
- **The textbook ViT fails from scratch on this data** (15 %), with no tuning of its own. The graph-attention plain ViT in [`Vision_Transformer`](../../Vision_Transformer) reaches 42 %.

## How this folder differs from rounds 01 and 02

The `cnn/` package here is round 01's, with these additions:

- `--final-test`: the test set is read only when asked.
- `cnn/transformers.py`: the textbook ViT and PVTv2-B0.
- Stochastic depth and dropout options for the CNN, and the tuning runs `cnn_small_<trial>`.
- `cnn_small_r2`: round 02's CNN small recipe under this protocol.
- `<name>_guided`: bird boxes during training only, as in the ViT's `g_box`. The box-guided crop is turned on, and the box-attention loss is applied to the class activation map of the last feature map.
- `<name>_n5` and `<name>_n10`: 5 or 10 training photos per species.

The last three groups are defined and tested but were not run before the project ended. [`run_queue.py`](../../ViT_PatchVisionX/05_annotation_guidance/run_queue.py) in the ViT folder runs them (stages `cnn` and `data`).

Round 02 has its own copy of the CNN code and already covers the CNN regularization search, so only `dp0.3_auto` was run here.

## How to run

From inside this folder:

```
python train.py cnn_small 42
python train.py pvtv2_b0 42
python train.py cnn_small_dp0.3_auto 43
python train.py cnn_small 42 --final-test    # only after the final settings are frozen
```
