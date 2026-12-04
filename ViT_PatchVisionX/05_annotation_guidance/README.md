# PatchVision-X round 05: which training-only annotations help?

Rounds 01 to 04 changed the training recipe. This round keeps one recipe and changes the **annotations the model may use during training**: nothing, bird boxes, part keypoints, or both. It also tests finer patches (12 x 12) and a second kind of self-supervised pretraining.

The annotations are used only as extra training losses. They are never an input, so nothing is needed at test time.

> **These are validation results.** Every run follows [`docs/PROTOCOL.md`](../../docs/PROTOCOL.md): the best epoch is chosen on the 600 validation photos and the test set is not read. Test numbers come only after the final settings are frozen. They cannot be compared directly with the test numbers of rounds 01 to 04.

## The short answer

| Run | Annotations used in training | Patches | Seeds | Score (validation top-1) |
|---|---|---|---|---|
| `g_none` | none | 16 x 16 | 42, 43 | 52.86 |
| `g_box` | bird boxes | 16 x 16 | 42, 43 | 54.17 |
| `g_keypoints` | part keypoints | 16 x 16 | 42, 43 | 56.13 |
| `g_both` | boxes and keypoints | 16 x 16 | 42 | 58.63 |
| `g_box_p12` | bird boxes | 12 x 12 | 42 | 59.37 |
| **`g_keypoints_p12`** | part keypoints | 12 x 12 | 42 | **63.12** |
| `g_box_pretrained` | bird boxes, after self-supervised pretraining | 16 x 16 | 42 | 41.97 |

The score is the protocol's decision score: the best 10-epoch rolling mean of validation top-1, averaged over the seeds run. A change counts only if it raises the score by at least 1.0 point.

1. **Keypoints beat boxes** by 1.96 points, with the same direction in both seeds.
2. **Boxes beat no annotations** by 1.31 points on average (0.64 with seed 42, 1.99 with seed 43).
3. **Using both** is 2.6 points above keypoints alone, on one seed.
4. **12 x 12 patches are the largest gain:** 5.9 points with boxes and 7.1 with keypoints, on one seed. Each run takes 5.8 hours against 2.6.
5. **Self-supervised pretraining hurt** by 11.5 points. Round 04 found the same with a different method (DINO).

Single-seed results can only screen an idea. The protocol requires three seeds before a result enters the final comparison.

## The recipe, the same for every run

Round 01's E4 recipe: `auto` augmentation, Mixup/CutMix on, drop-path 0.3, weight decay 0.05, label smoothing 0.1, EMA, flip-consistency loss, 300 epochs, early stopping off. Round 03's stronger regularizers are **not** used here.

| Run | Bird-box attention loss and box-guided crop | Part-keypoint loss |
|---|---|---|
| `g_none` | off | off |
| `g_box` | on | off |
| `g_keypoints` | off | on |
| `g_both` | on | on |

**Part-keypoint loss.** CUB marks up to 15 parts on each bird (beak, crown, wings and so on). When the model pools its 196 tokens down to 49, the first 15 pooling queries are trained to sit on these parts.

**12 x 12 patches.** The image is 216 x 216 and gives 18 x 18 = 324 tokens (81 after pooling), against 14 x 14 = 196 tokens with 16 x 16 patches.

**Self-supervised pretraining.** `pretrain.py` trains the encoder on the 5,394 training photos without labels (instance discrimination). `g_box_pretrained` then starts from those weights.

## Every run

| Run | Seed | Score | Best validation top-1 (epoch) | Memorizing gap | Attention on the bird | Part error |
|---|---|---|---|---|---|---|
| `g_none` | 42 | 52.83 | 53.00 (188) | 47.8 | 0.34 | 0.197 |
| `g_none` | 43 | 52.88 | 53.17 (202) | 45.8 | 0.35 | 0.210 |
| `g_box` | 42 | 53.47 | 53.67 (242) | 46.0 | 0.68 | 0.200 |
| `g_box` | 43 | 54.87 | 55.17 (242) | 45.2 | 0.68 | 0.208 |
| `g_keypoints` | 42 | 56.03 | 56.33 (193) | 43.8 | 0.34 | 0.094 |
| `g_keypoints` | 43 | 56.22 | 56.33 (273) | 43.5 | 0.33 | 0.091 |
| `g_both` | 42 | 58.63 | 58.83 (285) | 40.5 | 0.65 | 0.090 |
| `g_box_p12` | 42 | 59.37 | 59.67 (226) | 40.3 | 0.70 | 0.210 |
| `g_keypoints_p12` | 42 | 63.12 | 63.33 (176) | 36.8 | 0.34 | 0.088 |
| `g_box_pretrained` | 42 | 41.97 | 42.50 (202) | 57.8 | 0.59 | 0.237 |

- **Memorizing gap:** accuracy on clean training photos minus validation accuracy, in points. Lower is better.
- **Attention on the bird:** share of attention inside the bird box on validation photos. Only the box loss trains this.
- **Part error:** distance from each pooling query to its part, as a share of the image width, on validation photos. Lower is better.

Keypoints halve the part error and leave attention on the bird unchanged. Boxes do the opposite. The two signals teach different things, which fits `g_both` scoring highest at 16 x 16.

### How many keypoints are needed?

`g_keypoints` with keypoints from only a share of the training photos, seed 42:

| Share of training photos with keypoints | Score | Part error |
|---|---|---|
| 0 % (`g_none`) | 52.83 | 0.197 |
| 0.5 % | 53.43 | 0.125 |
| 1 % | 53.27 | 0.117 |
| 5 % | 56.75 | 0.095 |
| 10 % | 55.50 | 0.094 |
| 100 % | 56.03 | 0.094 |

On one seed, 5 % of the photos (about 270) gives the full gain. The differences between 5 %, 10 % and 100 % are within the noise of 600 validation photos.

### The two round 01 models under this protocol

`base` and `full` were rerun with round 01's `strong` augmentation for the full 300 epochs: `base` 41.82 and `full` 49.82.

## What is still missing

- **Test results.** None of these runs has been evaluated on the test set.
- **Seeds.** The protocol asks for seeds 42, 43 and 44. Seed 44 has not been run, and `g_both`, both 12 x 12 runs and the keypoint shares have one seed.
- **Round 03's recipe.** Drop-path 0.4, label smoothing 0.2 and weight decay 0.2 gave +1.8 test points in round 03. They have not been combined with keypoints or 12 x 12 patches.
- **`g_none_p12` and `g_both_p12`** are defined but not run.
- **Look-alike species metrics** need each run's `best_val_confusion.npy`. Only `g_box` and `g_box_pretrained` have it in this folder.
- **One run crashed.** The first `g_keypoints` attempt failed at start because the loss was not on the GPU. Its log is in `results/_crashed_g_keypoints/`; the fix and the rerun are in the Git history.

## How to run

From inside this folder:

```
python train.py g_keypoints 42            # trains, picks the best epoch on validation, does not read the test set
python train.py g_keypoints_p12 42
python pretrain.py 42                     # self-supervised pretraining, then: python train.py g_box_pretrained 42
python train.py g_keypoints 42 --final-test   # only after the final settings are frozen (protocol, section 5)
python watch_training.py g_keypoints 42   # live monitor in a second terminal
python tools/compare_guidance.py g_box g_keypoints --seeds 42 43   # the protocol's decision score
python tools/check_part_alignment.py      # draws the part points on real photos, after augmentation
```

Run names are defined in `guidance_trials()` and `patch_trials()` in [`Vision_Transformer/patchvision/config.py`](../../Vision_Transformer/patchvision/config.py). Results are written to `results/<run>/seed<seed>/`. The tests are in [`Vision_Transformer/tests`](../../Vision_Transformer/tests): from inside `Vision_Transformer/`, run `python -m pytest tests`.

All runs used an RTX 5090 with the packages in [`requirements-5090.txt`](../../requirements-5090.txt).
