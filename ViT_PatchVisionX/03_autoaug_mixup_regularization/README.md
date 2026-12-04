# PatchVision-X, round 03: round 02's regularizers with Mixup/CutMix back on

![task](https://img.shields.io/badge/task-fine--grained%20classification-blue) ![dataset](https://img.shields.io/badge/dataset-CUB--200--2011-green) ![pretrained](https://img.shields.io/badge/pretrained%20weights-none-red) ![model](https://img.shields.io/badge/model-PatchVision--X%204.27M-orange) ![runs](https://img.shields.io/badge/runs-1%20of%201-brightgreen) ![best](https://img.shields.io/badge/best%20test%20top--1-54.82%25-brightgreen) ![seeds](https://img.shields.io/badge/seeds-1%20of%203-yellow)

Round 01 ([`../01_strongaug_mixup_cutmix`](../01_strongaug_mixup_cutmix)) and round 02 ([`../02_autoaug_nomix_regularization`](../02_autoaug_nomix_regularization)) left two separate findings about PatchVision-X trained **from scratch** on 5,394 photos (about 27 per species):

* **Mixup/CutMix is worth about 3 points.** Round 01's E4 kept it and reached 53.00 % test top-1; round 02 removed it and its base run dropped 3.3 points below round 01 `full`.
* **Drop-path 0.4 + label smoothing 0.2 + weight decay 0.2 are worth about 6 points without it.** Round 02's final run r8 reached 50.05 %, +6.0 over its own base run.

This round asks one question: **do the two add up?** It trains **one run**, round 02's r8 with Mixup/CutMix switched back on, and compares it with the three earlier best runs on the same test photos.

> **Jump to:** [Result in one minute](#1-the-result-in-one-minute) · [The model](#2-the-model) · [What changed](#3-what-changed) · [The plan](#4-the-plan-one-run) · [Results](#5-results) · [Learning](#6-how-training-went) · [Attention](#7-does-it-look-at-the-bird) · [The run in detail](#8-the-run-in-detail) · [Where the gain came from](#9-where-the-gain-came-from) · [Against the other models](#10-against-the-plain-vit-and-the-cnns) · [Learned](#11-what-we-learned) · [Limits](#12-limits) · [Run it](#13-run-it-yourself)

---

## 1. The result in one minute

| | Round 01 `full` | Round 01 E4 (`ovf5`) | Round 02 r8 | **Round 03: r8 + Mixup/CutMix** |
|---|---|---|---|---|
| Recipe | `strong` aug + Mixup/CutMix, early stopping | `full` + drop-path 0.3 + `auto` aug, Mixup/CutMix, 300 epochs | `auto` aug, **no** Mixup/CutMix, drop-path 0.4 + label smoothing 0.2 + weight decay 0.2, 300 epochs | round 02 r8 **with Mixup/CutMix on** |
| Validation top-1 | 48.50 % | 53.33 % | 51.67 % | **54.00 %** |
| **Test top-1** | 47.39 % | 53.00 % | 50.05 % | **54.82 %** |
| Test top-5 | 73.59 % | 78.10 % | 74.46 % | **79.24 %** |
| Test macro-F1 | 47.05 % | 52.74 % | 49.50 % | **54.56 %** |
| Memorizing gap | 49.8 pts | 46.8 pts | 48.8 pts | **45.3 pts** |
| Calibration error (ECE) | **5.95 %** | 10.45 % | 8.35 % | 18.33 % |
| Attention inside the bird box | 0.66 | 0.66 | 0.68 | **0.72** |

One seed (42), 5,794 unseen test photos, sampling noise about ±1.3 points.

1. **Yes, they add up. Round 03 is the best PatchVision-X so far:** 54.82 % test top-1. It is **+1.81 points over round 01's E4** (only round 03 right on 427 photos, only E4 on 322; p = 0.0001), the previous best.
2. **Mixup/CutMix is worth 4.75 points on top of round 02's regularizers** (round 03 vs round 02 r8, the only difference between them; 606 vs 331 photos, p < 0.0001).
3. **It is best on every accuracy measure, memorizes the least, and looks at the bird the most:** gap 45.3 points, 72 % of the attention inside the bird box.
4. **Its confidence numbers are the worst of the four:** it is 36.5 % sure on average while it is right 54.8 % of the time (strongly **under**-confident, ECE 18.3 %).
5. **Memorizing is still not solved:** it still reaches about 99 % on the training photos; the gap shrank by 1.5 points against E4, not more.

![Round 03 against the earlier best runs](docs/figures/pvx3_01_overview.png)

---

## 2. The model

The same PatchVision-X as rounds 01 and 02 (full description: [round 01, section 3](../01_strongaug_mixup_cutmix/README.md#3-the-model)). Nothing in the network was changed.

| | PatchVision-X |
|---|---|
| Tokenizer | convolutional, stride 16 → 196 tokens of 256 numbers |
| Position information | **LFE block** (small depthwise convolution), no position embedding |
| Attention | **multi-scale** sparse graph attention: 8 heads in 4 groups with 3 × 3, 5 × 5, 9 × 9 and whole-photo neighbourhoods |
| Blocks | 4 on 196 tokens, graph pooling to 49 tokens, 4 more (8 in total), MLP ratio 3 |
| Head | LayerNorm → average of the 49 tokens → linear layer → 200 species (no class token) |
| Drop-path | **0.4** (round 01 `full`: 0.1, E4: 0.3) |
| Parameters / compute | **4.27 M** / 1.55 GFLOPs |
| Pretrained weights | none |

```mermaid
flowchart LR
    P["Photo<br/>224x224x3"] --> T["Conv tokenizer<br/>196 tokens x 256"]
    T --> S1["4 blocks, 196 tokens<br/>LFE + multi-scale<br/>graph attention"]
    S1 --> GP["Graph pooling<br/>196 -> 49"]
    GP --> S2["4 blocks<br/>49 tokens"]
    S2 --> H["Average + linear<br/>200 species"]
    S1 -. "attention maps<br/>(training only)" .-> X["bird-box loss<br/>flip-consistency loss"]
    style X fill:#fff3e0,stroke:#e67e22,stroke-dasharray: 5 5
```

### The four training-time extras: all ON

| # | Extra | Setting (as in rounds 01 and 02) |
|---|---|---|
| 1 | Bird-box attention loss | weight 0.1: penalises attention outside the bird box |
| 2 | EMA weights | decay 0.999: the averaged weights are evaluated |
| 3 | Flip-consistency loss | each photo and its mirror image; prediction weight 1.0, attention weight 1.0 |
| 4 | Box-guided crop | 30 % of training photos first cropped to the bird box + 10 to 40 % margin |

Details and their measured effects: [round 01, section 4](../01_strongaug_mixup_cutmix/README.md#4-the-four-training-time-extras). The bird boxes are used only as a training signal; the model never gets them as input, and at test time it is just the network above.

---

## 3. What changed

Round 03 sits exactly between round 01's E4 and round 02's r8:

| Setting | Round 01 `full` | Round 01 E4 | Round 02 r8 | **Round 03** |
|---|---|---|---|---|
| Augmentation | `strong` | `auto` | `auto` | `auto` |
| **Mixup / CutMix** | on | on | **off** | **on** |
| Drop-path | 0.1 | 0.3 | 0.4 | **0.4** |
| Label smoothing | 0.1 | 0.1 | 0.2 | **0.2** |
| Weight decay | 0.05 | 0.05 | 0.2 | **0.2** |
| Stopping | early stopping, patience 60 | 300 epochs | 300 epochs | 300 epochs |
| Extras (box loss, flip-consistency, box crop, EMA) | on | on | on | on |

* **Against round 02 r8, only one thing changed:** Mixup/CutMix is back on. So the difference between them measures what Mixup/CutMix adds on top of the stronger regularizers.
* **Against E4, three things changed:** drop-path 0.3 → 0.4, label smoothing 0.1 → 0.2, weight decay 0.05 → 0.2. So the difference between them measures what the stronger regularizers add on top of Mixup/CutMix (together, not one by one).

Everything else is as in round 01 `full`: AdamW, learning rate 5e-4, 10 warm-up epochs + cosine to 1e-6, batch 64, gradient clip 1.0, bf16, the best epoch chosen on **validation** top-1. The trainer is round 01's ([`../../Vision_Transformer/patchvision/engine.py`](../../Vision_Transformer/patchvision/engine.py)), with SAM off.

### Mixup and CutMix

<details>
<summary><b>What they do (click to open)</b></summary>

For every training batch, one of the two is picked at random:

* **Mixup:** two photos are blended pixel by pixel (for example 70 % photo A + 30 % photo B), and the target is blended the same way (70 % species A + 30 % species B).
* **CutMix:** a rectangle from photo B is pasted into photo A; the target is split by the area of the rectangle.

The share `lam` is drawn fresh for every batch. The model never sees one clean photo with one clean label during training, which makes memorizing harder.

</details>

In this run **every one of the 25,200 training steps was mixed**: 12,529 with Mixup and 12,671 with CutMix (counted in the training log), average share of the first photo 0.59. The saved config ([`results/patchvision_x/r8_mixup_cutmix/seed42/config.json`](results/patchvision_x/r8_mixup_cutmix/seed42/config.json)) says `"use_mixup_cutmix": true`.

The `auto` augmentation (random crop + flip + one TrivialAugment operation + random erasing) is unchanged from round 02; see [round 02, section 3](../02_autoaug_nomix_regularization/README.md#the-auto-augmentation).

---

## 4. The plan: one run

```mermaid
flowchart LR
    A["Round 01 E4<br/>Mixup/CutMix ON<br/>53.00 %"] --> C["Round 03<br/>r8 + Mixup/CutMix"]
    B["Round 02 r8<br/>dp 0.4 + LS 0.2 + WD 0.2<br/>Mixup/CutMix OFF<br/>50.05 %"] --> C
    C --> D{"better than E4<br/>on the same photos?"}
    style C fill:#fde2e2,stroke:#c0392b
```

| Run | What it is |
|---|---|
| `r8_mixup_cutmix` | round 02's `r8_combined` with `use_mixup_cutmix = True` |

Rules: **one seed (42)**; the best epoch is picked on **validation only** (600 photos); the test set is read once, at the end. No other runs were trained in this round. Hardware: RTX 5090, PyTorch 2.11.

---

## 5. Results

| Run | Mixup/CutMix | Drop-path | Label smoothing | Weight decay | Best epoch | Val top-1 | Gap (pts) | **Test top-1** | Test top-5 | Test macro-F1 | Test ECE | Attention in box |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Round 01 `full` | on | 0.1 | 0.1 | 0.05 | 153 | 48.50 % | 49.8 | 47.39 % | 73.59 % | 47.05 % | 5.95 % | 0.66 |
| Round 01 E4 | on | 0.3 | 0.1 | 0.05 | 252 | 53.33 % | 46.8 | 53.00 % | 78.10 % | 52.74 % | 10.45 % | 0.66 |
| Round 02 r8 | off | 0.4 | 0.2 | 0.2 | 231 | 51.67 % | 48.8 | 50.05 % | 74.46 % | 49.50 % | 8.35 % | 0.68 |
| **Round 03 r8 + Mixup/CutMix** | **on** | **0.4** | **0.2** | **0.2** | 295 | **54.00 %** | **45.3** | **54.82 %** | **79.24 %** | **54.56 %** | 18.33 % | **0.72** |

*Gap = accuracy on augmentation-free training photos minus validation accuracy, at the chosen epoch. ECE = calibration error, lower is better. Round 03: 300 epochs, 147 minutes on the RTX 5090 (29.4 s per epoch, 128 images per step because of the flip-consistency loss). Tables: [`docs/tables/`](docs/tables).*

### Are the differences real? Paired test on the same test photos

![Paired tests](docs/figures/pvx3_02_paired_tests.png)

| Round 03 vs | Change, test top-1 | Only round 03 right | Only the other right | p | |
|---|---|---|---|---|---|
| **Round 01 E4** (previous best) | **+1.81** | 427 | 322 | **0.0001** | better |
| Round 02 r8 (only Mixup/CutMix differs) | **+4.75** | 606 | 331 | **< 0.0001** | better |
| Round 01 `full` | **+7.44** | 716 | 285 | **< 0.0001** | better |

This shows the differences are not caused by which test photos happened to be drawn. It does **not** show they survive a different random seed; that needs the three-seed runs.

### Accuracy against memorizing

![Gap vs accuracy](docs/figures/pvx3_04_gap_vs_accuracy.png)

Round 03 is the furthest up and to the left of every PatchVision-X run so far: the most accurate on validation (54.00 %) and the smallest gap (45.3 points). The grey dots are round 02's single-change runs r0 to r7.

---

## 6. How training went

![Learning curves](docs/figures/pvx3_03_learning_curves.png)

What the four panels show:
* **Validation top-1 (top left):** round 03 learns **slower** at first. At epoch 100 it is at 43.2 %, below round 02 r8 (45.5 %) and E4 (45.2 %). It catches up around epoch 150 and keeps climbing to the end: 52.5 % at epoch 200, 53.5 % at 250, 54.0 % at 300. Its best epoch is 295, so it was **still improving when training stopped**.
* **Validation loss (top right):** round 03 and E4 (both with Mixup/CutMix) go lowest, 2.06 and 2.05, and stay low. Round 02 r8 (no mixing) bottoms out earlier and higher (2.24 at epoch 130).
* **Training photos (bottom left):** round 03 memorizes the slowest. It first reaches 99 % on clean training photos at epoch 245, against 210 for E4, 180 for `full` and 130 for round 02 r8.
* **Gap (bottom right):** round 03 has the lowest gap almost the whole way; it ends at 45.3 points against 46.5 (E4), 49.2 (round 02 r8) and 52.3 (`full`, at epoch 213).

![Race](docs/animations/pvx3_race.gif)

*The race: validation accuracy of the four runs over 300 epochs. Round 01 `full` stopped early at epoch 213.*

### EMA weights

![EMA effect](docs/figures/pvx3_05_ema_effect.png)

Evaluating the slow-moving average of the weights instead of the latest weights is worth **+1.5 points** on average after epoch 50 (up to +5.3), a little less than in round 02 r0 (+2.0) and round 01 (+2.4).

---

## 7. Does it look at the bird?

![Attention on the bird](docs/figures/pvx3_06_attention_on_bird.png)

* **More than any earlier run.** 0.72 of the attention falls inside the bird box on the test photos, against 0.66 (round 01 `full` and E4), 0.68 (round 02 r8) and 0.34 for attention spread evenly.
* **It gets there early and stays high.** On validation it peaks at 0.76 at epoch 40, then slowly settles to 0.72. The earlier runs peak at 0.67 to 0.70.
* Mixup/CutMix alone does not explain it: E4 also used Mixup/CutMix and stayed at 0.66. It is the combination with the stronger regularizers that pushes attention onto the bird.

Sixteen test photos, spread through the test set (not hand-picked). Rows: the photo with its bird box (green, not shown to the model), the attention of the last block, and the mean attention over all blocks. Title colour: green = correct, red = wrong.

![Round 03 attention gallery](results/patchvision_x/r8_mixup_cutmix/seed42/test_attention_gallery.png)

### Is the sparse gate doing anything?

No, as in rounds 01 and 02: the gate stayed at 0.50 and none of its values fell below 0.1.

---

## 8. The run in detail

| | Round 03: r8 + Mixup/CutMix |
|---|---|
| **Test top-1** | **54.82 %** |
| Test top-5 | 79.24 % |
| Test macro-F1 | 54.56 % |
| Validation top-1 at the chosen epoch | 54.00 % |
| Memorizing gap | 45.3 pts |
| Calibration error (ECE) | 18.33 % (under-confident) |
| Attention inside the bird box | 0.72 |
| Chosen epoch / epochs run | 295 / 300 |
| Training time (RTX 5090) | 147 min (29.4 s per epoch) |
| Parameters / compute / latency (batch 1) | 4.27 M / 1.55 GFLOPs / 13.7 ms |

### Did it improve on round 01 E4?

![Did it improve on E4](docs/figures/pvx3_08_did_it_improve.png)

Yes, by a smaller margin than the other steps. On the same test photos, only round 03 is right on 427 and only E4 on 322 (+1.81 points, p = 0.0001); both are right on 2,750 and both wrong on 2,295. Species by species: 115 species better, 81 worse, 4 unchanged, median change +1.7 F1 points. The biggest gains are Winter Wren (+25), Brown Pelican (+15) and Brewer Sparrow (+14); the biggest losses Pelagic Cormorant (−16), Slaty backed Gull (−13) and Pine Warbler (−13).

### Did it improve on round 02 r8? (the effect of Mixup/CutMix)

![Did it improve on round 02 r8](docs/figures/pvx3_08b_vs_round02_r8.png)

Clearly. Only round 03 is right on 606 photos, only round 02 r8 on 331 (+4.75 points, p < 0.0001). 150 species better, 46 worse, 4 unchanged, median change +4.8 F1 points. The biggest gains are Least Auklet (+32), Winter Wren (+27) and American Three toed Woodpecker (+26); the biggest losses Elegant Tern (−15), Black Tern (−14) and Whip poor Will (−13).

### Are the confidence numbers honest?

![Calibration](docs/figures/pvx3_07_calibration.png)

* **No. Round 03 is the most under-confident run so far.** It is 36.5 % sure on average while it is right 54.8 % of the time; its reliability curve lies well above the diagonal at every confidence level (ECE 18.3 %).
* **This continues the round 01 and 02 pattern, more strongly.** Every PatchVision-X run is under-confident (says about 42 %). Round 03 is more accurate *and* less sure, so the distance between the two grows.
* **Likely cause:** label smoothing 0.2 and Mixup/CutMix both train the model on soft targets (never 100 % one species), which pushes confidence down. Label smoothing 0.2 alone already lowered it in round 02 (r4: 37.4 % sure, right 46.3 %); here it is combined with Mixup/CutMix. This was not tested separately.
* **The ranking of the answers is not affected:** top-1 and top-5 use only the order of the scores. The fix for the confidence numbers is temperature scaling on the validation set after training; it is not applied here.

### Which species are easy and which are hard?

![Species](docs/figures/pvx3_09_species.png)

| | Round 01 `full` | Round 01 E4 | Round 02 r8 | **Round 03** |
|---|---|---|---|---|
| Median species F1 | 47.6 | 54.3 | 51.1 | **56.7** |
| Species with F1 above 80 | 5 | **12** | 10 | **12** |
| Species with F1 below 20 | 17 | **6** | 13 | **6** |
| Species never recognised (F1 = 0) | 0 | 0 | 0 | 0 |

* **Easiest:** Evening Grosbeak (91.2), Green Violetear (87.1), Painted Bunting (86.8), Red bellied Woodpecker (86.2), White breasted Kingfisher (86.2): strong, unique colours or patterns.
* **Hardest:** American Crow (4.0), Shiny Cowbird (11.8), Herring Gull (12.2), Pelagic Cormorant (14.8), Black Tern (16.3): plain black, grey or white birds with close look-alikes.

### What does the model confuse?

![Confusions](docs/figures/pvx3_10_confusions.png)

The most common mistakes are between close relatives, mostly gulls, terns and jaegers: **Herring Gull → California Gull** (10 photos), **Long tailed Jaeger → Pomarine Jaeger** (9), **Whip poor Will → Chuck will Widow**, **Elegant Tern → Caspian Tern**, **Western Gull → California Gull** (8 each).

<details>
<summary><b>The run's own plots, as saved by the trainer (click to open)</b></summary>

The run folder `results/patchvision_x/r8_mixup_cutmix/seed42/` has `curves.png`, `test_confusion_matrix.png`, `test_reliability.png` and `test_attention_gallery.png`.

![Round 03 curves](results/patchvision_x/r8_mixup_cutmix/seed42/curves.png)
![Round 03 confusion matrix](results/patchvision_x/r8_mixup_cutmix/seed42/test_confusion_matrix.png)
![Round 03 reliability](results/patchvision_x/r8_mixup_cutmix/seed42/test_reliability.png)

</details>

---

## 9. Where the gain came from

All four runs on the same test photos, paired:

| Step | What changes | Change, test top-1 | Only the newer right | Only the older right | p |
|---|---|---|---|---|---|
| `full` → E4 | drop-path 0.1 → 0.3, `strong` → `auto` aug, no early stopping | **+5.63** | 658 | 332 | < 0.0001 |
| E4 → round 03 | drop-path 0.3 → 0.4, label smoothing 0.1 → 0.2, weight decay 0.05 → 0.2 | **+1.81** | 427 | 322 | 0.0001 |
| `full` → round 02 r8 | `auto` aug, no early stopping, **Mixup/CutMix off**, drop-path 0.4, LS 0.2, WD 0.2 | +2.69 | 592 | 436 | < 0.0001 |
| round 02 r8 → round 03 | **Mixup/CutMix back on** | **+4.75** | 606 | 331 | < 0.0001 |

* **Mixup/CutMix is the largest single ingredient** for PatchVision-X on this data: +4.75 points when added to round 02 r8. In round 02, removing it cost 3.3 points (r0 against `full`). Both directions agree.
* **The stronger regularizers still help when Mixup/CutMix is on,** but less: +1.81 points over E4. Without Mixup/CutMix they were worth +5.97 (round 02 r8 vs r0). Part of what they do overlaps with what Mixup/CutMix does.
* **Which of the three regularizers matters most with Mixup/CutMix on is not measured.** They were changed together in this round.

---

## 10. Against the plain ViT and the CNNs

![Against the other models](docs/figures/pvx3_11_against_other_models.png)

| | Parameters | Best test top-1 so far |
|---|---|---|
| **PatchVision-X, round 03** | 4.27 M | **54.82 %** |
| PatchVision-X, round 01 E4 | 4.27 M | 53.00 % |
| CNN large, round 02 r8 | 11.28 M | 51.52 % |
| PatchVision-X, round 02 r8 | 4.27 M | 50.05 % |
| CNN small, round 02 r8 | 4.22 M | 47.65 % |
| Plain ViT, round 02 r8 | 4.31 M | 42.03 % |

* **PatchVision-X is now ahead of every model, including CNN large** with 2.6 times the parameters: +3.31 points (only PatchVision-X right on 679 photos, only CNN large on 487; p < 0.0001).
* **At the same size it is +7.2 points over CNN small and +12.8 over the plain ViT.**
* **Not fully like for like:** the CNNs and the plain ViT have no round 03. Their best runs are from round 02, without Mixup/CutMix, which did not hurt the CNNs but did hurt the plain ViT (−3.3 points).

---

## 11. What we learned

* **Mixup/CutMix and the stronger regularizers add up for PatchVision-X.** Together they give **54.82 %**, the best result in the project, +1.81 over the previous best (E4) and +7.44 over round 01 `full`.
* **Mixup/CutMix is the most important single ingredient for PatchVision-X** (+4.75 when added back), confirming rounds 01 and 02 from the other direction.
* **The run memorizes more slowly and looks at the bird more:** 99 % on training photos only at epoch 245, the smallest gap (45.3 points) and the highest attention on the bird (0.72).
* **It was still improving at epoch 300** (best epoch 295). A longer schedule might add a little more; this is not tested.
* **Its confidence numbers need fixing before use:** strongly under-confident (says 36.5 %, right 54.8 %). Temperature scaling on the validation set is the standard fix.
* **Memorizing is still not solved:** the gap is 45.3 points; the training photos are still learned almost by heart.

---

## 12. Limits

- **One seed.** Every number is seed 42; seeds 43 and 44 are not run. The +1.81 over E4 is significant on these photos but is the smallest of the steps, so it is the one most in need of more seeds.
- **One run.** The three regularizers were changed together; their separate effects with Mixup/CutMix on are not measured.
- **Small validation set.** 600 photos (3 per species) choose the best epoch; one photo is 0.17 points.
- **Calibration not corrected.** ECE 18.3 % is reported as is; temperature scaling is not applied.
- **The other models have no round 03.** The comparison in section 10 uses their round 02 best.
- **Different hardware.** Round 03, round 02 and E4 ran on an RTX 5090 (PyTorch 2.11); round 01 `full` on an RTX 4090 (PyTorch 2.5.1). Accuracy should be unaffected; times are not comparable.
- **Test set seen.** All test results were read; the chosen epoch uses validation only.

---

## 13. Run it yourself

Run everything from inside this folder. The code is imported from `../../Vision_Transformer/patchvision/` (via [`pvx/_pv.py`](pvx/_pv.py)), the data is read from the repository root (two levels up), and results are written to `results/patchvision_x/<run>/seed<seed>/`.

```powershell
cd ViT_PatchVisionX/03_autoaug_mixup_regularization
python train.py r8_mixup_cutmix 42               # the round-03 run
python run_queue.py                              # every run in pvx/config.py (here only r8_mixup_cutmix)
python watch_training.py r8_mixup_cutmix 42      # live monitor, in a second terminal
python docs/make_figures.py                      # rebuild the figures, tables and race on this page
```

A finished run is skipped and an interrupted one resumes from `last.pt`. Model weights (`*.pt`) are not stored in Git, so train a model before loading it. On Windows, set `PYTHONIOENCODING=utf-8` first.

<details>
<summary><b>Load a trained model and predict (click to open)</b></summary>

```python
import sys, torch
sys.path.insert(0, ".")                                   # run from inside ViT_PatchVisionX/03_autoaug_mixup_regularization/
from pvx.config import get_experiment                    # also makes ../../Vision_Transformer importable
from patchvision.models import PatchVisionX

exp = get_experiment("r8_mixup_cutmix")
model = PatchVisionX(exp.model)
ck = torch.load("results/patchvision_x/r8_mixup_cutmix/seed42/best_model.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ck["state"])                        # the EMA weights of the chosen epoch (295)
model.eval()
# logits, aux = model(x): x is a normalised (B, 3, 224, 224) tensor; logits are (B, 200), aux holds the attention maps
```

</details>

### Layout

```
ViT_PatchVisionX/03_autoaug_mixup_regularization/
├── README.md                     this page
├── train.py                      one run:  python train.py r8_mixup_cutmix 42
├── run_queue.py                  several runs one after another
├── watch_training.py             live monitor
├── pvx/
│   ├── config.py                 base recipe (round 01 `full` + auto aug + Mixup/CutMix, 300 epochs), RUNS (r8_mixup_cutmix)
│   └── _pv.py                    makes ../../Vision_Transformer/patchvision importable
├── docs/
│   ├── make_figures.py           result figures, race, tables, facts.txt
│   └── figures/  animations/  tables/  facts.txt
└── results/patchvision_x/r8_mixup_cutmix/seed42/   logs, curves, metrics, predictions, attention, checkpoints
```

The model, data pipeline, losses and trainer are in the shared [`../../Vision_Transformer/patchvision`](../../Vision_Transformer/patchvision) package (`models.py`, `data.py`, `engine.py`, `config.py`).

---

## References

1. A. Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.
2. C. Wah et al. *The Caltech-UCSD Birds-200-2011 Dataset.* California Institute of Technology, 2011.
3. H. Zhang et al. *mixup: Beyond Empirical Risk Minimization.* ICLR 2018.
4. S. Yun et al. *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features.* ICCV 2019.
5. S. G. Müller, F. Hutter. *TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation.* ICCV 2021.
6. G. Huang et al. *Deep Networks with Stochastic Depth.* ECCV 2016.
7. C. Guo et al. *On Calibration of Modern Neural Networks.* ICML 2017.
8. *Graph-based vision transformer with sparsity for training on small datasets from scratch.* Scientific Reports 15 (2025). <https://www.nature.com/articles/s41598-025-10408-0>
9. *MSCViT: A Small-size ViT architecture with Multi-Scale Self-Attention Mechanism for Tiny Datasets.* arXiv:2501.06040 (2025). <https://arxiv.org/abs/2501.06040>
