# PatchVision-X, round 04: self-supervised pretraining (DINO), then round 03's recipe

![task](https://img.shields.io/badge/task-fine--grained%20classification-blue) ![dataset](https://img.shields.io/badge/dataset-CUB--200--2011-green) ![outside data](https://img.shields.io/badge/outside%20photos-none-red) ![model](https://img.shields.io/badge/model-PatchVision--X%204.27M-orange) ![steps](https://img.shields.io/badge/steps-2%20of%202-brightgreen) ![result](https://img.shields.io/badge/test%20top--1-45.84%25%20(worse)-critical) ![best](https://img.shields.io/badge/best%20so%20far-54.82%25%20(round%2003)-brightgreen) ![seeds](https://img.shields.io/badge/seeds-1%20of%203-yellow)

Round 03 ([`../03_autoaug_mixup_regularization`](../03_autoaug_mixup_regularization)) is the best PatchVision-X so far: **54.82 %** test top-1, trained **from random weights** on 5,394 photos (about 27 per species). It still learns the training photos almost by heart (about 99 % on them, 45-point gap).

This round asks one question: **does it help to first let the network study the same training photos without labels, and only then train it on the species?** This is called *self-supervised pretraining*. We used the method **DINO** (Caron et al., 2021). It ran in two steps:

* **Step 1, DINO (no labels):** 300 epochs on the 5,394 training photos. No species names, no bird boxes, no validation or test photos.
* **Step 2, supervised:** round 03's recipe **exactly**, 300 epochs, but the network starts from the step-1 weights instead of random numbers.

So the **only** difference between round 03 and round 04 is the starting weights. **This round is PatchVision-X only**; the plain ViT and the CNNs were not trained.

> **Jump to:** [Result in one minute](#1-the-result-in-one-minute) · [The model](#2-the-model) · [What changed](#3-what-changed-self-supervised-pretraining) · [The plan](#4-the-plan-two-steps) · [Step 1: DINO](#5-step-1-what-dino-learned) · [Step 2: results](#6-step-2-results) · [Learning](#7-how-training-went) · [Attention](#8-does-it-look-at-the-bird) · [The run in detail](#9-the-run-in-detail) · [Why it did not work](#10-why-it-did-not-work) · [Against the other models](#11-against-the-plain-vit-and-the-cnns) · [Learned](#12-what-we-learned) · [Limits](#13-limits) · [Run it](#14-run-it-yourself)

---

## 1. The result in one minute

| | Round 01 `full` | Round 01 E4 | **Round 03 (random start)** | Round 04 (DINO start) |
|---|---|---|---|---|
| Starting weights | random | random | random | **DINO step 1** |
| Validation top-1 | 48.50 % | 53.33 % | **54.00 %** | 47.83 % |
| **Test top-1** | 47.39 % | 53.00 % | **54.82 %** | 45.84 % |
| Test top-5 | 73.59 % | 78.10 % | **79.24 %** | 72.42 % |
| Test macro-F1 | 47.05 % | 52.74 % | **54.56 %** | 45.60 % |
| Memorizing gap | 49.8 pts | 46.8 pts | **45.3 pts** | 45.5 pts |
| Calibration error (ECE) | **5.95 %** | 10.45 % | 18.33 % | 14.77 % |
| Attention inside the bird box | 0.66 | 0.66 | 0.72 | **0.76** |

One seed (42), 5,794 unseen test photos, sampling noise about ±1.3 points.

1. **No, it did not help. It hurt.** Round 04 is **8.98 points worse** than round 03 (45.84 % vs 54.82 %). On the same test photos, only round 04 is right on 254 and only round 03 on 773 (p < 0.0001).
2. **Step 1 did not learn anything useful about birds.** The kNN check (do photos of the same species get similar features?) stayed at **1 to 2.5 %** for all 300 epochs. Random, untrained weights already score 1.5 %. Pure guessing is 0.5 %.
3. **The reason: DINO "collapsed".** Within the first 20 training steps the teacher's answer became almost flat (entropy 8.0 of a maximum 8.32), and it never recovered. The features of every photo ended up in about **5 of 256 directions**.
4. **Starting from these weights was worse than starting from random numbers.** Step 2 learned more slowly from the first epoch on and never caught up: at epoch 100 it was at 31.3 % on validation against 43.2 % for round 03.
5. **Two numbers did improve, but not for a useful reason:** attention on the bird (0.76, the highest so far) and calibration error (14.8 %). The ECE is lower mostly because the accuracy is lower; the model is still strongly under-confident.
6. **Round 03 (54.82 %) stays the best PatchVision-X.**

![Round 04 against the earlier best runs](docs/figures/pvx4_01_overview.png)

---

## 2. The model

The same PatchVision-X as rounds 01 to 03 (full description: [round 01, section 3](../01_strongaug_mixup_cutmix/README.md#3-the-model)). Nothing in the network was changed.

| | PatchVision-X |
|---|---|
| Tokenizer | convolutional, stride 16 → 196 tokens of 256 numbers |
| Position information | **LFE block** (small depthwise convolution), no position embedding |
| Attention | **multi-scale** sparse graph attention: 8 heads in 4 groups with 3 × 3, 5 × 5, 9 × 9 and whole-photo neighbourhoods |
| Blocks | 4 on 196 tokens, graph pooling to 49 tokens, 4 more (8 in total), MLP ratio 3 |
| Head | LayerNorm → average of the 49 tokens → linear layer → 200 species (no class token) |
| Drop-path | 0.4 in step 2 (0.1 for the student in step 1) |
| Parameters / compute | **4.27 M** / 1.55 GFLOPs (4.22 M without the species head) |
| Outside data / pretrained weights | **none**: step 1 uses only the CUB training photos |

```mermaid
flowchart LR
    P["Photo<br/>224x224x3"] --> T["Conv tokenizer<br/>196 tokens x 256"]
    T --> S1["4 blocks, 196 tokens<br/>LFE + multi-scale<br/>graph attention"]
    S1 --> GP["Graph pooling<br/>196 -> 49"]
    GP --> S2["4 blocks<br/>49 tokens"]
    S2 --> F["Average<br/>256 numbers<br/>(the 'feature')"]
    F --> H["Step 2: linear layer<br/>200 species"]
    F -. "Step 1 only" .-> D["DINO head<br/>256 -> 1024 -> 1024 -> 256 -> 4096"]
    style D fill:#e0f2ec,stroke:#1b7f6b,stroke-dasharray: 5 5
```

In step 1 the species layer is removed and a small **DINO head** is put on the 256-number feature instead. After step 1 the DINO head is thrown away; only the network body is kept and a fresh species layer is added.

### The four training-time extras (step 2): all ON

| # | Extra | Setting (as in rounds 01 to 03) |
|---|---|---|
| 1 | Bird-box attention loss | weight 0.1: penalises attention outside the bird box |
| 2 | EMA weights | decay 0.999: the averaged weights are evaluated |
| 3 | Flip-consistency loss | each photo and its mirror image; prediction weight 1.0, attention weight 1.0 |
| 4 | Box-guided crop | 30 % of training photos first cropped to the bird box + 10 to 40 % margin |

None of the four is used in step 1 (step 1 sees no boxes and no labels).

---

## 3. What changed: self-supervised pretraining

| Setting | Round 03 | **Round 04** |
|---|---|---|
| Starting weights | random | **DINO teacher after 300 epochs of step 1** |
| Everything in step 2 (augmentation `auto`, Mixup/CutMix on, drop-path 0.4, label smoothing 0.2, weight decay 0.2, 300 epochs, the four extras, AdamW lr 5e-4, batch 64) | | **identical** |
| Extra training time | none | **+4 h** (step 1) |

### What is DINO? (in simple words)

<details open>
<summary><b>How step 1 works</b></summary>

* There are **two copies** of PatchVision-X: a **student** and a **teacher**. Both end in the DINO head, which turns every photo into a list of 4,096 scores (an "answer").
* Every training photo is cut into **6 random views**: 2 large ones (32 to 100 % of the photo) and 4 small ones (5 to 32 %). Each view also gets random colour changes, blur, grey-scale and flips.
* The **teacher** looks only at the 2 large views. The **student** looks at all 6.
* **The task:** the student's answer for every view must match the teacher's answer for the *other* views of the same photo. To do that, the network must find what stays the same across the views (ideally: which bird it is).
* Only the **student** is trained with gradients. The **teacher** is a slow moving average of the student (momentum 0.996 → 1.0).
* Two tricks are meant to stop the "cheat" answer where every photo gets the same output:
  * **centering:** the average teacher answer is subtracted, so no single score can win for every photo;
  * **sharpening:** the teacher's answer is made peaky with a low temperature (0.04 → 0.07).
* Every 10 epochs a **kNN check** measures progress: each validation photo is labelled by the 20 most similar training photos (by feature). Labels are read only to score this check, never to train.

</details>

![The six views of one photo](docs/figures/pvx4_02_dino_views.png)

*Two training photos and the 6 views DINO made of each. Notice photo 2, small view 3: only grass. The student is asked to give it the same answer as a view that shows the bird.*

### Step 1 settings

| Setting | Value | Note |
|---|---|---|
| Photos | 5,394 training photos | no labels, no boxes |
| Views per photo | 2 large + 4 small, all 224 × 224 | PatchVision-X needs 224 × 224 (fixed 14 × 14 grid), so small views are enlarged |
| Batch | 64 photos = 384 views | 84 steps per epoch, 25,200 steps |
| Epochs | 300 | 4 h 4 min on the RTX 5090, about 1,380 views per second |
| Optimizer | AdamW, lr 5e-4 (10 warm-up epochs, cosine to 1e-6), weight decay 0.04 → 0.4, gradient clip 3.0 | as in the DINO paper |
| DINO head | 256 → 1024 → 1024 → 256 → **4,096** outputs | the paper uses 65,536; smaller here for 5,394 photos |
| Temperatures | student 0.1, teacher 0.04 → 0.07 over 30 epochs | as in the paper |
| Centering momentum | 0.9 | as in the paper |
| Teacher momentum | 0.996 → 1.0 | as in the paper |
| Saved | the **teacher** network body: `results/ssl_dino/seed42/backbone_final.pt` | start of step 2 |

---

## 4. The plan: two steps

```mermaid
flowchart LR
    A["5,394 training photos<br/>NO labels"] --> B["Step 1: DINO<br/>300 epochs, 4 h<br/>student + teacher"]
    B --> C["teacher body<br/>backbone_final.pt"]
    C --> D["Step 2: round 03 recipe<br/>WITH labels<br/>300 epochs, 2.5 h"]
    D --> E{"better than round 03<br/>on the same test photos?"}
    R["Round 03<br/>same recipe<br/>random start<br/>54.82 %"] --> E
    style B fill:#e0f2ec,stroke:#1b7f6b
    style D fill:#e0f2ec,stroke:#1b7f6b
```

| Run | What it is |
|---|---|
| `ssl_dino` (step 1) | DINO pretraining, 300 epochs, results in `results/ssl_dino/seed42/` |
| `r8_mixup_cutmix_dino` (step 2) | round 03's `r8_mixup_cutmix`, started from the step-1 teacher; results in `results/patchvision_x/r8_mixup_cutmix_dino/seed42/` |

Rules: **one seed (42)**; step 1 never sees labels, boxes, validation or test photos (validation labels only score the kNN check); in step 2 the best epoch is picked on **validation only** (600 photos); the test set is read once, at the end. No other runs were trained in this round. Hardware: RTX 5090, PyTorch 2.11.

---

## 5. Step 1: what DINO learned

![DINO pretraining](docs/figures/pvx4_03_dino_pretraining.png)

What the four panels show:
* **Teacher's answer (top left):** entropy measures how flat the teacher's 4,096 scores are. 8.32 means completely flat (the same score everywhere: "I have no idea"). A healthy DINO run goes **down** over time. Here it stayed between 7.5 and 8.27 the whole time and ended at 7.98.
* **The first steps (top right):** at the very first step it was 7.14; after **20 steps** it was already 8.0. The flat answer appeared almost at once and was never undone.
* **kNN check (bottom left):** 1.0 to 2.3 % for all 300 epochs (best 2.33 % at epoch 230, last 2.17 %). Random, untrained weights score 1.5 % on the same check. Round 03's trained network scores 52.7 %.
* **Schedules (bottom right):** what was planned for learning rate, weight decay, teacher temperature and teacher momentum. All ran as planned; nothing crashed.

The DINO loss went from 8.26 (epoch 1) to 7.92 (epoch 10) and back up to 8.08 (epoch 300). It is close to its own maximum (8.32), which tells the same story: the student mostly learned to give flat answers too.

### What do the features look like? (inference-only check)

We took the network body at several points of step 1, computed the 256-number feature of every training and validation photo, and measured three things ([`docs/analyze_features.py`](docs/analyze_features.py), inference only, no training):

![Feature check](docs/figures/pvx4_04_feature_check.png)

| Network body | kNN val top-1 | How alike different photos are (cosine, 1 = identical) | Directions used (of 256) |
|---|---|---|---|
| Random weights (round 03's start) | 1.5 % | 0.99 | 29 |
| DINO epoch 50 | 1.0 % | 0.45 | 7 |
| DINO epoch 100 | 1.7 % | 0.28 | 6 |
| DINO epoch 200 | 2.0 % | 0.45 | 5 |
| **DINO epoch 300 (round 04's start)** | 2.2 % | 0.47 | **5** |
| Round 03 after training (with labels) | 52.7 % | 0.03 | 166 |
| Round 04 after training (with labels) | 41.7 % | 0.02 | 144 |

* **DINO made the photos look different from each other** (cosine 0.99 → 0.47), so it was not the most extreme collapse where every photo gets the same feature.
* **But it squeezed everything into about 5 directions out of 256**, and those 5 directions do not separate species (kNN 2 %). This is known as *dimensional collapse*: the network uses a few simple directions (for example overall brightness or colour) that are enough to make the loss go flat, and ignores the rest.
* **After step 2, round 04's features are still poorer than round 03's:** 144 directions and 41.7 % kNN, against 166 and 52.7 %.

<details>
<summary><b>kNN check every 10 epochs (click to open)</b></summary>

Full table: [`docs/tables/dino_pretraining_knn.md`](docs/tables/dino_pretraining_knn.md).

| Epoch | DINO loss | Teacher entropy (max 8.32) | kNN val top-1 |
|---|---|---|---|
| 1 | 8.258 | 7.916 | 1.67 % |
| 10 | 7.925 | 7.567 | 1.83 % |
| 50 | 8.284 | 8.227 | 1.00 % |
| 100 | 8.249 | 8.191 | 1.67 % |
| 150 | 8.182 | 8.102 | 1.67 % |
| 200 | 8.119 | 8.022 | 1.67 % |
| 250 | 8.088 | 7.989 | 2.33 % |
| 300 | 8.083 | 7.981 | 2.17 % |

</details>

---

## 6. Step 2: results

| Run | Starting weights | Best epoch | Val top-1 | Gap (pts) | **Test top-1** | Test top-5 | Test macro-F1 | Test ECE | Attention in box |
|---|---|---|---|---|---|---|---|---|---|
| Round 01 `full` | random | 153 | 48.50 % | 49.8 | 47.39 % | 73.59 % | 47.05 % | 5.95 % | 0.66 |
| Round 01 E4 | random | 252 | 53.33 % | 46.8 | 53.00 % | 78.10 % | 52.74 % | 10.45 % | 0.66 |
| **Round 03** | random | 295 | **54.00 %** | **45.3** | **54.82 %** | **79.24 %** | **54.56 %** | 18.33 % | 0.72 |
| Round 04 | DINO step 1 | 262 | 47.83 % | 45.5 | 45.84 % | 72.42 % | 45.60 % | 14.77 % | **0.76** |

*Gap = accuracy on augmentation-free training photos minus validation accuracy, at the chosen epoch. ECE = calibration error, lower is better. Round 04 step 2: 300 epochs, 148 minutes on the RTX 5090 (29.5 s per epoch), plus 239 minutes for step 1. Tables: [`docs/tables/`](docs/tables).*

### Are the differences real? Paired test on the same test photos

![Paired tests](docs/figures/pvx4_05_paired_tests.png)

| Round 04 vs | Change, test top-1 | Only round 04 right | Only the other right | p | |
|---|---|---|---|---|---|
| **Round 03** (only the start differs) | **−8.96** | 254 | 773 | **< 0.0001** | worse |
| Round 01 E4 | −7.15 | 302 | 716 | < 0.0001 | worse |
| Round 01 `full` | −1.52 | 464 | 552 | 0.006 | worse |

*The paired numbers are computed from the saved per-photo predictions; they can differ from the summary table by 0.02 to 0.04 points (one or two photos).*

**Round 04 is worse than every earlier PatchVision-X best run, even round 01 `full`.** The loss against round 03 is far beyond what different test photos could cause. It does **not** show what other seeds would give; that needs the three-seed runs.

---

## 7. How training went

![Learning curves](docs/figures/pvx4_06_learning_curves.png)

What the four panels show (round 04 in green, round 03 in red, E4 in purple for reference):
* **Validation top-1 (top left):** round 04 is behind from the start and stays behind. Validation top-1 at selected epochs:

  | Epoch | 10 | 20 | 50 | 100 | 150 | 200 | 250 | 300 |
  |---|---|---|---|---|---|---|---|---|
  | Round 03 | 4.7 % | 12.5 % | 29.8 % | 43.2 % | 49.5 % | 52.5 % | 53.5 % | 54.0 % |
  | **Round 04** | 4.0 % | 7.2 % | 20.0 % | 31.3 % | 39.2 % | 44.0 % | 47.3 % | 46.7 % |

* **Validation loss (top right):** round 04 comes down more slowly and settles higher: lowest 2.42 (epoch 248) against 2.06 for round 03.
* **Training photos (bottom left):** round 04 **never** reaches 99 % on the clean training photos; it ends at 94.7 %. Round 03 reaches 99 % at epoch 245. So round 04 is not memorizing more; it is simply learning **less**, on training and validation photos alike.
* **Gap (bottom right):** round 04's gap grows later, because it learns the training photos later, but it ends at about the same height (48 points at epoch 300).

### Did the DINO start give a head start?

![Head start](docs/figures/pvx4_07_head_start.png)

**No.** A useful pretrained start learns faster in the first epochs. Here the two runs are level for about 12 epochs, then round 03 pulls away. By epoch 60 round 03 is at 31.5 % and round 04 at 20.8 %. The training loss tells the same story: round 04 is higher from about epoch 8 on.

![Race](docs/animations/pvx4_race.gif)

*The race: validation accuracy of the four runs over 300 epochs. Round 01 `full` stopped early at epoch 213.*

---

## 8. Does it look at the bird?

![Attention on the bird](docs/figures/pvx4_08_attention_on_bird.png)

* **Yes, more than any earlier run:** 0.76 of the attention falls inside the bird box on the test photos, against 0.72 for round 03 and 0.66 for round 01 `full` and E4 (0.34 for attention spread evenly).
* **But it does not turn into accuracy.** Round 04 looks at the bird more and still recognises fewer birds. The bird-box loss (on in every run) pulls attention onto the bird; the weaker features cannot tell the species apart from what they see there.

Sixteen test photos, spread through the test set (not hand-picked). Rows: the photo with its bird box (green, not shown to the model), the attention of the last block, and the mean attention over all blocks. Title colour: green = correct, red = wrong.

![Round 04 attention gallery](results/patchvision_x/r8_mixup_cutmix_dino/seed42/test_attention_gallery.png)

### Is the sparse gate doing anything?

No, as in rounds 01 to 03: the gate stayed at 0.50 and none of its values fell below 0.1.

---

## 9. The run in detail

| | Round 04: DINO start + round 03 recipe |
|---|---|
| **Test top-1** | **45.84 %** |
| Test top-5 | 72.42 % |
| Test macro-F1 | 45.60 % |
| Validation top-1 at the chosen epoch | 47.83 % |
| Memorizing gap | 45.5 pts |
| Calibration error (ECE) | 14.77 % (under-confident) |
| Attention inside the bird box | 0.76 |
| Chosen epoch / epochs run | 262 / 300 |
| Training time (RTX 5090) | step 1: 239 min (47.5 s per epoch) + step 2: 148 min (29.5 s per epoch) = **6 h 27 min** |
| Parameters / compute / latency (batch 1) | 4.27 M / 1.55 GFLOPs / 13.6 ms (the same network as round 03) |

### Round 04 against round 03, photo by photo and species by species

![Round 04 vs round 03](docs/figures/pvx4_10_vs_round03.png)

* **Photos:** both right on 2,404, both wrong on 2,363, only round 04 right on 254, only round 03 right on 773.
* **Species:** **174 species worse, 25 better**, 1 unchanged; median change −8.9 F1 points.
* **Biggest losses:** Winter Wren (−37), Northern Waterthrush (−33), Pied billed Grebe (−32).
* **Biggest gains:** Elegant Tern (+16), Bronzed Cowbird (+14), Whip poor Will (+13).

### Are the confidence numbers honest?

![Calibration](docs/figures/pvx4_09_calibration.png)

* **No, as in every PatchVision-X run.** Round 04 is 31.1 % sure on average while it is right 45.8 % of the time: strongly **under**-confident (ECE 14.8 %).
* **The lower ECE than round 03 (18.3 %) is not a real improvement.** Both runs use the same soft targets (label smoothing 0.2 + Mixup/CutMix); round 04 is less accurate, so the distance between "says" and "right" is simply smaller.
* The ranking of the answers (top-1, top-5) is not affected. Temperature scaling on the validation set would fix the numbers; it is not applied.

### Which species are easy and which are hard?

![Species](docs/figures/pvx4_11_species.png)

| | Round 01 `full` | Round 01 E4 | **Round 03** | Round 04 |
|---|---|---|---|---|
| Median species F1 | 47.6 | 54.3 | **56.7** | 44.9 |
| Species with F1 above 80 | 5 | **12** | **12** | 2 |
| Species with F1 below 20 | 17 | **6** | **6** | 17 |
| Species never recognised (F1 = 0) | 0 | 0 | 0 | **1** (Herring Gull) |

* **Easiest:** Evening Grosbeak (86.2), Green Violetear (84.7), Painted Bunting (80.0), Yellow headed Blackbird (79.3), Hooded Merganser (79.3): strong, unique colours.
* **Hardest:** Herring Gull (0.0), Western Wood Pewee (7.1), Mockingbird (7.4), American Crow (8.9), Black Tern (13.6): plain grey, black or brown birds with close look-alikes.

### What does the model confuse?

![Confusions](docs/figures/pvx4_12_confusions.png)

Close relatives again: **Anna Hummingbird → Ruby throated Hummingbird**, **Long tailed Jaeger → Pomarine Jaeger**, **Western Gull → California Gull**, **Western Wood Pewee → Olive sided Flycatcher** (8 photos each), then gulls, terns, shrikes and cuckoos (7 each).

<details>
<summary><b>The run's own plots, as saved by the trainer (click to open)</b></summary>

The run folder `results/patchvision_x/r8_mixup_cutmix_dino/seed42/` has `curves.png`, `test_confusion_matrix.png`, `test_reliability.png` and `test_attention_gallery.png`.

![Round 04 curves](results/patchvision_x/r8_mixup_cutmix_dino/seed42/curves.png)
![Round 04 confusion matrix](results/patchvision_x/r8_mixup_cutmix_dino/seed42/test_confusion_matrix.png)
![Round 04 reliability](results/patchvision_x/r8_mixup_cutmix_dino/seed42/test_reliability.png)

</details>

---

## 10. Why it did not work

What we **measured**:
1. **The teacher's answer went almost flat within 20 steps** (entropy 7.14 → 8.0, maximum 8.32) and stayed flat for 300 epochs. In DINO, centering pushes the answer towards flat and sharpening pushes it towards peaky; here centering won from the start.
2. **The features collapsed to about 5 of 256 directions**, and those directions do not separate species (kNN 2.2 %, about the same as random weights).
3. **These weights were a worse start than random numbers.** Step 2 was slower from epoch 12 on and never caught up.

Likely causes (**not tested**, one run only):
* **Very little data.** DINO is normally trained on 1.28 million ImageNet photos; here it had 5,394, all of birds that look alike.
* **Small batch.** 64 photos per step (the paper uses 1,024). Centering uses the average answer of the batch, which is much noisier with 64.
* **All views at 224 × 224.** PatchVision-X has a fixed 14 × 14 grid, so the small views (5 to 32 % of the photo) were enlarged to full size. They are blurry and often show only background (see photo 2, small view 3: grass). The student is asked to match "grass" with "bird", and the easiest answer that fits both is a flat one.
* **Settings copied from the paper, not tuned.** The DINO head (4,096 outputs), temperatures and momentum were not adjusted for this small dataset. Only one setting was tried.
* **The step-1 weights end up in an unusual state.** Weight decay grows to 0.4 and the network is trained to give flat answers; supervised training then first has to undo this.

---

## 11. Against the plain ViT and the CNNs

![Against the other models](docs/figures/pvx4_13_against_other_models.png)

| | Parameters | Best test top-1 so far |
|---|---|---|
| **PatchVision-X, round 03** | 4.27 M | **54.82 %** |
| PatchVision-X, round 01 E4 | 4.27 M | 53.00 % |
| CNN large, round 02 r8 | 11.28 M | 51.52 % |
| CNN small, round 02 r8 | 4.22 M | 47.65 % |
| PatchVision-X, round 01 `full` | 4.27 M | 47.39 % |
| PatchVision-X, round 04 (DINO start) | 4.27 M | 45.84 % |
| Plain ViT, round 02 r8 | 4.31 M | 42.03 % |

* Round 04 is still **+3.83 points above the plain ViT** (only round 04 right on 662 photos, only the plain ViT on 440; p < 0.0001).
* It is **below CNN small** (−1.78; 569 vs 672, p = 0.004) and **CNN large** (−5.64; 454 vs 781, p < 0.0001).
* Round 03 stays ahead of every model.

---

## 12. What we learned

* **Self-supervised pretraining with DINO did not help PatchVision-X on CUB alone. It hurt by about 9 points** (45.84 % vs 54.82 %, same recipe, same seed, same test photos).
* **Step 1 collapsed almost at once:** a flat teacher answer after 20 steps, features in about 5 of 256 directions, kNN no better than random weights.
* **A bad start is worse than no start:** the DINO weights made supervised training slower and lower, not faster.
* **Watching the kNN check and the teacher entropy early would have caught this in the first few epochs.** Both were flat from epoch 1.
* **Attention on the bird is not enough on its own:** round 04 had the highest attention on the bird (0.76) and one of the lowest accuracies.
* **Round 03 (54.82 %) stays the best PatchVision-X and the best model in the project.**

---

## 13. Limits

- **One seed.** Every number is seed 42; seeds 43 and 44 are not run.
- **One DINO setting.** Head size, temperatures, momentum, batch size, number of views and view size were not varied. A tuned DINO, or a different method (for example masked image modelling, MAE), might behave differently. This is not tested.
- **CUB photos only.** Step 1 used only the 5,394 training photos. Pretraining on many more unlabelled photos is the usual setting for DINO and is not tested here.
- **Causes not tested one by one.** Section 10 lists likely causes; none was checked with its own run.
- **Small validation set.** 600 photos (3 per species) choose the best epoch; one photo is 0.17 points.
- **Calibration not corrected.** ECE 14.8 % is reported as is.
- **The other models have no round 04.** Section 11 uses their round 02 best.
- **Test set seen.** All test results were read; the chosen epoch uses validation only.

---

## 14. Run it yourself

Run everything from inside this folder. The code is imported from `../../Vision_Transformer/patchvision/` (via [`pvx/_pv.py`](pvx/_pv.py)), the data is read from the repository root (two levels up), and results are written to `results/`.

```powershell
cd ViT_PatchVisionX/04_self_supervised_learning
python run_round04.py                  # step 1 then step 2, in one terminal (about 6.5 h on an RTX 5090)
python ssl_pretrain.py                 # step 1 only: DINO, 300 epochs -> results/ssl_dino/seed42/
python ssl_pretrain.py --epochs 2 --max-steps 5    # quick smoke test -> results/ssl_dino_smoke/
python finetune.py                     # step 2 only: round 03 recipe from results/ssl_dino/seed42/backbone_final.pt
python docs/analyze_features.py        # inference-only feature check (kNN, cosine, directions used)
python docs/make_figures.py            # rebuild the figures, tables and race on this page
```

Both steps resume from `last.pt` after an interruption. Model weights (`*.pt`) are not stored in Git, so train before loading. On Windows, set `PYTHONIOENCODING=utf-8` first. Step 1 needs about 27 GB of GPU memory with batch 64.

<details>
<summary><b>Load a trained model and predict (click to open)</b></summary>

```python
import sys, torch
sys.path.insert(0, ".")                                   # run from inside ViT_PatchVisionX/04_self_supervised_learning/
from pvx.config import get_experiment                    # also makes ../../Vision_Transformer importable
from patchvision.models import PatchVisionX

exp = get_experiment("r8_mixup_cutmix_dino")
model = PatchVisionX(exp.model)
ck = torch.load("results/patchvision_x/r8_mixup_cutmix_dino/seed42/best_model.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ck["state"])                        # the EMA weights of the chosen epoch (262)
model.eval()
# logits, aux = model(x): x is a normalised (B, 3, 224, 224) tensor; logits are (B, 200), aux holds the attention maps
```

</details>

### Layout

```
ViT_PatchVisionX/04_self_supervised_learning/
├── README.md                     this page
├── run_round04.py                step 1 + step 2 in one terminal
├── ssl_pretrain.py               step 1: DINO (multi-view data, student/teacher, DINO head and loss, kNN check)
├── finetune.py                   step 2: round 03 recipe, starting from the DINO teacher body
├── pvx/
│   ├── config.py                 SSLConfig (step 1 settings), RUNS (r8_mixup_cutmix_dino = round 03's r8 + Mixup/CutMix)
│   └── _pv.py                    makes ../../Vision_Transformer/patchvision importable
├── docs/
│   ├── analyze_features.py       inference-only feature check -> tables/feature_check.csv
│   ├── make_figures.py           result figures, race, tables, facts.txt
│   └── figures/  animations/  tables/  facts.txt
└── results/
    ├── ssl_dino/seed42/                          step 1: train_log, history.csv, backbone_epoch050..300.pt, backbone_final.pt
    └── patchvision_x/r8_mixup_cutmix_dino/seed42/  step 2: logs, curves, metrics, predictions, attention, checkpoints
```

The model, data pipeline, losses and supervised trainer are in the shared [`../../Vision_Transformer/patchvision`](../../Vision_Transformer/patchvision) package (`models.py`, `data.py`, `engine.py`, `config.py`).

---

## References

1. M. Caron et al. *Emerging Properties in Self-Supervised Vision Transformers* (DINO). ICCV 2021.
2. A. Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.
3. C. Wah et al. *The Caltech-UCSD Birds-200-2011 Dataset.* California Institute of Technology, 2011.
4. L. Jing et al. *Understanding Dimensional Collapse in Contrastive Self-supervised Learning.* ICLR 2022.
5. K. He et al. *Masked Autoencoders Are Scalable Vision Learners* (MAE). CVPR 2022.
6. H. Zhang et al. *mixup: Beyond Empirical Risk Minimization.* ICLR 2018.
7. S. Yun et al. *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features.* ICCV 2019.
8. C. Guo et al. *On Calibration of Modern Neural Networks.* ICML 2017.
9. *Graph-based vision transformer with sparsity for training on small datasets from scratch.* Scientific Reports 15 (2025). <https://www.nature.com/articles/s41598-025-10408-0>
