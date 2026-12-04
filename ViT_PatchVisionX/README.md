# PatchVision-X: round 01 vs round 02 vs round 03 (+ round 04, self-supervised)

![task](https://img.shields.io/badge/task-fine--grained%20classification-blue) ![dataset](https://img.shields.io/badge/dataset-CUB--200--2011-green) ![pretrained](https://img.shields.io/badge/pretrained%20weights-none-red) ![model](https://img.shields.io/badge/model-PatchVision--X%204.27M-orange) ![rounds](https://img.shields.io/badge/rounds-4%20done-green) ![best](https://img.shields.io/badge/best%20test%20top--1-54.82%25%20(round%2003)-brightgreen) ![seeds](https://img.shields.io/badge/seeds-1%20of%203-yellow)

PatchVision-X is the project's main model: a 4.27 M-parameter graph-attention Vision Transformer with a local feature block (LFE), multi-scale attention and four training-time extras (bird-box attention loss, flip-consistency loss, box-guided crop, EMA weights), trained **from scratch** on CUB-200-2011 (5,394 training photos, about 27 per species). Each experiment round has its own folder with its own detailed README. **This page compares the rounds**: what changed in the training recipe, what it did to accuracy, memorizing, confidence and attention, and where the change came from. **Part A** (just below) puts rounds 01 to 03 side by side in simple words. **Part C** adds round 04 (self-supervised pretraining with DINO, which did not help). **Part B** (sections 1 to 9) is the original, more detailed round 01 vs round 02 comparison.

| Folder | Training recipe | Result (test top-1) |
|---|---|---|
| [`01_strongaug_mixup_cutmix/`](01_strongaug_mixup_cutmix) | `strong` augmentation (all operations stacked) + Mixup/CutMix, early stopping. `full` run, four one-change trials, and two combined runs (E4). | `full` 47.39 %, **E4 53.00 %** |
| [`02_autoaug_nomix_regularization/`](02_autoaug_nomix_regularization) | `auto` augmentation (one TrivialAugment operation), **no Mixup/CutMix**, 300 epochs, then a one-change-at-a-time search (drop-path, label smoothing, weight decay, SAM) and the winners combined (r8). The same round as the CNNs and the plain ViT. | r8 50.05 % |
| [`03_autoaug_mixup_regularization/`](03_autoaug_mixup_regularization) | round 02's r8 (drop-path 0.4 + label smoothing 0.2 + weight decay 0.2) with **Mixup/CutMix turned back on**. One run. | **54.82 %** (best so far) |
| [`04_self_supervised_learning/`](04_self_supervised_learning) | **Step 1:** self-supervised pretraining (DINO) on the training photos **without labels**, 300 epochs. **Step 2:** round 03's recipe exactly, but starting from the step-1 weights instead of random numbers. PatchVision-X only. | 45.84 % (worse than round 03) |
| [`05_annotation_guidance/`](05_annotation_guidance) | Round 01's E4 recipe with different **training-only annotations**: none, bird boxes, part keypoints, or both; also 12 x 12 patches and a second self-supervised pretraining test. Validation only, under [`docs/PROTOCOL.md`](../docs/PROTOCOL.md). | not tested yet; validation 63.12 % with keypoints and 12 x 12 patches (round 03: 54.00 %) |

The model is identical in rounds 01 to 04 and **the four extras are on in every run** of those rounds. Round 05 turns the box extras on and off, adds a part-keypoint loss, and tests a finer patch size. The code (model, data pipeline, losses, trainer) is in the shared package [`../Vision_Transformer/patchvision`](../Vision_Transformer/patchvision); the data (`CUB_200_2011/`, `DataPreprocessing_Results/`) is read from the repository root. The plain ViT that PatchVision-X is built on is in [`../Vision_Transformer`](../Vision_Transformer).

> **Part A, all three rounds:** [Short answer](#a1-the-short-answer) · [Words used](#a2-words-used-on-this-page) · [The recipes](#a3-the-three-recipes-in-one-picture) · [Scores](#a4-the-scores) · [Photo mixing](#a5-the-big-lesson-photo-mixing) · [What it sees](#a6-what-the-model-sees-in-round-03) · [Training](#a7-how-training-went) · [Confidence](#a8-is-it-honest-about-how-sure-it-is) · [Species](#a9-which-bird-species-got-better) · [Photos](#a10-real-photos-fixed-and-broken) · [Other models](#a11-against-the-other-models) · [Learned](#a12-what-we-learned-from-all-three-rounds) · [Limits](#a13-what-we-do-not-know-yet)
>
> **Part C, round 04 (self-supervised):** [Short answer](#c1-the-short-answer) · [What we tried](#c2-what-we-tried) · [What went wrong](#c3-what-went-wrong-in-step-1) · [Step 2](#c4-step-2-learning-from-the-dino-start) · [Learned](#c5-what-we-learned-from-round-04)
>
> **Part B, round 01 vs round 02 in detail:** [Result in one minute](#1-the-result-in-one-minute) · [The two recipes](#2-the-two-recipes) · [Where the change came from](#3-where-the-change-came-from) · [Training](#4-how-training-went) · [Results in detail](#5-results-in-detail) · [Against the other models](#6-against-the-plain-vit-and-the-cnns) · [Takeaways](#7-what-we-learned) · [Limits](#8-limits) · [Reproduce](#9-reproduce-the-figures)

---

# Part A: all three rounds

## A1. The short answer

**Round 03 is the best PatchVision-X so far: it names 54.82 % of new bird photos correctly.**

| | Round 01 `full` | Round 01 E4 | Round 02 r8 | **Round 03** |
|---|---|---|---|---|
| Photo mixing (Mixup/CutMix) | on | on | **off** | **on** |
| Stronger regularizers (drop-path 0.4, label smoothing 0.2, weight decay 0.2) | no | partly (drop-path 0.3) | yes | **yes** |
| **Test top-1** (new photos named right) | 47.39 % | 53.00 % | 50.05 % | **54.82 %** |
| Test top-5 (right answer in its top 5 guesses) | 73.59 % | 78.10 % | 74.46 % | **79.24 %** |
| Memorizing gap (lower = better) | 49.8 | 46.8 | 48.8 | **45.3** |
| Looks at the bird (share of attention on the bird) | 0.66 | 0.66 | 0.68 | **0.72** |
| Confidence error (lower = better) | **5.95 %** | 10.45 % | 8.35 % | 18.33 % |

Same model, same 5,794 test photos, seed 42.

In plain words:

1. **Round 03 wins.** It beats the old best (round 01 E4) by **1.81 points**: it gets 427 photos right that E4 gets wrong, and E4 gets 322 right that round 03 gets wrong. The test says this is not luck on these photos (p = 0.0001).
2. **Photo mixing is the most important trick.** Round 02 turned it off and lost points. Round 03 turned it back on and gained **4.75 points**.
3. **The stronger regularizers also help**, but less once mixing is on.
4. **Round 03 memorizes the least and looks at the bird the most.**
5. **One thing got worse:** round 03 is right 54.8 % of the time but only *says* it is 36.5 % sure. It is too modest. This can be fixed after training.

![The score round by round](docs/figures/y01_score_journey.png)

---

## A2. Words used on this page

| Word | What it means here |
|---|---|
| **Top-1** | out of all test photos, how many the model names correctly (its first guess) |
| **Top-5** | how often the right species is somewhere in the model's 5 best guesses |
| **Memorizing gap** | score on the training photos minus score on new photos. Big gap = the model learned the training photos by heart instead of learning birds |
| **Photo mixing (Mixup/CutMix)** | two training photos are blended (Mixup) or a patch of one is pasted on the other (CutMix); the answer is blended too, e.g. "70 % bunting, 30 % jay" |
| **Drop-path** | during training, randomly skip some layers of the model, so it cannot lean on one path |
| **Label smoothing** | never tell the model "100 % this species", only e.g. "80 %", so it does not become over-sure |
| **Weight decay** | keeps the model's numbers small, so it stays simple |
| **Confidence error (ECE)** | the gap between how sure the model says it is and how often it is really right |
| **p** | the chance that a difference this big happens by luck. Small p (below 0.05) = real difference |

---

## A3. The three recipes in one picture

![The four recipes](docs/figures/y03_recipes.png)

* **Round 01** used strong photo changes and photo mixing. Its best run (E4) also turned up drop-path.
* **Round 02** switched photo mixing **off** and searched, one change at a time, for the best regularizers. The winners were drop-path 0.4, label smoothing 0.2 and weight decay 0.2.
* **Round 03** took round 02's winners and switched photo mixing back **on**. Nothing else changed.

The model, the four extras, the optimizer and the data are the same everywhere. Full details: [round 01](01_strongaug_mixup_cutmix/README.md), [round 02](02_autoaug_nomix_regularization/README.md), [round 03](03_autoaug_mixup_regularization/README.md).

---

## A4. The scores

![Six measures](docs/figures/y02_six_measures.png)

Round 03 is best on five of the six measures. The only one it loses is the confidence error (see [A8](#a8-is-it-honest-about-how-sure-it-is)).

![Out of 100 photos](docs/figures/y10_out_of_100_photos.png)

Out of every 100 new bird photos, round 03 names about 55 correctly, round 01 `full` about 47. With 200 species, guessing would get less than 1.

### Is round 03 really better, or just lucky?

Each pair below is tested on the **same** 5,794 photos:

| Round 03 compared with | Change | Photos only round 03 got right | Photos only the other got right | Real? |
|---|---|---|---|---|
| Round 01 E4 (old best) | **+1.81** | 427 | 322 | yes (p = 0.0001) |
| Round 02 r8 | **+4.75** | 606 | 331 | yes (p < 0.0001) |
| Round 01 `full` | **+7.44** | 716 | 285 | yes (p < 0.0001) |

---

## A5. The big lesson: photo mixing

![Photo mixing effect](docs/figures/y04_photo_mixing_effect.png)

We measured the effect of photo mixing twice, from opposite sides:

* **Taking it away** (round 01 `full` → round 02 r0): **−3.28 points**. In this step the photo changes and the stopping rule also changed, so not all of the drop is from mixing.
* **Putting it back** (round 02 r8 → round 03): **+4.75 points**. Here **only** mixing changed, so this is a clean measure.

Both say the same thing: **for PatchVision-X, photo mixing is worth roughly 3 to 5 points.** The stronger regularizers from round 02 did not replace it. Used together, the two add up.

---

## A6. What the model sees in round 03

![Round 03 training photos](docs/figures/y05_round03_training_photos.png)

Every training photo first gets **one** gentle random change (crop, flip and one effect, like round 02), and then it is **mixed** with another photo in the batch (like round 01). The model has to answer "10 % bunting, 90 % jay" or "69 % bunting, 31 % jay". It never sees the same clean photo with one clean label twice. This makes it much harder to memorize. In round 03 every single training step (25,200 of them) was mixed.

---

## A7. How training went

![Training curves](docs/figures/y06_training_curves.png)

* **Score on new photos (top left):** round 03 starts **slower**. At epoch 100 it is behind the others (43.2 %). But it keeps climbing and is on top from about epoch 160 to the end. Its best epoch is 295 of 300, so it was **still improving when training stopped**.
* **Score on training photos (top right):** round 03 memorizes the **slowest**. It reaches 99 % only at epoch 245. Round 02 r8 (no mixing) got there at epoch 130.
* **Memorizing gap (bottom left):** round 03 has the smallest gap almost the whole time; it ends at 45.3 points.
* **Looking at the bird (bottom right):** round 03 learns to look at the bird fastest and stays highest (about 0.72 at the end).

![Race of the three rounds](docs/animations/y_race_three_rounds.gif)

*The race: score on new photos (left) and on training photos (right), epoch by epoch.*

---

## A8. Is it honest about how sure it is?

![Confidence](docs/figures/y07_confidence.png)

* **Every PatchVision-X run is too modest:** it is right more often than it says (all curves are above the dotted line).
* **Round 03 is the most modest:** it says it is 36.5 % sure on average, but it is right 54.8 % of the time. That is why its confidence error (18.3 %) is the highest.
* **Why (likely):** label smoothing and photo mixing both teach the model never to be 100 % sure. Round 03 uses both.
* **Does it matter?** Not for the score: the top-1 answer stays the same. It matters only if someone uses the confidence number itself. A simple fix after training ("temperature scaling") can correct it. It is not applied yet.

---

## A9. Which bird species got better?

![Species](docs/figures/y08_species.png)

* **Against round 01 E4:** 115 species better, 81 worse, 4 the same.
* **Against round 02 r8:** 150 species better, 46 worse, 4 the same. Adding photo mixing helped most species.
* There are only 30 test photos per species, so one species can jump by 10 to 20 points by chance. The **count** of species that improved is what matters.
* The hardest birds are still the same: plain black, grey or white birds with close look-alikes (crows, gulls, terns).

---

## A10. Real photos: fixed and broken

![Photos fixed and broken](docs/figures/y09_photos_fixed_and_broken.png)

Compared with round 01 E4, round 03 **fixed 427** test photos and **broke 322**. Most of the "broken" ones go to a close relative (for example Black footed Albatross → Sooty Albatross), which is the same kind of mistake the fixed ones had before. 2,750 photos are right in both; 2,295 are wrong in both.

---

## A11. Against the other models

![Against the other models](docs/figures/y11_against_other_models.png)

* **Round 03 is now the best model in the whole project**, including CNN large, which is 2.6 times bigger (+3.31 points, p < 0.0001).
* At the same size, it is 7.2 points ahead of CNN small and 12.8 ahead of the plain ViT.
* **Fairness note:** the CNNs and the plain ViT have not had a round 03 yet. Their best runs are from round 02 (no photo mixing). Photo mixing did not help the CNNs in round 02, but it may help the plain ViT.

---

## A12. What we learned from all three rounds

1. **Photo mixing (Mixup/CutMix) is the most important training trick for PatchVision-X.** Without it, the model loses about 3 to 5 points.
2. **Stronger regularizers (drop-path 0.4, label smoothing 0.2, weight decay 0.2) help on top of mixing** (+1.8 points over E4), though less than without mixing (+6.0 in round 02).
3. **Combining the best of round 01 and round 02 gave the best result: 54.82 %.**
4. **Memorizing went down a little each time** (49.8 → 46.8 → 45.3 points), but the model still learns almost all training photos by heart. With only about 27 photos per species, this is hard to stop.
5. **The model looks at the bird more and more** (0.66 → 0.68 → 0.72 of its attention inside the bird box).
6. **PatchVision-X is too modest about its answers**, and round 03 the most. This needs a fix before the confidence numbers are used.

---

## A13. What we do not know yet

- **Only one seed (42).** The +1.81 over E4 is the smallest step, so it needs seeds 43 and 44 to be sure.
- **One round-03 run.** The three regularizers were changed together, so we do not know which one helps most when mixing is on.
- **It was still improving at epoch 300.** A longer run might add a little more; not tested.
- **Confidence not fixed yet** (temperature scaling not applied).
- **The other models have no round 03.**

Figures for Part A: `python ViT_PatchVisionX/docs/make_comparison_03.py` (writes `docs/figures/y01 … y11`, `docs/animations/y_race_three_rounds.gif` and `docs/facts_03.txt` with every number used above).

---

# Part C: round 04, self-supervised pretraining

Full details: [round 04 README](04_self_supervised_learning/README.md).

## C1. The short answer

**Round 04 did not help. It named 45.84 % of new bird photos correctly, 8.98 points less than round 03 (54.82 %).**

| | Round 03 | Round 04 |
|---|---|---|
| Starting weights | random numbers | weights from self-supervised step 1 (DINO) |
| Everything else in training | round 03 recipe | **the same** |
| **Test top-1** | **54.82 %** | 45.84 % |
| Test top-5 | **79.24 %** | 72.42 % |
| Memorizing gap (lower = better) | **45.3** | 45.5 |
| Looks at the bird | 0.72 | **0.76** |
| Confidence error (lower = better) | 18.33 % | **14.77 %** |
| Training time (RTX 5090) | **2 h 27 min** | 6 h 27 min (4 h step 1 + 2.5 h step 2) |

On the same 5,794 test photos: only round 04 right on 254, only round 03 right on 773 (p < 0.0001). **Round 03 stays the best.**

![Round 04 against the earlier best runs](04_self_supervised_learning/docs/figures/pvx4_01_overview.png)

## C2. What we tried

* **Step 1 (no labels):** the network studies the 5,394 training photos without species names. Each photo is cut into 6 random views. A *student* network must give the same answer for every view of the same photo as a *teacher* network (a slow average of the student). This method is called **DINO**.
* **Step 2 (with labels):** the round 03 recipe, unchanged, starting from the step-1 weights.
* The idea: if step 1 already learns what birds look like, step 2 should learn faster and memorize less.

![Six views of one photo](04_self_supervised_learning/docs/figures/pvx4_02_dino_views.png)

## C3. What went wrong in step 1

* **The teacher gave an almost flat answer after only 20 steps** ("every bird is a bit of everything") and stayed that way for all 300 epochs.
* **The step-1 features could not tell birds apart:** a check that labels each validation photo by its most similar training photos scored 1 to 2.5 % the whole time. Untrained random weights already score 1.5 %. Round 03's trained network scores 52.7 %.
* **The features used only about 5 of their 256 directions** (round 03: 166).

![DINO step 1](04_self_supervised_learning/docs/figures/pvx4_03_dino_pretraining.png)

Likely reasons (not tested one by one): far too few photos for DINO (5,394 instead of the usual 1.28 million), a small batch (64 instead of 1,024), small views enlarged to 224 × 224 that often show only background, and settings copied from the paper without tuning.

## C4. Step 2: learning from the DINO start

![Learning curves](04_self_supervised_learning/docs/figures/pvx4_06_learning_curves.png)

* **No head start.** The two runs were level for about 12 epochs, then round 03 pulled ahead and stayed ahead (epoch 100: 43.2 % vs 31.3 % on validation).
* **Round 04 learned less of everything.** It never reached 99 % on its own training photos (94.7 % at the end); round 03 did at epoch 245.
* **174 of 200 species got worse**, 25 better.

![Race](04_self_supervised_learning/docs/animations/pvx4_race.gif)

## C5. What we learned from round 04

1. **Self-supervised pretraining with DINO on CUB alone made PatchVision-X worse** (−8.98 points), with the same recipe and seed.
2. **A bad start is worse than a random start.** The DINO weights slowed training down instead of speeding it up.
3. **The problem showed in the first epoch** (flat teacher answer, kNN check at chance level). These two numbers are good early warnings.
4. **Looking at the bird is not enough:** round 04 had the highest attention on the bird (0.76) but lower accuracy.
5. **Not tested:** other seeds, tuned DINO settings, more unlabelled photos, or a different method such as MAE.

---

# Part B: round 01 vs round 02 in detail

*This part was written before round 03. Its numbers are unchanged. Where a statement was overtaken by round 03, a note says so.*

## 1. The result in one minute

Round 01 has two runs that matter: `full` (the base recipe, the fair comparison for round 02's base) and **E4** (`ovf5_dp0.3_autoaug`, round 01's tuned winner).

| | Round 01 `full` | Round 01 E4 | **Round 02 final (r8)** |
|---|---|---|---|
| Test top-1 | 47.39 % | **53.00 %** | 50.05 % |
| Test top-5 | 73.59 % | **78.10 %** | 74.46 % |
| Test macro-F1 | 47.05 % | **52.74 %** | 49.50 % |
| Validation top-1 (chosen epoch) | 48.50 % | **53.33 %** | 51.67 % |
| Memorizing gap | 49.8 pts | **46.8 pts** | 48.8 pts |
| Calibration error (ECE) | **5.95 %** | 10.45 % | 8.35 % |
| Attention inside the bird box | 0.66 | 0.66 | **0.68** |
| r8 vs this run, test top-1 | **+2.69** (only r8 right 592, only `full` right 436; p ≈ 1e-6) | **−2.93** (only r8 right 388, only E4 right 558; p ≈ 4e-8) | |

One seed (42), the same 5,794 unseen test photos, sampling noise about ±1.3 points. p = exact paired (McNemar) test on the same photos. Round 02 = its final run (r8, best on validation).

**In short:**

1. **Round 02 beats round 01's base run**: r8 is +2.7 points over `full` on top-1, +0.9 on top-5, +2.5 on macro-F1; 122 of 200 species improved.
2. **Round 02 does not beat round 01's best run.** E4 is still 2.9 points ahead. E4 kept Mixup/CutMix; round 02 removed it.
3. **The new augmentation recipe alone made PatchVision-X worse**: −3.3 points (p < 0.0001), exactly as for the plain ViT. Drop-path, label smoothing and weight decay won that back and more.
4. **Memorizing went down only a little** (49.8 → 48.8 points). PatchVision-X still gets about 100 % of its training photos right.
5. **It looks at the bird a little more** (0.66 → 0.68 of its attention inside the bird box), and it keeps improving that until the last epoch.

![Round 01 vs round 02](docs/figures/x01_round01_vs_round02.png)

---

## 2. The two recipes

The model (conv tokenizer, LFE, 8 multi-scale sparse graph-attention blocks, graph pooling, 4.27 M parameters), the four extras, the data split, the optimizer (AdamW, lr 5e-4, 10 warm-up epochs + cosine to 1e-6), batch size 64, gradient clip 1.0, bf16 and the trainer are **identical** in both rounds. Only the training recipe changed:

| Setting | Round 01 `full` | Round 01 E4 | Round 02 (final r8) | Why it was changed in round 02 |
|---|---|---|---|---|
| Augmentation | `strong`: random crop + flip + rotate/shift/zoom + colour change + random erase, **all stacked on every photo** | `auto` | `auto`: random crop (35 to 100 %) + flip + **one** random TrivialAugment operation + random erase (25 %) | the same round as the CNNs and the plain ViT |
| Mixup / CutMix | on, every batch (50/50) | on | **off**, photos are never mixed | to test whether mixing is needed |
| Drop-path | 0.1 | 0.3 | **0.4** | won on validation (r2) |
| Label smoothing | 0.1 | 0.1 | **0.2** | won on validation (r4) |
| Weight decay | 0.05 | 0.05 | **0.2** | won on validation (r6) |
| SAM optimizer | no | no | no | +2 validation photos only, doubles the time: left out by choice |
| Extras (box loss, flip-consistency, box-guided crop 30 %, EMA) | on | on | on | kept, so the rounds are comparable |
| Stopping | early stopping, patience 60 (stopped at epoch 213) | all 300 epochs | **all 300 epochs** | every run gets the same budget |
| Runs | `full` + 4 trials + 2 combined = 7 | | 9 (r0 base, r1–r7 one change each, r8 winners combined) | find what helps, one change at a time |

How the round 02 search worked, and every run's numbers, are in the [round 02 README](02_autoaug_nomix_regularization/README.md). The model, the extras and round 01's trials are described step by step in the [round 01 README](01_strongaug_mixup_cutmix/README.md).

### What the model actually sees

![Training photos in each round](docs/figures/x02_training_photos.png)

*The same Painted Bunting photo through each round's real training code, including the box-guided crop (30 % of photos are first cropped to the bird box). The green outline is the bird box: it follows every crop, flip and rotation, but it is used only by the bird-box loss, never as an input. Round 01 stacks every operation on every photo and then mixes it with another photo in the batch: the model is asked to answer "10 % bunting, 90 % jay" or "69 % bunting, 31 % jay". Round 02 changes one thing at a time and never mixes, so every photo keeps one clear label.*

Round 02's augmentation in more detail (the 14 operations, the chain, the same photo over 8 epochs): [round 02 README, section 3](02_autoaug_nomix_regularization/README.md#3-what-changed-from-round-01).

---

## 3. Where the change came from

Going from round 01 to round 02 changed several things at once. The round 02 runs let us take them apart, one step at a time, on the same test photos:

![Where the change came from](docs/figures/x03_where_the_change_came_from.png)

| Step | Test top-1 change | Only new right / only old right | p | Gap change |
|---|---|---|---|---|
| round 01 `full` → r0 (`auto` aug, no Mixup/CutMix, 300 epochs) | **−3.28** | 448 / 638 | **< 0.0001** | 49.8 → 53.5 |
| r0 → r2 (+ drop-path 0.4) | **+2.33** | 524 / 389 | **< 0.0001** | 53.5 → 50.2 |
| r2 → r8 (+ label smoothing 0.2 + weight decay 0.2) | **+3.64** | 510 / 299 | **< 0.0001** | 50.2 → 48.8 |
| **round 01 `full` → round 02 final** | **+2.69** | 592 / 436 | **< 0.0001** | 49.8 → 48.8 |
| *for reference: round 01 `full` → E4* | *+5.63* | *658 / 332* | *< 0.0001* | *49.8 → 46.8* |

* **The new base recipe on its own is a clear step back.** Without Mixup/CutMix, PatchVision-X loses 3.3 points and memorizes more (gap +3.7). The plain ViT lost exactly the same 3.3 points; the CNNs lost nothing. The extras (box loss, flip-consistency) do not replace the photo mixing.
* **Drop-path wins back most of it** (+2.3), and **label smoothing + weight decay add more on top** (+3.6). Every step is significant, and each step also shrinks the gap.
* **E4 shows the other route:** round 01's search kept Mixup/CutMix and added drop-path 0.3 + `auto` augmentation. That gained +5.6 over `full`, more than round 02's +2.7.

---

## 4. How training went

![Training curves](docs/figures/x04_training_curves.png)

* **Validation top-1 (left):** round 02 climbs **faster** for the first 100 epochs (likely because unmixed photos with one clear label are easier to learn early on). `full` levels off near 48 % and early stopping ends it at epoch 213. E4 climbs slowest early but keeps rising and finishes highest (chosen epoch 252); r8 picks epoch 231.
* **Training photos (second panel):** round 02 also **memorizes faster**: 99 % on clean training photos by epoch 130, against 180 for `full` and 210 for E4. All three end at about 100 %.
* **Gap (third panel):** r8 reaches its gap of about 49 to 50 points by epoch 110 and stays there; E4, with Mixup/CutMix, stays lowest the whole way (about 47 at the end).
* **Attention on the bird (right):** in round 01, attention inside the bird box peaks early (0.70 at epoch 36 for `full`, 0.67 at epoch 48 for E4) and then slowly falls to 0.66. In round 02 it **keeps rising until the last epoch** (0.68 at epoch 297). A likely reason: without mixed photos, every training photo has one bird and one box, so the box loss gets a cleaner signal.

![Race](docs/animations/x_race_round01_vs_round02.gif)

*The race: validation accuracy (left) and accuracy on the training photos (right). Dashed = round 01 `full`, dotted = round 01 E4, solid = round 02 final.*

| | Round 01 `full` | Round 01 E4 | Round 02 final (r8) |
|---|---|---|---|
| Epochs run / chosen epoch | 213 / 153 | 300 / 252 | 300 / 231 |
| Training time | 71 min (RTX 4090, 20.1 s per epoch) | 278 min (RTX 5090, 55.5 s per epoch) | 148 min (RTX 5090, 29.6 s per epoch) |
| Runs in the round | 7 | | 9 (about 25 h in total, SAM alone 4.75 h) |

The runs did not all use the same machine or software, so their times are not directly comparable. Each round's own animations: [round 01's trials race](01_strongaug_mixup_cutmix/docs/animations/trials_race.gif) and [round 02's race of all 9 runs](02_autoaug_nomix_regularization/docs/animations/pvx_race.gif).

---

## 5. Results in detail

### 5.1 Confidence: are the numbers honest?

![Calibration](docs/figures/x05_calibration.png)

| | Round 01 `full` | Round 01 E4 | Round 02 r0 | **Round 02 final (r8)** |
|---|---|---|---|---|
| Average confidence | 41.5 % | 42.5 % | 42.2 % | 41.7 % |
| Actual accuracy | 47.4 % | 53.0 % | 44.1 % | 50.1 % |
| ECE | 5.95 % | 10.45 % | **2.33 %** | 8.35 % |

* **PatchVision-X is under-confident in both rounds** (curves above the diagonal): it is right more often than it says. That is the safer direction.
* **Its average confidence stays near 42 % whatever the recipe**, while its accuracy goes from 44 % to 53 %. So the more accurate the run, the larger its ECE: E4 has the highest ECE because it is the most accurate, not because it is over-confident.
* **This differs from the plain ViT**, which became over-confident when Mixup/CutMix was removed (r0 said 47 %, was right 36 %). PatchVision-X did not: its r0 is the best calibrated run of all.

### 5.2 Which species improved?

![Species](docs/figures/x06_species.png)

* **122 of 200 species improved** against `full`, 73 got worse, 5 stayed the same (median +2.9 F1 points; median species F1 47.6 → 51.1).
* Biggest gains: Horned Puffin (+23), Sooty Albatross (+21), Western Grebe (+20). Biggest losses: Least Auklet (−35), Black throated Sparrow (−20), Palm Warbler (−19).
* With 30 test photos per species, single-species swings of 20 points are mostly noise; the count of improved species is the reliable signal.
* The hardest species stay hard in both rounds: plain black, grey or brown birds with close look-alikes (crows and ravens, pewees, gulls). Lists per round: [round 01, section 7](01_strongaug_mixup_cutmix/README.md#which-species-are-easy-and-which-are-hard) and [round 02, section 8](02_autoaug_nomix_regularization/README.md#which-species-are-easy-and-which-are-hard).

### 5.3 Photos fixed and broken

![Photos fixed and broken](docs/figures/x07_photos_fixed_and_broken.png)

* Round 02 **fixed 592 test photos** that round 01 `full` got wrong, and **broke 436** that `full` got right: a net gain of 156 photos out of 5,794.
* 2,310 photos are right in both and 2,456 are wrong in both. Most answers do not change; the recipe moves the border cases.
* Many "broken" photos go to a close relative, the same kind of mistake the "fixed" photos had in round 01.

### 5.4 Where the model looks

Both rounds put about two thirds of the attention on the bird (0.66 for `full` and E4, 0.68 for r8), against 0.34 for attention spread evenly and 0.36 for the plain ViT. Per-run attention and r8's attention gallery: [round 02, section 7](02_autoaug_nomix_regularization/README.md#7-does-it-still-look-at-the-bird). Round 01's attention maps: [round 01, section 7](01_strongaug_mixup_cutmix/README.md#where-the-models-look).

---

## 6. Against the plain ViT and the CNNs

All four models went through the same two rounds with the same settings ([`../Vision_Transformer`](../Vision_Transformer/README.md), [`../CNN_Baseline`](../CNN_Baseline/README.md)):

| Test top-1 | **PatchVision-X (4.27 M)** | Plain ViT (4.31 M) | CNN small (4.22 M) | CNN large (11.28 M) |
|---|---|---|---|---|
| Round 01 (base recipe) | **47.39 %** | 39.52 % | 43.65 % | 45.86 % |
| Round 02 r0 (new recipe, old regularizers) | 44.11 % (**−3.28**) | 36.24 % (**−3.28**) | 43.75 % (+0.10) | 46.03 % (+0.17) |
| Round 02 final (r8) | 50.05 % | 42.03 % | 47.65 % | **51.52 %** |
| Round 01 → round 02 | +2.66 | +2.51 | +4.00 | +5.66 |
| Best single change in round 02 | drop-path (0.4 on validation, 0.5 on test) | drop-path 0.4 | weight decay 0.2 | weight decay 0.2 |
| Best of rounds 01 and 02 | **53.00 % (E4)** | 42.03 % | 47.65 % | 51.52 % |
| Best including round 03 | **54.82 % (round 03)** | 42.03 % | 47.65 % | 51.52 % |
| Round 04 (DINO start, PatchVision-X only) | 45.84 % | – | – | – |

* **PatchVision-X behaves like a ViT, not like a CNN.** Dropping Mixup/CutMix cost both transformers exactly 3.3 points and neither CNN anything; drop-path is the best single change for both transformers and hurts the CNNs.
* **It is the best model of its size in both rounds**: +8.0 points over the plain ViT and +2.4 over CNN small in round 02. Only CNN large, with 2.6 times the parameters, edges ahead in round 02 (+1.5).
* **Its best result overall (E4, 53.00 %) is the best in the project**, ahead of CNN large's best (51.52 %). *Update: round 03 has since raised this to 54.82 % ([A11](#a11-against-the-other-models)).*

---

## 7. What we learned

1. **For PatchVision-X, as for the plain ViT, Mixup/CutMix matters.** Removing it cost 3.3 points. The extras do not replace it, and the round-02 regularizers only partly do: round 01's E4 (Mixup/CutMix kept) is still 2.9 points ahead.
2. **Drop-path and label smoothing suit PatchVision-X**; weight decay helps on top. The combination (r8) beats `full` by 2.7 points, and every step is significant.
3. **Memorizing is reduced only a little.** The gap moved from 49.8 to 48.8 points (E4: 46.8); PatchVision-X still reaches about 100 % on its training photos with every recipe tried so far.
4. **Without mixed photos the bird-box loss works more cleanly:** attention on the bird keeps rising until the last epoch and ends higher (0.68).
5. **PatchVision-X is under-confident in both rounds**: its confidence stays near 42 % while accuracy rises, so ECE grows with accuracy.
6. **The natural next step is to combine both rounds' lessons**: r8's regularizers with Mixup/CutMix turned back on. *Update: this is round 03. It reached 54.82 %, the best so far ([Part A](#part-a-all-three-rounds), [round 03 README](03_autoaug_mixup_regularization/README.md)).*

---

## 8. Limits

- **One seed.** All numbers are seed 42. The differences are significant on the test photos, but they are not shown to hold for another random seed; that needs the three-seed runs.
- **Not a clean A/B test.** Round 01 → round 02 changed augmentation, mixing, stopping and regularization together. Section 3 separates them using round 02's own runs, which shows the order of the steps, not every possible combination (r8's regularizers with Mixup/CutMix kept on was not tried here; it was tried later as round 03, see [Part A](#a5-the-big-lesson-photo-mixing)).
- **`full` stopped early, round 02 ran 300 epochs.** E4 also ran 300 epochs, so the E4 vs r8 comparison has equal budgets.
- **SAM left out of r8 by choice** (section 2), although it passed the rule by one validation photo.
- **Different hardware.** `full`: RTX 4090, PyTorch 2.5.1; E4 and round 02: RTX 5090, PyTorch 2.11. Accuracy should be unaffected; times are not comparable.
- **Test set seen.** All test results were read. Every decision (winners, final run) was made on validation only.
- *Update:* round 04 tried self-supervised pretraining (DINO) before round 03's recipe; it was worse (45.84 %), see [Part C](#part-c-round-04-self-supervised-pretraining).

---

## 9. Reproduce the figures

```bash
python ViT_PatchVisionX/docs/make_comparison.py
```

It reads only finished results (`01_strongaug_mixup_cutmix/results/{full,ovf5_dp0.3_autoaug}/` and `02_autoaug_nomix_regularization/results/patchvision_x/`) and writes `docs/figures/x01 … x07`, `docs/animations/x_race_round01_vs_round02.gif` and `docs/facts.txt` (every number quoted in Part B). Model weights (`*.pt`) are not stored in Git. On Windows, set `PYTHONIOENCODING=utf-8` first.

The Part A figures (all three rounds) come from a second script, which also reads `03_autoaug_mixup_regularization/results/patchvision_x/r8_mixup_cutmix/`:

```bash
python ViT_PatchVisionX/docs/make_comparison_03.py
```

The Part C figures are made inside the round 04 folder:

```bash
cd ViT_PatchVisionX/04_self_supervised_learning
python docs/analyze_features.py    # inference-only feature check
python docs/make_figures.py        # docs/figures/pvx4_01 ... pvx4_13, docs/animations/pvx4_race.gif
```

```
ViT_PatchVisionX/
├── README.md                         this page: round 01 vs round 02 vs round 03 (+ round 04)
├── docs/
│   ├── make_comparison.py            figures + facts for Part B (round 01 vs 02)
│   ├── make_comparison_03.py         figures + facts for Part A (all three rounds)
│   ├── facts.txt  facts_03.txt
│   ├── figures/                      x01 ... x07 (Part B), y01 ... y11 (Part A)
│   └── animations/                   x_race_round01_vs_round02.gif, y_race_three_rounds.gif
├── 01_strongaug_mixup_cutmix/        round 01: full, trials, E4: code, results, README
├── 02_autoaug_nomix_regularization/  round 02: r0-r8: code, results, README
├── 03_autoaug_mixup_regularization/  round 03: r8 + Mixup/CutMix: code, results, README
└── 04_self_supervised_learning/      round 04: DINO pretraining + round 03 recipe: code, results, figures, README
```

The shared code (model, data, trainer) is in [`../Vision_Transformer/patchvision`](../Vision_Transformer/patchvision).
