# PatchVision: a Vision Transformer vs a CNN, both trained from scratch on 200 bird species

![task](https://img.shields.io/badge/task-fine--grained%20classification-blue) ![dataset](https://img.shields.io/badge/dataset-CUB--200--2011-green) ![classes](https://img.shields.io/badge/classes-200-lightgrey) ![training](https://img.shields.io/badge/pretrained%20weights-none-red) ![rounds](https://img.shields.io/badge/rounds-01%20to%2005-blue) ![runs](https://img.shields.io/badge/finished%20runs-48-brightgreen) ![best](https://img.shields.io/badge/best%20test%20top--1-54.82%25%20(PatchVision--X%20round%2003)-brightgreen)

**The question.** With only about 27 training photos per species, can a Vision Transformer learned from scratch keep up with a CNN? We built a small hybrid Vision Transformer (**PatchVision-X**), a matched **CNN baseline**, trained both under the same recipe, and compared them on the same 5,794 unseen test photos.

> **Final status.** The project is finished with the runs listed here. Sections 1 to 9 are the **round 01** study and its E4 follow-up, kept as they were with short *Update* notes. [Section 11](#11-rounds-02-to-04-tuning-every-model-then-pushing-patchvision-x) covers rounds 02 to 04, [section 12](#12-round-05-which-training-only-annotations-help) covers round 05, and **[section 13](#13-final-summary) is the final summary**. In short:
>
> | Test top-1 | Plain ViT | PatchVision-X | CNN small | CNN large |
> |---|---|---|---|---|
> | Round 01 (same untuned recipe) | 39.52 % | 47.39 % (E4: 53.00 %) | 43.65 % | 45.86 % |
> | Round 02 (each model tuned, no Mixup/CutMix) | 42.03 % | 50.05 % | 47.65 % | **51.52 %** |
> | Round 03 (round 02 + Mixup/CutMix back on, PatchVision-X only) | – | **54.82 %** | – | – |
> | Round 04 (self-supervised DINO pretraining first, PatchVision-X only) | – | 45.84 % (worse) | – | – |
>
> * **PatchVision-X round 03 (54.82 %) is the best model with a test result**, +3.31 points over the best CNN (CNN large round 02, 2.6× bigger; p < 0.0001).
> * **But in round 02, with every model tuned and no Mixup/CutMix, CNN large was ahead of PatchVision-X** (51.52 % vs 50.05 %, p = 0.02). PatchVision-X needs Mixup/CutMix; the CNNs were not tried with round 03's recipe.
> * **Round 05, on validation only:** part keypoints used as a training-only signal help more than bird boxes, and 12 x 12 patches help most. The best run reaches 63.3 % validation top-1 against 54.0 % for round 03, on one seed and without a test result.
> * **Self-supervised pretraining on CUB alone did not work**, with either of two methods (DINO in round 04, instance discrimination in round 05).
> * **Every model still memorizes**: about 99 % right on training photos, a 37 to 63 point gap to new photos.

> **Jump to:** [Result in one minute](#1-the-result-in-one-minute) · [The two models](#3-the-two-models-side-by-side) · [Results](#4-results) · [Winner and why](#5-the-winner-and-why) · [E4 study](#7-e4-the-regularization-study) · [Limits](#8-limits-of-this-study) · [Reproduce](#9-how-to-reproduce) · [Inference optimization](#10-inference-optimization-making-patchvision-x-fast) · **[Rounds 02 to 04 (latest)](#11-rounds-02-to-04-tuning-every-model-then-pushing-patchvision-x)** · [Round 05](#12-round-05-which-training-only-annotations-help) · **[Final summary](#13-final-summary)**

---

## 1. The result in one minute

<table>
<tr>
<td width="62%">

### PatchVision-X wins on accuracy

| Model | Params | **Top-1** | Top-5 | Macro-F1 |
|---|---|---|---|---|
| ViT base (no extras) | 4.31 M | 39.52 % | 65.12 % | 39.12 % |
| **PatchVision-X** (ours) | 4.27 M | **47.39 %** | **73.59 %** | **47.05 %** |
| CNN small (matched size) | 4.22 M | 43.65 % | 69.02 % | 43.54 % |
| CNN large (ResNet-18 size) | 11.28 M | 45.86 % | 71.16 % | 45.79 % |

One seed (42), 5,794 test photos, sampling noise about ±1.3 points.

With the regularization recipe found in E4 (tuned for the ViT only, [section 7](#7-e4-the-regularization-study)), PatchVision-X reaches **53.00 % top-1 / 78.10 % top-5**. The CNNs have not had a comparable tuning pass yet.

*Update: they have now (round 02, [section 11.2](#112-round-02-every-model-gets-its-own-tuning)). Tuned, CNN large reaches 51.52 % and edges past PatchVision-X's round 02 run (50.05 %). PatchVision-X's round 03 (54.82 %) is the best overall ([section 11.3](#113-round-03-patchvision-x-with-mixupcutmix-back-on)).*

</td>
<td>

**Three things to remember**

1. PatchVision-X beats the same-size CNN by **3.8 points** and the 2.6× larger CNN by **1.5 points**. Both gaps are statistically significant on the test photos (paired test, [section 4.5](#45-is-the-lead-real-paired-significance-test)).
2. The plain ViT (`base`) is the **worst** of the four. A transformer without the extras really does lose to CNNs on this little data, which is the worry in the project proposal.
3. **Every** model memorizes the training photos (about 100 % right on them, 40 to 48 % on new photos). The gap is about 50 points for all of them.
4. **Regularization tuning moves the ViT furthest** (E4): combining stochastic depth 0.3 with `auto` augmentation lifts PatchVision-X from 47.4 % to **53.0 %** and shrinks the memorizing gap to 46.8 points. Only the ViT was tuned, so this is not a like-for-like comparison with the CNNs.

</td>
</tr>
</table>

![Headline accuracy](assets/figures/01_headline_accuracy.png)

> **Honest caveats, up front.** One seed per model. PatchVision-X also gets training signals the CNN does not (bird bounding boxes, flip-consistency). The CNN was not tuned. ViT and CNN runs used different GPUs, so training and inference times are not like-for-like. Details in [section 8](#8-limits-of-this-study).

---

## 2. What we did, in order

```mermaid
flowchart LR
    A["Data preparation<br/>fixed split 5,394 / 600 / 5,794<br/>augmentation tiers"] --> B["ViT: base and full<br/>PatchVision-X vs its stripped-down twin"]
    B --> C["ViT: 4 one-change<br/>regularization trials"]
    C --> D["CNN baselines<br/>small 4.2 M and large 11.3 M"]
    D --> E["Comparison<br/>ViT vs CNN<br/>(this page)"]
    E --> F["E4: combined<br/>regularization<br/>(done)"]
    F --> G["Next: 3 seeds,<br/>depth and patch-size,<br/>report"]
    style F fill:#d5e8d4,stroke:#2ca02c
    style G fill:#eeeeee,stroke:#999999,stroke-dasharray: 5 5
```

| Step | What happened | Folder |
|---|---|---|
| 1 | Looked at the data, fixed the train/validation/test split, chose augmentation levels | [`DataPreprocessing_Results/`](DataPreprocessing_Results), two notebooks at the repo root |
| 2 | Built **PatchVision-X** from scratch in PyTorch; trained `base` (extras off) and `full` (extras on) | [`Vision_Transformer/01_strongaug_mixup_cutmix/`](Vision_Transformer/01_strongaug_mixup_cutmix) (plain ViT `base`), [`ViT_PatchVisionX/01_strongaug_mixup_cutmix/`](ViT_PatchVisionX/01_strongaug_mixup_cutmix) (`full`) |
| 3 | Four **one-change** regularization trials on top of `full` | [`ViT_PatchVisionX/01_strongaug_mixup_cutmix/`](ViT_PatchVisionX/01_strongaug_mixup_cutmix) |
| 4 | Built two **CNN baselines** from scratch, trained with the same recipe | [`CNN_Baseline/`](CNN_Baseline) |
| 5 | Compared everything: accuracy, calibration, cost, per species, significance | this page, [`assets/`](assets) |
| 6 | **E4**: combine the regularization settings that helped | [`ViT_PatchVisionX/01_strongaug_mixup_cutmix/`](ViT_PatchVisionX/01_strongaug_mixup_cutmix), [section 7](#7-e4-the-regularization-study) |
| 7 | **Inference optimization, step 1**: same-GPU speed baseline of all four models, profiler | [`Inference_Optimization/`](Inference_Optimization), [section 10](#10-inference-optimization-making-patchvision-x-fast) |
| 8 | **Round 02, all four models**: new recipe (`auto` augmentation, no Mixup/CutMix, 300 epochs, EMA on), the same one-change runs r0 to r7 for every model, then each model's winners combined (r8) | `*/02_autoaug_nomix_regularization/`, [section 11.2](#112-round-02-every-model-gets-its-own-tuning) |
| 9 | **Round 03, PatchVision-X**: round 02's r8 with Mixup/CutMix back on → **54.82 %**, best so far | [`ViT_PatchVisionX/03_autoaug_mixup_regularization/`](ViT_PatchVisionX/03_autoaug_mixup_regularization), [section 11.3](#113-round-03-patchvision-x-with-mixupcutmix-back-on) |
| 10 | **Round 04, PatchVision-X**: self-supervised DINO pretraining on the training photos (no labels), then round 03's recipe → 45.84 %, worse | [`ViT_PatchVisionX/04_self_supervised_learning/`](ViT_PatchVisionX/04_self_supervised_learning), [section 11.4](#114-round-04-self-supervised-pretraining-dino) |

```mermaid
flowchart LR
    A["Round 01<br/>same untuned recipe<br/>+ E4 (PatchVision-X)"] --> B["Round 02<br/>all 4 models tuned<br/>r0 to r8, no Mixup/CutMix"]
    B --> C["Round 03<br/>PatchVision-X:<br/>r8 + Mixup/CutMix<br/>54.82 %"]
    C --> D["Round 04<br/>PatchVision-X:<br/>DINO pretraining first<br/>45.84 %"]
    D --> E["Next: 3 seeds,<br/>round 03 recipe for the CNNs<br/>and the plain ViT"]
    style C fill:#d5e8d4,stroke:#2ca02c
    style D fill:#f8d7da,stroke:#c0392b
    style E fill:#eeeeee,stroke:#999999,stroke-dasharray: 5 5
```

### The data (shared by both models)

**CUB-200-2011**: 11,788 photos of 200 look-alike bird species (many gulls, terns, warblers, sparrows). The split is fixed in `DataPreprocessing_Results/` and used by every run:

| Split | Photos | Used for |
|---|---|---|
| Train | 5,394 (26 to 27 per species) | learning |
| Validation | 600 (3 per species) | picking the best epoch, early stopping, and **all tuning decisions** |
| Test | 5,794 | the final grade, read once at the end of a run |

The bird bounding boxes that ship with the dataset are **never** given to a model as input. PatchVision-X uses them only as a training-time teaching signal ([section 3](#3-the-two-models-side-by-side)); the CNN does not use them at all.

![Dataset samples](Vision_Transformer/01_strongaug_mixup_cutmix/docs/figures/dataset_samples.png)

---

## 3. The two models side by side

![Architectures](assets/figures/07_architectures.png)

<details>
<summary><b>Same diagram as flowcharts (click to open)</b></summary>

**PatchVision-X** (hybrid transformer, 4.27 M parameters)

```mermaid
flowchart TD
    P["Photo 224x224x3"] --> T["Conv tokenizer<br/>196 tokens (14x14), 256 numbers each"]
    T --> S1["Stage 1: 4 blocks on 196 tokens<br/>LFE depthwise conv + multi-scale graph attention + MLP"]
    S1 --> G["Graph pooling<br/>196 to 49 tokens"]
    G --> S2["Stage 2: 4 blocks on 49 tokens"]
    S2 --> A["Average the 49 tokens"]
    A --> H["Linear layer: 200 species scores"]
```

**CNN small** (ResNet-style, 4.22 M parameters)

```mermaid
flowchart TD
    P["Photo 224x224x3"] --> ST["Stem: 7x7 conv /2 + max-pool<br/>56x56x39"]
    ST --> R1["Stage 1: 2 residual blocks, 39 ch, 56x56"]
    R1 --> R2["Stage 2: 2 residual blocks, 78 ch, 28x28"]
    R2 --> R3["Stage 3: 2 residual blocks, 156 ch, 14x14"]
    R3 --> R4["Stage 4: 2 residual blocks, 312 ch, 7x7"]
    R4 --> GP["Global average pooling"]
    GP --> H["Linear layer: 200 species scores"]
```

</details>

### How they differ

| | **PatchVision-X** | **CNN small** | **CNN large** |
|---|---|---|---|
| Core operation | Self-attention on a **graph** of image tokens | 3×3 convolutions with shared filters | same as CNN small |
| What each layer sees | Attention spans the **whole image** in every head; head groups build their queries and keys from 3×3, 5×5, 9×9, or all tokens | Local 3×3 windows; the view grows layer by layer | same |
| Built-in assumption | Little. Locality is added by a depthwise-conv block (LFE) and the graph | "Nearby pixels belong together" | same |
| Depth | 8 blocks (4 on 196 tokens, 4 on 49) | 8 residual blocks | 8 residual blocks |
| Width | 256 numbers per token | 39 / 78 / 156 / 312 channels | 64 / 128 / 256 / 512 channels |
| Parameters | 4.27 M | 4.22 M | 11.28 M |
| Compute per photo | 1.55 GFLOPs | 1.40 GFLOPs | 3.63 GFLOPs |
| Origin | Ideas from two small-data ViT papers (GvT and MSCViT), implemented from scratch | Standard ResNet design, from scratch | Standard ResNet-18 layout, from scratch |
| Uses bird boxes in training | **Yes** (attention loss, box-guided crop) | No | No |
| Flip-consistency training | **Yes** | No | No |

Everything not in the last two rows is identical for all three: same photos, same augmentation, same loss, same optimizer, same schedule.

### The same training recipe for both

| Setting | Value (all models) |
|---|---|
| Augmentation | `strong` tier (random crop, flip, rotate, colour jitter, random erase) + mixup / CutMix |
| Loss | cross-entropy with label smoothing 0.1 |
| Optimizer | AdamW, peak learning rate 5e-4, weight decay 0.05 |
| Schedule | 10 warm-up epochs, then cosine decay to 1e-6; batch 64; up to 300 epochs |
| EMA weights | on for PatchVision-X (`full`) and both CNNs; off in the ViT `base` ablation |
| Stopping and choice of epoch | early stopping on **validation** (patience 60); best epoch chosen on validation |
| Test set | evaluated once, with the chosen epoch |

### PatchVision-X: what the "extras" are

`base` is PatchVision-X with its additions switched **off**; `full` has them **on**. That single comparison is worth +7.9 points.

| Extra | Idea | Measured effect |
|---|---|---|
| Bird-box attention loss | Penalize attention that falls outside the bird's box (training only) | Attention inside the box: **0.66** vs 0.36 for `base` (chance is 0.34) |
| Flip consistency | Show every photo and its mirror image; require the same answer and mirrored attention | Same prediction on a mirrored photo: **93.0 %** vs 77.7 % |
| EMA weights | Evaluate a smoothed average of the weights | **+2.4 points** on average (epochs 50 to 213) |
| Box-guided crop | 30 % of training photos are first cropped to the bird | not isolated yet |
| LFE block + multi-scale heads | Locality and multi-scale context | not isolated yet |

*"Not isolated yet" means the single-ingredient ablations exist in the code but have not been run, so we know only that the combination helps.*

![Where the models look](ViT_PatchVisionX/01_strongaug_mixup_cutmix/docs/figures/attention_base_vs_full.png)

*Eight test photos, evenly spaced (not hand-picked). White rectangle = bird box (never shown to the model). `base` often looks at branches and background; `full` concentrates on the bird.*

---

## 4. Results

### 4.1 Accuracy

![Headline accuracy](assets/figures/01_headline_accuracy.png)

Left: top-1 with its 95 % sampling interval. Right: top-5 and macro-F1. PatchVision-X leads on all three.

### 4.2 Scorecard

![Scorecard](assets/figures/05_scorecard.png)

PatchVision-X wins every quality column except calibration; the plain ViT `base` is the best calibrated. The time columns are grey and **not ranked**, because the ViT and CNN runs used different GPUs.

<details>
<summary><b>Full numbers (click to open)</b></summary>

| Model | Params | GFLOPs | Top-1 | Top-5 | Macro-F1 | ECE | Train-val gap | Best epoch / run | Train time* | 1-photo latency* |
|---|---|---|---|---|---|---|---|---|---|---|
| ViT base | 4.31 M | 1.55 | 39.52 % | 65.12 % | 39.12 % | **2.49 %** | 59.8 pts | 186 / 246 | 48.4 min | 12.8 ms |
| PatchVision-X | 4.27 M | 1.55 | **47.39 %** | **73.59 %** | **47.05 %** | 5.95 % | **49.8 pts** | 153 / 213 | 71.2 min | 15.0 ms |
| CNN small | 4.22 M | 1.40 | 43.65 % | 69.02 % | 43.54 % | 7.07 % | 54.7 pts | 163 / 223 | 33.5 min | 1.55 ms |
| CNN large | 11.28 M | 3.63 | 45.86 % | 71.16 % | 45.79 % | 8.56 % | 53.3 pts | 140 / 200 | 30.0 min | 1.95 ms |

\*ViT runs: RTX 4090, PyTorch 2.5.1. CNN runs: RTX 5090, PyTorch 2.11. **Not comparable.** ECE = calibration error, lower is better. Train-val gap = accuracy on augmentation-free training photos minus validation accuracy.

</details>

### 4.3 Learning curves and the memorizing problem

![Learning curves](assets/figures/03_learning_curves.png)

All four models learn the training photos almost perfectly (middle), yet only reach 40 to 48 % on new photos (left). PatchVision-X keeps the smallest gap (right), but it is still about 50 points. This is the central open problem of the project.

![Training race](assets/animations/training_race.gif)

*The race: validation accuracy (left) keeps separating the models, while training accuracy (right) goes to 100 % for everyone.*

### 4.4 Cost

![Cost](assets/figures/02_efficiency.png)

**Hardware-independent facts:** PatchVision-X and CNN small are the same size (4.27 M vs 4.22 M parameters) and need about the same compute (1.55 vs 1.40 GFLOPs). CNN large costs 2.6× the parameters and 2.3× the compute. So the 3.8-point win of PatchVision-X over CNN small is **not** bought with a bigger model.

**What we cannot say yet:** how much slower PatchVision-X is in wall-clock time. The recorded numbers (15 ms vs 1.6 ms per photo; 71 vs 34 minutes) come from different GPUs and software versions. A same-GPU benchmark is on the to-do list. Note also that PatchVision-X trains each batch twice (original and mirrored) for flip-consistency, which costs real time.

> **Update: the same-GPU benchmark is done.** All four models were re-measured on one RTX 5090 with one software stack: PatchVision-X takes **9.70 ms** per photo against **1.48 ms** for CNN small (6.5×), and the cause is identified. See [section 10](#10-inference-optimization-making-patchvision-x-fast).

### 4.5 Is the lead real? Paired significance test

Both models are tested on the very same photos, so we can ask: on the photos where they disagree, who is right more often?

| Comparison (A vs B) | A minus B, top-1 points | Photos only A gets right | Photos only B gets right | p-value (exact paired test) | Significant at 5 %? |
|---|---|---|---|---|---|
| PatchVision-X vs CNN small | +3.76 | 742 | 524 | < 0.0001 | yes |
| PatchVision-X vs CNN large | +1.55 | 668 | 578 | 0.0117 | yes |
| CNN large vs CNN small | +2.21 | 478 | 350 | < 0.0001 | yes |
| PatchVision-X vs ViT base | +7.85 | 789 | 334 | < 0.0001 | yes |

PatchVision-X is right and both CNNs are wrong on **493** test photos; both CNNs are right and PatchVision-X is wrong on **349**.

> **What this does and does not show.** It shows the lead is not caused by which test photos happened to be drawn. It does **not** show the lead survives a different random seed; that needs the three-seed runs, which are not done yet ([section 8](#8-limits-of-this-study)).

### 4.6 Species by species

![Per species](assets/figures/06_per_species.png)

PatchVision-X has the higher F1 on **137 of 200** species against CNN small and on **115 of 200** against CNN large. The CNNs are not beaten everywhere.

| | Hardest species (F1) | Easiest species (F1) | Most frequent mix-ups |
|---|---|---|---|
| **PatchVision-X** | American Crow (4), Slaty backed Gull (7), White necked Raven (11) | Green Violetear (92), Painted Bunting (86), Evening Grosbeak (85) | Herring Gull → California Gull (11×), Great Grey Shrike → Loggerhead Shrike (9×), Arctic Tern → Common Tern (8×) |
| **CNN small** | Fish Crow (9), Lincoln Sparrow (10), American Crow (11) | Painted Bunting (86), Red headed Woodpecker (83), Downy Woodpecker (80) | Elegant Tern → Caspian Tern (9×), American Crow → Fish Crow (8×), Eared Grebe → Horned Grebe (8×) |

Both models fail on the same kinds of pairs (look-alike gulls, terns, crows, sparrows), which are hard for human birders too.

### 4.7 Sample results

Twelve test photos spread evenly through the test set, **not hand-picked**. Green = correct, red = wrong.

![Sample predictions](assets/figures/08_samples_even.png)

![Prediction reveal](assets/animations/prediction_reveal.gif)

<details>
<summary><b>Where PatchVision-X wins and where the CNNs win (click to open)</b></summary>

Six photos drawn at random from each group:

![PatchVision-X right, both CNNs wrong](assets/figures/09_samples_vit_wins.png)

![Both CNNs right, PatchVision-X wrong](assets/figures/10_samples_cnn_wins.png)

</details>

<details>
<summary><b>More from the individual runs (click to open)</b></summary>

**CNN small** training curves, confusion matrix and calibration:

![CNN small curves](CNN_Baseline/01_strongaug_mixup_cutmix/results/cnn_small/seed42/curves.png)
![CNN small confusion](CNN_Baseline/01_strongaug_mixup_cutmix/results/cnn_small/seed42/test_confusion_matrix.png)
![CNN small calibration](CNN_Baseline/01_strongaug_mixup_cutmix/results/cnn_small/seed42/test_reliability.png)

**PatchVision-X** flip test, EMA effect and attention over training:

![Flip consistency](ViT_PatchVisionX/01_strongaug_mixup_cutmix/docs/figures/flip_consistency.png)
![EMA effect](ViT_PatchVisionX/01_strongaug_mixup_cutmix/docs/figures/ema_effect.png)
![Attention over training](ViT_PatchVisionX/01_strongaug_mixup_cutmix/docs/animations/attention_over_training.gif)

More figures: [`ViT_PatchVisionX/01_strongaug_mixup_cutmix/README.md`](ViT_PatchVisionX/01_strongaug_mixup_cutmix/README.md) (PatchVision-X), [`Vision_Transformer/01_strongaug_mixup_cutmix/README.md`](Vision_Transformer/01_strongaug_mixup_cutmix/README.md) (plain ViT) and [`CNN_Baseline/01_strongaug_mixup_cutmix/README.md`](CNN_Baseline/01_strongaug_mixup_cutmix/README.md).

</details>

---

## 5. The winner and why

<table>
<tr><td>

### 🏆 PatchVision-X is the most accurate model

**47.39 % top-1 · 73.59 % top-5 · 47.05 % macro-F1**, the best of the four on all three, with the smallest memorizing gap (49.8 points).

| vs | Top-1 lead | Significant? |
|---|---|---|
| CNN small (same size) | **+3.76 points** | yes (p < 0.0001) |
| CNN large (2.6× bigger) | **+1.55 points** | yes (p = 0.012) |
| ViT base (same model, extras off) | **+7.85 points** | yes (p < 0.0001) |

</td></tr>
</table>

### Why it wins (what the evidence supports)

1. **The extras, not the transformer itself, make the difference.** The plain version of the same network (`base`) is *worse* than both CNNs (39.5 % vs 43.7 % and 45.9 %). Adding the extras lifts it by 7.9 points and past both CNNs. A bare ViT loses to a CNN on 27 photos per species; a ViT with locality, multi-scale context, and training-time guidance does not.
2. **It looks at the bird.** Its attention falls on the bird's box (0.66) far more than chance (0.34); `base` is at chance (0.36). Cleaner evidence of focus means less learning from background.
3. **It is stable under a mirrored photo** (same answer 93 % of the time vs 78 %), a free regularizer that a CNN did not get.
4. **Smoother final weights** (EMA, +2.4 points). The CNNs also use EMA, so this does not explain the gap to them.

> **What we cannot claim.** We have not run the ablations that would say *which* extra matters most; the code for them exists. Two of the extras (bird boxes, flip-consistency) are extra supervision the CNN never had, so part of the lead may be "more guidance" and not "better architecture". Giving the CNN a comparable boost is future work.

### Where the CNN is the better choice

| Criterion | Better | Why |
|---|---|---|
| Fewest parameters and compute | **CNN small** | 4.22 M, 1.40 GFLOPs (a hair below PatchVision-X) |
| Best calibrated confidence | **ViT base** (ECE 2.5 %) | PatchVision-X is more accurate but more over-confident (ECE 6.0 % vs CNN small 7.1 %) |
| Simplicity | **CNNs** | standard architecture, no custom code, no box annotations needed |
| Speed per photo and training time | *unknown* | CNN runs measured faster, but on a different GPU; same-GPU benchmark pending |

**Bottom line.** If accuracy is the goal and a custom training recipe is acceptable, use **PatchVision-X**. If you need a quick, simple baseline with no special annotations, a **CNN** gets within 2 to 4 points.

> **After E4.** With the tuned recipe, PatchVision-X goes up to 53.00 % top-1 ([section 7](#7-e4-the-regularization-study)), +7.2 points over CNN large. That gap compares a *tuned* ViT with *untuned* CNNs, so the like-for-like numbers above remain the headline. Running the same tuning on the CNN is the next step.

> **After rounds 02 and 03.** The same tuning was then run for every model (round 02). With it, **CNN large (51.52 %) is ahead of PatchVision-X (50.05 %)** by 1.43 points (p = 0.02), while PatchVision-X stays ahead of CNN small (+2.43, p = 0.0001) and the plain ViT (+8.04). Round 03 then put Mixup/CutMix back for PatchVision-X only, which lifted it to **54.82 %**, +3.31 over CNN large. So the fair summary today is: **tuned and without Mixup/CutMix, the bigger CNN wins by a little; with Mixup/CutMix, PatchVision-X wins, but the CNNs have not been given that recipe yet.** See [section 11.5](#115-what-this-means-for-vit-vs-cnn).

---

## 6. The regularization trials (ViT, one change at a time)

To fight memorizing, four cheap fixes were each applied alone on top of `full` (validation decides; test numbers are shown for the record only):

| Run | The one change | Epochs run | Lowest val loss | Val top-1 (smoothed) | Gap (pts) | Test top-1 | Test ECE |
|---|---|---|---|---|---|---|---|
| `full` (reference) | none | 213 | 2.32 | 48.4 % | 49.8 | 47.39 % | 5.95 % |
| `ovf1_droppath0.3` | stochastic depth 0.1 → 0.3 | 300 | **2.14** | **51.3 %** | 48.3 | **52.07 %** | 10.77 % |
| `ovf2_wd0.1` | weight decay 0.05 → 0.1 | 208 | 2.26 | 50.1 % | 49.2 | 50.03 % | 7.38 % |
| `ovf3_autoaug` | `strong` → `auto` augmentation | 239 | **2.14** | 50.6 % | 48.5 | 50.26 % | 8.09 % |
| `ovf4_dropout0.1` | dropout 0 → 0.1 | 253 | 2.23 | 50.8 % | 48.8 | 48.08 % | 5.70 % |

![Trials race](ViT_PatchVisionX/01_strongaug_mixup_cutmix/docs/animations/trials_race.gif)

**Reading it honestly:** all four lowered validation loss and raised validation accuracy by 2 to 3 points, but **none closed the memorizing gap** (still about 48 to 50 points), and calibration got worse in three of four. The validation set has only 600 photos, so the four are within noise of each other. `ovf1` is not a perfectly fair comparison: it was the only one that ran all 300 epochs. Combining the settings is tested in [section 7](#7-e4-the-regularization-study).

---

## 7. E4: the regularization study

This is experiment **E4** from the proposal: *which training choices help a small-data model most?* The four one-change trials in [section 6](#6-the-regularization-trials-vit-one-change-at-a-time) answered "does each help alone". E4 asks the next question: **do they add up?**

| Run | What is combined |
|---|---|
| `ovf5_dp0.3_autoaug` | stochastic depth 0.3 + `auto` augmentation (the two best single changes) |
| `ovf6_all_four` | stochastic depth 0.3 + weight decay 0.1 + `auto` augmentation + dropout 0.1 |

Both ran the full 300-epoch schedule (early stopping off), so they are comparable with `ovf1`, which also ran all 300. The best epoch is chosen on **validation** only; test numbers are shown for the record.

### Results

| Run | Epochs run | Best epoch | Lowest val loss | Val top-1, smoothed | Gap (pts) | Test top-1 | Test top-5 | Test macro-F1 | Test ECE |
|---|---|---|---|---|---|---|---|---|---|
| `full` (reference) | 213 | 153 | 2.32 | 48.4 % | 49.8 | 47.39 % | 73.59 % | 47.05 % | 5.95 % |
| drop-path 0.3 | 300 | 246 | 2.14 | 51.4 % | 48.3 | 52.07 % | 75.15 % | 51.68 % | 10.77 % |
| weight decay 0.1 | 208 | 148 | 2.26 | 50.1 % | 49.2 | 50.03 % | 75.15 % | 49.57 % | 7.38 % |
| auto-augment | 239 | 179 | 2.14 | 50.6 % | 48.5 | 50.26 % | 75.79 % | 50.07 % | 8.09 % |
| dropout 0.1 | 253 | 193 | 2.23 | 50.8 % | 48.8 | 48.08 % | 73.16 % | 47.62 % | 5.70 % |
| **E4: drop-path 0.3 + auto-aug** | 300 | 252 | 2.05 | **53.1 %** | 46.8 | **53.00 %** | 78.10 % | 52.74 % | 10.45 % |
| **E4: all four together** | 300 | 258 | **2.02** | 52.9 % | **46.7** | 52.40 % | **78.22 %** | 52.26 % | 9.19 % |

![E4 regularization study](assets/figures/11_e4_regularization.png)

![E4 race](assets/animations/e4_regularization_race.gif)

*The race: validation accuracy while training for all seven runs. The two E4 runs (red and brown) finish on top.*

### Is the improvement real? Paired test on the same test photos

| Comparison (A vs B) | A minus B, top-1 points | Photos only A gets right | Photos only B gets right | p-value | Significant at 5 %? |
|---|---|---|---|---|---|
| E4 drop-path 0.3 + auto-aug vs `full` | +5.63 | 658 | 332 | < 0.0001 | yes |
| E4 drop-path 0.3 + auto-aug vs drop-path 0.3 alone | +0.97 | 481 | 425 | 0.0676 | no |
| E4 all four vs `full` | +5.06 | 606 | 313 | < 0.0001 | yes |
| E4 all four vs drop-path 0.3 alone | +0.40 | 437 | 414 | 0.4508 | no |
| E4 drop-path 0.3 + auto-aug vs E4 all four | +0.57 | 396 | 363 | 0.2454 | no |

### What E4 shows

1. **Regularization helps a lot, and the combination helps a little more.** Against the original `full` recipe the gain is +5.1 to +5.6 test points (significant). Against the best single change (drop-path 0.3) the gain is only +0.4 to +1.0 points, which is **not** statistically significant. On validation the ordering is the same: smoothed top-1 of 53.1 % and 52.9 % against 51.4 % and 48.4 %, and validation loss of 2.05 and 2.02 against 2.14 and 2.32.
2. **The two combinations are tied.** Adding weight decay and dropout to drop-path plus auto-augmentation bought nothing measurable (p = 0.25). By the project's rule (best smoothed validation accuracy), **`ovf5` (drop-path 0.3 + auto-augmentation) is the winner**, chosen at epoch 252; `ovf6` has the lowest validation loss but the difference is within noise.
3. **The clearest gain is in top-5:** 78.1 % and 78.2 % against 73.6 % for `full` (+4.5 points).
4. **The memorizing gap moved, but did not close.** It fell from 49.8 points (`full`) and 48.3 (best single change) to 46.7 to 46.8. This is the first measurable movement, but the model still gets about 100 % right on training photos and 53 % on new ones.
5. **There is a price: calibration.** Confidence became less honest (ECE 10.5 % and 9.2 % against 6.0 % for `full`), as with most of the single changes. Where the model looks is unchanged (attention inside the bird box 0.66).
6. **Neither run stopped early.** The best epochs (252 and 258) are late in the schedule, which is why early stopping would have saved little here.

### What this means for the ViT-vs-CNN comparison

With its tuned recipe, PatchVision-X reaches **53.00 % top-1** (E4 winner), which is **+7.18 points over CNN large** and **+9.39 over CNN small** (both p < 0.0001). But this must not be read as "the architecture is 7 points better":

- the CNNs received **no** regularization search, and PatchVision-X has now had six runs of tuning;
- PatchVision-X still has the extra training signals the CNN lacks (bird boxes, flip-consistency).

The fair headline comparison is still the one in [section 1](#1-the-result-in-one-minute): both models under the same, untuned recipe (47.4 % vs 43.7 % and 45.9 %). The natural next experiment is the same regularization pass for the CNN (stronger augmentation, drop-path or stochastic depth, more weight decay), to see whether it closes the gap.

> **Note on hardware.** The two E4 runs were trained on the RTX 5090 with PyTorch 2.11, while `full` and the four one-change trials used an RTX 4090 with PyTorch 2.5.1. We do not expect an accuracy effect, but we cannot rule out small differences. Their training times are not reported because the two runs shared the GPU.

---

## 8. Limits of this study

- **One seed.** Every number is seed 42. Differences of a few points could move with other seeds. Three seeds are required by the proposal and not done yet.
- **Unequal help.** PatchVision-X uses bird boxes and flip-consistency in training; the CNN does not. The ViT has had a regularization search ([sections 6 and 7](#6-the-regularization-trials-vit-one-change-at-a-time)); the CNN has had none and uses the ViT's learning rate and weight decay without tuning.
- **Different hardware.** ViT runs (`base`, `full`, the four one-change trials): RTX 4090, PyTorch 2.5.1. CNN runs and the two E4 runs: RTX 5090, PyTorch 2.11. Accuracy is not affected by this in any way we expect, but all timing numbers are.
- **Small validation set.** 600 photos (3 per species) is a noisy yardstick for picking the best epoch and for comparing the trials.
- **Test set seen.** We have looked at test results for all runs. Decisions after this point should be made on validation only.
- **Not the proposal's plain ViT.** The proposal described a textbook ViT (6 blocks, 384 dimensions, class token). We built the stronger PatchVision-X hybrid instead; the `base` run is the nearest "plain" reference but still uses the conv tokenizer and graph attention. The deviation is documented in [`Vision_Transformer/01_strongaug_mixup_cutmix/README.md`](Vision_Transformer/01_strongaug_mixup_cutmix/README.md#differences-from-the-original-project-proposal).
- **GvT-style, not GvT.** The attention follows the paper's main equations, but the model is much larger, adds MLP blocks, and interprets two parts of the paper. Details: [`docs/GVT_COMPARISON.md`](docs/GVT_COMPARISON.md).
- *Update (rounds 02 to 04):* the CNNs and the plain ViT have now had a regularization search (round 02), so "the CNN was not tuned" no longer holds for round 02. Still open: **one seed** for every run; the CNNs and the plain ViT have **no round 03** (Mixup/CutMix with the round 02 regularizers); rounds 03 and 04 are one run each; calibration is not corrected (PatchVision-X is strongly under-confident in round 03, ECE 18.3 %). See [section 11.7](#117-limits-of-rounds-02-to-04).

---

## 9. How to reproduce

```powershell
# data: download CUB-200-2011 into ./CUB_200_2011 (not stored in Git)
# the split, normalisation and augmentation settings are already in DataPreprocessing_Results/

# plain ViT (from inside Vision_Transformer/01_strongaug_mixup_cutmix/)
python train.py base 42

# PatchVision-X (from inside ViT_PatchVisionX/01_strongaug_mixup_cutmix/)
python train.py full 42
python train.py ovf1_droppath0.3 42
python train.py ovf5_dp0.3_autoaug 42

# CNN (from inside CNN_Baseline/01_strongaug_mixup_cutmix/)
python train.py cnn_small 42
python train.py cnn_large 42

# the round commands above train, pick the best epoch on validation, then evaluate the test set once
# a finished training is reused, not repeated

# guidance study and its reference models (section 12): validation only unless --final-test is added
# (from inside ViT_PatchVisionX/05_annotation_guidance/)
python train.py g_keypoints 42
python train.py g_keypoints_p12 42
# (from inside CNN_Baseline/03_protocol_references/)
python train.py pvtv2_b0 42

# rebuild every figure and animation on this page (from the repo root)
python assets/make_assets.py
python assets/make_assets_rounds.py     # section 11: rounds 01 to 04, all models (figures 12 to 15, best_models_race.gif)
```

<details>
<summary><b>Rounds 02 to 04 (click to open)</b></summary>

```powershell
# round 02, every model: the same runs r0_reference ... r8_combined (one at a time, or run_queue.py for all;
# each line is run from the repo root)
cd Vision_Transformer/02_autoaug_nomix_regularization;   python train.py vit_base r8_combined 42
cd ViT_PatchVisionX/02_autoaug_nomix_regularization;     python train.py r8_combined 42
cd CNN_Baseline/02_autoaug_nomix_regularization;         python train.py cnn_small r8_combined 42   # and cnn_large

# round 03, PatchVision-X
cd ViT_PatchVisionX/03_autoaug_mixup_regularization;     python train.py r8_mixup_cutmix 42

# round 04, PatchVision-X: DINO step 1 then the round 03 recipe (about 6.5 h on an RTX 5090)
cd ViT_PatchVisionX/04_self_supervised_learning;         python run_round04.py
```

Each round folder has its own README with the exact commands, a live monitor and a `docs/` script that rebuilds its figures. Rounds 02 to 04 used Python 3.12 and PyTorch 2.11 (CUDA 12.8) on an RTX 5090.

</details>

Runs resume automatically from `last.pt` if interrupted. Model weights (`*.pt`) are not stored in Git. Software used: Python 3.11 and PyTorch 2.5.1 (CUDA 12.4) for the ViT runs; Python 3.12 and PyTorch 2.11 (CUDA 12.8) for the CNN runs.

### Repository map

```
patchvision-vit-cub200/
├── README.md                          <- this page
├── DataPreprocessing_Results/         shared: split files, normalisation, augmentation settings
├── patchvision_*_preprocessing.ipynb  shared: data exploration and preparation
├── Vision_Transformer/                the plain Vision Transformer: shared code (patchvision/) and one folder per round, each with its own README
├── ViT_PatchVisionX/                  PatchVision-X: one folder per round, each with its own README
│   ├── 01_strongaug_mixup_cutmix/     round 01: full, four one-change trials, E4
│   ├── 02_autoaug_nomix_regularization/  round 02: r0 to r8
│   ├── 03_autoaug_mixup_regularization/  round 03: r8 + Mixup/CutMix (best, 54.82 %)
│   ├── 04_self_supervised_learning/   round 04: DINO pretraining + round 03 recipe
│   ├── 05_annotation_guidance/        round 05: boxes vs part keypoints, 12 x 12 patches (validation only)
│   └── README.md                      PatchVision-X rounds compared (01 vs 02 vs 03, + 04)
├── Vision_Transformer/                (also) 01_strongaug_mixup_cutmix/ and 02_autoaug_nomix_regularization/ for the plain ViT
├── CNN_Baseline/                      everything about the CNN baselines: one folder per round, each with its own README
│                                      (01_strongaug_mixup_cutmix/, 02_autoaug_nomix_regularization/, model summaries,
│                                      03_protocol_references/: CNNs, PVTv2-B0 and a textbook ViT for round 05)
├── docs/                              experiment protocol, literature notes, comparison with the GvT paper
├── Inference_Optimization/            speed study of the trained models (step 1 done), section 10
└── assets/                            figures, animations and tables for this page, plus make_assets.py and make_assets_rounds.py
```

---

## 10. Inference optimization: making PatchVision-X fast

**The new question.** PatchVision-X is the most accurate model in this study, but is it practical? A model that
wins on accuracy and loses badly on speed is hard to deploy. This part of the project measures how fast every
model really runs, finds out *why* PatchVision-X is slow, and then removes that cost step by step without losing
accuracy. Everything lives in [`Inference_Optimization/`](Inference_Optimization).


```mermaid
flowchart LR
    A["Step 1<br/>baseline<br/>9.70 ms"] --> B["Step 2<br/>compile, graphs,<br/>half precision"]
    B --> C["Step 3<br/>ONNX /<br/>TensorRT"]
    C --> D["Step 4<br/>INT8"]
    D --> E["Step 5<br/>token merging,<br/>distillation"]
    E --> F["Step 6<br/>Triton kernel"]
    F --> G["Step 7<br/>serving"]
    style A fill:#d5e8d4,stroke:#2ca02c
    style B fill:#eeeeee,stroke:#999999,stroke-dasharray: 5 5
    style C fill:#eeeeee,stroke:#999999,stroke-dasharray: 5 5
    style D fill:#eeeeee,stroke:#999999,stroke-dasharray: 5 5
    style E fill:#eeeeee,stroke:#999999,stroke-dasharray: 5 5
    style F fill:#eeeeee,stroke:#999999,stroke-dasharray: 5 5
    style G fill:#eeeeee,stroke:#999999,stroke-dasharray: 5 5
```

### 10.1 Step 1: the baseline

The timing numbers in [section 4.4](#44-cost) came from two different GPUs and two PyTorch versions, so they
could not be compared. So here we again **re-measured** everything on **one machine, with one method**.

| Setting | Value |
|---|---|
| GPU | NVIDIA RTX 5090 (32 GB), driver 610.60, Windows 11 |
| Software | Python 3.12.10, PyTorch 2.11.0 (CUDA 12.8, cuDNN 9.19), PyTorch defaults (TF32 for convolutions only, no cuDNN autotune) |
| Models | the trained `best_model.pt` (EMA weights) of all 10 runs; speed for the 4 distinct architectures |
| What is timed | the model's forward pass on a photo already on the GPU (`torch.inference_mode`), plain PyTorch, FP32 |
| How | 50 warm-up calls, then 3 rounds × 100 calls timed with CUDA events; median and p95 reported. Batch-1 latency repeated 5 times, interleaved across models |
| Batch sizes | 1, 8, 32, 64, 128, 256 |

> The `ovf1` to `ovf6` runs are the `full` architecture trained with different regularization (drop-path,
> dropout, weight decay, augmentation), none of which is active at inference. They all have the same speed,
> so "PatchVision-X" below means that architecture, with the E4 winner (`ovf5`, 53.0 %) as its weights.
>
> *Update:* the later PatchVision-X rounds (02, 03, 04) also use this exact architecture; only training changed. So the speed numbers here hold for the round 03 model (54.82 %) too.

#### First, a sanity check: the models load correctly

Before timing anything, all 10 checkpoints were run on the 5,794 test photos again. Every one reproduces its
recorded accuracy to within **0.16 points (9 photos)**. The tiny differences come from the order of
floating-point rounding, not from a loading problem. From here on, the **FP32 predictions are the reference**
that every optimized version must match.

![Accuracy reproduction check](Inference_Optimization/docs/figures/s1_04_accuracy_check.png)

#### How fast is each model?

![Step 1 speed overview](Inference_Optimization/docs/figures/s1_01_speed_overview.png)

| Model | Params | GFLOPs / photo | **Latency, batch 1** | p95, batch 1 | Photos / s, batch 256 | Test top-1 |
|---|---|---|---|---|---|---|
| ViT base | 4.31 M | 1.55 | 9.01 ms | 9.91 ms | 5,044 | 39.68 % |
| **PatchVision-X** | 4.27 M | 1.55 | **9.70 ms** | 10.47 ms | 4,536 | **52.99 %** (`ovf5`) |
| CNN small | 4.22 M | 1.40 | 1.48 ms | 1.79 ms | 16,217 | 43.77 % |
| CNN large | 11.28 M | 3.63 | 1.34 ms | 1.61 ms | 10,730 | 45.88 % |

*Batch-1 latency: median of 5 repeats (spread under ±1 %). Top-1 re-measured in FP32.*

**PatchVision-X is 6.5× slower than the same-size CNN for one photo, and 3.6× slower at large batches**,
even though it needs about the same arithmetic (1.55 vs 1.40 GFLOPs). Below, the same numbers as a race:

<p align="center">
  <img src="Inference_Optimization/docs/animations/s1_one_second_race.gif" width="720" alt="One-second race: how many photos each model classifies at batch 1">
</p>

#### What happens as the batch grows

![Batch-size sweep](Inference_Optimization/docs/figures/s1_02_batch_sweep.png)

The left chart gives away the problem. For the two ViTs, classifying **1 photo takes 10.0 ms and 32 photos take
10.7 ms**: 32 times the work costs almost nothing extra. Only from batch 64 does the time grow with the work.
A GPU that is really computing does not behave like that; one that is **waiting** does.

#### Why: the ViTs are launch-bound, not compute-bound

A GPU runs a model as a long list of small programs (*kernels*), each started by the CPU. If the kernels are
tiny, the GPU finishes each one before the CPU has launched the next, and sits idle in between. The profiler
shows exactly this:

![Where the time goes](Inference_Optimization/docs/figures/s1_03_where_time_goes.png)

| Model (batch 1) | Kernels per forward pass | GPU actually computing | Total latency | GPU busy |
|---|---|---|---|---|
| ViT base | 620 | 1.32 ms | 9.01 ms | 15 % |
| **PatchVision-X** | **668** | **1.40 ms** | **9.70 ms** | **14 %** |
| CNN small | 135 | 0.49 ms | 1.48 ms | 33 % |
| CNN large | 123 | 0.54 ms | 1.34 ms | 41 % |

At batch 1, **PatchVision-X does only 1.4 ms of real GPU work; the other ~8 ms is the GPU waiting** for the CPU
to launch its 668 small kernels (about 5× as many as a CNN). The graph attention is written as many small
tensor operations (graph masks, normalizations, einsums, the sparse gate, head mixing), and each is its own
kernel. At batch 64 the kernels get big enough to keep the GPU busy (84 %), which is why the gap to the CNN
shrinks with larger batches.

Here is the real GPU timeline of one photo, from the CUDA device trace:

<p align="center">
  <img src="Inference_Optimization/docs/animations/s1_gpu_timeline.gif" width="860" alt="Real GPU kernel timeline of one forward pass, PatchVision-X vs CNN small">
</p>

*Each tick is one kernel. The profiler itself slows the CPU side down (14.8 ms here vs 9.7 ms without it), but
the GPU work is the same: 1.39 ms in 660 kernels for PatchVision-X, 0.46 ms in 117 kernels for CNN small.*

#### The starting point

![Accuracy vs latency](Inference_Optimization/docs/figures/s1_05_accuracy_vs_latency.png)

PatchVision-X sits far right: most accurate, but slowest. The rest of the project tries to move it left into the
CNN speed zone while keeping its accuracy.

#### What Step 1 tells us

1. **The like-for-like gap is 6.5× at batch 1 and 3.6× at batch 256**, on the same GPU. The older numbers (15 ms vs
   1.6 ms, about 10×) exaggerated it because they came from different machines.
2. **It is not the arithmetic.** PatchVision-X and CNN small need nearly the same compute (1.55 vs 1.40 GFLOPs),
   and the GPU is busy only 14 % of the time.
3. **It is kernel-launch overhead**: 668 small kernels per photo. This is the most fixable kind of slowness.
   Fusing kernels (`torch.compile`) and replaying the whole forward pass as one unit (CUDA graphs) attack exactly
   this, so Step 2 should give the biggest jump.
4. The training-only outputs (attention maps for the box loss, gate statistics) are still computed at inference
   in the baseline. Removing them is free speed.

> **Limits of Step 1.** One GPU (RTX 5090) on Windows. The Windows display driver mode (WDDM) is known to add
> kernel-launch overhead, so launch-bound models may run faster on Linux; not tested here. The timings are model
> only: JPEG decoding and resizing are excluded (the same for every model). The lab PC is shared; GPU
> utilization was logged before every measurement, and the batch-1 repeats agree within ±1 %.

<details>
<summary><b>Full Step 1 numbers, every batch size (click to open)</b></summary>

| Model | Batch | Latency median (ms) | p95 (ms) | Photos / s | Peak GPU memory (MB) |
|---|---|---|---|---|---|
| ViT base | 1 | 9.29 | 10.64 | 108 | 35 |
| ViT base | 8 | 9.86 | 11.18 | 812 | 104 |
| ViT base | 32 | 10.04 | 10.79 | 3,187 | 335 |
| ViT base | 64 | 14.74 | 15.12 | 4,343 | 619 |
| ViT base | 128 | 27.02 | 27.51 | 4,738 | 1,083 |
| ViT base | 256 | 50.75 | 51.25 | 5,044 | 2,127 |
| PatchVision-X | 1 | 9.98 | 10.90 | 100 | 37 |
| PatchVision-X | 8 | 10.35 | 11.24 | 773 | 112 |
| PatchVision-X | 32 | 10.70 | 11.73 | 2,990 | 370 |
| PatchVision-X | 64 | 15.69 | 16.09 | 4,080 | 687 |
| PatchVision-X | 128 | 29.32 | 29.74 | 4,366 | 1,222 |
| PatchVision-X | 256 | 56.44 | 57.08 | 4,536 | 2,401 |
| CNN small | 1 | 1.52 | 1.89 | 659 | 41 |
| CNN small | 8 | 1.31 | 1.44 | 6,123 | 60 |
| CNN small | 32 | 2.08 | 2.16 | 15,365 | 163 |
| CNN small | 64 | 3.88 | 4.20 | 16,506 | 302 |
| CNN small | 128 | 6.96 | 7.29 | 18,397 | 577 |
| CNN small | 256 | 15.79 | 16.43 | 16,217 | 1,128 |
| CNN large | 1 | 1.33 | 1.85 | 751 | 69 |
| CNN large | 8 | 1.40 | 1.67 | 5,729 | 110 |
| CNN large | 32 | 2.99 | 3.39 | 10,710 | 285 |
| CNN large | 64 | 5.32 | 5.72 | 12,033 | 481 |
| CNN large | 128 | 11.04 | 11.61 | 11,598 | 910 |
| CNN large | 256 | 23.86 | 24.31 | 10,730 | 1,767 |

This sweep is a single run per row; the batch-1 numbers in the main table are the median of 5 repeats, which is
why they differ slightly (e.g. 9.98 vs 9.70 ms). Raw data:
[`speed.csv`](Inference_Optimization/results/step1_baseline/speed.csv),
[`repeatability_bs1.csv`](Inference_Optimization/results/step1_baseline/repeatability_bs1.csv),
[`profile.csv`](Inference_Optimization/results/step1_baseline/profile.csv),
[`accuracy.csv`](Inference_Optimization/results/step1_baseline/accuracy.csv),
[`env.json`](Inference_Optimization/results/step1_baseline/env.json).

</details>

<details>
<summary><b>Reproduce Step 1 (click to open)</b></summary>

```powershell
# one-time: environment (PyTorch 2.11 + CUDA 12.8, plus the export / optimization tools used in later steps)
python -m venv pv-venv
pv-venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pv-venv\Scripts\python -m pip install -r Inference_Optimization/requirements.txt

# needs CUB_200_2011/ in the repo root and the best_model.pt files in each results/<run>/seed42/ folder
pv-venv\Scripts\python Inference_Optimization/step1_baseline.py           # accuracy check, speed sweep, profiler
pv-venv\Scripts\python Inference_Optimization/step1_repeatability.py      # 5x repeated batch-1 latency
pv-venv\Scripts\python Inference_Optimization/step1_timeline.py           # GPU kernel timeline of one photo
pv-venv\Scripts\python Inference_Optimization/make_figures.py             # every figure and GIF above
```

</details>

---

## 11. Rounds 02 to 04: tuning every model, then pushing PatchVision-X

Sections 1 to 9 compare the models under **one shared, untuned recipe** (round 01), plus a tuning pass for PatchVision-X only (E4). That left two open questions: *what happens when every model gets its own tuning?* and *how far can PatchVision-X go?* Three more rounds answered them. Every run: seed 42, the same split, the same 5,794 test photos, chosen epoch decided on **validation only**, no outside photos or pretrained weights.

![Every round, every model](assets/figures/12_rounds_journey.png)

### 11.1 The short answer

| Model | Params | Round 01 | Round 02 (tuned) | Round 03 | Round 04 | **Best** |
|---|---|---|---|---|---|---|
| **PatchVision-X** | 4.27 M | 47.39 % (E4 53.00 %) | 50.05 % | **54.82 %** | 45.84 % | **54.82 % (round 03)** |
| CNN large | 11.28 M | 45.86 % | **51.52 %** | – | – | 51.52 % (round 02) |
| CNN small | 4.22 M | 43.65 % | **47.65 %** | – | – | 47.65 % (round 02) |
| Plain ViT | 4.31 M | 39.52 % | **42.03 %** | – | – | 42.03 % (round 02) |

Test top-1, seed 42. Full table with top-5, F1, gap, ECE and epochs: [`assets/tables/rounds_final_runs.md`](assets/tables/rounds_final_runs.md).

1. **PatchVision-X round 03 is the most accurate model in the project: 54.82 %.** It is +3.31 points over CNN large (p < 0.0001), +7.18 over CNN small and +12.79 over the plain ViT, with the smallest memorizing gap of any run (45.3 points).
2. **Tuning helped every model in round 02:** plain ViT +2.50, CNN small +4.02, CNN large +5.68, PatchVision-X +2.69 over their round 01 runs (all p < 0.0001).
3. **With every model tuned and no Mixup/CutMix (round 02), CNN large was the best** (51.52 % vs 50.05 % for PatchVision-X, p = 0.02).
4. **Mixup/CutMix is the most important ingredient for PatchVision-X:** adding it back to round 02's recipe gave +4.75 points (round 03).
5. **Self-supervised pretraining (DINO) on CUB alone did not work:** it collapsed and cost PatchVision-X 8.98 points (round 04).

![The best runs so far](assets/figures/14_best_runs.png)

<p align="center">
  <img src="assets/animations/best_models_race.gif" width="760" alt="Race: validation accuracy of the best run of each model over 300 epochs">
</p>

*The race: validation accuracy of each model's best run over 300 epochs.*

### 11.2 Round 02: every model gets its own tuning

**The recipe changed for everyone** (compared with round 01):

| Setting | Round 01 | **Round 02** |
|---|---|---|
| Augmentation | `strong` (all operations stacked) | **`auto`**: random crop + flip + one TrivialAugment operation + random erasing |
| Mixup / CutMix | on | **off** |
| Stopping | early stopping on validation (patience 60) | **all 300 epochs** |
| EMA weights | on (off for the plain ViT `base`) | **on for every model** |
| PatchVision-X extras (box loss, flip-consistency, box crop) | on | on (still PatchVision-X only) |

**Then the same nine runs for every model:** r0 = the new reference; r1 to r7 = **one change at a time** (drop-path 0.2 / 0.4 / 0.5, label smoothing 0.2, weight decay 0.1 / 0.2, SAM); r8 = the changes that beat r0 on validation, combined.

![Round 02, all models](assets/figures/13_round02_all_models.png)

<details>
<summary><b>Every round 02 run, test top-1 (click to open)</b></summary>

| Run | The one change | Plain ViT | CNN small | PatchVision-X | CNN large |
|---|---|---|---|---|---|
| r0 | reference | 36.24 % | 43.75 % | 44.11 % | 46.03 % |
| r1 | drop-path 0.2 | 37.33 % | 43.82 % | 45.72 % | 46.62 % |
| r2 | drop-path 0.4 | 39.30 % | 42.30 % | 46.48 % | 44.62 % |
| r3 | drop-path 0.5 | 38.97 % | 40.16 % | 47.46 % | 43.55 % |
| r4 | label smoothing 0.2 | 36.24 % | 45.32 % | 46.25 % | 47.89 % |
| r5 | weight decay 0.1 | 35.61 % | 45.03 % | 44.63 % | 47.89 % |
| r6 | weight decay 0.2 | 36.90 % | 47.43 % | 44.91 % | 50.28 % |
| r7 | SAM | 34.28 % | 43.11 % | 44.75 % | 46.82 % |
| **r8** | **winners combined** | **42.03 %** | **47.65 %** | **50.05 %** | **51.52 %** |

The winners were picked on **validation**, not on these test numbers. Each model's r8:

| Model | r8 = |
|---|---|
| Plain ViT | drop-path 0.4 + label smoothing 0.2 + weight decay 0.2 |
| PatchVision-X | drop-path 0.4 + label smoothing 0.2 + weight decay 0.2 (SAM left out) |
| CNN small | drop-path 0.2 + label smoothing 0.2 + weight decay 0.2 (SAM left out) |
| CNN large | drop-path 0.2 + label smoothing 0.2 + weight decay 0.2 + SAM |

</details>

**Round 02 final runs, paired on the same test photos:**

| Comparison | Difference, test top-1 | Only the first right | Only the second right | p |
|---|---|---|---|---|
| CNN large vs PatchVision-X | **+1.43** | 656 | 573 | 0.02 |
| PatchVision-X vs CNN small | +2.43 | 735 | 594 | 0.0001 |
| PatchVision-X vs plain ViT | +8.04 | 749 | 283 | < 0.0001 |
| CNN large vs CNN small | +3.87 | 558 | 334 | < 0.0001 |
| CNN small vs plain ViT | +5.61 | 847 | 522 | < 0.0001 |

* **The combination (r8) has the highest test top-1 of the nine runs for every model** (on validation, CNN large's r8 ties its best single change, r6 weight decay 0.2, at 50.50 %).
* **The plain ViT is still last** (42.03 %), 5.6 points behind the same-size CNN: without PatchVision-X's additions a transformer loses on this little data.
* **Removing Mixup/CutMix hurt PatchVision-X** (its r0 was 3.3 points below round 01 `full`), but **not the CNNs**.
* Calibration got worse for the CNNs' r8 runs (ECE 14 to 16 %), mainly from label smoothing 0.2.

Details: [plain ViT round 02](Vision_Transformer/02_autoaug_nomix_regularization/README.md), [PatchVision-X round 02](ViT_PatchVisionX/02_autoaug_nomix_regularization/README.md), [CNN round 02](CNN_Baseline/02_autoaug_nomix_regularization/README.md), and the round 01 vs 02 comparisons in [`Vision_Transformer/README.md`](Vision_Transformer/README.md), [`ViT_PatchVisionX/README.md`](ViT_PatchVisionX/README.md) and [`CNN_Baseline/README.md`](CNN_Baseline/README.md).

### 11.3 Round 03: PatchVision-X with Mixup/CutMix back on

Rounds 01 and 02 pointed two ways: Mixup/CutMix was worth about 3 points (round 01), and the round 02 regularizers were worth about 6 points without it. **Round 03 = PatchVision-X round 02 r8 with Mixup/CutMix switched back on.** One run, nothing else changed.

| | Round 01 `full` | Round 01 E4 | Round 02 r8 | **Round 03** |
|---|---|---|---|---|
| Mixup/CutMix | on | on | off | **on** |
| Drop-path / label smoothing / weight decay | 0.1 / 0.1 / 0.05 | 0.3 / 0.1 / 0.05 | 0.4 / 0.2 / 0.2 | **0.4 / 0.2 / 0.2** |
| **Test top-1** | 47.39 % | 53.00 % | 50.05 % | **54.82 %** |
| Test top-5 | 73.59 % | 78.10 % | 74.46 % | **79.24 %** |
| Memorizing gap | 49.8 | 46.8 | 48.8 | **45.3** |
| Attention inside the bird box | 0.66 | 0.66 | 0.68 | **0.72** |
| Calibration error (ECE) | **5.95 %** | 10.45 % | 8.35 % | 18.33 % |

* **Best PatchVision-X and best model so far**: +1.81 over E4 (427 vs 322 photos, p = 0.0001), +4.75 over round 02 r8 (606 vs 331), +7.44 over round 01 `full`.
* **It was still improving at epoch 300** (best epoch 295). 147 minutes on the RTX 5090.
* **It memorizes the slowest** (99 % on training photos only at epoch 245) and **looks at the bird the most**.
* **Its confidence is the least honest:** it is 36.5 % sure on average while right 54.8 % of the time (under-confident). Temperature scaling would fix this; not applied.

![PatchVision-X round 03](ViT_PatchVisionX/03_autoaug_mixup_regularization/docs/figures/pvx3_01_overview.png)

Details: [round 03 README](ViT_PatchVisionX/03_autoaug_mixup_regularization/README.md) and the simple-words comparison of rounds 01 to 03 in [`ViT_PatchVisionX/README.md`](ViT_PatchVisionX/README.md).

### 11.4 Round 04: self-supervised pretraining (DINO)

**The question:** does it help to let PatchVision-X first study the training photos **without labels**, and only then train it on the species?

* **Step 1, DINO (no labels):** each of the 5,394 training photos is cut into 6 random views (2 large, 4 small). A *student* network must give the same answer for every view as a *teacher* network (a slow average of the student). 300 epochs, 4 hours. No labels, no boxes, no validation or test photos.
* **Step 2:** round 03's recipe **exactly**, but starting from the step-1 weights instead of random numbers. 300 epochs, 2.5 hours.

| | Round 03 (random start) | Round 04 (DINO start) |
|---|---|---|
| **Test top-1** | **54.82 %** | 45.84 % |
| Test top-5 | **79.24 %** | 72.42 % |
| Memorizing gap | **45.3** | 45.5 |
| Attention inside the bird box | 0.72 | **0.76** |
| Training time | **2 h 27 min** | 6 h 27 min |

* **It made PatchVision-X 8.98 points worse** (254 vs 773 photos, p < 0.0001). 174 of 200 species got worse.
* **Step 1 collapsed within 20 steps:** the teacher's answer became almost flat (entropy 8.0 of a maximum 8.32) and stayed that way. A kNN check of the features (do photos of the same species get similar features?) stayed at 1 to 2.5 % for all 300 epochs, the same as random weights (1.5 %). The features ended up in about 5 of 256 directions (round 03: 166).
* **A bad start was worse than a random start:** step 2 learned more slowly from epoch 12 on and never caught up.
* **Likely causes (not tested one by one):** far too few photos for DINO (5,394 instead of the usual 1.28 million), a small batch (64 instead of 1,024), small views enlarged to 224 × 224 that often show only background, and settings copied from the paper without tuning.

![DINO step 1](ViT_PatchVisionX/04_self_supervised_learning/docs/figures/pvx4_03_dino_pretraining.png)

Details: [round 04 README](ViT_PatchVisionX/04_self_supervised_learning/README.md).

### 11.5 What this means for ViT vs CNN

| Setting | Winner | By how much |
|---|---|---|
| Round 01: same untuned recipe | **PatchVision-X** | +1.55 over CNN large (p = 0.012), +3.76 over CNN small |
| Round 02: every model tuned, no Mixup/CutMix | **CNN large** | +1.43 over PatchVision-X (p = 0.02); PatchVision-X still +2.43 over the same-size CNN small |
| Best of each model so far | **PatchVision-X (round 03)** | +3.31 over CNN large (p < 0.0001), +7.18 over CNN small |

* **At the same size, PatchVision-X beats the CNN in every round** (round 01: +3.76, round 02: +2.43, best runs: +7.18).
* **Against the 2.6× bigger CNN large, the answer depends on the recipe:** PatchVision-X wins with Mixup/CutMix, CNN large wins without it.
* **Not yet like for like:** the CNNs and the plain ViT have not been trained with round 03's recipe (round 02 regularizers + Mixup/CutMix). In round 02, removing Mixup/CutMix did not hurt the CNNs, so it is not clear they would gain as much. This is the next comparison to run.
* **A plain ViT is not enough:** it is last in every round. PatchVision-X's additions (locality block, multi-scale graph attention, training-time extras) are what make the transformer competitive.

### 11.6 Every run in one picture

![All runs: accuracy vs memorizing](assets/figures/15_all_runs_accuracy_vs_memorizing.png)

All 48 finished runs. The best runs move up and to the left (more accurate, less memorizing), but **no run gets below a 45-point memorizing gap**: every model still learns its training photos almost by heart. With about 27 photos per species this remains the central open problem.

### 11.7 Limits of rounds 02 to 04

- **One seed (42) for every run.** Seeds 43 and 44 (required by the proposal) are not run. The smallest differences (CNN large vs PatchVision-X in round 02, +1.43; round 03 vs E4, +1.81) are the ones most in need of more seeds.
- **Round 03 and round 04 are PatchVision-X only.** The other three models have no round 03 or 04.
- **One run per round 03 / round 04 setting.** The three regularizers were changed together; DINO was tried with one setting only.
- **PatchVision-X still gets extra training signals** (bird boxes, flip-consistency) that the CNNs do not.
- **Calibration not corrected** in any round (temperature scaling not applied).
- **Small validation set** (600 photos, 3 per species): one photo is 0.17 points.
- **Test set seen** for every run; all choices were made on validation only.

### 11.8 Where to read more

| Folder | README |
|---|---|
| Plain ViT, rounds 01 and 02 | [`Vision_Transformer/README.md`](Vision_Transformer/README.md) |
| PatchVision-X, rounds 01 to 04 compared | [`ViT_PatchVisionX/README.md`](ViT_PatchVisionX/README.md) |
| PatchVision-X round 01 / 02 / 03 / 04 | [01](ViT_PatchVisionX/01_strongaug_mixup_cutmix/README.md) · [02](ViT_PatchVisionX/02_autoaug_nomix_regularization/README.md) · [03](ViT_PatchVisionX/03_autoaug_mixup_regularization/README.md) · [04](ViT_PatchVisionX/04_self_supervised_learning/README.md) |
| CNN small and CNN large, rounds 01 and 02 | [`CNN_Baseline/README.md`](CNN_Baseline/README.md), [model summaries](CNN_Baseline/CNN_small_model_summary.md) |
| Inference speed | [`Inference_Optimization/README.md`](Inference_Optimization/README.md) |

Figures for this section: `python assets/make_assets_rounds.py` (writes `assets/figures/12_* … 15_*`, `assets/animations/best_models_race.gif`, `assets/tables/rounds_final_runs.md` and `assets/tables/facts_rounds.txt`).

## 12. Round 05: which training-only annotations help?

Rounds 01 to 04 changed the training recipe. Round 05 keeps one recipe (round 01's E4) and changes the annotations PatchVision-X may use **during training only**: nothing, bird boxes, part keypoints, or both. It also tests 12 x 12 patches.

> **Validation results, not test results.** Round 05 follows [`docs/PROTOCOL.md`](docs/PROTOCOL.md): the best epoch is chosen on the 600 validation photos and the test set is not read until the final settings are frozen. These numbers cannot be compared directly with the test numbers in sections 1 to 11.

| Run | Annotations used in training | Patches | Seeds | Validation top-1 (score) |
|---|---|---|---|---|
| `g_none` | none | 16 x 16 | 2 | 52.86 |
| `g_box` | bird boxes | 16 x 16 | 2 | 54.17 |
| `g_keypoints` | part keypoints | 16 x 16 | 2 | 56.12 |
| `g_both` | boxes and keypoints | 16 x 16 | 1 | 58.63 |
| `g_box_p12` | bird boxes | 12 x 12 | 1 | 59.37 |
| **`g_keypoints_p12`** | part keypoints | 12 x 12 | 1 | **63.12** |

The score is the best 10-epoch rolling mean of validation top-1, averaged over the seeds run. For scale, round 03's best validation top-1 is 54.00 % and round 01 E4's is 53.33 %, on the same 600 photos.

- **Part keypoints help more than bird boxes** (+1.96 points, same direction in both seeds), and the two together help more than either alone (one seed).
- **Finer patches are the largest gain** (+5.9 to +7.1 points on one seed), at about 2.2 times the training time.
- **Self-supervised pretraining hurt here too** (41.97 against 53.47). Round 04 found the same with DINO, so two different methods agree.
- **Reference models** under the same rules: CNN small 45.05, CNN large 45.85, PVTv2-B0 40.18, textbook ViT 14.73.

**Limits:** round 05 has no test results, at most two seeds per run, and does not use round 03's stronger regularizers. See [section 13](#13-final-summary).

Details: [`ViT_PatchVisionX/05_annotation_guidance`](ViT_PatchVisionX/05_annotation_guidance/README.md) and [`CNN_Baseline/03_protocol_references`](CNN_Baseline/03_protocol_references/README.md). The background reading is in [`docs/LITERATURE_NOTES.md`](docs/LITERATURE_NOTES.md) and [`docs/GVT_COMPARISON.md`](docs/GVT_COMPARISON.md).

---

## 13. Final summary

The project ends here, with the runs above. This section says what they show together and what they do not.

### Every final run on one scale

Rounds 01 to 04 report test accuracy. Round 05 reports validation accuracy only. The one measure every run has is its best validation top-1 on the same 600 photos:

![Every final run on one scale](assets/figures/16_all_final_runs_validation.png)

| Run | Best validation top-1 | Test top-1 | Seeds |
|---|---|---|---|
| Plain ViT, tuned (round 02) | 43.00 % | 42.03 % | 1 |
| CNN small, tuned (round 02) | 48.67 % | 47.65 % | 1 |
| CNN large, tuned (round 02) | 50.50 % | 51.52 % | 1 |
| PatchVision-X, first recipe (round 01) | 48.50 % | 47.39 % | 1 |
| PatchVision-X, E4 recipe (round 01) | 53.33 % | 53.00 % | 1 |
| PatchVision-X, best recipe (round 03) | 54.00 % | **54.82 %** | 1 |
| PatchVision-X after DINO pretraining (round 04) | 47.83 % | 45.84 % | 1 |
| PVTv2-B0, untuned (CNN round 03) | 40.33 % | not evaluated | 1 |
| PatchVision-X, no annotations (round 05) | 53.08 % | not evaluated | 2 |
| PatchVision-X, bird boxes (round 05) | 54.42 % | not evaluated | 2 |
| PatchVision-X, part keypoints (round 05) | 56.33 % | not evaluated | 2 |
| PatchVision-X, boxes and keypoints (round 05) | 58.83 % | not evaluated | 1 |
| PatchVision-X, boxes, 12 x 12 patches (round 05) | 59.67 % | not evaluated | 1 |
| PatchVision-X, keypoints, 12 x 12 patches (round 05) | **63.33 %** | not evaluated | 1 |

For the runs in this table that have both, validation and test accuracy are within 2 points of each other, so validation is a reasonable guide. It is still only 3 photos per species, and each value has a standard error of about 2 points.

### What the project shows

1. **A small Vision Transformer can beat a CNN from scratch on 27 photos per species, with the right recipe.** PatchVision-X (4.27 M parameters) reaches 54.82 % test top-1, against 47.65 % for the CNN of the same size and 51.52 % for a CNN 2.6 times larger.
2. **The recipe matters as much as the model.** The same PatchVision-X goes from 47.39 % to 54.82 % with better regularization and augmentation. Without Mixup/CutMix it falls behind the large CNN.
3. **Training-only annotations add to that.** On validation, part keypoints add about 3 points over no annotations and about 2 over bird boxes, in both seeds. Boxes and keypoints together add about 6 on one seed. Nothing extra is needed at test time.
4. **Finer patches are the largest single gain found**: about 6 to 7 validation points on one seed, at 2.2 times the training time.
5. **Self-supervised pretraining on 5,394 photos hurt**, with two different methods, by 9 test points and by about 11 validation points.
6. **Memorizing is not solved.** Every model is about 99 % right on its training photos. The best run still has a gap of 37 points.

### Limits

- **Round 05 was not evaluated on the test set.** Its protocol holds the test set back until the final configurations are frozen with three seeds each, and the project ended before that. Its results are validation results, and none is a claim under the protocol's rule.
- **Seeds.** Rounds 01 to 04 use one seed. Round 05 uses two seeds for its three main runs and one for the rest.
- **Rounds 02 to 04 looked at test results for every run**, including the tuning runs, although each choice was made on validation.
- **The two lines of work do not share a recipe.** Round 05 is built on round 01's E4 recipe and round 03 improved on it, so the two gains have not been combined.
- **The CNN comparison is not complete.** The CNNs did not get round 03's recipe, and the guided CNN was not run.
- Earlier limits still hold: [section 8](#8-limits-of-this-study) and [section 11.7](#117-limits-of-rounds-02-to-04).

### What a follow-up would run

The experiments are already defined and tested, and one command runs them in order of importance on a GPU: [`ViT_PatchVisionX/05_annotation_guidance/run_queue.py`](ViT_PatchVisionX/05_annotation_guidance/run_queue.py). The first two stages (about 23 GPU hours) add the third seed and combine round 03's recipe with keypoints. After that, [`tools/final_report.py`](ViT_PatchVisionX/05_annotation_guidance/tools/final_report.py) produces the test comparison with its statistics.

Rebuild the figure and table in this section with `python assets/make_assets_final.py`.

---

## References

1. Dosovitskiy et al. *An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.
2. Touvron et al. *Training Data-Efficient Image Transformers & Distillation through Attention* (DeiT). ICML 2021.
3. Wah et al. *The Caltech-UCSD Birds-200-2011 Dataset.* Caltech, 2011.
4. *Graph-based vision transformer with sparsity for training on small datasets from scratch.* Scientific Reports 15 (2025).
5. *MSCViT: A Small-size ViT architecture with Multi-Scale Self-Attention Mechanism for Tiny Datasets.* arXiv:2501.06040 (2025).
6. Zhang et al. *mixup: Beyond Empirical Risk Minimization.* ICLR 2018.
7. Yun et al. *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features.* ICCV 2019.
8. Müller, Hutter. *TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation.* ICCV 2021.
9. Huang et al. *Deep Networks with Stochastic Depth.* ECCV 2016.
10. Foret et al. *Sharpness-Aware Minimization for Efficiently Improving Generalization* (SAM). ICLR 2021.
11. Caron et al. *Emerging Properties in Self-Supervised Vision Transformers* (DINO). ICCV 2021.
12. Guo et al. *On Calibration of Modern Neural Networks.* ICML 2017.
