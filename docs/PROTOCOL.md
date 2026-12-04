# PatchVision experiment protocol

**Status: approved November 6, 2026.** Any change from here on goes in the deviation log with its date and reason.

**Closed December 3, 2026, before the final evaluation.** The runs made under this protocol are validation results only. See the last entry of the deviation log.

## 1. Question

How much do training-only annotations (boxes and part keypoints) help a small Vision Transformer trained from scratch on CUB-200-2011, and how much of its lead over a matched CNN comes from guidance and not from architecture?

## 2. Fixed setup

| Item | Rule |
|---|---|
| Data | Official CUB split, using the existing 5,394 train, 600 validation and 5,794 test files |
| Input | 224 x 224, with the existing normalization and augmentation tiers |
| Pretrained weights | None from other datasets; one test uses self-supervised pretraining on the training images only (section 4) |
| Hardware and software | RTX 5090, Python 3.12, PyTorch 2.11.0, torchvision 0.26.0, one recorded Docker image |
| Schedule | 300 epochs, early stopping off, for every model |
| Best epoch | Highest validation top-1; the earliest epoch wins a tie |
| Seeds | 42, 43 and 44 |
| Traceability | Every run records its config, environment and git commit |
| Results folder | Protocol runs go in `ViT_PatchVisionX/05_annotation_guidance/results/` and `CNN_Baseline/03_protocol_references/results/`, apart from the other rounds (named `results_protocol/` until December 3, 2026) |

The same seed does not give an exact repeat. Two runs of `ovf5_dp0.3_autoaug` with seed 42 gave 53.00% and 53.87% test top-1.

## 3. Metrics

**Primary:** test top-1 accuracy, as mean and standard deviation over the three seeds.

**Secondary:** top-5, macro-F1, ECE, train-validation gap, parameters, GFLOPs, training time, and latency on one GPU.

**Look-alike metrics**, fixed from species names before seeing any new results. A group is all species whose name ends in the same word, such as Gull or Warbler, with at least 2 species. This gives 37 groups, 167 species and 4,833 test images.
- **Within-group accuracy:** top-1 on those test images.
- **Within-group confusion:** the share of those images predicted as a different species in the same group.

**Confused-pair metric:** before any part-guided run, take the most confused species pairs from the box-only ViT's validation predictions, using all three seeds, and freeze that list. The metric is the share of those species' test images predicted as their partner species. The exact list size is fixed when the list is frozen and recorded in the deviation log.

**Localization, for guided ViT models:** attention inside the bird box, and attention near part locations if parts are used.

## 4. How decisions are made during development

Development uses validation data only, with the default `train.py` command.

- **Score:** the best 10-epoch rolling mean of validation top-1, averaged over the seeds used.
- **A change is adopted** only if it raises the score by at least 1.0 point. One repeat run moved this score by about 0.4 points, and the validation set has only 600 images.
- **If it falls short,** the lower validation loss decides, and if that is also close, the simpler model wins.
- **Single-seed runs** can only screen ideas. A change entering the final comparison needs three seeds.

| Work | Seeds |
|---|---|
| Pilots, tuning, depth and patch size | 1 |
| Ablations | 3 |
| Final comparison, keypoint budget and data-size sweep | 3 |

**Part-guidance pilot:** before the full study, run one seed of keypoints vs. box. If validation shows no movement in accuracy, within-group confusion or part localization, part guidance stops being the main claim, and the guidance comparison with the CNN becomes the main contribution. Either way, the outcome goes in the deviation log.

**Self-supervised pretraining test:** one seed of `g_box_pretrained` against `g_box`, with the standard adoption rule. If adopted, every final model, including the CNNs, starts from pretraining on the same training images, and this is reported as a change to the recipe.

**Equal tuning:** the CNNs get the same search as the ViT, covering stochastic depth, weight decay, auto augmentation, dropout, and the same two combinations, with the same decision rule.

## 5. Test set rules

- `--final-test` is used only after the final configurations are frozen and the commit is tagged.
- Each frozen configuration is evaluated once per seed, and nothing is tuned afterward.
- If a bug forces a rerun, the bug and both results go in the deviation log and the paper.

**To disclose in the paper:**
- Test results for all earlier runs were seen, and the regularization recipe came from those runs.
- 21 same-species near-duplicate pairs cross the official splits, 19 of them involving test images.

## 6. Primary comparisons and claim rule

| # | Comparison |
|---|---|
| P1 | ViT with keypoint guidance vs. ViT with box guidance |
| P2 | ViT with box guidance vs. ViT without guidance |
| P3 | ViT vs. matched CNN, both tuned and unguided |
| P4 | ViT vs. matched CNN, both tuned and guided |

P1 is removed if the pilot rules out part guidance. The ViT with both box and keypoint guidance, the keypoint budget at 0.5%, 1%, 5%, 10% and 100% of training images, and all other comparisons are reported as descriptive.

**A result counts as a claim only if both hold:**
1. The difference has the same direction in all three seeds.
2. The Holm-adjusted p-value across the primary comparisons is below 0.05. It comes from a paired bootstrap that resamples test images 10,000 times, using each image's accuracy averaged over the seeds.

Three seeds give limited power, so every comparison reports the per-seed differences and the 95% bootstrap interval. Exact paired tests for each seed are reported as supporting detail. Negative and inconclusive results are reported.

## 7. Required before the first new run

- [x] Turn early stopping off for all models
- [x] Make saved predictions and reported accuracy use the same top-1 result
- [x] Commit an environment file and record the Docker image, in `requirements-5090.txt`
- [x] Finish the GvT code comparison and literature review, in `docs/GVT_COMPARISON.md` and `docs/LITERATURE_NOTES.md`

## 8. Deviation log

| Date | Change | Reason | Effect on results |
|---|---|---|---|
| Nov 6, 2026 | 8x8 patches will not run first. After the pilot, 12x12 runs on one seed, and 8x8 runs only if 12x12 gains at least 1.0 point and a speed test shows it is affordable | One full 8x8 run is estimated at 30 to 40 hours, and the main question does not depend on it. Agreed with Samruddhi Chitnis | None yet |
| Nov 6, 2026 | Added the self-supervised pretraining test | Overfitting remains large, and Cao et al. report large gains from this approach on other models. Added before any guidance or pretraining results existed | None yet |
| Nov 6, 2026 | Main question and P1 now compare keypoints with boxes. Added the both-signals model, keypoint budget, confused-pair metric and pilot rule | The literature review found that keypoint supervision of attention is already published, and that its accuracy gains can be small. Made before any part-guidance code or results existed | None yet |
| Dec 3, 2026 | Merged with Samruddhi Chitnis's rounds 02 to 04 and inference study. Protocol runs moved to `ViT_PatchVisionX/05_annotation_guidance/` and `CNN_Baseline/03_protocol_references/`; the shared code moved to `Vision_Transformer/patchvision/` | One repository for both lines of work | No protocol result changed. Rounds 02 to 04 were run outside this protocol: one seed each, with test results seen for every run, including the tuning runs. This must be disclosed with the items in section 5 |
| Dec 3, 2026 | The confused-pair list was not frozen before the first keypoint run. It will be frozen from the `g_box` validation runs of all three seeds with `tools/freeze_confused_pairs.py`, before any test evaluation | Missed during the pilot | Validation results of the keypoint runs were seen before the list existed. The list still uses no keypoint run and no test data. To disclose |
| Dec 3, 2026 | CNN guidance for P4 is defined: the box-guided crop, plus the ViT's box-attention loss applied to the class activation map of the CNN's last feature map, with the same weight (0.1) | A CNN has no attention map; the class activation map is its closest counterpart. Defined before any guided CNN run | None yet |
| Dec 3, 2026 | The data-size sweep uses 5 and 10 training images per species, drawn with the run's seed, and repeats them so every run takes the same number of steps | Fewer images would otherwise also mean fewer updates. Defined before any sweep run | None yet |
| Dec 3, 2026 | Added one-seed screening runs that combine each annotation setting with round 03's regularizers (`<name>_r3`), and `cnn_small_r2` for round 02's CNN recipe | Rounds 02 and 03 found those recipes on validation, outside this protocol. The standard adoption rule applies | None yet |
| Dec 3, 2026 | The project closed with the runs already made. The final evaluation in section 5 was not done, seed 44 was not run, and the open experiments stay defined in `run_queue.py` | No more GPU time | No comparison in section 6 was tested, so the protocol supports no claim. Every result from these runs is a validation result and is reported as descriptive |
