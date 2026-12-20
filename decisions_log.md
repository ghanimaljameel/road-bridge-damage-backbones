# Decisions log

Road and bridge damage re-evaluation, using the data of Li et al. (2026).

Folds are numbered 1–5 here, as in the paper. In `fold_metrics.csv` they run from 0 to 4.

| ID | Decision | Why | What it changes |
|---|---|---|---|
| D1 | Images in the `good` folders were labelled undamaged; images in the `damage` folders, damaged. | The Science Data Bank archive stores them as `road_and_bridge/damage/{train,test}` and `road_and_bridge/good/{train,test}`. The first label rule missed `good`. It was fixed before any model was trained. | Nothing. Each class has 410 images. |
| D2 | The authors' train and test folders were pooled. Stratified 5-fold cross-validation, repeated with seeds 0, 1 and 2, replaced their split. Within each training fold, 15% of the images (stratified) were held out for early stopping. | The published ranking rests on one 600/220 split with no validation set. | The test images differ from those of Li et al., so the comparison is between protocols. |
| D3 | Exact duplicates were checked by file hash. | Leakage check. | None found; all 820 images kept. Near-duplicates and overlapping patches were not checked (see L1). |
| D4 | MobileNetV4-M, seed 0, fold 3 crashed when its validation outputs became non-finite. A guard was added: a non-finite output counts as "no improvement" and the last good weights are kept. | Mixed-precision training on a T4 GPU. | Runs with finite outputs are unaffected. The failed run was repeated from scratch. Three low runs peaked in the first three epochs (MobileNetV4-M seed 1 fold 4 and seed 2 fold 2; EfficientNetV2-S seed 2 fold 2). They look like early divergence and are reported, not removed. |
| D5 | Seed 0 ran first. Seeds 1 and 2 followed the same day with no setting changed except the D4 guard. | Colab time. | Three seeds were the notebook's default from the start. Seed-0 results were seen before seeds 1 and 2 ran, but nothing was tuned on them. |
| D6 | Each model was compared with EfficientNet-B1 on F1 by the corrected resampled t-test (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004), with Holm adjustment over seven comparisons. | Friedman–Nemenyi treats the 15 overlapping runs as independent, which makes it optimistic. | Added after the first results. The Methods say so and report it as a sensitivity analysis. |
| D7 | The McNemar test and the bootstrap intervals use the pooled out-of-fold predictions of seed 0 only. | The notebook pools predictions per seed, so each image is predicted once. | Stated in the Methods and captions. |
| D8 | No run was excluded. | A run is dropped only for a known cause, and none had one. | Low runs widen the SDs of MobileNetV4-M and EfficientNetV2-S. |
| D9 | Cost was measured on the Colab CPU: batch size 1, mean of 20 timed passes after 3 warm-ups. Operations came from the PyTorch FLOP counter (MACs = FLOPs / 2), with random weights. | Gives a hardware-neutral comparison between models. | The CPU model was not recorded, so the latencies are relative only. |

## Limitations carried into the paper

- L1, spatial leakage. Folds are random at image level. Li et al. (2026) do not report where each image lies or whether patches overlap, so neighbouring images could sit in both training and test folds.
- L2, not an exact replication. The input images (original orthophotos, not segmentation maps), the head (no FPN) and the training recipe all differ from Li et al. The gap to their numbers mixes these effects.
- L3, one dataset. One event, one region, binary labels, 820 images.
- L4, Grad-CAM is qualitative. It covers six images from fold 1 of seed 0.
- L5, latency. Measured on an unrecorded Colab CPU. No edge device was tested.
