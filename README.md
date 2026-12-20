# Road and bridge damage: eight backbones under repeated cross-validation

Code and run-level results for a re-evaluation of the road and bridge damage data released by Li et al. (2026, *AI in Civil Engineering* 5:24). Eight pretrained backbones (EfficientNet-B1, MobileNetV3-L, ResNet-152, ConvNeXt V2-T, EfficientNetV2-S, Swin-T, DINOv2 ViT-S/14 and MobileNetV4-M) were fine-tuned with one recipe and tested by stratified five-fold cross-validation repeated with three seeds, 120 runs in all.

Author: Ghanim Q. Al-Jameel, Department of Civil Engineering, University of Warith Al-Anbiyaa, Karbala, Iraq (ORCID 0009-0007-2374-3279).

## What is where

- `notebook/Road_Bridge_Damage_Modern_Backbones.ipynb` is the Colab notebook that trained and tested every model, with its outputs. It ran on a T4 GPU. After the runs, one code comment that wrongly described the images as colour maps was corrected; the code itself is unchanged.
- `inputs/` holds the notebook's results. `fold_metrics.csv` has all 120 runs, and `oof_predictions.csv` has the predicted probability of damage for every image, model and seed. Beside it are the notebook's summary tables, the single-split results of Li et al. and `ledger_manual_entries.json`, which holds values read by hand from their paper, their released code and the notebook figures. `CHECKSUMS.txt` gives SHA-256 sums of the original files.
- `analysis/analyse.py` checks the data, recomputes every statistic against the notebook's own output and writes `results_ledger.json`. Every number in the paper is in that ledger.
- `tables/` has Tables 1–4 and S1–S4 as CSV files. `make_tables.py` builds all of them except Table 1, which is text written from the paper and code of Li et al.
- `figures/` has Figures 1–7. `make_figures.py` draws Figures 2, 3, 4 and 6. Figure 1 is drawn from `Figure1_workflow.dot` with Graphviz, and the notebook made Figures 5 and 7.
- `decisions_log.md` lists the choices made during the study and what each one changes.

## Rerunning

Training: put the data ZIP in `My Drive/RBD/` on Google Drive, open the notebook in Colab, choose a T4 GPU and run all cells. Results go to `My Drive/RBD/results`.

Statistics, tables and figures need Python 3 with pandas, numpy, scipy and matplotlib. Run the scripts in this order, because the later two read the ledger:

```
python analysis/analyse.py
python tables/make_tables.py
python figures/make_figures.py
```

To redraw Figure 1: `dot -Tpdf figures/Figure1_workflow.dot -o figures/Figure1_workflow.pdf`

## Data

The orthophotos are not included. They are published by Li et al. (2026) at https://www.scidb.cn/s/bURze2. Figure 7 shows six of their images.
