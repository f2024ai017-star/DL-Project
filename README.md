# Skin Lesion Classification with Transfer Learning

A Keras model that names eight kinds of skin lesion from a dermoscopic photo, flags possible cancers, shows where it looked, and refuses photos that are not skin.

AI335L Deep Learning Lab, semester project, NASTP Institute of Information Technology.

> Student research project, not a medical device. Always ask a doctor about a skin change.

## Problem

Skin cancer is easier to treat when it is found early, but a skin specialist is not always available. Most published models are tested on photos from the same source they were trained on. We ask how well a small pretrained network works, and what happens when the photos come from somewhere else.

## Dataset

All images come from the [ISIC Archive](https://www.isic-archive.com) in the 256 px size.

| Dataset | Year | Images used | Used for | Licence |
|---|---|---|---|---|
| [MILK10k](https://doi.org/10.34970/648456) | 2025 | 5,129 | training, validation, test | CC BY-NC |
| [DERM12345](https://doi.org/10.34970/705541) | 2024 | 7,259 | training, validation, test | CC BY |
| [MEL-SELF](https://doi.org/10.34970/011797) | 2026 | 3,008 | test only | CC BY |

Photos of one patient (DERM12345) or one lesion (MILK10k) stay in one set. Five pairs of nearly identical photos saved under different IDs were found, and 15 linked images were removed from training and validation. The split is in `data/split_manifest.csv`.

## Method

1. Crop the centre square and resize to 160 x 160.
2. Train two baselines (Logistic Regression on colours, a small CNN) and two ImageNet networks (MobileNetV2, EfficientNetB0).
3. Train the pretrained networks in two phases: new layer only, then the last 40 layers.
4. Control overfitting with augmentation, dropout, label smoothing and early stopping. Class weights help the rare classes.
5. Choose everything on validation images. Score the test set at the end.
6. Before a photo is classified, check that it looks like a skin photo (`src/photo_check.py`).

## Results

Test set, 2,768 images. Macro F1 gives every class the same importance.

| Model | Accuracy | Macro F1 (95% interval) | Cancer AUC | Parameters | Training |
|---|---|---|---|---|---|
| Logistic Regression | 42.4% | 0.273 (0.246 to 0.298) | 0.860 | 440 | 3 s |
| CNN from scratch | 71.2% | 0.392 (0.350 to 0.439) | 0.956 | 0.39 M | 29 min |
| **MobileNetV2 (final)** | 78.0% | 0.548 (0.497 to 0.588) | 0.969 | 2.27 M | 12 min |
| EfficientNetB0 | 78.6% | 0.556 (0.511 to 0.597) | 0.971 | 4.06 M | 16 min |

MobileNetV2 was chosen on validation images, where it scored 0.573 against 0.569. The two are equal within the interval.

A model trained on one dataset does much worse on the other: DERM12345 only scores 0.325 on MILK10k, against 0.552 when trained on both. On MEL-SELF the final model left 86% of benign photos unflagged, but it caught only 13 of 27 cancers, so it is not safe for real use.

All tables are in `reports/`, all figures in `reports/figures/`.

## How to run

Python 3.10, no graphics card needed.

```
pip install -r requirements.txt
python app/app.py                       # demo page with the trained model
python -m src.predict data/sample/*.jpg # the same from the command line
python -m pytest tests                  # quick checks
```

The notebook `notebooks/skin_lesion_project.ipynb` shows the data, results and predictions without downloading anything.

To repeat the whole project (about 3 hours of training on a laptop processor):

```
python data/download_data.py            # 15,411 images, about 170 MB
python -m src.data                      # split and image cache
python -m src.eda                       # data plots
python -m src.baseline                  # Logistic Regression
python run_experiments.py               # all networks
python -m src.photo_check               # the check for wrong photos
python -m src.evaluate --runs logistic cnn mobilenet efficientnet no_weights no_augment no_finetune only_milk only_derm seed_1 seed_2 --final mobilenet
python -m src.summary                   # comparison tables
```

The seed is 42. Small differences between computers are normal.

## Folders

```
app/        demo page
data/       download script, labels, split, sample photos
models/     final model, photo check, settings and history of every run
notebooks/  project notebook
reports/    result tables, figures, report
src/        data, models, training, evaluation, prediction
tests/      quick checks
```

## Team

| Name | Registration ID | Contribution |
|---|---|---|
| Syeda Areesha Abbas | F2024AI036 | ________ |
| ________ | ________ | ________ |
| ________ | ________ | ________ |
| ________ | ________ | ________ |

## References

The full list is in the report. Main sources: Tschandl et al., MILK10k (2026); Yilmaz et al., DERM12345 (2024); MEL-SELF Trial (2026); Sandler et al., MobileNetV2 (2018); Selvaraju et al., Grad-CAM (2017).
