# Geometric Shape Detection and Counting

IDC409 project, topic 6: **Object Identification**. Identify and count simple geometric shapes (circle, triangle, square, pentagon, hexagon) in generated images and in Kaggle datasets.

Authors: ARGHA PATRA (MS24159); SUJAY MITRA (MS23058); KAVYAJEET SINGH (MS24223)

## Overview

The pipeline has two parts:

1. **Classification.** Each image is reduced to a centred 64x64 binary silhouette. Five geometric features are extracted and classified with a Random Forest.
2. **Counting.** In multi-shape scenes, every contour is detected, normalised in exactly the same way as the training silhouettes, and classified. Touching shapes are separated with a distance transform and watershed.

## Data

| Source | Images used | Classes |
|---|---|---|
| Generated (`src/generate_shapes.py`) | 1,250 single shapes + 140 multi-shape scenes | all 5 |
| [Kaggle 2D shapes (17 shapes)](https://www.kaggle.com/datasets/khalidboussaroual/2d-geometric-shapes-17-shapes) | 2,000 (400 per class, sampled) | all 5 |
| [Kaggle simple shapes](https://www.kaggle.com/datasets/dineshpiyasamara/geometric-shapes-dataset) | 900 (300 per class, sampled) | circle, square, triangle |

Total: 4,150 single-shape images with a stratified 80/20 train/test split (3,320 / 830). The Kaggle datasets are not included in the repo; download them into `data/raw/kaggle_2d_shapes/` and `data/raw/kaggle_simple_shapes/`.

Metadata is stored in a SQLite database (`data/shapes.db`, schema in `src/schema.sql`) and read, written, updated and deleted with SQL from the notebooks. The database file is not committed; notebook 04 rebuilds it.

## Method

**Preprocessing (`src/preprocess.py`).** The sources differ in size, background colour, and shape size, so grayscale thresholding is unreliable (for example, yellow on white). Instead, the background colour is estimated from the image border, the colour distance of every pixel to it is thresholded with Otsu, and the largest contour is cropped, padded to a square and resized to 64x64.

**Features (`src/features.py`).** Contour features were computed (area, circularity, solidity, fill ratios, vertex counts, Hu moments) and reduced from 16 to 5 using correlation analysis, PCA and Random Forest importances: `n_vertices_4`, `circle_fill`, `rect_fill`, `rect_aspect`, `hu1`.

**Models.** Logistic regression, decision tree, KNN, SVM, Random Forest and an MLP (32, 16) on the 5 features, plus a small CNN (3 convolution layers, dropout, rotation and flip augmentation) on the raw 64x64 silhouettes. They are compared with leave-one-source-out cross-validation (train on two sources, validate on the third).

**Counting (`src/counting.py`).** Shape mask, contours, 64x64 silhouette per contour, features, classifier. Blobs with solidity below 0.92 are split with a distance transform and watershed.

## Results

### Classification

**Model comparison.** Accuracy under leave-one-source-out cross-validation (training split only). All models except the CNN use the 5 geometric features; the CNN uses the raw 64x64 silhouettes:

| Model | held-out generated | held-out kaggle_2d | held-out kaggle_simple |
|---|---|---|---|
| Random Forest | 1.000 | 1.000 | 1.000 |
| Logistic regression | 0.999 | 1.000 | 0.997 |
| Decision tree | 1.000 | 1.000 | 0.996 |
| SVM (RBF) | 1.000 | 1.000 | 0.967 |
| KNN | 1.000 | 1.000 | 0.951 |
| MLP (32, 16) | 1.000 | 1.000 | 0.999 |
| CNN (raw 64x64 silhouettes) | 0.986 | 0.996 | 0.987 |

The CNN needs no hand-made features but is slightly less accurate. MLP and CNN were run with a single seed, so differences of about 1% are within seed noise.

All models score high. Random Forest is the best by a small margin, followed by the MLP. A small CNN trained directly on the silhouettes (3 convolution layers, 12 epochs, rotation and flip augmentation) reaches 100% on the test split and 98.6% to 99.6% under leave-one-source-out, without any hand-crafted features. KNN and SVM drop slightly on `kaggle_simple`, whose small, jagged shapes shift some features (for example the vertex count). Results are from single runs, so differences of about one percent between the top models are within what a different random seed could change.

**Final evaluation** of the selected model (Random Forest, 5 features):

| Evaluation | Result |
|---|---|
| Test set (830 images) | accuracy 1.000, macro-F1 1.000 |
| Leave-one-source-out, held-out `generated` | accuracy 1.000 |
| Leave-one-source-out, held-out `kaggle_2d` | accuracy 1.000 |
| Leave-one-source-out, held-out `kaggle_simple` | accuracy 0.9989 |

The Random Forest scores 1.000 on kaggle_simple during model comparison and 0.9989 in the final evaluation; the difference is one or two images out of 900.

![Confusion matrix](outputs/confusion_matrix.png)

Several features separate the classes almost perfectly on their own (`hu1`, `circle_fill` and `rect_fill` each score at least 0.97 alone on every held-out source), so this task is easy for these features. 111 test silhouettes are identical to training ones (axis-aligned squares and circles look the same after normalisation), so the random split is slightly optimistic, and the leave-one-source-out numbers are the more reliable ones.

### Counting on clean scenes

100 train and 40 test scenes (2 to 6 shapes, light noise, shapes separated): exact total count and every per-class count were correct in all scenes (MAE 0.0). The classifier was trained only on single-shape silhouettes.

![Counting demo](outputs/counting_demo.png)

### Extensions: noise, blur, touching and overlapping shapes

40 scenes per difficulty level. An exact count means the predicted total equals the true total.

| Level | Contours only | With watershed split |
|---|---|---|
| clean | 1.000 | 1.000 |
| noisy (sigma 25) | 1.000 | 1.000 |
| blurry | 1.000 | 1.000 |
| touching | 0.750 | **1.000** |
| overlap | 0.475 | **0.825** |

![Before and after watershed](outputs/extension_before_after.png)

**Limitations.** Per-class correctness is lower than the exact count on the hardest levels (touching 0.925, overlap 0.650). The classifier was trained on complete shapes, so fragments of partly hidden shapes can be misclassified, and a small shape lying on a large one can stay merged because it has no separate peak in the distance map. Handling heavy occlusion would need a different approach, for example, training on partial shapes.

## Repository layout

```
src/            generate_shapes.py, hard_scenes.py, preprocess.py, features.py, counting.py, schema.sql
notebooks/      01 setup check, 02 data check, 03 load data, 04 database, 05 EDA,
                06 features, 07 models, 08 evaluation, 09 counting, 10 extensions, 11 cnn
outputs/        figures and result tables
environment.yml conda environment
```

## Reproducing

```bash
conda env create -f environment.yml
conda activate shapes
python src/generate_shapes.py        # generated single shapes and scenes
```

## Using it on a new image

```bash
python train_model.py            # trains and saves models/shape_rf.joblib (once)
python predict.py my_image.png   # prints the counts and saves outputs/predictions/my_image_result.png
```

Works best on flat-coloured shapes on a plain background. Shapes outside the five classes (for example rectangles) are assigned to the nearest class.

Then download the Kaggle data into `data/raw/` and run the notebooks in order (03 to 11). Run notebook 04 only once; it rebuilds the database, and notebook 05 adds the statistics columns.