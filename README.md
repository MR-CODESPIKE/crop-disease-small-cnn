---
language:
- en
pipeline_tag: image-classification
library_name: pytorch
tags:
- crop-disease
- plant-disease
- image-classification
---
# SmallCNN

## Model and run

Original 19-class baseline. This repository contains this run only. On Hugging Face, the trained checkpoint is `weights/model_state_dict.pt`. On GitHub, download the checkpoint from the [v1.0.0 release](https://github.com/MR-CODESPIKE/crop-disease-small-cnn/releases/tag/v1.0.0) using this [direct asset link](https://github.com/MR-CODESPIKE/crop-disease-small-cnn/releases/download/v1.0.0/model_state_dict.pt). The exact training source is available at `training/train_seven_models.py`.

The model was trained with pytorch on a Kaggle T4 GPU. It accepts 256 × 256 RGB images. Input normalization uses mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`. The checkpoint was selected using validation macro-F1, then evaluated on the held-out test split.

## Test results

| Metric | Result |
|---|---:|
| Test accuracy | 67.46% |
| Test macro-F1 | 70.71% |
| Test images | 7855 |
| Number of classes | 19 |
| Train / validation images | 29513 / 3009 |
| Parameter count | 1964691 |
| Best validation epoch | 12 |
| Best validation macro-F1 | 89.26% |

This model predicts 19 labels. The ordered labels are listed in `class_names.json`.

## Files

- `weights/model_state_dict.pt` — checkpoint path in the Hugging Face repository; on GitHub, use the release asset link above.
- `training/train_seven_models.py` — original training pipeline used for this model/run.
- `results/metrics.json` — architecture, preprocessing, split sizes, selection details, and aggregate scores.
- `results/per_class_test.csv` — per-class test precision, recall, F1, and support.
- `results/confusion_matrix.csv` — aggregate confusion matrix.
- `results/training_history.csv` — epoch-level training and validation metrics.
- `class_names.json` — ordered label list.
- `data_provenance.json` and `training_provenance.json` — dataset/source provenance and split notes.
- `run_metadata.json` — Kaggle run reference and release scope.

## Labels

- `banana__black_sigatoka`
- `banana__healthy`
- `cassava__cbb`
- `cassava__cbsd`
- `cassava__cgm`
- `cassava__cmd`
- `cassava__healthy`
- `maize__fall_armyworm`
- `maize__healthy`
- `maize__leaf_blight`
- `maize__leaf_spot`
- `maize__mln`
- `maize__msv`
- `rice__blast`
- `rice__blb`
- `rice__healthy`
- `tomato__blight_curl`
- `tomato__healthy`
- `tomato__tuta`

## Data and license

Training used the private Kaggle input `abdulumar2244/clean-crop-disease-19c-v1`. The source dataset is not included in this repository. Its metadata labels the collection license as `other` and states that the collection does not replace or relicense source-specific terms. See `data_provenance.json` for source records. No raw training or test images, and no row-level file manifest, are distributed here.

No model or code license is specified in this repository. Public visibility alone does not grant reuse rights.

## Limitations

The reported metrics come from one held-out split of a curated, multi-source image collection. They do not establish performance on new farms, cameras, regions, cultivars, or field conditions. The model is a research prototype and is not a substitute for agronomic or plant-pathology advice.

## Related repositories

- [Hugging Face model](https://huggingface.co/MR-CODESPIKE/crop-disease-small-cnn)
- [GitHub repository](https://github.com/MR-CODESPIKE/crop-disease-small-cnn)
