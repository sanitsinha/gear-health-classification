# Gear Health Classification using Vibration Signal Analysis

A vibration-based gear health classification pipeline built on the PHM2023 dataset. The project uses tachometer-guided segmentation, angular resampling, STFT-based signal representations, and an EfficientNet-B0-based Domain2Vec architecture.

## Overview

The objective is to classify known gear health conditions from multi-axis vibration measurements while learning representations that separate health-related information from operating-speed information.

### Pipeline

1. **Metadata extraction** — parse health labels, rotational speed, torque, and recording identifiers from the dataset structure and filenames.
2. **Signal preprocessing** — load the three accelerometer channels (X, Y, Z) and the tachometer signal.
3. **Tachometer-guided segmentation** — detect rising tachometer pulses and construct revolution-aligned windows.
4. **Angular resampling** — resample each window to a fixed number of angular samples.
5. **Signal representation** — compute an STFT representation independently for each vibration axis and combine the three representations into a 65 × 65 × 3 input.
6. **Representation learning** — train an EfficientNet-B0-based Domain2Vec model with separate health and speed embeddings and adversarial heads using gradient reversal.
7. **Evaluation** — evaluate health classification on a recording-wise train/validation/test split.

## Model

The Domain2Vec network uses an EfficientNet-B0 feature-extraction backbone and learns two distinct embeddings:

- **Health embedding:** intended to retain information useful for gear health classification.
- **Speed embedding:** intended to represent operating-speed information.

Adversarial prediction heads and gradient reversal are used to encourage the two representations to suppress information associated with the other target.

The health classification task covers seven known health labels present in the training data: `0, 1, 2, 3, 4, 6, 8`. The notebook also models 15 operating-speed classes.

## Dataset

This project uses the publicly available PHM2023 gear dataset. The raw dataset is not included in this repository.

After downloading and extracting the dataset, set `DATA_ROOT` in the notebook to the directory containing the dataset's `.txt` recording files. The notebook expects the folder and filename structure to encode health level and operating metadata.

**Dataset source:** Add the official PHM2023 dataset/challenge URL here before publishing.

## Data split and reported result

The notebook uses `GroupShuffleSplit` with recording/file identifiers as groups, so windows originating from the same recording are not distributed across different splits.

| Split | Recordings |
|---|---:|
| Train | 1,410 |
| Validation | 303 |
| Test | 303 |
| **Total** | **2,016** |

The Stage-1 health classifier achieved **96.31% segment-level test accuracy** across the seven known gear health conditions, as reported for this experiment.

## Repository contents

```text
gear-health-classification/
├── gear-health-classification.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Environment and dependencies

The notebook implementation uses **TensorFlow/Keras** (not PyTorch), along with NumPy, Pandas, SciPy, scikit-learn, Matplotlib, Seaborn, Joblib, and tqdm.

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

A GPU is recommended for practical training time. TensorFlow GPU support depends on your operating system, Python version, and CUDA/cuDNN setup; follow the current TensorFlow installation instructions for your environment.

## Running the notebook

1. Download the PHM2023 dataset from its official source.
2. Extract the data and update `DATA_ROOT` in the notebook.
3. Install the dependencies.
4. Run the notebook cells from top to bottom.
5. Review the generated evaluation metrics and plots.

The notebook includes training, evaluation, model-artifact export, and an optional submission-generation section. The submission section contains a placeholder test-data path that must be updated to match the actual test archive layout.

## Reproducibility notes

- The train/validation/test split is recording-wise, not a random split of individual windows.
- The notebook's preprocessing and model settings are defined in its configuration cell. Keep those settings unchanged when reproducing the reported result.
- Training time depends strongly on hardware; the notebook was developed around a GPU training workflow.
- Dataset files and trained model weights are not committed to this repository.

## Notes

This repository contains the Stage-1 PHM2023 gear health classification workflow. It does not include private or redistributed copies of the dataset.
