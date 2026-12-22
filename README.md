<div align="center">

<img src="assets/header.svg" alt="Adult Income Prediction" width="100%">

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

[Overview](#overview) · [Data](#data) · [Model](#model) · [Results](#results) · [Run it](#run-it) · [Limitations](#limitations) · [Video](#video) · [Author](#author)

</div>

## Overview

This project predicts whether a person earns more than $50K a year using the Adult Income dataset. It uses an artificial neural network (ANN) and tests how different design choices change the result.

## Data

| Step | Details |
|---|---|
| Raw data | 48,842 rows, 15 columns |
| Cleaning | Replaced `?` with missing values and dropped those rows, leaving 45,222 |
| Dropped columns | `fnlwgt`, `education` |
| Encoding | One-hot encoding, giving 80 input features |
| Split | 80% train, 20% test, stratified |
| Class balance | 34,014 at or below $50K, 11,208 above |

## Model

<img src="assets/network.svg" alt="Neural network architecture" width="100%">

The baseline has 18,689 parameters, uses the Adam optimizer and binary cross-entropy loss.

## Experiments

<img src="assets/pipeline.svg" alt="Project pipeline" width="100%">

1. Data cleaning and exploratory analysis
2. Baseline ANN
3. Activation functions: ReLU, Tanh, Sigmoid, ELU
4. Weight initialization: Glorot, He, zeros
5. Loss functions: BCE, MSE, weighted BCE, focal loss
6. Batch normalization
7. Optimizers and learning rates

## Results

Models further right find more high earners. Models higher up raise fewer false alarms.

<img src="assets/results.svg" alt="Precision against recall by model" width="100%">

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline | **0.8486** | 0.7323 | 0.6137 | 0.6678 | 0.9041 |
| **Weighted BCE** | 0.8049 | 0.5729 | **0.8359** | **0.6798** | **0.9053** |
| Focal loss | 0.7939 | 0.6527 | 0.3604 | 0.4644 | 0.6320 |
| BatchNorm | 0.7910 | **0.9583** | 0.1641 | 0.2803 | 0.9021 |
| Final combined | 0.7928 | 0.9532 | 0.1726 | 0.2923 | 0.8918 |

**Weighted BCE gives the best F1-score and recall.** It finds far more high earners than the baseline, at the cost of more false positives. The final combined model is very precise but misses most high earners.

<img src="assets/confusion.svg" alt="Weighted BCE prediction breakdown" width="100%">

### Weight initialization (final validation accuracy)

| He uniform | He normal | Glorot uniform | Glorot normal | Zeros |
|---|---|---|---|---|
| 0.8513 | 0.8502 | 0.8485 | 0.8447 | 0.7526 |

<details>
<summary><b>View training plots</b></summary>

#<img src="assets/confusion.svg" alt="Weighted BCE prediction breakdown" width="100%">

### Weight initialization
![Initialization comparison](assets/initializers.png)

#### Optimizers
![Optimizer comparison](assets/optimizers.png)

#### ROC curves
![ROC curves](assets/roc.png)

</details>

## Run it

1. Clone this repository.
2. Install the libraries:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn tensorflow jupyter
   ```
3. Download the Adult Income dataset as `adult.csv` and put it next to the notebook.
4. In the notebook, change the `read_csv` path to `"adult.csv"`.
5. Run:
   ```bash
   jupyter notebook Adult_Income_Dataset_.ipynb
   ```

## Limitations

- Numeric features are not scaled: `StandardScaler` is created but never applied.
- The focal loss has a tensor shape mismatch, so its result does not reflect true focal loss.
- No random seed is set for TensorFlow, so results vary between runs.
- The data includes race and gender. This is a learning project and should not be used for decisions about people.

## Video

<div align="center">
<a href="PASTE_VIDEO_LINK_HERE"><img src="assets/video.svg" alt="Watch the project video" width="440"></a>
</div>

## Author

**Lohar Mahesh**
