# Jet Physics Classification – High-Energy Physics & ML

## Project Overview

This project implements a complete Machine Learning pipeline applied to High-Energy Physics (HEP), with the aim of predicting the `nJets`mcolumn, the number of jets with transverse momentum above 40 GeV. To focus better on a binary classification project rather than addressing the challenges of a complicated and highly unbalanced multiclass classification problem, I assigned label 0 to events with 2 nJets, while label 1 to events with nJets ≥ 3.
.

The workflow starts from a real collision dataset (energy, momentum, jet directions), applies rigorous physical preprocessing (invariant mass calculation, outlier filtering, corrupt variable removal), then builds an ML pipeline comprising:

- Dataset preparation and feature engineering
- Class balancing via SMOTE
- Normalization and numerical transformations
- PCA for dimensionality reduction
- Hyperparameter tuning via Nested Cross-Validation
- Classification with various scikit-learn models

---

## Dataset

- **Type**: Multi-jet particle physics events
- **Format**: CSV with hundreds of kinematic variables (momenta, energies, angles)
- **Preprocessing included**:
  - Invariant mass calculation of the two leading jets
  - Missing value handling
  - Removal of columns with too many NaNs
  - Creation of derived variables
  
The dataset is loaded directly from the notebook.

---

## Technical Architecture

### 1. Physical Preprocessing

- Invariant mass calculation:
  ```python
  E = E1 + E2
  px = px1 + px2
  py = py1 + py2
  pz = pz1 + pz2
  mass = np.sqrt(E**2 - (px**2 + py**2 + pz**2))
  ```
- Elimination of incomplete events
- Index reset and clean DataFrame construction

### 2. Machine Learning Pipeline
The entire pipeline is built with scikit-learn:

```python
Pipeline([
    ('scaler', StandardScaler()),
    ('dim_reduction', PCA(n_components=0.8)),
    ('classifier', SVC())
])
```
The pipeline is nested in a complete schema with optional sampler:

- No balancing
- SMOTE
- Random undersampling

### 3. Nested Cross-Validation

To ensure a non-optimistic estimate of final performance:
- Outer CV → generalized performance estimation
- Inner CV → search for best hyperparameters

This approach avoids leakage and overfitting during tuning.

---

## Results and Analysis

The obtained results include:

- Better classification with non-linear models (SVM, Random Forest)
- Effective dimensionality reduction with PCA (explains ~80% of variance)
- SMOTE improves the recall of the minority class
- Nested CV provides stable and non-inflated estimates

The notebook also displays:
- Accuracy, Precision, Recall, F1
- Confusion Matrix
- Comparison of models with and without sampling
- Boxplot of CV performance

---

## Requirements
```
numpy
pandas
matplotlib
scikit-learn
imblearn
```
---

## Usage

1. Clone the repository:
```bash
git clone https://github.com/.../JetsClassificationProject.git
```
2. Install the dependences:
```bash
pip install -r requirements.txt
```
3. Start the notebook:
```bash
jupyter notebook JetsClassificationProject.ipynb
```
---

## Project Structure
```graphql
.
├── JetsClassificationProject.ipynb
├── requirements.txt
└── README.md
```

--- 

## License
The data was taken from the CERN Open Data Portal: `https://opendata.cern.ch/`

The open data are released under the Creative Commons CC0 waiver `https://creativecommons.org/publicdomain/zero/1.0/`.



