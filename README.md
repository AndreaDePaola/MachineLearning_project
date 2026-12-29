# Jet Physics Classification – High-Energy Physics & ML

## Project Overview

This project implements a complete Machine Learning pipeline applied to High-Energy Physics (HEP), with the aim of predicting the `nJets` column, the number of jets with transverse momentum above 40 GeV. To focus better on a binary classification project rather than addressing the challenges of a complicated and highly unbalanced multiclass classification problem, I assigned label 0 to events with 2 nJets, while label 1 to events with nJets ≥ 3.


The workflow starts from a real collision dataset taken from Kaggle `https://www.kaggle.com/datasets/fedesoriano/multijet-primary-dataset`, applies rigorous physical preprocessing, then builds an ML pipeline comprising:

- Dataset preparation and feature engineering
- Class balancing via SMOTE
- Normalization and numerical transformations
- PCA for dimensionality reduction
- Hyperparameter tuning via Nested Cross-Validation
- Classification with various scikit-learn models

---

## Dataset

- The file is structured to provide essential kinematic information for each collision event. The 17 columns can be grouped into three main categories:

  - Event identifiers:
  Run, Lumi, Event: These uniquely identify each recorded collision over time.

  - “Razor” variables (Advanced Physics):
    - 𝑀𝑅: An estimate of the overall mass scale. If the produced particles had no mass, this value would correspond to the mass of the heavy “parent” particle.
    - $R^2$: A dimensionless variable that quantifies how the energy is distributed and how much imbalance exists between visible and invisible particles.
      
  - Jet kinematics:
  Megajets (𝐸,𝑃𝑥,𝑃𝑦,𝑃𝑧): The four-momentum vectors (energy and momentum) of the two main jet groupings (leading and subleading megajet).

  - Global metrics:
     - 𝐻𝑇 (scalar sum of transverse momenta)
     - MET (missing transverse energy)
     - the count of jets (nJets) and jets originating from bottom quarks (nBJets).

- Original aim of the experiment:
  Detection of invisible particles: Supersymmetry predicts the existence of particles that do not interact with the detector (such as potential Dark Matter candidates). Physicists use MET (Missing Transverse Energy) and the variable $R^2$ to infer the presence of these invisible particles by observing the energy imbalance in the event.

- **Preprocessing included**:
  - Invariant mass calculation of the two leading jets
  - Missing value handling
  - Removal of rows with more than 3 missing values
  - Creation of derived variables
  
The dataset (`MultiJetRun2010B.csv`) is included in the repository and is loaded directly from the notebook.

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
best_model = IMBPipeline([
    ('transformation', final_transformation),
    ('sampler', SMOTE(random_state=42, sampling_strategy='minority')),
    ('dim_reduction', None),
    ('classifier', SVC())
])
```


### 3. Nested Cross-Validation

- Outer CV → generalized performance estimation
- Inner CV → search for best hyperparameters

This approach avoids leakage and overfitting during tuning.

---

## Results and Analysis

The obtained results include:

- Best classifier: SVM with RBF kernel, selected in all 5 outer folds (nested CV: weighted F1 0.854)
- The nested CV selects no oversampling, because it optimizes the weighted F1. After tuning (C = 100, gamma = 0.01), SMOTE gives the best cross-validated scores and finds more events of the minority class: recall 0.756 against 0.723 without it
- Final model on the test set: accuracy 0.873; for the minority class precision 0.882, recall 0.742, F1 0.806. Lowering the decision threshold to -0.2 brings the recall to 0.790 and the F1 to 0.817
- Nested CV provides stable and non-inflated estimates: the test set confirms them
- Dimensionality reduction is not useful (never selected)

The notebook also displays:
- Accuracy, Precision, Recall, F1
- Confusion Matrix
- Learning and validation curves

---

## Requirements
```
numpy
pandas
matplotlib
scikit-learn
imbalanced-learn
missingno
mlxtend
seaborn
scipy
```
---

## Usage

1. Clone the repository:
```bash
git clone https://github.com/AndreaDePaola/MachineLearning_project.git
```
2. Install the dependencies:
```bash
cd MachineLearning_project
python -m venv .venv
.venv\Scripts\activate   # Linux / macOS: source .venv/bin/activate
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
├── MultiJetRun2010B.csv
├── requirements.txt
└── README.md
```

--- 

## License
The data was taken from the CERN Open Data Portal: `https://opendata.cern.ch/`

The open data are released under the Creative Commons CC0 waiver `https://creativecommons.org/publicdomain/zero/1.0/`.



