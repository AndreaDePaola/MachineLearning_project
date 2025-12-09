# Jet Physics Classification – High-Energy Physics & ML

## Project Overview

Questo progetto implementa una pipeline completa di Machine Learning applicata alla fisica delle alte energie (HEP), con l’obiettivo di classificare eventi multi-jet come **Signal** o **Background**.

Il workflow parte da un dataset reale di collisioni (energia, momento, direzioni dei jet), applica un preprocessing fisico rigoroso (calcolo delle masse invarianti, filtraggio outlier, rimozione variabili corrotte), quindi costruisce una pipeline ML comprendente:

- Preparazione del dataset e feature engineering
- Bilanciamento della classe tramite *SMOTE*
- Normalizzazione e trasformazioni numeriche
- PCA per riduzione dimensionale
- Hyperparameter tuning tramite **Nested Cross-Validation**
- Classificazione con diversi modelli scikit-learn

---

## Dataset

- **Tipo:** eventi multi-jet di fisica delle particelle  
- **Formato:** CSV con centinaia di variabili cinematiche (momenti, energie, angoli)  
- **Preprocessing incluso:**  
  - Calcolo massa invariante dei due jet principali  
  - Gestione valori mancanti  
  - Filtraggio righe corrotte  
  - Rimozione colonne con troppi NaN  
  - Creazione variabili derivate  

Il dataset viene caricato direttamente dal notebook.

---

## Technical Architecture

### 1. Preprocessing Fisico

- Calcolo massa invariante:
  ```python
  E = E1 + E2
  px = px1 + px2
  py = py1 + py2
  pz = pz1 + pz2
  mass = np.sqrt(E**2 - (px**2 + py**2 + pz**2))
  ```
- Eliminazione eventi incompleti
- Reset dell’indice e costruzione DataFrame pulito

### 2. Pipeline di Machine Learning
L’intera pipeline è costruita con scikit-learn:
```python
Pipeline([
    ('scaler', StandardScaler()),
    ('dim_reduction', PCA(n_components=0.8)),
    ('classifier', SVC())
])
```
La pipeline è annidata in uno schema completo con sampler opzionale:
- Nessun bilanciamento
- SMOTE
- Random undersampling

### 3. Nested Cross-Validation
Per garantire una stima non ottimistica delle prestazioni finali:
- Outer CV → stima delle performance generalizzate
- Inner CV → ricerca migliori iperparametri
Questo approccio evita leakage e overfitting durante il tuning.

---

## Results and Analysis

I risultati ottenuti includono:
- Migliore classificazione con modelli non lineari (SVM, Random Forest)
- Riduzione dimensionale efficace con PCA (spiega ~80% della varianza)
- SMOTE migliora la recall della classe minoritaria
- Nested CV fornisce stime stabili e non gonfiate

Il notebook mostra inoltre:
- Accuracy, Precision, Recall, F1
- Confusion Matrix
- Confronto modelli con e senza sampling
- Boxplot delle prestazioni in CV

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

1. Clona il repository:
```bash
git clone https://github.com/.../JetsClassificationProject.git
```
2. Installa le dipendenze:
```bash
pip install -r requirements.txt
```
3. Avvia il notebook:
```bash
jupyter notebook JetsClassificationProject.ipynb
```
---

## Project Structure
```graphql
.
├── JetsClassificationProject.ipynb   # Notebook principale con tutta la pipeline
├── requirements.txt                  # Dipendenze
└── README.md                         # Documentazione del progetto
```

--- 

## License
The data was taken from the CERN Open Data Portal: `https://opendata.cern.ch/`
The open data are released under the Creative Commons CC0 waiver `https://creativecommons.org/publicdomain/zero/1.0/`.



