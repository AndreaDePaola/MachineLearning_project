# MachineLearning_project
This is my first machine learing project developed during my AI bachelor.

## Overview

Questo progetto utilizza una porzione dei dati pubblici della collaborazione CMS (RunB 2010, MultiJet primary dataset) per costruire un modello di machine learning in grado di classificare il numero di jet presenti in un evento.
Dato che nJets è una variabile di conteggio, ho scelto di convertirla in un problema di classificazione binaria, così da concentrarmi sulle tecniche di modellazione più che sulla complessità della multiclass.

## Dataset

I dati provengono dagli open data del CERN e includono variabili cinematiche come MR, Rsq, le quattro-componenti dei megajet, HT, MET, il numero totale di jet e il numero di b-tagged jet.
La descrizione completa del formato è disponibile nella documentazione ufficiale del dataset.

## Obiettivo

L’obiettivo del progetto è prevedere se un evento contiene un “alto” o “basso” numero di jet (in base alla soglia definita nel preprocessing).
