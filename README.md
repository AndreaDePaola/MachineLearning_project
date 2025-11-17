# MachineLearning_project
This is my first machine learing project developed during my AI bachelor.

## Overview

This project uses a portion of the public data from the CMS collaboration (RunB 2010, MultiJet primary dataset) to build a machine learning model capable of classifying the number of jets ($\text{nJets}$) present in an event. Given that $\text{nJets}$ is a count variable, it has been converted into a binary classification problem to focus on advanced modeling techniques rather than the inherent complexity of multiclass classification.

## Dataset

The data originates from CERN open data and includes key kinematic variables such as MR, Rsq, the four-components of the megajets, HT, MET, the total number of jets ($\text{nJets}$), and the number of $\text{b}$-tagged jets ($\text{nBTags}$). A complete description of the data format is available in the official dataset documentation.

## Objective

The main objective of the project is to predict whether an event contains 2 or 2 jets, based on a specific threshold that will be defined during the initial preprocessing stage.
