# Federated-Learning-of-Heterogeneous-Neural-Graphical-Structures

# Federated Learning with Neural Graphical Models (FedNGM)

## Overview

This project implements and empirically evaluates **Federated Learning with Neural Graphical Models (FedNGM)**, based on the work of Chajewska and Shrivastava (2024).

Federating probabilistic graphical models presents challenges beyond conventional federated learning because clients must establish a shared dependency structure while retaining their locally learned model parameters. FedNGM addresses this through a graph-based aggregation framework that combines local dependency discovery, consensus graph construction, Neural Graphical Model (NGM) training, and global model distillation.

This project evaluates the framework using the **2015 CDC Birth Cohort Linked Birth–Infant Death dataset**, containing 3,988,733 live births. The experiments investigate local predictive performance, global model distillation, dependency structure recovery, and the quality of synthetic samples used during aggregation.

## Research Objectives

- Reproduce the FedNGM framework using a large-scale real-world clinical dataset.
- Evaluate local Neural Graphical Models across heterogeneous clients.
- Investigate consensus dependency graph construction and its structural properties.
- Evaluate global model distillation using synthetic samples generated from local models.
- Analyze model convergence and identify implementation challenges affecting reproducibility.
- Investigate the limitations of synthetic-sample generation in preserving learned probabilistic dependencies.

## Methodology

The implementation follows five principal stages of the FedNGM framework.

1. **Local Graph Recovery:** Each client independently estimates a dependency graph from its local dataset using partial correlations.
2. **Consensus Graph Construction:** The server aggregates client graphs by intersecting feature sets and taking the union of dependency edges.
3. **Local NGM Training:** Each client trains a Neural Graphical Model under the consensus dependency structure while retaining locally learned parameters.
4. **Global Model Distillation:** The server generates synthetic samples from locally trained models and uses them to train a global Neural Graphical Model.
5. **Model Stitching:** Client-specific variables can be incorporated into the global network while retaining frozen global weights.

The experimental evaluation focuses on the first four stages. Model stitching is described as part of the framework but is not evaluated because all clients share the same feature set.

## Dataset

**Dataset:** CDC Birth Cohort Linked Birth–Infant Death Data Files, 2015.

**Source:** National Center for Health Statistics (NCHS).

The dataset is publicly available through the [CDC/NCHS Vital Statistics Online Data Portal](https://www.cdc.gov/nchs/data_access/vitalstatsonline.htm).



## Evaluation Metrics

The experiments use the following metrics:

| Task | Evaluation metrics |
|---|---|
| Gestational-age prediction | MAE, RMSE |
| Birthweight prediction | MAE, RMSE |
| One-year survival prediction | ROC-AUC |
| Model convergence | Reconstruction error |
| Graph recovery | Number of recovered dependency edges |

A mean-predictor baseline is included for regression tasks to establish a reference for evaluating predictive performance.

## Experimental Results

### Local Neural Graphical Models

The locally trained NGMs demonstrate predictive performance across all three clients.

| Metric | Local NGM | Mean baseline |
|---|---:|---:|
| Gestational-age RMSE | 2.18 weeks | 2.52 weeks |
| Birthweight RMSE | 512 g | 606 g |
| Survival AUC | 0.73 | 0.50 |

The local models improve upon the regression baselines by approximately 13% for gestational age and 16% for birthweight.

### Global Model Distillation

The distilled global model exhibits substantially weaker predictive performance.

| Metric | Global NGM | Mean baseline |
|---|---:|---:|
| Gestational-age RMSE | 3.97 weeks | 2.52 weeks |
| Birthweight RMSE | 812 g | 606 g |
| Survival AUC | 0.44 | 0.50 |

These results indicate that the global distillation stage does not preserve the predictive performance observed in the locally trained models.

### Sampling and Convergence Analysis

Further experiments investigate the discrepancy between local and global model performance.

The analysis examines:
- Reconstruction error during training.
- Synthetic sample distribution characteristics.
- Sensitivity to synthetic sample budget.
- Sensitivity to conditional noise scale.
- Structural constraint enforcement.

## Reproducibility

The reported experiment uses random seed `0`, covering weight initialization, batch shuffling, and sampling.


## References

1. Chajewska, U., & Shrivastava, H. (2024). *Federated Learning with Neural Graphical Models*. arXiv:2309.11680. https://arxiv.org/abs/2309.11680

2. Shrivastava, H., & Chajewska, U. (2022). *Neural Graphical Models*. arXiv:2210.00453. https://arxiv.org/abs/2210.00453

3. National Center for Health Statistics (2019). *Birth Cohort Linked Birth–Infant Death Data Files, 2015*. Centers for Disease Control and Prevention.

## Acknowledgements

This project is based on the FedNGM framework proposed by Chajewska and Shrivastava. The implementation and experiments aim to examine its practical reproducibility and performance using a large-scale real-world clinical dataset.