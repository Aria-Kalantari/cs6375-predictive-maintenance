# CS 6375 Final Project — Predictive Maintenance

**Project Type 1 · Machine failure classification**

This project compares machine learning models on the AI4I 2020 Predictive Maintenance dataset. The goal is to understand which models catch different kinds of failures and whether adding features derived from the sensor measurements helps explain performance differences.

## Repository

The project is on GitHub at https://github.com/Aria-Kalantari/cs6375-predictive-maintenance. You can browse the code, the commit history, and the pull requests there to see how the project was built step by step.

## Dataset

The dataset contains 10,000 simulated machine observations. The binary target is `Machine failure`. The inputs describe product type, air and process temperatures, rotational speed, torque, and tool wear. Failure-mode labels are reserved for error analysis. [UCI dataset and download](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).

## Experiments

1. Inspect class balance, missing values, feature distributions, and correlations. Set aside a test set and fit preprocessing on training data. (Sections 1–2)
2. Compare logistic regression, k-nearest neighbors, Gaussian Naive Bayes, decision trees, random forests, gradient boosting, and a small neural network using the same evaluation splits. (Sections 3 and 5)
3. Study soft-margin SVMs with linear, degree-two polynomial, and RBF kernels. Compare the effect of the penalty parameter `C` and check whether a hard-margin linear model is feasible. (Section 4)
4. Repeat selected comparisons with derived features such as mechanical power and torque multiplied by tool wear. Examine whether these features help models catch the failure types they previously missed. (Section 6)
5. Compare average precision, failure recall, and fit time. Use confusion matrices and a breakdown by failure type to explain the results. (Section 7)

Section 8 of the notebook sums up the findings, lessons, and limitations.

## Main results

- The best model is a random forest with four derived features (temperature difference, power, power squared, and strain). It reaches an average precision of 0.91 in cross-validation and 0.90 on the test set, and all 49 of its test alarms at the default threshold were real failures.
- Models rank roughly by the kind of boundary they can draw: linear models reach about 0.47 average precision in cross-validation, the RBF SVM and the neural network 0.73–0.76, and the tree ensembles 0.82–0.83.
- Tool-wear failures are missed by every model. The simulator picks the failure point at random within a range of tool wear that many normal rows share.
- The derived features help the random forest and the linear SVM the most, and the neural network barely at all.

These results describe randomly held-out rows from the same simulated run, not later operation. Section 8 explains why.

## Files

| File | Contents |
|---|---|
| `predictive_maintenance.ipynb` | The whole project, with outputs saved |
| `numpy_mlp.py` | The neural network written from scratch with NumPy (Section 5) |
| `requirements.txt` | Pinned package versions |
| `figures/` | Figures saved by the notebook |
| `data/` | Created on the first run to hold the downloaded CSV (not committed) |

## Setup

Tested with Python 3.14 on macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

Open `predictive_maintenance.ipynb` in Jupyter and run all cells, or run it from the terminal and save the outputs in place:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 predictive_maintenance.ipynb
```

On the first run the notebook downloads the dataset from UCI and saves it as `data/ai4i2020.csv`. If the download fails, download the zip from the [UCI page](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) and put `ai4i2020.csv` in `data/`.

A full run takes about 6 minutes on a laptop. The grid searches use all CPU cores.

## Reproducibility

The shared settings are in the notebook's first code cell: `SEED = 42`, `TEST_SIZE = 0.2`, and `N_SPLITS = 5`. The seed fixes the train/test split, the cross-validation folds, the tree models, and the neural network's starting weights and batch order. Running the notebook again gives the same scores; only the fit and predict times in Section 7 change.

The test set is set aside in Section 1 and used only once, in Section 7. All tuning uses stratified 5-fold cross-validation on the training set.

## Sources

- Matzka, S. (2020). Explainable Artificial Intelligence for Predictive Maintenance Applications. *2020 Third International Conference on Artificial Intelligence for Industries (AI4I)*, 69–74. https://doi.org/10.1109/AI4I49448.2020.00023
- AI4I 2020 Predictive Maintenance Dataset (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C. Licensed under CC BY 4.0.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

## AI assistance

I outlined my project strategy and used AI to get feedback on it and check whether my planned experiments addressed the rubric. When I knew what I wanted a part of the notebook to do, I asked AI how to implement it in Python or scikit-learn and used its suggestions to write and revise the code. I decided which comparisons to pursue and reviewed the results to understand what changed and why.
