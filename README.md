# CS 6375 Final Project — Predictive Maintenance

**Project Type 1 · Machine failure classification**

This project compares machine learning models on the AI4I 2020 Predictive Maintenance dataset. The goal is to understand which models catch different kinds of failures and whether adding features derived from the sensor measurements helps explain performance differences.

## Dataset

The dataset contains 10,000 simulated machine observations. The binary target is `Machine failure`. The inputs describe product type, air and process temperatures, rotational speed, torque, and tool wear. Failure-mode labels are reserved for error analysis. [UCI dataset and download](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).

## Planned experiments

1. Inspect class balance, missing values, feature distributions, and correlations. Set aside a test set and fit preprocessing on training data.
2. Compare logistic regression, k-nearest neighbors, Gaussian Naive Bayes, decision trees, random forests, gradient boosting, and a small neural network using the same evaluation splits.
3. Study soft-margin SVMs with linear, degree-two polynomial, and RBF kernels. Compare the effect of the penalty parameter `C` and check whether a hard-margin linear model is feasible.
4. Repeat selected comparisons with derived features such as mechanical power and torque multiplied by tool wear. Examine whether these features help models catch the failure types they previously missed.
5. Compare average precision, failure recall, and fit time. Use confusion matrices and a breakdown by failure type to explain the results.
