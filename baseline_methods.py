# -*- coding: utf-8 -*-
"""
baseline_methods.py
异常检测基线方法
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor


def fixed_threshold_predict(df, score_col="d_min", threshold=0.01):
    y_score = df[score_col].values
    y_pred = (y_score > threshold).astype(int)
    return y_pred, y_score


def mean_sigma_predict(df, score_col="d_min", k=2.0):
    scores = df[score_col].values
    threshold = scores.mean() + k * scores.std()
    y_pred = (scores > threshold).astype(int)
    return y_pred, scores


def quantile_predict(df, score_col="d_min", q=0.99):
    scores = df[score_col].values
    threshold = np.quantile(scores, q)
    y_pred = (scores > threshold).astype(int)
    return y_pred, scores


def isolation_forest_predict(feature_df, contamination=0.1, random_state=42):
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state
    )
    raw_pred = model.fit_predict(feature_df)
    y_pred = (raw_pred == -1).astype(int)

    # sklearn 中 score 越大越正常，所以取负号作为异常分数
    y_score = -model.score_samples(feature_df)

    return y_pred, y_score


def one_class_svm_predict(feature_df, nu=0.1):
    model = OneClassSVM(
        kernel="rbf",
        gamma="scale",
        nu=nu
    )
    raw_pred = model.fit_predict(feature_df)
    y_pred = (raw_pred == -1).astype(int)
    y_score = -model.decision_function(feature_df)

    return y_pred, y_score


def lof_predict(feature_df, contamination=0.1):
    model = LocalOutlierFactor(
        n_neighbors=20,
        contamination=contamination
    )
    raw_pred = model.fit_predict(feature_df)
    y_pred = (raw_pred == -1).astype(int)
    y_score = -model.negative_outlier_factor_

    return y_pred, y_score