from __future__ import annotations

import numpy as np


def pearson(y_true, y_pred):
    return float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else 0.0


def spearman(y_true, y_pred):
    from scipy.stats import spearmanr

    return float(spearmanr(y_true, y_pred).statistic) if len(y_true) > 1 else 0.0
