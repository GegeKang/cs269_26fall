"""Logistic-regression baseline: a simple classifier on input embeddings, compiled on the same schedule."""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from eval.simulate import TaskLog


def make_logreg_compiler(log: TaskLog, emb: np.ndarray):
    n_cls = len(log.labels)

    def compile_fn(pool):
        start = time.perf_counter()
        y = log.teacher[pool]
        if len(set(y)) < 2:  # a single class seen so far: predict it with its empirical confidence
            const = np.full(n_cls, 0.0)
            const[y[0]] = 1.0
            return (lambda idx: np.tile(const * 0.5 + 0.5 / n_cls, (len(idx), 1))), time.perf_counter() - start, {}
        clf = LogisticRegression(max_iter=2000, C=4.0).fit(emb[pool], y)
        train_s = time.perf_counter() - start

        def predict(idx):
            p = np.zeros((len(idx), n_cls))
            p[:, clf.classes_] = clf.predict_proba(emb[idx])
            return p
        return predict, train_s, {}

    return compile_fn
