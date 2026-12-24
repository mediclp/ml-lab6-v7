import unittest
import numpy as np
import pandas as pd
from src.common import split, clean, pipeline, ZERO
from src.metrics import gain, evaluate
from sklearn.tree import DecisionTreeClassifier


class TestCommon(unittest.TestCase):
    def test_split(self):
        y = pd.Series([0, 1] * 50)
        a, b, c, d = split(y.to_frame(), y)
        self.assertEqual((len(a), len(b), d.sum()), (80, 20, 10))
        self.assertFalse(set(a.index) & set(b.index))

    def test_zero(self):
        X = pd.DataFrame([[0] * 6], columns=["preg"] + ZERO)
        self.assertEqual(clean(X).isna().sum().sum(), 5)
        self.assertEqual(clean(X).iloc[0, 0], 0)

    def test_median(self):
        m = pipeline(DecisionTreeClassifier())
        m.fit(pd.DataFrame({"x": [2, 4, np.nan]}), [0, 1, 1])
        self.assertEqual(m[0].statistics_[0], 3)

    def test_gain(self):
        t = DecisionTreeClassifier(criterion="entropy").fit([[0], [1]], [0, 1])
        self.assertAlmostEqual(gain(t), 1)

    def test_metrics(self):
        result = evaluate([0, 1], np.array([0.2, 0.8]))
        self.assertAlmostEqual(result["G-mean"], 1)
