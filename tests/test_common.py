"""Проверки на искусственной выборке: без публикации исходных наблюдений."""
import unittest
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from src.common import TARGET, FEATURES, ZERO_COLUMNS, replace_invalid_zeros, make_pipeline, split_data
from src.metrics import root_information_gain

def example():
    X = pd.DataFrame(np.tile(np.arange(1, 9), (20, 1)), columns=FEATURES)
    X["Беременности"] = 0
    X["Глюкоза"] = np.arange(20) + 60
    return X

class CommonTests(unittest.TestCase):
    def test_only_invalid_zeros_replaced(self):
        X = example()
        X.loc[0, ZERO_COLUMNS] = 0
        clean = replace_invalid_zeros(X)
        self.assertTrue(clean.loc[0, ZERO_COLUMNS].isna().all())
        self.assertEqual(clean.loc[0, "Беременности"], 0)

    def test_no_mutation(self):
        X = example()
        X.loc[0, "ИМТ"] = 0
        replace_invalid_zeros(X)
        self.assertEqual(X.loc[0, "ИМТ"], 0)

    def test_split_stratified_reproducible(self):
        df = example().assign(**{TARGET: [0]*10 + [1]*10})
        a, b, _, y_test = split_data(df)
        self.assertEqual((len(a), len(b)), (16, 4))
        self.assertEqual(y_test.value_counts().to_dict(), {0: 2, 1: 2})
        self.assertTrue(a.index.equals(split_data(df)[0].index))
        self.assertTrue(set(a.index).isdisjoint(b.index))

    def test_imputer_ignores_test(self):
        X = example()
        X.loc[0, "Глюкоза"] = 0
        train = X.iloc[:10]
        test = X.iloc[10:].copy()
        test["Глюкоза"] = 9999
        pipe = make_pipeline(DecisionTreeClassifier(random_state=42))
        pipe.fit(train, [0, 1]*5)
        expected = np.median(train.loc[train["Глюкоза"] > 0, "Глюкоза"])
        self.assertAlmostEqual(pipe.named_steps["median"].statistics_[1], expected)
        self.assertEqual(pipe[:-1].transform(test)["Глюкоза"].iloc[0], 9999)

    def test_information_gain(self):
        X = [[0], [1], [2], [3]]
        tree = DecisionTreeClassifier(criterion="entropy", max_depth=1).fit(X, [0, 0, 1, 1])
        self.assertAlmostEqual(root_information_gain(tree), 1.0)

if __name__ == "__main__":
    unittest.main()
