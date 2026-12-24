from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from lightgbm import LGBMClassifier


def trees():
    return {
        "Gini": DecisionTreeClassifier(max_depth=3, random_state=42),
        "Entropy": DecisionTreeClassifier(max_depth=3, criterion="entropy", random_state=42),
        "Deep": DecisionTreeClassifier(min_samples_leaf=10, random_state=42)
    }


def ensembles(n):
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=n, min_samples_leaf=4, oob_score=True, random_state=42),
        "LightGBM": LGBMClassifier(
            n_estimators=n, num_leaves=7, learning_rate=0.05, class_weight="balanced",
            random_state=42, verbosity=-1, n_jobs=1, importance_type="gain"),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=n, learning_rate=0.5, random_state=42)
    }
