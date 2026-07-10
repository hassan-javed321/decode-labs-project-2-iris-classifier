"""Dataset utilities."""

from sklearn.datasets import load_iris


def load_dataset():
    """Load the Iris dataset."""

    iris = load_iris()

    return iris.data, iris.target, iris.target_names
