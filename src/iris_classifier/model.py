"""Machine learning model utilities."""

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from .constants import N_NEIGHBORS, RANDOM_STATE, TEST_SIZE


def prepare_data(features, targets):
    """Split data into training and testing sets."""

    return train_test_split(
        features,
        targets,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )


def train_model(x_train, y_train):
    """Train the KNN classifier."""

    model = KNeighborsClassifier(n_neighbors=N_NEIGHBORS)

    model.fit(x_train, y_train)

    return model
