from .dataset import load_dataset
from .model import prepare_data, train_model
from .evaluation import evaluate_model


def main() -> None:
    features, targets, labels = load_dataset()

    x_train, x_test, y_train, y_test = prepare_data(
        features,
        targets,
    )

    model = train_model(x_train, y_train)

    accuracy = model.score(x_test, y_test)

    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")
    print(f"Classes: {labels}")
    print(f"Model accuracy: {accuracy:.2%}")

    evaluate_model(
        model,
        x_test,
        y_test,
        labels,
    )
