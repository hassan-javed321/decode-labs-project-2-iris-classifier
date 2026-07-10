"""Model evaluation utilities."""

from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(model, x_test, y_test, labels) -> None:
    """Evaluate the trained model."""

    predictions = model.predict(x_test)

    matrix = confusion_matrix(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        target_names=labels,
    )

    print("\nConfusion Matrix")
    print(matrix)

    print("\nClassification Report")
    print(report)
