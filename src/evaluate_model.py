from sklearn.metrics import accuracy_score, classification_report

def evaluate_model(model, X_test, y_test, feature_names):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("\nAccuracy:", acc)

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    # Feature importance
    print("\n Feature Importance ")
    coef = model.named_steps['model'].coef_[0]

    for feature, value in zip(feature_names, coef):
        print(f"{feature}: {value:.4f}")