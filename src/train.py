from pathlib import Path

import joblib
import yaml

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from src.data.load_data import load_dataset
from src.features import (
    build_preprocessor,
    prepare_features,
)


ROOT = Path(__file__).resolve().parents[1]


def load_config():

    config_path = ROOT / "configs" / "configs.yaml"

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return yaml.safe_load(file)


def main():

    config = load_config()

    # Load dataset
    df = load_dataset()

    X, y = prepare_features(
        df,
        target=config["data"]["target"],
        drop_columns=config["data"]["drop_columns"],
    )

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["split"]["test_size"],
        random_state=config["split"]["random_state"],
        stratify=y,
    )

    # Candidate models
    models = {
        "Logistic Regression": LogisticRegression(
            **config["models"]["logistic_regression"]
        ),
        "Random Forest": RandomForestClassifier(
            **config["models"]["random_forest"]
        ),
    }

    cv = StratifiedKFold(
        n_splits=config["training"]["cv_folds"],
        shuffle=True,
        random_state=config["split"]["random_state"],
    )

    results = {}

    # Compare candidate models
    for name, classifier in models.items():

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(X_train),
                ),
                (
                    "classifier",
                    classifier,
                ),
            ]
        )

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=config["training"]["scoring"],
            n_jobs=-1,
        )

        results[name] = scores.mean()

        print(
            f"{name}: CV F1 = {scores.mean():.4f}"
        )

    # Select best baseline model
    best_name = max(results, key=results.get)

    print("\nBest baseline:", best_name)

    # Basic hyperparameter tuning
    if best_name == "Logistic Regression":

        classifier = LogisticRegression(
            max_iter=1000
        )

        param_grid = {
            "classifier__C": [0.1, 1.0, 10.0],
        }

    else:

        classifier = RandomForestClassifier(
            random_state=42
        )

        param_grid = {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [None, 10, 20],
        }

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(X_train),
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=config["training"]["scoring"],
        n_jobs=-1,
        refit=True,
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    print("\nBest parameters:")
    print(search.best_params_)

    print("Best CV F1:", search.best_score_)

    # Final test evaluation
    predictions = best_model.predict(X_test)

    probabilities = best_model.predict_proba(
        X_test
    )[:, 1]

    print("\nAccuracy:", accuracy_score(
        y_test,
        predictions,
    ))

    print("F1:", f1_score(
        y_test,
        predictions,
    ))

    print("ROC-AUC:", roc_auc_score(
        y_test,
        probabilities,
    ))

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
        )
    )

    print("\nConfusion matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
        )
    )

    # Save trained pipeline
    model_path = ROOT / config["output"]["model_path"]

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(best_model, model_path)

    print("\nModel saved:", model_path)


if __name__ == "__main__":
    main()