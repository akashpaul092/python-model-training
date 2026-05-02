import argparse
import csv
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier


BASE_DATASET_PATH = "updated_dataset_v2.csv"
MODEL_PATH = "incident_model.joblib"
ONLINE_DATA_PATH = "online_training_data.csv"


@dataclass
class Sample:
    cust_type: str
    account_no: str
    incident_type: str
    amount: float
    label: Optional[int] = None

    def to_feature_dict(self) -> Dict[str, object]:
        # Use categorical tokens + numeric amount (log scaled) for robustness.
        amount_value = max(float(self.amount), 0.0)
        return {
            "cust_type": str(self.cust_type),
            "account_no": str(self.account_no),
            "incident_type": str(self.incident_type),
            "amount_log": float(np.log1p(amount_value)),
        }


class OnlineIncidentModel:
    def __init__(self, n_features: int = 2**12):
        self.hasher = FeatureHasher(n_features=n_features, input_type="dict")
        self.model = SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            learning_rate="optimal",
            random_state=42,
        )
        self.is_fitted = False
        self.class_counts = {0: 0, 1: 0}

    def _transform(self, samples: Iterable[Sample]):
        feature_dicts = [s.to_feature_dict() for s in samples]
        return self.hasher.transform(feature_dicts)

    def _balanced_sample_weights(self, y: np.ndarray) -> np.ndarray:
        # Compute per-sample weights like class_weight="balanced", but compatible with partial_fit.
        class_counts = {
            0: int(np.sum(y == 0)),
            1: int(np.sum(y == 1)),
        }
        total = max(len(y), 1)
        n_classes = 2
        weights = np.ones_like(y, dtype=float)
        for cls in (0, 1):
            count = class_counts[cls]
            if count > 0:
                cls_weight = total / (n_classes * count)
                weights[y == cls] = cls_weight
        return weights

    def fit_initial(self, samples: List[Sample]) -> None:
        if not samples:
            raise ValueError("No training samples found.")
        labeled = [s for s in samples if s.label is not None]
        if not labeled:
            raise ValueError("Training data has no labels.")
        X = self._transform(labeled)
        y = np.array([int(s.label) for s in labeled], dtype=int)
        sample_weight = self._balanced_sample_weights(y)
        self.model.partial_fit(
            X, y, classes=np.array([0, 1], dtype=int), sample_weight=sample_weight
        )
        self.class_counts[0] += int(np.sum(y == 0))
        self.class_counts[1] += int(np.sum(y == 1))
        self.is_fitted = True

    def partial_train(self, sample: Sample, label: int) -> None:
        X = self._transform([sample])
        y = np.array([int(label)], dtype=int)
        majority = max(self.class_counts[0], self.class_counts[1], 1)
        current_count = self.class_counts[int(label)]
        sample_weight = np.array(
            [float(majority / max(current_count, 1))], dtype=float
        )
        if not self.is_fitted:
            self.model.partial_fit(
                X,
                y,
                classes=np.array([0, 1], dtype=int),
                sample_weight=np.array([1.0], dtype=float),
            )
            self.class_counts[int(label)] += 1
            self.is_fitted = True
            return
        self.model.partial_fit(X, y, sample_weight=sample_weight)
        self.class_counts[int(label)] += 1

    def predict(self, sample: Sample) -> Tuple[int, float]:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        X = self._transform([sample])
        pred = int(self.model.predict(X)[0])
        if hasattr(self.model, "predict_proba"):
            prob = float(self.model.predict_proba(X)[0][pred])
        else:
            score = float(self.model.decision_function(X)[0])
            prob = float(1 / (1 + np.exp(-score)))
            if pred == 0:
                prob = 1.0 - prob
        return pred, prob

    def save(self, model_path: str = MODEL_PATH) -> None:
        joblib.dump(
            {
                "model": self.model,
                "hasher": self.hasher,
                "is_fitted": self.is_fitted,
                "class_counts": self.class_counts,
            },
            model_path,
        )

    @classmethod
    def load(cls, model_path: str = MODEL_PATH):
        bundle = joblib.load(model_path)
        obj = cls()
        obj.model = bundle["model"]
        obj.hasher = bundle["hasher"]
        obj.is_fitted = bundle["is_fitted"]
        obj.class_counts = bundle.get("class_counts", {0: 0, 1: 0})
        return obj


def _to_sample(row: Dict[str, str]) -> Sample:
    return Sample(
        cust_type=row["cust_type"],
        account_no=row["account_no"],
        incident_type=row["incident_type"],
        amount=float(row["amount"]),
        label=int(row["label"]) if row.get("label") not in (None, "", "None") else None,
    )


def read_csv_samples(path: str) -> List[Sample]:
    if not os.path.exists(path):
        return []
    samples: List[Sample] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(_to_sample(row))
    return samples


def append_online_sample(path: str, sample: Sample, label: int) -> None:
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        fieldnames = ["cust_type", "account_no", "incident_type", "amount", "label"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "cust_type": sample.cust_type,
                "account_no": sample.account_no,
                "incident_type": sample.incident_type,
                "amount": sample.amount,
                "label": int(label),
            }
        )


def build_or_load_model(base_dataset_path: str = BASE_DATASET_PATH) -> OnlineIncidentModel:
    if os.path.exists(MODEL_PATH):
        return OnlineIncidentModel.load(MODEL_PATH)

    base_samples = read_csv_samples(base_dataset_path)
    online_samples = read_csv_samples(ONLINE_DATA_PATH)
    all_samples = base_samples + online_samples

    model = OnlineIncidentModel()
    model.fit_initial(all_samples)
    model.save(MODEL_PATH)
    return model


def interactive_mode(model: OnlineIncidentModel) -> None:
    print("\nInteractive prediction started.")
    print("Enter values for: cust_type, account_no, incident_type, amount")
    print("Type 'exit' at cust_type prompt to stop.\n")

    while True:
        cust_type = input("cust_type: ").strip()
        if cust_type.lower() == "exit":
            print("Exiting.")
            break
        account_no = input("account_no: ").strip()
        incident_type = input("incident_type: ").strip()
        amount_raw = input("amount: ").strip()

        try:
            amount = float(amount_raw)
        except ValueError:
            print("Invalid amount. Please enter a numeric value.\n")
            continue

        sample = Sample(
            cust_type=cust_type,
            account_no=account_no,
            incident_type=incident_type,
            amount=amount,
        )
        pred, conf = model.predict(sample)
        print(f"Predicted label: {pred} (confidence: {conf:.4f})")

        true_label_raw = input(
            "Actual label (0/1) if known; press Enter to use prediction for self-training: "
        ).strip()
        if true_label_raw == "":
            used_label = pred
            print("No true label provided. Using predicted label for online update.")
        elif true_label_raw in {"0", "1"}:
            used_label = int(true_label_raw)
        else:
            print("Invalid label. Skipping online update.\n")
            continue

        model.partial_train(sample, used_label)
        append_online_sample(ONLINE_DATA_PATH, sample, used_label)
        model.save(MODEL_PATH)
        print("Model updated with this sample.\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train and run an online model for incident label prediction."
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain from base + online CSV data and overwrite model file.",
    )
    args = parser.parse_args()

    if args.retrain and os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)

    model = build_or_load_model(BASE_DATASET_PATH)
    interactive_mode(model)


if __name__ == "__main__":
    main()
