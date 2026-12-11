"""Evaluate KNN on labeled SSH data or score SSH intervals with Mamdani."""

import argparse
import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("failed_logins", "successful_logins", "unique_usernames")
LABELS = ("normal", "mencurigakan")
DEFAULT_CSV = Path(__file__).with_name("ssh_login_dummy.csv")
INTERVAL_COLUMN = "interval_start_utc"

# Sample the output universe at increments of 0.1 points.
SCORE_AXIS = np.linspace(0, 100, 1001)
OUTPUT_CURVES = {
    "rendah": np.interp(SCORE_AXIS, [0, 20, 50, 100], [1, 1, 0, 0]),
    "sedang": np.interp(SCORE_AXIS, [0, 25, 50, 75, 100], [0, 0, 1, 0, 0]),
    "tinggi": np.interp(SCORE_AXIS, [0, 50, 80, 100], [0, 0, 1, 1]),
}


def mamdani_priority(failed, successful, usernames):
    """Return the centroid score and the rules that contributed to it."""
    many_failures = float(np.interp(failed, [3, 9], [0, 1]))
    many_usernames = float(np.interp(usernames, [1, 4], [0, 1]))
    no_success = float(successful == 0)
    conditions = (
        (("gagal sedikit", 1 - many_failures), ("gagal banyak", many_failures)),
        (("username sedikit", 1 - many_usernames), ("username banyak", many_usernames)),
        (("ada sukses", 1 - no_success), ("tanpa sukses", no_success)),
    )

    aggregated = np.zeros_like(SCORE_AXIS)
    active_rules = []
    for indices in product((0, 1), repeat=len(conditions)):
        antecedents = [condition[index] for condition, index in zip(conditions, indices)]
        strength = min(degree for _, degree in antecedents)
        if strength == 0:
            continue

        risk_indicators = sum(indices)
        level = ("rendah", "sedang", "tinggi", "tinggi")[risk_indicators]
        clipped = np.minimum(strength, OUTPUT_CURVES[level])
        aggregated = np.maximum(aggregated, clipped)
        description = " + ".join(name for name, _ in antecedents)
        active_rules.append((description, level, strength))

    centroid = np.trapezoid(SCORE_AXIS * aggregated, SCORE_AXIS) / np.trapezoid(
        aggregated, SCORE_AXIS
    )
    return float(centroid), active_rules


def read_features(row):
    values = tuple(int(row[name]) for name in FEATURES)
    failed, successful, usernames = values
    if min(values) < 0 or not 1 <= usernames <= failed + successful:
        raise ValueError("jumlah percobaan atau username tidak valid")
    return values


def load_dataset(path):
    features = []
    labels = []

    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        for line_number, row in enumerate(reader, start=2):
            try:
                values = read_features(row)
                label = (row["label"] or "").strip()
                if label not in LABELS:
                    raise ValueError("label harus normal atau mencurigakan")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"CSV baris {line_number}: {error}") from error

            features.append(values)
            labels.append(label)

    return features, labels


def score_mamdani_csv(path):
    columns = (INTERVAL_COLUMN, *FEATURES)
    results = []

    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = [name for name in columns if name not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"Kolom CSV tidak ditemukan: {', '.join(missing)}")

        for line_number, row in enumerate(reader, start=2):
            try:
                timestamp = (row[INTERVAL_COLUMN] or "").strip()
                if not timestamp:
                    raise ValueError("waktu mulai interval kosong")

                values = read_features(row)
                score, _ = mamdani_priority(*values)
            except (TypeError, ValueError) as error:
                raise ValueError(f"CSV baris {line_number}: {error}") from error

            results.append((timestamp, *values, f"{score:.2f}"))

    if not results:
        raise ValueError("CSV tidak berisi baris data")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((*columns, "mamdani_score"))
    writer.writerows(results)


def evaluate_knn(features, labels):
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    print(f"KNN | {len(x_train)} data latih, {len(x_test)} data uji")
    print(f"Akurasi data uji: {accuracy_score(y_test, predictions):.1%}")
    print("Confusion matrix (baris aktual, kolom prediksi; normal, mencurigakan):")
    print(confusion_matrix(y_test, predictions, labels=LABELS))
    print(classification_report(y_test, predictions, labels=LABELS, zero_division=0))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Path ke dataset CSV.")
    parser.add_argument(
        "--mamdani-only",
        action="store_true",
        help="Hitung skor Mamdani dari CSV interval SSH tanpa label.",
    )
    args = parser.parse_args()

    if args.mamdani_only:
        if args.csv is None:
            parser.error("--mamdani-only memerlukan --csv dengan file interval SSH")
        try:
            score_mamdani_csv(args.csv)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return

    features, labels = load_dataset(args.csv or DEFAULT_CSV)
    model = evaluate_knn(features, labels)
    demos = [(5, 1, 1), (5, 0, 4)]
    demo_predictions = model.predict(demos)

    print("Demo Mamdani | urutan fitur: gagal, sukses, username unik")
    for values, prediction in zip(demos, demo_predictions):
        score, rules = mamdani_priority(*values)
        print(f"  {values} | KNN: {prediction} | prioritas: {score:.2f}/100")
        for description, level, strength in rules:
            print(f"    {description} -> {level} (aktivasi {strength:.2f})")


if __name__ == "__main__":
    main()
