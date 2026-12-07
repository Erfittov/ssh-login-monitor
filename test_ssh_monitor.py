from sklearn.model_selection import train_test_split

from analyze_ssh import (
    DEFAULT_CSV,
    LABELS,
    evaluate_knn,
    load_dataset,
    mamdani_priority,
)


def test_dataset_has_100_valid_samples():
    features, labels = load_dataset(DEFAULT_CSV)
    assert len(features) == len(labels) == 100
    assert labels.count("normal") == 60
    assert labels.count("mencurigakan") == 40
    for failed, successful, usernames in features:
        assert failed >= 0 and successful >= 0
        assert 1 <= usernames <= failed + successful


def test_knn_produces_20_valid_test_predictions():
    features, labels = load_dataset(DEFAULT_CSV)
    model = evaluate_knn(features, labels)
    _, test_features, _, test_labels = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    predictions = model.predict(test_features)

    assert model.named_steps["standardscaler"].n_samples_seen_ == 80
    assert len(predictions) == len(test_labels) == 20
    assert set(predictions).issubset(LABELS)


def test_mamdani_gives_higher_priority_to_the_multi_account_example():
    lower_score, lower_rules = mamdani_priority(5, 1, 1)
    higher_score, higher_rules = mamdani_priority(5, 0, 4)
    assert 0 <= lower_score < higher_score <= 100
    assert lower_rules and higher_rules
