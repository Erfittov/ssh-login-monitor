"""Streamlit dashboard for synthetic SSH activity and Cowrie scores."""

import csv
from pathlib import Path

import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from analyze_ssh import DEFAULT_CSV, LABELS, evaluate_knn, load_dataset, mamdani_priority


COWRIE_SCORES = Path(__file__).with_name("cowrie_mamdani_scores.csv")


def load_cowrie_scores(source):
    return [
        {
            "Waktu UTC": row["interval_start_utc"],
            "Login gagal": int(row["failed_logins"]),
            "Login sukses": int(row["successful_logins"]),
            "Username unik": int(row["unique_usernames"]),
            "Prioritas /100": float(row["mamdani_score"]),
        }
        for row in csv.DictReader(source)
    ]


@st.cache_data
def build_dashboard(csv_modified_ns):
    features, labels = load_dataset(DEFAULT_CSV)
    with DEFAULT_CSV.open(encoding="utf-8", newline="") as source:
        metadata = list(csv.DictReader(source))

    model = evaluate_knn(features, labels)
    # Recover the same test indices used by evaluate_knn for the evaluation tab.
    _, test_indices = train_test_split(
        range(len(labels)), test_size=0.2, random_state=42, stratify=labels
    )
    predictions = model.predict(features)
    records = []
    for index in test_indices:
        failed, successful, usernames = features[index]
        score, rules = mamdani_priority(failed, successful, usernames)
        table_row = {
            "Waktu UTC": metadata[index]["window_start_utc"],
            "IP sumber": metadata[index]["source_ip"],
            "Login gagal": failed,
            "Login sukses": successful,
            "Username unik": usernames,
            "Prediksi KNN": str(predictions[index]),
            "Prioritas /100": score,
        }
        records.append((table_row, labels[index], rules))
    dataset = [
        {
            "Waktu UTC": row["window_start_utc"],
            "IP sumber": row["source_ip"],
            "Login gagal": failed,
            "Login sukses": successful,
            "Username unik": usernames,
            "Label simulasi": label,
        }
        for row, (failed, successful, usernames), label in zip(metadata, features, labels)
    ]
    ranked = sorted(records, key=lambda record: record[0]["Prioritas /100"], reverse=True)
    return dataset, ranked


st.set_page_config(page_title="SSH Login Monitor", layout="wide")
st.title("SSH Login Monitor")
dataset, records = build_dashboard(DEFAULT_CSV.stat().st_mtime_ns)
activity, evaluation, dataset_tab, cowrie_tab = st.tabs(
    ["Aktivitas", "Evaluasi KNN", "Dataset", "Cowrie"]
)

with activity:
    st.caption("Data simulasi · Satu IP sumber per jendela lima menit")
    selected_label = st.selectbox("Filter prediksi KNN", ("Semua", *LABELS))
    filtered = [
        record for record in records
        if selected_label in ("Semua", record[0]["Prediksi KNN"])
    ]
    st.caption("Data uji diurutkan dari prioritas pemeriksaan tertinggi.")
    st.dataframe(
        [record[0] for record in filtered],
        hide_index=True,
        column_config={"Prioritas /100": st.column_config.NumberColumn(format="%.2f")},
    )
    if filtered:
        selected = st.selectbox(
            "Pilih aktivitas untuk melihat aturan Mamdani",
            range(len(filtered)),
            format_func=lambda index: (
                f'{filtered[index][0]["Waktu UTC"]} · {filtered[index][0]["IP sumber"]}'
            ),
        )
        row, _, rules = filtered[selected]
        st.metric("Prioritas pemeriksaan", f'{row["Prioritas /100"]:.2f}/100')
        st.dataframe(
            [
                {"Kondisi": condition, "Keluaran": level, "Aktivasi": round(strength, 3)}
                for condition, level, strength in rules
            ],
            hide_index=True,
        )

with evaluation:
    actual = [label for _, label, _ in records]
    predicted = [row["Prediksi KNN"] for row, _, _ in records]
    matrix = confusion_matrix(actual, predicted, labels=LABELS)
    st.metric(f"Akurasi pada {len(actual)} sampel uji", f"{accuracy_score(actual, predicted):.0%}")
    st.table([
        {"Label aktual": label, **{
            f"Prediksi {prediction}": int(matrix[index, column])
            for column, prediction in enumerate(LABELS)
        }}
        for index, label in enumerate(LABELS)
    ])

with dataset_tab:
    st.caption(
        f"{len(dataset)} sampel sintetis · Satu baris merangkum aktivitas satu IP "
        "dalam lima menit. Label simulasi berasal dari skenario pembangkitan data."
    )
    st.dataframe(dataset, hide_index=True)


with cowrie_tab:
    st.caption("Skor Mamdani dari log Cowrie · Interval aktif 15 detik")
    uploaded = st.file_uploader("Unggah CSV skor Cowrie", type=["csv"])
    try:
        if uploaded is not None:
            rows = load_cowrie_scores(uploaded.getvalue().decode("utf-8-sig").splitlines())
        elif COWRIE_SCORES.is_file():
            with COWRIE_SCORES.open(encoding="utf-8-sig", newline="") as source:
                rows = load_cowrie_scores(source)
        else:
            rows = []

        if rows:
            st.caption(f"{len(rows)} interval SSH")
            st.dataframe(
                rows,
                hide_index=True,
                column_config={"Prioritas /100": st.column_config.NumberColumn(format="%.2f")},
            )
        else:
            st.info("Unggah cowrie_mamdani_scores.csv untuk menampilkan hasil Cowrie.")
    except (OSError, UnicodeError, csv.Error, KeyError, TypeError, ValueError):
        st.error("CSV skor Cowrie tidak dapat dibaca. Gunakan hasil ekspor --mamdani-only.")
