# Aplikasi Streamlit UAS - Dataset Bike Sharing (day.csv)
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ==========================================================
# KONFIGURASI HALAMAN & PEMETAAN LABEL
# ==========================================================
st.set_page_config(
    page_title="Prediksi Penyewaan Sepeda (Bike Sharing)",
    page_icon="🚲",
    layout="wide",
)

sns.set_theme(style="whitegrid")

SEASON_LABELS = {
    1: "Season 1 (Dingin / Des–Mar)",
    2: "Season 2 (Semi / Mar–Jun)",
    3: "Season 3 (Panas / Jun–Sep)",
    4: "Season 4 (Gugur / Sep–Des)",
}

YEAR_LABELS = {0: "2018", 1: "2019"}

WEATHER_LABELS = {
    1: "1 - Cerah / Berawan Ringan",
    2: "2 - Berkabut / Berawan",
    3: "3 - Hujan / Salju Ringan",
}

WEEKDAY_LABELS = {
    0: "Minggu",
    1: "Senin",
    2: "Selasa",
    3: "Rabu",
    4: "Kamis",
    5: "Jumat",
    6: "Sabtu",
}

MONTH_LABELS = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "Mei",
    6: "Jun",
    7: "Jul",
    8: "Agu",
    9: "Sep",
    10: "Okt",
    11: "Nov",
    12: "Des",
}

FEATURE_COLS = [
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "hum",
    "windspeed",
]
CAT_COLS = ["season", "mnth", "weekday", "weathersit"]
NUM_COLS = ["temp", "hum", "windspeed"]
PASS_COLS = ["yr", "holiday", "workingday"]


# ==========================================================
# FUNGSI LOAD DATA & TRAINING MODEL
# ==========================================================
@st.cache_data
def load_data() -> pd.DataFrame:
    data_path = Path(__file__).resolve().parent / "day.csv"
    df = pd.read_csv(data_path)
    df["dteday_dt"] = pd.to_datetime(df["dteday"], format="%d-%m-%Y")
    df["tahun"] = df["yr"].map(YEAR_LABELS)
    df["musim"] = df["season"].map(SEASON_LABELS)
    df["cuaca"] = df["weathersit"].map(WEATHER_LABELS)
    df["hari"] = df["weekday"].map(WEEKDAY_LABELS)
    df["bulan"] = df["mnth"].map(MONTH_LABELS)
    return df


def clean_dataset(df: pd.DataFrame, impute_zero_hum: bool) -> pd.DataFrame:
    df_model = df.copy()
    if impute_zero_hum:
        hum_median = df_model.loc[df_model["hum"] > 0, "hum"].median()
        df_model.loc[df_model["hum"] == 0, "hum"] = hum_median
    return df_model


@st.cache_resource
def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float,
    impute_zero_hum: bool,
    random_state: int = 42,
):
    df_model = clean_dataset(df, impute_zero_hum)
    X = df_model[FEATURE_COLS]
    y = df_model["cnt"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    prep_linear = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
            ("pass", "passthrough", PASS_COLS),
        ]
    )

    prep_tree = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", "passthrough", NUM_COLS),
            ("pass", "passthrough", PASS_COLS),
        ]
    )

    model_defs = {
        "Linear Regression": Pipeline(
            [("prep", prep_linear), ("model", LinearRegression())]
        ),
        "Decision Tree": Pipeline(
            [
                ("prep", prep_tree),
                ("model", DecisionTreeRegressor(max_depth=8, random_state=random_state)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", prep_tree),
                (
                    "model",
                    RandomForestRegressor(n_estimators=200, random_state=random_state),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("prep", prep_tree),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=3,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    fitted_models = {}
    predictions = {}
    rows = []

    for name, pipe in model_defs.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_pred = np.clip(y_pred, 0, None)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

        fitted_models[name] = pipe
        predictions[name] = y_pred
        rows.append(
            {
                "Model": name,
                "MAE": round(float(mae), 2),
                "RMSE": round(float(rmse), 2),
                "R² Score": round(float(r2), 4),
                "MAPE (%)": round(float(mape), 2),
            }
        )

    metrics_df = (
        pd.DataFrame(rows)
        .sort_values("R² Score", ascending=False)
        .reset_index(drop=True)
    )
    return fitted_models, metrics_df, predictions, X_train, X_test, y_train, y_test


def get_readable_feature_name(raw_name: str) -> str:
    clean = raw_name.replace("cat__", "").replace("num__", "").replace("pass__", "")
    if clean.startswith("season_"):
        code = int(float(clean.split("_")[1]))
        return f"Musim: {code}"
    if clean.startswith("mnth_"):
        code = int(float(clean.split("_")[1]))
        return f"Bulan: {MONTH_LABELS.get(code, code)}"
    if clean.startswith("weekday_"):
        code = int(float(clean.split("_")[1]))
        return f"Hari: {WEEKDAY_LABELS.get(code, code)}"
    if clean.startswith("weathersit_"):
        code = int(float(clean.split("_")[1]))
        return f"Cuaca: {WEATHER_LABELS.get(code, code).split(' - ')[1]}"
    mapping = {
        "yr": "Tahun (2019 vs 2018)",
        "temp": "Suhu (°C)",
        "hum": "Kelembapan (%)",
        "windspeed": "Kecepatan Angin",
        "holiday": "Hari Libur",
        "workingday": "Hari Kerja",
    }
    return mapping.get(clean, clean)


def load_or_stop() -> pd.DataFrame:
    try:
        return load_data()
    except FileNotFoundError:
        st.error(
            "File `day.csv` tidak ditemukan. Pastikan `day.csv` berada di folder yang "
            "sama dengan `app.py`."
        )
        st.stop()


# ==========================================================
# LOAD DATA & SIDEBAR
# ==========================================================
df = load_or_stop()

st.sidebar.title("Navigasi")
page = st.sidebar.radio(
    "Pilih Halaman",
    [
        "Ringkasan & Dataset",
        "EDA (Eksplorasi Data)",
        "Training & Evaluasi Metrik",
        "Prediksi Interaktif",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("Pengaturan Model")
test_size_pct = st.sidebar.slider("Proporsi Data Uji (%)", 15, 30, 20, step=5)
test_size = test_size_pct / 100.0
impute_zero_hum = st.sidebar.checkbox(
    "Imputasi kelembapan 0% ke median",
    value=True,
    help="Baris 10-03-2018 memiliki hum = 0% (anomali). Jika dicentang, diganti median.",
)

fitted_models, metrics_df, predictions, X_train, X_test, y_train, y_test = (
    train_and_evaluate(df, test_size=test_size, impute_zero_hum=impute_zero_hum)
)
best_model_name = metrics_df.loc[0, "Model"]

st.sidebar.divider()
st.sidebar.caption(
    "Dataset: `day.csv` (Bike Sharing 2018–2019)\n\n"
    f"Model Terbaik Saat Ini: **{best_model_name}** "
    f"(R² = {metrics_df.loc[0, 'R² Score']:.4f})"
)

# Header utama
st.title("🚲 Dashboard EDA & Prediksi Penyewaan Sepeda")
st.caption(
    "Proyek UAS — Analisis Data Eksploratif (EDA), Perbandingan Model Regresi, "
    "Evaluasi Metrik, dan Prediksi Jumlah Rental Harian (`cnt`)."
)

# ==========================================================
# HALAMAN 1: RINGKASAN & DATASET
# ==========================================================
if page == "Ringkasan & Dataset":
    total_cnt = int(df["cnt"].sum())
    mean_2018 = df.loc[df["yr"] == 0, "cnt"].mean()
    mean_2019 = df.loc[df["yr"] == 1, "cnt"].mean()
    growth_pct = (mean_2019 - mean_2018) / mean_2018 * 100
    reg_share = df["registered"].sum() / df["cnt"].sum() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Observasi", f"{len(df)} hari", f"{df.shape[1] - 6} kolom asli")
    c2.metric("Total Penyewaan", f"{total_cnt:,}".replace(",", "."))
    c3.metric(
        "Rata-rata Harian",
        f"{df['cnt'].mean():,.0f}".replace(",", "."),
        f"+{growth_pct:.1f}% di 2019",
    )
    c4.metric("Porsi Registered", f"{reg_share:.1f}%")

    st.subheader("Pratinjau Dataset (`day.csv`)")
    raw_cols = [
        "instant",
        "dteday",
        "season",
        "yr",
        "mnth",
        "holiday",
        "weekday",
        "workingday",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
        "casual",
        "registered",
        "cnt",
    ]
    st.dataframe(df[raw_cols].head(15), hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Cek Kualitas Data")
        missing_count = int(df[raw_cols].isnull().sum().sum())
        dup_count = int(df[raw_cols].duplicated().sum())
        leakage_ok = bool((df["casual"] + df["registered"] == df["cnt"]).all())
        hum_zero_rows = int((df["hum"] == 0).sum())

        qc_df = pd.DataFrame(
            {
                "Pemeriksaan": [
                    "Rentang tanggal",
                    "Missing values",
                    "Data duplikat",
                    "Cek leakage (casual + registered == cnt)",
                    "Anomali kelembapan (hum == 0%)",
                ],
                "Hasil": [
                    f"{df['dteday_dt'].min().strftime('%d-%m-%Y')} s/d {df['dteday_dt'].max().strftime('%d-%m-%Y')}",
                    f"{missing_count} sel kosong",
                    f"{dup_count} baris duplikat",
                    "Selalu sama (100%)" if leakage_ok else "Berbeda",
                    f"{hum_zero_rows} baris (10-03-2018)",
                ],
            }
        )
        st.dataframe(qc_df, hide_index=True)

    with col_b:
        st.subheader("Temuan Penting untuk Modeling")
        st.markdown(
            "- **Target prediksi:** `cnt` (total sepeda yang disewa per hari).\n"
            "- **Pencegahan data leakage:** `casual` dan `registered` **wajib dibuang** dari fitur "
            "karena jumlah keduanya selalu persis sama dengan `cnt`.\n"
            "- **Multikolinearitas tinggi:** `temp` dan `atemp` berkorelasi **0,9917**, jadi hanya "
            "`temp` yang dipakai sebagai fitur suhu.\n"
            "- **Catatan kode `season`:** berdasarkan tanggal transisi dan suhu rata-rata "
            "(Season 1 = 12,2°C, Season 3 = 29,0°C), penamaan musim di aplikasi ini disesuaikan "
            "dengan kondisi kalender/suhu sebenarnya."
        )

    st.subheader("Statistik Deskriptif Fitur Numerik")
    num_summary = (
        df[["temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt"]]
        .describe()
        .T
    )
    num_summary = num_summary[["count", "mean", "std", "min", "50%", "max"]].round(2)
    num_summary.columns = ["Count", "Mean", "Std", "Min", "Median", "Max"]
    st.dataframe(num_summary)

# ==========================================================
# HALAMAN 2: EDA (EKSPLORASI DATA)
# ==========================================================
elif page == "EDA (Eksplorasi Data)":
    st.subheader("Filter Eksplorasi Data")
    f1, f2 = st.columns(2)
    selected_years = f1.multiselect(
        "Tahun", options=["2018", "2019"], default=["2018", "2019"]
    )
    selected_seasons = f2.multiselect(
        "Musim",
        options=list(SEASON_LABELS.values()),
        default=list(SEASON_LABELS.values()),
    )

    filtered = df[
        df["tahun"].isin(selected_years) & df["musim"].isin(selected_seasons)
    ].copy()

    if filtered.empty:
        st.warning("Tidak ada data untuk kombinasi filter tersebut. Ubah pilihan di atas.")
        st.stop()

    st.caption(f"Menampilkan **{len(filtered)}** dari {len(df)} hari.")

    # Baris 1: Tren Bulanan & Distribusi cnt
    g1, g2 = st.columns(2)
    with g1:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        monthly = filtered.groupby(["tahun", "mnth"])["cnt"].mean().reset_index()
        palette_yr = {"2018": "#4C72B0", "2019": "#DD8452"}
        for yr_lbl in ["2018", "2019"]:
            sub = monthly[monthly["tahun"] == yr_lbl]
            if not sub.empty:
                ax.plot(
                    sub["mnth"],
                    sub["cnt"],
                    marker="o",
                    linewidth=2.2,
                    label=yr_lbl,
                    color=palette_yr[yr_lbl],
                )
        ax.set_title("Rata-rata Penyewaan Harian per Bulan", fontweight="bold")
        ax.set_xlabel("Bulan")
        ax.set_ylabel("Rata-rata Rental (cnt)")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels([MONTH_LABELS[m] for m in range(1, 13)])
        ax.legend(title="Tahun")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g2:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        sns.histplot(filtered["cnt"], bins=25, kde=True, color="#2A9D8F", ax=ax)
        mean_val = filtered["cnt"].mean()
        ax.axvline(
            mean_val,
            color="#E63946",
            linestyle="--",
            linewidth=1.8,
            label=f"Mean: {mean_val:,.0f}",
        )
        ax.set_title("Distribusi Total Penyewaan Harian (cnt)", fontweight="bold")
        ax.set_xlabel("Jumlah Rental (cnt)")
        ax.set_ylabel("Frekuensi (hari)")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Baris 2: Suhu vs cnt & Rata-rata per Cuaca
    g3, g4 = st.columns(2)
    with g3:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for yr_lbl, color in [("2018", "#4C72B0"), ("2019", "#DD8452")]:
            sub = filtered[filtered["tahun"] == yr_lbl]
            if not sub.empty:
                ax.scatter(
                    sub["temp"], sub["cnt"], alpha=0.65, s=28, label=yr_lbl, color=color
                )
        if len(filtered) > 1 and filtered["temp"].nunique() > 1:
            z = np.polyfit(filtered["temp"], filtered["cnt"], 1)
            x_line = np.linspace(filtered["temp"].min(), filtered["temp"].max(), 100)
            ax.plot(
                x_line,
                np.polyval(z, x_line),
                color="#222222",
                linestyle="--",
                linewidth=1.6,
                label="Garis Tren",
            )
        ax.set_title("Hubungan Suhu (temp) vs Jumlah Rental", fontweight="bold")
        ax.set_xlabel("Suhu (°C)")
        ax.set_ylabel("Jumlah Rental (cnt)")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g4:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        weather_order = [1, 2, 3]
        w_means = (
            filtered.groupby("weathersit")["cnt"].mean().reindex(weather_order).dropna()
        )
        w_names = [WEATHER_LABELS[i].replace(" - ", "\n") for i in w_means.index]
        colors = ["#2A9D8F", "#E9C46A", "#E76F51"][: len(w_means)]
        bars = ax.bar(w_names, w_means.values, color=colors)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 90,
                f"{b.get_height():,.0f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title("Rata-rata Penyewaan per Kondisi Cuaca", fontweight="bold")
        ax.set_ylabel("Rata-rata Rental (cnt)")
        ax.set_ylim(0, max(w_means.values) * 1.18)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Baris 3: Season & Weekday (registered vs casual)
    g5, g6 = st.columns(2)
    with g5:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        s_means = filtered.groupby("season")["cnt"].mean().sort_index()
        s_names = [f"Season {i}" for i in s_means.index]
        s_colors = ["#457B9D", "#52B788", "#E76F51", "#F4A261"][: len(s_means)]
        bars = ax.bar(s_names, s_means.values, color=s_colors)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 90,
                f"{b.get_height():,.0f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title("Rata-rata Penyewaan per Musim", fontweight="bold")
        ax.set_ylabel("Rata-rata Rental (cnt)")
        ax.set_ylim(0, max(s_means.values) * 1.18)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g6:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        wd = (
            filtered.groupby("weekday")[["registered", "casual"]]
            .mean()
            .reindex(range(7))
            .fillna(0)
        )
        wd_labels = [WEEKDAY_LABELS[i][:3] for i in wd.index]
        ax.bar(wd_labels, wd["registered"], label="Registered", color="#4C72B0")
        ax.bar(
            wd_labels,
            wd["casual"],
            bottom=wd["registered"],
            label="Casual",
            color="#DD8452",
        )
        ax.set_title("Komposisi Registered vs Casual per Hari", fontweight="bold")
        ax.set_ylabel("Rata-rata Rental")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Baris 4: Heatmap Korelasi & Boxplot Outlier
    g7, g8 = st.columns(2)
    with g7:
        fig, ax = plt.subplots(figsize=(6.6, 5.0))
        corr_cols = [
            "cnt",
            "registered",
            "casual",
            "temp",
            "atemp",
            "yr",
            "hum",
            "windspeed",
            "weathersit",
        ]
        corr_mat = filtered[corr_cols].corr()
        sns.heatmap(
            corr_mat,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            ax=ax,
            annot_kws={"size": 8},
        )
        ax.set_title("Heatmap Korelasi Fitur Numerik", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g8:
        fig, ax = plt.subplots(figsize=(6.6, 5.0))
        outlier_cols = ["temp", "hum", "windspeed"]
        melted = filtered[outlier_cols].melt(var_name="Fitur", value_name="Nilai")
        sns.boxplot(x="Fitur", y="Nilai", data=melted, color="#90CAF9", ax=ax)
        ax.set_title("Deteksi Pencilan (Boxplot Fitur Cuaca)", fontweight="bold")
        ax.set_ylabel("Nilai (°C / % / Kecepatan)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ==========================================================
# HALAMAN 3: TRAINING & EVALUASI METRIK
# ==========================================================
elif page == "Training & Evaluasi Metrik":
    st.subheader("Skema Preprocessing & Pembagian Data")
    p1, p2, p3 = st.columns(3)
    p1.metric("Data Latih (Train)", f"{len(X_train)} hari", f"{100 - test_size_pct}%")
    p2.metric("Data Uji (Test)", f"{len(X_test)} hari", f"{test_size_pct}%")
    p3.metric("Model Terbaik", best_model_name, f"R² = {metrics_df.loc[0, 'R² Score']:.4f}")

    st.info(
        "Fitur yang digunakan (10 kolom): `season`, `yr`, `mnth`, `holiday`, `weekday`, "
        "`workingday`, `weathersit`, `temp`, `hum`, `windspeed`. "
        "Kolom yang dibuang: `instant`, `dteday`, `casual`, `registered` (mencegah leakage), "
        "dan `atemp` (menghindari multikolinearitas dengan `temp`). "
        "Encoding kategorikal dilakukan dengan `OneHotEncoder` di dalam `Pipeline`."
    )

    st.subheader("Perbandingan Metrik Evaluasi (Data Uji)")
    st.dataframe(metrics_df, hide_index=True)

    m1, m2 = st.columns(2)
    with m1:
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        plot_df = metrics_df.sort_values("R² Score", ascending=True)
        bars = ax.barh(plot_df["Model"], plot_df["R² Score"], color="#2A9D8F")
        for b in bars:
            ax.text(
                b.get_width() + 0.005,
                b.get_y() + b.get_height() / 2,
                f"{b.get_width():.4f}",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xlim(0, 1.05)
        ax.set_title("Perbandingan R² Score (Makin Tinggi Makin Baik)", fontweight="bold")
        ax.set_xlabel("R² Score")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with m2:
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        plot_df = metrics_df.sort_values("RMSE", ascending=False)
        bars = ax.barh(plot_df["Model"], plot_df["RMSE"], color="#E76F51")
        for b in bars:
            ax.text(
                b.get_width() + 10,
                b.get_y() + b.get_height() / 2,
                f"{b.get_width():.1f}",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xlim(0, plot_df["RMSE"].max() * 1.18)
        ax.set_title("Perbandingan RMSE (Makin Rendah Makin Baik)", fontweight="bold")
        ax.set_xlabel("RMSE (unit rental/hari)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Detail Diagnostik Model")
    chosen_model = st.selectbox(
        "Pilih model untuk dilihat diagnostiknya:",
        options=metrics_df["Model"].tolist(),
        index=0,
    )
    y_pred_sel = predictions[chosen_model]
    residuals = y_test.values - y_pred_sel

    d1, d2 = st.columns(2)
    with d1:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.scatter(y_test, y_pred_sel, alpha=0.65, color="#4C72B0", s=32)
        min_v = min(float(y_test.min()), float(y_pred_sel.min()))
        max_v = max(float(y_test.max()), float(y_pred_sel.max()))
        ax.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.8, label="Ideal (y = x)")
        ax.set_title(f"Aktual vs Prediksi — {chosen_model}", fontweight="bold")
        ax.set_xlabel("Nilai Aktual (cnt)")
        ax.set_ylabel("Nilai Prediksi")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with d2:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.scatter(y_pred_sel, residuals, alpha=0.65, color="#DD8452", s=32)
        ax.axhline(0, color="red", linestyle="--", linewidth=1.6)
        ax.set_title(f"Residual Plot — {chosen_model}", fontweight="bold")
        ax.set_xlabel("Nilai Prediksi")
        ax.set_ylabel("Residual (Aktual − Prediksi)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Feature Importance untuk model berbasis tree
    sel_pipe = fitted_models[chosen_model]
    sel_est = sel_pipe.named_steps["model"]
    if hasattr(sel_est, "feature_importances_"):
        st.subheader(f"Top 10 Fitur Paling Berpengaruh ({chosen_model})")
        feat_names = sel_pipe.named_steps["prep"].get_feature_names_out()
        fi_df = (
            pd.DataFrame(
                {
                    "Fitur": [get_readable_feature_name(f) for f in feat_names],
                    "Importance": sel_est.feature_importances_,
                }
            )
            .sort_values("Importance", ascending=False)
            .head(10)
        )

        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        fi_plot = fi_df.sort_values("Importance", ascending=True)
        ax.barh(fi_plot["Fitur"], fi_plot["Importance"], color="#457B9D")
        ax.set_title(f"Feature Importance — {chosen_model}", fontweight="bold")
        ax.set_xlabel("Tingkat Kepentingan")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.subheader("Top 10 Koefisien Terbesar (Linear Regression)")
        feat_names = sel_pipe.named_steps["prep"].get_feature_names_out()
        coef_df = (
            pd.DataFrame(
                {
                    "Fitur": [get_readable_feature_name(f) for f in feat_names],
                    "Koefisien": sel_est.coef_,
                    "Abs": np.abs(sel_est.coef_),
                }
            )
            .sort_values("Abs", ascending=False)
            .head(10)
        )
        st.dataframe(coef_df[["Fitur", "Koefisien"]].round(2), hide_index=True)

# ==========================================================
# HALAMAN 4: PREDIKSI INTERAKTIF
# ==========================================================
elif page == "Prediksi Interaktif":
    st.subheader("Simulasi Prediksi Jumlah Penyewaan Sepeda Harian")
    st.write(
        "Masukkan kondisi hari di bawah ini untuk memprediksi total penyewaan (`cnt`). "
        f"Secara default menggunakan **{best_model_name}** (R² tertinggi)."
    )

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            in_yr = st.selectbox(
                "Tahun", options=[0, 1], index=1, format_func=lambda x: YEAR_LABELS[x]
            )
            in_mnth = st.selectbox(
                "Bulan",
                options=list(range(1, 13)),
                index=8,
                format_func=lambda x: f"{x} - {MONTH_LABELS[x]}",
            )
            in_season = st.selectbox(
                "Musim",
                options=list(SEASON_LABELS.keys()),
                index=2,
                format_func=lambda x: SEASON_LABELS[x],
            )
            in_weekday = st.selectbox(
                "Hari",
                options=list(WEEKDAY_LABELS.keys()),
                index=3,
                format_func=lambda x: WEEKDAY_LABELS[x],
            )

        with col2:
            in_holiday = st.selectbox(
                "Hari Libur Nasional?",
                options=[0, 1],
                index=0,
                format_func=lambda x: "Tidak" if x == 0 else "Ya",
            )
            default_wd = 0 if (in_holiday == 1 or in_weekday in [0, 6]) else 1
            in_weathersit = st.selectbox(
                "Kondisi Cuaca",
                options=list(WEATHER_LABELS.keys()),
                index=0,
                format_func=lambda x: WEATHER_LABELS[x],
            )
            st.caption(
                f"Status `workingday` otomatis: **{'Hari Kerja' if default_wd == 1 else 'Akhir Pekan / Libur'}**"
            )
            selected_pred_model = st.selectbox(
                "Model Utama",
                options=metrics_df["Model"].tolist(),
                index=0,
            )

        with col3:
            in_temp = st.slider(
                "Suhu (°C)", min_value=2.0, max_value=36.0, value=24.0, step=0.5
            )
            in_hum = st.slider(
                "Kelembapan (%)", min_value=15.0, max_value=100.0, value=60.0, step=1.0
            )
            in_wind = st.slider(
                "Kecepatan Angin", min_value=1.0, max_value=35.0, value=12.0, step=0.5
            )

        submitted = st.form_submit_button("Prediksi Jumlah Rental", type="primary")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "season": in_season,
                    "yr": in_yr,
                    "mnth": in_mnth,
                    "holiday": in_holiday,
                    "weekday": in_weekday,
                    "workingday": 0 if (in_holiday == 1 or in_weekday in [0, 6]) else 1,
                    "weathersit": in_weathersit,
                    "temp": in_temp,
                    "hum": in_hum,
                    "windspeed": in_wind,
                }
            ]
        )

        comp_rows = []
        for m_name, m_pipe in fitted_models.items():
            pred_val = float(np.clip(m_pipe.predict(input_df)[0], 0, None))
            comp_rows.append({"Model": m_name, "Prediksi (unit/hari)": round(pred_val)})
        comp_df = pd.DataFrame(comp_rows)

        main_pred = int(
            comp_df.loc[
                comp_df["Model"] == selected_pred_model, "Prediksi (unit/hari)"
            ].values[0]
        )

        if main_pred >= 6000:
            demand_lbl = "Tinggi (Ramai)"
        elif main_pred >= 3500:
            demand_lbl = "Sedang"
        else:
            demand_lbl = "Rendah (Sepi)"

        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Estimasi Penyewaan", f"{main_pred:,} sepeda".replace(",", "."))
        r2.metric("Kategori Permintaan", demand_lbl)
        r3.metric("Model Utama", selected_pred_model)

        st.subheader("Perbandingan Prediksi Antar Model")
        c_tbl, c_plt = st.columns([1, 1.4])
        with c_tbl:
            st.dataframe(comp_df, hide_index=True)
        with c_plt:
            fig, ax = plt.subplots(figsize=(5.6, 3.2))
            colors = [
                "#2A9D8F" if m == selected_pred_model else "#8ECAE6"
                for m in comp_df["Model"]
            ]
            bars = ax.bar(comp_df["Model"], comp_df["Prediksi (unit/hari)"], color=colors)
            for b in bars:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 90,
                    f"{int(b.get_height()):,}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )
            ax.set_ylabel("Prediksi Rental / Hari")
            ax.set_ylim(0, max(comp_df["Prediksi (unit/hari)"].max(), 500) * 1.2)
            ax.tick_params(axis="x", labelsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
