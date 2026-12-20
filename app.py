from __future__ import annotations

import io
import os
import traceback
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, KFold
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

app = Flask(__name__)

MATCH_KEYS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
    "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]
TARGETS = ["G3_mat", "G3_por"]
PREVIOUS_GRADES = ["G1_mat", "G2_mat", "G1_por", "G2_por"]
RF_GRID = {
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 3, 5],
    "max_features": ["sqrt", 0.33, 1.0],
}


def read_csv_upload(file_storage: Any, label: str) -> pd.DataFrame:
    if not file_storage or not file_storage.filename:
        raise ValueError(f"File {label} belum dipilih.")
    raw = file_storage.read()
    if not raw:
        raise ValueError(f"File {label} kosong.")
    try:
        return pd.read_csv(io.BytesIO(raw), sep=";")
    except Exception as exc:
        raise ValueError(
            f"File {label} tidak berhasil dibaca. Pastikan format CSV memakai pemisah titik koma (;)."
        ) from exc


def build_group_ids(merged: pd.DataFrame) -> pd.Series:
    # Meniru proses pengelompokan identitas silang dari notebook asli.
    group = merged["im"].copy()
    for _ in range(10):
        group = group.groupby(merged["ip"]).transform("min")
        group = group.groupby(merged["im"]).transform("min")
    return group


def make_cv(groups_train: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups_train)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for seed in range(3):
        splitter = KFold(n_splits=5, shuffle=True, random_state=seed)
        for _, valid_group_indices in splitter.split(unique_groups):
            validation_groups = unique_groups[valid_group_indices]
            is_validation = np.isin(groups_train, validation_groups)
            splits.append((np.where(~is_validation)[0], np.where(is_validation)[0]))
    return splits


def metric_row(y_true: pd.Series, prediction: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "mae": float(mean_absolute_error(y_true, prediction)),
        "r2": float(r2_score(y_true, prediction)),
    }


def run_analysis(mat: pd.DataFrame, por: pd.DataFrame) -> dict[str, Any]:
    missing_mat = [column for column in MATCH_KEYS + ["G1", "G2", "G3"] if column not in mat.columns]
    missing_por = [column for column in MATCH_KEYS + ["G1", "G2", "G3"] if column not in por.columns]
    if missing_mat or missing_por:
        raise ValueError(
            "Kolom dataset tidak sesuai. Pastikan kedua file adalah Student Performance dari UCI. "
            f"Kolom kurang di Matematika: {missing_mat or '-'}; Portugis: {missing_por or '-'}"
        )

    mat = mat.copy()
    por = por.copy()
    mat["im"] = mat.index
    por["ip"] = por.index
    merged = mat.merge(por, on=MATCH_KEYS, suffixes=("_mat", "_por"))
    if len(merged) < 50:
        raise ValueError(
            f"Hasil penggabungan hanya {len(merged)} baris. Periksa apakah kedua dataset benar dan berasal dari versi yang sesuai."
        )

    groups = build_group_ids(merged)
    x = pd.get_dummies(merged.drop(columns=TARGETS + ["im", "ip"]), drop_first=True, dtype=float)
    y = merged[TARGETS].astype(float)

    if x.empty or x.shape[1] == 0:
        raise ValueError("Tidak ada fitur prediktor yang dapat digunakan setelah preprocessing.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_indices, test_indices = next(splitter.split(x, y, groups))
    groups_train = groups.iloc[train_indices].to_numpy()
    cv_splits = make_cv(groups_train)

    scenarios = {
        "A": x.astype(float),
        "B": x.drop(columns=PREVIOUS_GRADES, errors="ignore").astype(float),
    }
    results: list[dict[str, Any]] = []
    feature_importance: dict[str, list[dict[str, Any]]] = {}
    best_parameters: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Any] = {}

    for scenario_name, scenario_x in scenarios.items():
        scenario_x = scenario_x.loc[:, scenario_x.iloc[train_indices].std() > 0]
        if scenario_x.shape[1] == 0:
            raise ValueError(f"Skenario {scenario_name} tidak memiliki fitur yang bervariasi.")

        search_model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1)
        search = GridSearchCV(
            estimator=search_model,
            param_grid=RF_GRID,
            cv=cv_splits,
            n_jobs=-1,
            scoring="neg_root_mean_squared_error",
            refit=True,
        )
        search.fit(scenario_x.iloc[train_indices], y.iloc[train_indices])
        best_parameters[scenario_name] = search.best_params_
        rf_prediction = search.predict(scenario_x.iloc[test_indices])
        trained_models[(scenario_name, "Random Forest")] = search.best_estimator_

        importance = pd.Series(search.best_estimator_.feature_importances_, index=scenario_x.columns)
        top_features = importance.nlargest(10).sort_values()
        feature_importance[scenario_name] = [
            {"name": str(name), "value": float(value), "width": max(2, float(value) * 100)}
            for name, value in top_features.items()
        ]

        linear_model = LinearRegression()
        linear_model.fit(scenario_x.iloc[train_indices], y.iloc[train_indices])
        linear_prediction = linear_model.predict(scenario_x.iloc[test_indices])
        trained_models[(scenario_name, "Regresi Linier")] = linear_model

        for model_name, prediction in [
            ("Regresi Linier", linear_prediction),
            ("Random Forest", rf_prediction),
        ]:
            for target_index, target_name in enumerate(TARGETS):
                values = metric_row(y[target_name].iloc[test_indices], prediction[:, target_index])
                results.append({
                    "scenario": scenario_name,
                    "scenario_label": "A · Dengan G1 & G2" if scenario_name == "A" else "B · Tanpa G1 & G2",
                    "model": model_name,
                    "target": "Matematika" if target_name == "G3_mat" else "Bahasa Portugis",
                    **values,
                })

    # Uji asumsi OLS dilakukan pada data training, sesuai notebook.
    assumption_rows: list[dict[str, Any]] = []
    residuals: dict[tuple[str, str], np.ndarray] = {}
    vif_rows: list[dict[str, Any]] = []
    residual_correlations: list[dict[str, Any]] = []

    for scenario_name, scenario_x in scenarios.items():
        scenario_x = scenario_x.loc[:, scenario_x.iloc[train_indices].std() > 0]
        x_train = sm.add_constant(scenario_x.iloc[train_indices], has_constant="add")
        for target_name in TARGETS:
            ols_result = sm.OLS(y[target_name].iloc[train_indices], x_train).fit()
            residual = ols_result.resid
            residuals[(scenario_name, target_name)] = residual.to_numpy()
            cooks = OLSInfluence(ols_result).cooks_distance[0]
            assumption_rows.append({
                "scenario": scenario_name,
                "target": "Matematika" if target_name == "G3_mat" else "Bahasa Portugis",
                "shapiro_p": float(stats.shapiro(residual).pvalue),
                "bp_p": float(het_breuschpagan(residual, x_train)[1]),
                "dw": float(durbin_watson(residual)),
                "cook_count": int((cooks > 4 / len(residual)).sum()),
            })

        vif_x = sm.add_constant(scenario_x.iloc[train_indices], has_constant="add")
        if vif_x.shape[1] > 1:
            vif_values = []
            for index in range(1, vif_x.shape[1]):
                try:
                    value = float(variance_inflation_factor(vif_x.to_numpy(), index))
                except Exception:
                    value = float("nan")
                if np.isfinite(value):
                    vif_values.append((str(vif_x.columns[index]), value))
            for name, value in sorted(vif_values, key=lambda item: item[1], reverse=True)[:5]:
                vif_rows.append({"scenario": scenario_name, "feature": name, "vif": value})

        correlation, p_value = stats.pearsonr(
            residuals[(scenario_name, "G3_mat")],
            residuals[(scenario_name, "G3_por")],
        )
        residual_correlations.append({
            "scenario": scenario_name,
            "correlation": float(correlation),
            "p_value": float(p_value),
        })

    # Rule-Based Decision System: pilih model berdasarkan R² tertinggi.
    # Jika R² sama, gunakan RMSE terendah lalu MAE terendah sebagai tie-breaker.
    conclusions: list[dict[str, str]] = []
    for scenario_name in ("A", "B"):
        scenario_label = "Dengan nilai sebelumnya (G1 dan G2)" if scenario_name == "A" else "Tanpa nilai sebelumnya (G1 dan G2)"
        for target_label in ("Matematika", "Bahasa Portugis"):
            candidates = [row for row in results if row["scenario"] == scenario_name and row["target"] == target_label]
            winner = sorted(candidates, key=lambda row: (-row["r2"], row["rmse"], row["mae"]))[0]
            other = next(row for row in candidates if row is not winner)
            if winner["r2"] > other["r2"]:
                reason = f"memiliki R² lebih tinggi ({winner['r2']:.3f} dibanding {other['r2']:.3f})"
            elif winner["rmse"] < other["rmse"]:
                reason = f"memiliki R² sama, tetapi RMSE lebih rendah ({winner['rmse']:.3f})"
            else:
                reason = f"memiliki R² dan RMSE setara, dengan MAE lebih rendah ({winner['mae']:.3f})"
            conclusions.append({
                "scenario": scenario_name,
                "scenario_label": scenario_label,
                "target": target_label,
                "winner": winner["model"],
                "reason": reason,
                "paragraph": (
                    f"Pada prediksi nilai akhir {target_label} untuk skenario {scenario_label.lower()}, "
                    f"{winner['model']} menjadi model dengan hasil evaluasi terbaik karena {reason}. "
                    f"Nilai RMSE sebesar {winner['rmse']:.3f} dan MAE sebesar {winner['mae']:.3f}."
                ),
            })

    return {
        "merged_rows": len(merged),
        "feature_count_a": int(scenarios["A"].shape[1]),
        "feature_count_b": int(scenarios["B"].shape[1]),
        "train_count": len(train_indices),
        "test_count": len(test_indices),
        "results": results,
        "conclusions": conclusions,
        "feature_importance": feature_importance,
        "best_parameters": best_parameters,
        "assumptions": assumption_rows,
        "vif": vif_rows,
        "residual_correlations": residual_correlations,
        "notes": [
            "Hasil dihitung ulang dari file CSV yang diunggah, bukan angka contoh yang ditulis tetap di website.",
            "Grid Search Random Forest mencoba 27 kombinasi parameter dengan 15 fold validasi; proses dapat memerlukan beberapa menit.",
            "Uji asumsi OLS diterapkan pada data training. Nilai p di bawah 0,05 menunjukkan indikasi pelanggaran asumsi terkait.",
        ],
    }


@app.get("/")
def index():
    return render_template("index.html", result=None, error=None)


@app.post("/analisis")
def analyze():
    try:
        # Dataset sudah disertakan di folder data; tidak perlu upload manual.
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        math_path = os.path.join(data_dir, "student-mat.csv")
        portuguese_path = os.path.join(data_dir, "student-por.csv")
        if not (os.path.isfile(math_path) and os.path.isfile(portuguese_path)):
            raise ValueError("Dataset bawaan tidak ditemukan. Pastikan folder data ikut diekstrak bersama aplikasi.")
        math_data = pd.read_csv(math_path, sep=";")
        portuguese_data = pd.read_csv(portuguese_path, sep=";")
        result = run_analysis(math_data, portuguese_data)
        return render_template("index.html", result=result, error=None)
    except Exception as exc:
        app.logger.exception("Analisis gagal")
        message = str(exc) if isinstance(exc, ValueError) else (
            "Analisis gagal dijalankan. Periksa instalasi library. Lihat pesan error di terminal untuk detail."
        )
        return render_template("index.html", result=None, error=message), 400

@app.errorhandler(413)
def file_too_large(_error):
    return render_template(
        "index.html", result=None,
        error="Ukuran file terlalu besar. Maksimum total upload adalah 32 MB.",
    ), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
