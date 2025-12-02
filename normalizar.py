
import json
import math
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from typing import Optional, Dict, Any
import re


RUTA_JSON = "datos_u2.json"
VIDEO_PATH = None
METROS_POR_PIXEL = 0.05    
NORMALIZACION = "minmax"   
CONF_LOW_THRESHOLD = 0.4
PREDICTION_ERROR_THRESH_METROS = 2.0
SAMPLE_FRAMES_PER_ID = 5
OUTPUT_DIR = "u2_outputs"



def cargar_json_arreglado(path):
    """Corrige errores comunes de JSON y lo carga correctamente."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    # quitar BOM
    raw = raw.lstrip("\ufeff")

    raw = re.sub(r",\s*([\]}])", r"\1", raw)

    raw = re.sub(r"//.*", "", raw)

    try:
        data = json.loads(raw)
        return data
    except json.JSONDecodeError as e:
        print("❌ ERROR JSON en línea:", e)
        print("Revisa el archivo, está mal formado.")
        raise e



def cargar_json(ruta: str) -> pd.DataFrame:
    data = cargar_json_arreglado(ruta)
    df = pd.DataFrame(data)

    campos = ["frame", "timestamp", "id", "x", "y", "vx", "vy", "confianza", "clase"]
    for c in campos:
        if c not in df.columns:
            df[c] = np.nan

    return df


def validar_dataframe_basico(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "n_rows": int(len(df)),
        "n_ids": int(df["id"].nunique()),
        "frames_min_max": (int(df["frame"].min()), int(df["frame"].max())),
        "conf_mean": float(df["confianza"].mean()),
        "conf_std": float(df["confianza"].std()),
        "pct_conf_baja": float((df["confianza"] < CONF_LOW_THRESHOLD).mean()),
        "counts_por_clase": df["clase"].value_counts().to_dict(),
    }



def calcular_desplazamientos(df, mpp):
    df = df.sort_values(["id", "frame"]).reset_index(drop=True)

    df["dx_px"] = df.groupby("id")["x"].diff().fillna(0.0)
    df["dy_px"] = df.groupby("id")["y"].diff().fillna(0.0)

    df["dx_m"] = df["dx_px"] * mpp
    df["dy_m"] = df["dy_px"] * mpp

    # velocidad en metros/frame (NO dividir entre dt)
    df["vel_m_per_frame"] = np.sqrt(df["dx_m"]**2 + df["dy_m"]**2)

    return df


def calcular_prediccion_error(df, mpp):
    df["x_m"] = df["x"] * mpp
    df["y_m"] = df["y"] * mpp

    df["vx_m"] = df["vx"] * mpp
    df["vy_m"] = df["vy"] * mpp

    df["x_prev"] = df.groupby("id")["x_m"].shift(1)
    df["y_prev"] = df.groupby("id")["y_m"].shift(1)
    df["vx_prev"] = df.groupby("id")["vx_m"].shift(1)
    df["vy_prev"] = df.groupby("id")["vy_m"].shift(1)

    df["x_pred"] = df["x_prev"] + df["vx_prev"].fillna(0)
    df["y_pred"] = df["y_prev"] + df["vy_prev"].fillna(0)

    df["pred_error_m"] = np.sqrt((df["x_m"] - df["x_pred"])**2 +
                                 (df["y_m"] - df["y_pred"])**2)

    df["pred_error_m"] = df["pred_error_m"].fillna(0)

    return df


def resumen_error_por_id(df):
    g = df.groupby("id")["pred_error_m"]
    res = g.agg(["mean", "std", "max", "count"]).reset_index()
    res = res.rename(columns={
        "mean": "pred_error_mean_m",
        "std": "pred_error_std_m",
        "max": "pred_error_max_m",
    })
    res["pct_error_alto"] = df.groupby("id")["pred_error_m"] \
                                .apply(lambda s: (s > PREDICTION_ERROR_THRESH_METROS).mean()) \
                                .values
    return res


#  NORMALIZACIÓN
def normalizar_dataframe(df, metodo="minmax"):
    df = df.copy()
    cols = ["x_m", "y_m", "dx_m", "dy_m", "vel_m_per_frame", "pred_error_m"]

    if metodo == "minmax":
        for c in cols:
            mn = df[c].min()
            mx = df[c].max()
            df[c + "_norm"] = 0 if mx == mn else (df[c] - mn) / (mx - mn)

    elif metodo == "zscore":
        for c in cols:
            mu = df[c].mean()
            sd = df[c].std()
            df[c + "_norm"] = 0 if sd == 0 else (df[c] - mu) / sd

    return df


#  MÉTRICAS YOLO
def calcular_metricas_yolo(df):
    metrics = {
        "conf_mean_global": float(df["confianza"].mean()),
        "conf_std_global": float(df["confianza"].std()),
        "pct_baja_conf": float((df["confianza"] < CONF_LOW_THRESHOLD).mean()),
        "por_id": {}
    }

    g = df.groupby("id")["confianza"].agg(["mean", "std", "count"])
    for idx, row in g.iterrows():
        metrics["por_id"][int(idx)] = {
            "conf_mean": float(row["mean"]),
            "conf_std": float(row["std"]),
            "n_obs": int(row["count"])
        }

    return metrics



#  MÉTRICA COMPUESTA
def construir_metricas_compuestas(yolo_metrics, error_df):
    comp = {}

    max_err = error_df["pred_error_mean_m"].max() + 1e-6
    error_df["pred_norm"] = 1 - (error_df["pred_error_mean_m"] / max_err)

    for _, row in error_df.iterrows():
        iid = int(row["id"])
        conf = yolo_metrics["por_id"].get(iid, {}).get("conf_mean", 
                                                       yolo_metrics["conf_mean_global"])
        pred = float(row["pred_norm"])

        comp[iid] = {
            "conf": conf,
            "pred_norm": pred,
            "score": float(conf * pred)
        }
    return comp


#  MAIN
def main():
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    print("Cargando JSON...")
    df = cargar_json(RUTA_JSON)

    print("Validando estructura...")
    v_basic = validar_dataframe_basico(df)

    print("Calculando desplazamientos...")
    df = calcular_desplazamientos(df, METROS_POR_PIXEL)

    print("Error de predicción...")
    df = calcular_prediccion_error(df, METROS_POR_PIXEL)

    print("Resumen error por ID...")
    err_res = resumen_error_por_id(df)

    print("Métricas YOLO...")
    yolo_metrics = calcular_metricas_yolo(df)

    print("Normalizando...")
    dfn = normalizar_dataframe(df, NORMALIZACION)

    print("Métricas compuestas...")
    comp = construir_metricas_compuestas(yolo_metrics, err_res)

    # --------- SALIDAS ----------------
    dfn.to_json(f"{OUTPUT_DIR}/datos_u2_normalized.json",
                orient="records", indent=2)

    err_res.to_csv(f"{OUTPUT_DIR}/resumen_por_id.csv", index=False)

    with open(f"{OUTPUT_DIR}/metrics_report.json", "w", encoding="utf8") as f:
        json.dump({
            "validacion_basica": v_basic,
            "yolo": yolo_metrics,
            "error_global_mean_m": float(df["pred_error_m"].mean()),
            "error_global_max_m": float(df["pred_error_m"].max()),
            "composite_per_id": comp,
            "normalizacion": NORMALIZACION
        }, f, indent=2, ensure_ascii=False)

    print("\n✅ PROCESAMIENTO COMPLETO")
    print("Generado:")
    print(" - datos_u2_normalized.json")
    print(" - resumen_por_id.csv")
    print(" - metrics_report.json")


if __name__ == "__main__":
    main()
