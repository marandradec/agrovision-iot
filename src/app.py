"""
AgroVision Cacao — Evaluación en Vivo + Dashboard Sanitario Unificado (YOLOv11)

Estructura:
- Pestaña 1 (Principal):
    * Bloque superior: Evaluación de 1 foto o de un lote de fotos (con métricas detalladas y registro automático en CSV)
    * Bloque inferior: Dashboard Sanitario que se actualiza automáticamente tras cada predicción
- Pestaña 2: Validación técnica del modelo (curvas de entrenamiento y matrices de confusión)
"""
import os
import re
import io
import glob
import shutil
import tempfile
import importlib.util
from datetime import datetime

import torch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gradio as gr


# ───────────────────────── 1. CONFIGURACIÓN ─────────────────────────
def _primera_existente(rutas):
    return next((p for p in rutas if p and os.path.isdir(p)), None)


RUN_DIR = _primera_existente([
    os.environ.get("RUN_DIR", ""),
    "./models",
    "./results",
    "/content/drive/MyDrive/Proy_Niot2/proyecto_v2",
    ".",
]) or "."

MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(RUN_DIR, "weights", "best.pt"))
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join("models", "best.pt")

TEST_LOG = os.path.join(RUN_DIR, "reporte_test_gradio_geolocalizado.csv")
DEVICE = 0 if torch.cuda.is_available() else "cpu"

CAPTURAS_DIR = os.path.join(RUN_DIR, "capturas_gradio")
os.makedirs(CAPTURAS_DIR, exist_ok=True)

IMG_DIRS = [d for d in [
    os.environ.get("IMG_DIR", ""),
    CAPTURAS_DIR,
    "./data/valid/images",
    "./data/train/images",
] if d and os.path.isdir(d)]

EXPORT_DIR = os.path.join(tempfile.gettempdir(), "agrovision_exports")
os.makedirs(EXPORT_DIR, exist_ok=True)

COL_ENF, COL_SAN, COL_TOT = "Enfermas", "Sanas", "Total_Detectadas"
COL_PROP_ENF, COL_PROP_SAN = "Proporcion_Enfermas (%)", "Proporcion_Sanas (%)"
COL_CMAX_M, COL_CPROM_M = "Conf_Max_Monilia (%)", "Conf_Prom_Monilia (%)"
COL_CMAX_S = "Conf_Max_Sanas (%)"

C_ENF, C_SAN = "#E8590C", "#2F9E44"
UMBRAL_ALERTA, UMBRAL_CRITICO = 20.0, 45.0
CONF_DEFECTO = 0.658  # Umbral óptimo obtenido en validación
TODAS = "Todas"


# ───────────────────────── 2. GESTIÓN DE REPORTES CSV ─────────────────────────
def listar_reportes():
    rutas = sorted(glob.glob(os.path.join(RUN_DIR, "reporte_*.csv")), key=os.path.getmtime, reverse=True)
    return {os.path.basename(r): r for r in rutas}


def fecha_desde_nombre(nombre):
    """Extrae la fecha de captura desde el nombre del archivo (IMG_YYYYMMDD_... o epoch ms)."""
    n = str(nombre).split(".rf.")[0]
    for m in re.finditer(r"(20\d{2})(\d{2})(\d{2})", n):
        try:
            return datetime(int(m[1]), int(m[2]), int(m[3])).date()
        except ValueError:
            continue
    m = re.search(r"(?<!\d)(1[5-9]\d{11})(?!\d)", n)
    if m:
        return datetime.fromtimestamp(int(m[1]) / 1000).date()
    return pd.NaT


def cargar_reporte(nombre):
    ruta = listar_reportes().get(nombre)
    if not ruta or not os.path.exists(ruta):
        return None
    df = pd.read_csv(ruta, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    for c in (COL_ENF, COL_SAN, COL_TOT, COL_PROP_ENF, COL_PROP_SAN, COL_CMAX_M, COL_CPROM_M, COL_CMAX_S):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "Fecha_Hora" in df.columns:
        df["Fecha"] = pd.to_datetime(df["Fecha_Hora"], errors="coerce").dt.date
    elif "Imagen" in df.columns:
        df["Fecha"] = df["Imagen"].map(fecha_desde_nombre)
    else:
        df["Fecha"] = pd.NaT
    return df


def opciones_fecha(df):
    fechas = sorted({str(f) for f in df["Fecha"].dropna()}) if df is not None else []
    return [TODAS] + fechas


def filtrar(df, desde, hasta):
    if df is None or ((not desde or desde == TODAS) and (not hasta or hasta == TODAS)):
        return df
    f = df["Fecha"].map(lambda x: str(x) if pd.notna(x) else None)
    mask = f.notna()
    if desde and desde != TODAS:
        mask &= f >= desde
    if hasta and hasta != TODAS:
        mask &= f <= hasta
    return df[mask]


# ───────────────────────── 3. KPIs Y RECOMENDACIONES ─────────────────────────
def calcular_kpis(df):
    enf, san = int(df[COL_ENF].sum()), int(df[COL_SAN].sum())
    total = enf + san
    conf_m = (df[COL_CPROM_M] * df[COL_ENF]).sum() / enf if enf else np.nan
    conf_s = np.nan
    if COL_CMAX_S in df.columns:
        v = df.loc[df[COL_CMAX_S] > 0, COL_CMAX_S]
        conf_s = v.mean() if len(v) else np.nan
    return dict(
        imagenes=len(df), total=total, enf=enf, san=san,
        pct_enf=100 * enf / total if total else 0.0,
        pct_san=100 * san / total if total else 0.0,
        conf_m=conf_m, conf_s=conf_s, con_enf=int((df[COL_ENF] > 0).sum()),
        graves=int((df[COL_PROP_ENF] >= 75).sum()),
    )


def nivel_sanitario(pct):
    if pct >= UMBRAL_CRITICO:
        return "CRÍTICO", "#E03131"
    if pct >= UMBRAL_ALERTA:
        return "ALERTA", "#F59F00"
    return "CONTROLADO", C_SAN


def recomendaciones(k):
    nivel, _ = nivel_sanitario(k["pct_enf"])
    if k["total"] == 0:
        return nivel, ["No hay mazorcas detectadas en el periodo o lote seleccionado."]
    recs = {
        "CRÍTICO": [
            "Retirar y eliminar (enterrar o sacar de la parcela) las mazorcas enfermas con prioridad inmediata.",
            "Aumentar la frecuencia de recorridos de monitoreo y cosecha sanitaria (idealmente semanal).",
            "Revisar poda y regulación de sombra para mejorar ventilación y reducir humedad.",
            "Consultar con un ingeniero agrónomo si es necesario un plan de control adicional.",
        ],
        "ALERTA": [
            "Programar la remoción de mazorcas enfermas en los próximos recorridos.",
            "Reforzar el monitoreo en los lotes con mayor proporción de enfermas.",
            "Verificar drenaje, poda y aireación del cultivo.",
        ],
        "CONTROLADO": [
            "Mantener el monitoreo periódico y la cosecha oportuna de mazorcas maduras.",
            "Retirar de inmediato cualquier mazorca enferma aislada para evitar propagación.",
        ],
    }[nivel][:]
    if k["graves"]:
        recs.append(f"{k['graves']} foto(s) tienen 75% o más de mazorcas enfermas: revisar esos puntos primero.")
    if pd.notna(k["conf_m"]) and k["conf_m"] < 70:
        recs.append("La confianza promedio del modelo en monilia es baja (<70%): validar visualmente antes de actuar.")
    return nivel, recs


def md_recomendaciones(k):
    nivel, recs = recomendaciones(k)
    lista = "\n".join(f"- {r}" for r in recs)
    return (f"### Recomendaciones — Estado {nivel}\n{lista}\n\n"
            "<sub>Sugerencias generales automáticas basadas en el % de mazorcas enfermas; "
            "validar con un ingeniero agrónomo.</sub>")


def _fmt(v, suf="%"):
    return "—" if pd.isna(v) else f"{v:.1f}{suf}"


def html_kpis(k):
    estado, color = nivel_sanitario(k["pct_enf"])

    def card(t, v, sub="", borde="#495057"):
        return (f"<div style='flex:1;min-width:150px;padding:14px 16px;border-radius:10px;"
                f"background:#1f2023;color:#ffffff;border-left:5px solid {borde}'>"
                f"<div style='font-size:12px;color:#ced4da'>{t}</div>"
                f"<div style='font-size:26px;font-weight:700;line-height:1.2;color:#ffffff'>{v}</div>"
                f"<div style='font-size:11px;color:#adb5bd'>{sub}</div></div>")

    sub_s = "no disponible en este reporte" if pd.isna(k["conf_s"]) else "promedio de confianza máx."
    return ("<div style='display:flex;gap:12px;flex-wrap:wrap'>"
            + card("Total de mazorcas", f"{k['total']:,}", f"en {k['imagenes']} imágenes")
            + card("Sanas", _fmt(k["pct_san"]), f"{k['san']:,} mazorcas", C_SAN)
            + card("Enfermas (monilia)", _fmt(k["pct_enf"]), f"{k['enf']:,} mazorcas", C_ENF)
            + card("Confianza prom. Monilia", _fmt(k["conf_m"]), "ponderada por nº de enfermas")
            + card("Confianza máx. Sanas", _fmt(k["conf_s"]), sub_s)
            + card("Estado sanitario", estado, f"{k['con_enf']} de {k['imagenes']} fotos con monilia", color)
            + "</div>")


# ───────────────────────── 4. INFERENCIA ─────────────────────────
_modelo = None


def modelo_disponible():
    return os.path.exists(MODEL_PATH) and importlib.util.find_spec("ultralytics") is not None


def get_modelo():
    global _modelo
    if _modelo is None:
        from ultralytics import YOLO
        _modelo = YOLO(MODEL_PATH)
    return _modelo


if __name__ == "__main__":
    print("Para ejecutar la interfaz completa de Gradio, abre src/app.py y configura RUN_DIR / MODEL_PATH.")
