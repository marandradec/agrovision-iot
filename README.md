# AgroVision Cacao — Detección Temprana de Monilia (YOLOv11 + IoT)

Sistema de visión por computador e IoT para la detección temprana de **moniliasis** (*Moniliophthora roreri*) en mazorcas de cacao, diseñado para apoyar la poda sanitaria oportuna y reducir pérdidas de cosecha en pequeños productores.

## Equipo
- **María Andrade**
- **Xiomara Velásquez**
- **Byron Guale**
- **Valeria Pérez**

## Problema y Objetivo
La moniliasis destruye entre el **30% y 80%** de la cosecha de cacao cuando se detecta manualmente de forma tardía. **AgroVision Cacao** automatiza la identificación en campo mediante estaciones de monitoreo IoT y un modelo **YOLOv11s**, generando alertas y reportes sanitarios a través de un dashboard interactivo en **Gradio**.

## Estructura del Repositorio

```text
agrovision-cacao/
├── config/
│   └── data.yaml                 # Configuración de clases y rutas del dataset (Roboflow)
├── data/                         # Dataset local (ignorado en Git por tamaño)
├── docs/
│   └── Presentacion_Pitch.pdf    # Presentación del pitch del proyecto
├── models/                       # Pesos entrenados (best.pt / last.pt - ignorados en Git)
├── notebooks/
│   └── entrenamiento_y_gradio.ipynb  # Notebook completo de Colab (entrenamiento, métricas y Gradio)
├── results/
│   ├── figures/                  # Gráficos de métricas, curvas y matriz de confusión
│   └── metrics/                  # Tablas CSV y JSON con resultados de validación
├── src/
│   └── app.py                    # Aplicación web unificada en Gradio (inferencia + dashboard)
├── .gitignore
├── requirements.txt
└── README.md
```

## Resultados del Modelo (YOLOv11s)
Entrenamiento realizado en Google Colab (GPU Tesla T4, 80 épocas, `imgsz=520` ajustado a `544`, `batch=16`).

### Validación con umbral óptimo (`conf = 0.658`)
| Categoría | Accuracy | Recall | Precision | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| **Global** | 69.2% | 76.7% | 84.2% | 80.3% |

*(Consulta los gráficos detallados por clase y la matriz de confusión en `results/figures/` y `results/metrics/`).*

## Propuesta IoT (Costo estimado: $74 por estación)
- **ESP32-CAM con panel solar:** 1 captura diaria con buena iluminación.
- **RTC DS3231 con interruptor:** Gestión energética entre ciclos para ahorro de batería.
- **Respaldo en microSD:** Almacenamiento local (`CAMXX_AAAAMMDD.jpg`) y registro de voltaje.
- **Módulo celular 4G:** Envío programado de imágenes hacia el pipeline de inferencia.

## Pesos del Modelo (YOLOv11)

Los pesos entrenados de **AgroVision Cacao** (`run_v2`) se alojan en Google Drive para mantener el repositorio ligero:

- **Modelo principal (`best.pt`):** [Descargar `best.pt` desde Google Drive](https://drive.google.com/file/d/1hEL5DUaMdoWNtNbOIYinezHNl8t9h-4z/view?usp=sharing)
- **Último checkpoint (`last.pt`):** [Descargar `last.pt` desde Google Drive](https://drive.google.com/file/d/1DPZgvLE-B_2VXj1_bobkyySCrOGHYHtn/view?usp=sharing)

### Ubicación esperada en el proyecto
1. Descarga `best.pt`.
2. Colócalo en la carpeta `models/` (`models/best.pt`).
3. Ejecuta el dashboard (`python src/app.py`) o el notebook de inferencia.

## Cómo ejecutar localmente

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/tu-usuario/agrovision-cacao.git
   cd agrovision-cacao
   ```

2. **Crear entorno virtual e instalar dependencias:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/Mac:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Colocar los pesos del modelo:**
   Descarga [`best.pt`](https://drive.google.com/file/d/1hEL5DUaMdoWNtNbOIYinezHNl8t9h-4z/view?usp=sharing) desde Google Drive y ubícalo en `models/best.pt`.

4. **Ejecutar el Dashboard en Gradio:**
   ```bash
   python src/app.py
   ```

## 📄 Licencia y Dataset
- **Dataset:** `adm_niot` (v1) en [Roboflow Universe](https://universe.roboflow.com/byrons-workspace-him8c/adm_niot/dataset/1) — Licencia **CC BY 4.0**.
- **Clases:** `['Enfermas', 'Sanas']` (`nc: 2`).
