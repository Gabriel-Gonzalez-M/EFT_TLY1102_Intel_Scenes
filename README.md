# Sistema de Clasificación Automática de Escenas Naturales mediante Redes Neuronales (EFT — TLY1102)

**Asignatura:** Técnicas Avanzadas de Machine Learning I (`TLY1102`)  
**Autores:** Gabriel González, Sebastián Cornejo   
**Metodología:** CRISP-DM  
**Video de presentación:** [Ver presentación en YouTube](https://youtu.be/4Umxy8TUADI)

---

## 1. Descripción del Problema de Negocio y Variante Propia

### 1.1 Problema de Negocio
Una plataforma digital de contenido turístico y banco fotográfico recibe diariamente miles de imágenes de paisajes y entornos urbanos sin etiquetar. El etiquetado manual es lento, costoso e inconsistente, afectando la indexación del catálogo y las búsquedas de los usuarios.  
Se requiere un **prototipo funcional de Deep Learning** capaz de recibir imágenes de entrada, procesarlas automáticamente y predecir su categoría entre 6 clases: `buildings`, `forest`, `glacier`, `mountain`, `sea` y `street`.

### 1.2 Declaración de Variante Propia
Para resguardar la autenticidad del desarrollo frente a soluciones estándar de internet, se definió la siguiente variante propia:
1. **Semilla propia única (`SEED = 25112026`):** Fijada transversalmente para la partición Train/Val (80%/20%) y la reproducibilidad de inicializadores y capas estocásticas.
2. **Contraste controlado de representación y preprocesamiento:** Evaluación directa sobre las mismas particiones entre representación vectorizada reducida (`64x64x3` para **MLP**) frente a representación tensorial nativa (`150x150x3` para **CNN Base** y **CNN Mejorada**).
3. **Auditoría focalizada en clases visualmente similares e interpretabilidad:** Análisis de errores y mapas de activación **Grad-CAM** sobre pares conflictivos (`mountain` / `glacier` / `sea` y `buildings` / `street`), junto con validación mediante prototipo de inferencia independiente.

---

## 2. Objetivos del Proyecto

* **Objetivo General:** Construir, validar y comparar un sistema reproducible de clasificación automática de imágenes basado en redes neuronales siguiendo la metodología CRISP-DM.
* **Objetivos Específicos:**
  1. Auditar la calidad, balanceo y dimensiones del conjunto de datos mediante un EDA reproducible.
  2. Construir un flujo de datos único (`Train / Val / Test`) con trazabilidad completa.
  3. Implementar y contrastar al menos dos enfoques de modelamiento (**MLP Base** vs **CNN Base** y **CNN Mejorada**).
  4. Diagnosticar el sobreajuste y aplicar técnicas de regularización evaluando su impacto en la generalización.
  5. Desplegar un prototipo funcional capaz de predecir la clase de imágenes de entrada y analizar sus limitaciones.

---

## 3. Definición de KPIs

| KPI | Meta Mínima | Justificación de Negocio | Estado Final (`CNN_Mejorada`) |
| :--- | :---: | :--- | :---: |
| **Accuracy en Test** | $\ge 80.0\%$ | Asegurar confiabilidad mínima para pre-etiquetado automático. | **CUMPLE (`85.50%`)** |
| **F1-Score Macro** | $\ge 0.80$ | Garantizar rendimiento equilibrado en las 6 categorías. | **CUMPLE (`0.8549`)** |
| **Eficiencia Paramétrica** | Reducción $\ge 50\%$ vs MLP | Reducir peso del modelo y costo de inferencia para despliegue ágil. | **CUMPLE (`-96.8%`: `424.006` params, `4.95 MB`)** |

---

## 4. Descripción de las Fuentes de Datos Utilizadas

* **Dataset:** *Intel Image Classification Dataset* (Kaggle: `puneet6060/intel-image-classification`).
* **Volumen Total Etiquetado:** **17.034 imágenes RGB** distribuidas en **6 clases**:
  * `seg_train`: **14.034 imágenes** (`buildings`: 2.191, `forest`: 2.271, `glacier`: 2.404, `mountain`: 2.512, `sea`: 2.274, `street`: 2.382).
  * `seg_test`: **3.000 imágenes** (`buildings`: 437, `forest`: 474, `glacier`: 553, `mountain`: 525, `sea`: 510, `street`: 501).
* **Automatización:** El notebook descarga el dataset automáticamente mediante `kagglehub` si no se encuentra presente en `./data/`.

---

## 5. Preparación y Análisis Exploratorio de Datos (EDA)

### 5.1 Hallazgos del EDA
* **Balanceo:** Las clases presentan una distribución equilibrada (~15.6% a ~17.9% por clase en `seg_train`), por lo que no se requieren técnicas artificiales de remuestreo.
* **Auditoría de Resoluciones:** Sobre una muestra de 1.200 imágenes de `seg_train`, se detectaron **9 variantes de resolución** (11 imágenes no miden `150x150x3`, presentando tamaños como `150x136`, `150x113` o `150x110`), justificando el redimensionamiento obligatorio en el pipeline.

![Distribución de Clases](images/outputs/eda_distribucion_clases.png)
![Muestras Representativas](images/outputs/eda_muestras_clases.png)

### 5.2 Preparación y Partición (`SEED = 25112026`)
* **División:** `seg_train` se dividió con `validation_split=0.2`, `shuffle=True` y `seed=25112026` en **11.228 imágenes de entrenamiento (80%)** y **2.806 de validación (20%)**, manteniendo `seg_test` (**3.000 imágenes**, `shuffle=False`) estrictamente aislado para la evaluación final.
* **Pipeline:** API `tf.data` con lotes `batch_size=32`, etiquetas `categorical` (one-hot), `.cache()` en RAM y `.prefetch(AUTOTUNE)`.
* **Normalización:** Capa `Rescaling(1./255)` integrada dentro de cada arquitectura. En el modelo **MLP**, se integra adicionalmente `Resizing(64, 64)` antes de `Flatten()` para evitar explosión dimensional sobre `67.500` entradas.

---

## 6. Metodología Utilizada (CRISP-DM)

El proyecto se estructuró íntegramente en las 6 fases de **CRISP-DM**:
1. **Comprensión del Negocio:** Definición del caso de uso, alcance, variante propia y KPIs.
2. **Comprensión de los Datos:** Conteos por clase, verificación de balanceo, auditoría de resoluciones e inspección visual.
3. **Preparación de los Datos:** Partición reproducible Train/Val/Test (`SEED = 25112026`), estandarización y pipeline `tf.data`.
4. **Modelado:** Desarrollo incremental de 3 modelos (`MLP_Base`, `CNN_Base`, `CNN_Mejorada`).
5. **Evaluación:** Contraste cuantitativo en Test, curvas de aprendizaje, matrices de confusión, análisis de errores aleatorios y explicabilidad **Grad-CAM**.
6. **Despliegue (Prototipo):** Carga independiente del artefacto `.keras` y predicción sobre nuevas imágenes de entrada.

---

## 7. Desarrollo de los Modelos de Aprendizaje Automático

1. **`MLP_Base` (`64x64x3`, `13.281.414` parámetros / `152.05 MB`):**
   * `Resizing(64, 64)` + `Rescaling(1./255)` + *Data Augmentation* leve + `Flatten(12.288)` + 4 bloques densos (`1024 → 512 → 256 → 128`) con inicialización `HeNormal`, `BatchNormalization`, `ReLU` y `Dropout` decreciente (`0.4 → 0.1`).
2. **`CNN_Base` (`150x150x3`, `5.402.566` parámetros / `61.87 MB`):**
   * 3 bloques `Conv2D` (`32 → 64 → 128` filtros `3x3`) + `MaxPooling2D` + `Flatten(41.472)` + `Dense(128)` + `Softmax(6)`, entrenada sin regularización avanzada para diagnosticar el comportamiento de sobreajuste.
3. **`CNN_Mejorada` (`150x150x3`, `424.006` parámetros / `4.95 MB`):**
   * Construida con la API Funcional de Keras: 4 bloques convolucionales (`32 → 64 → 128 → 256`), `BatchNormalization` por bloque, reemplazo de `Flatten` por `GlobalAveragePooling2D` y clasificador compacto regularizado.

---

## 8. Optimización de Hiperparámetros y Regularización

A partir del sobreajuste severo observado en `CNN_Base` (**24.56 puntos** de brecha entre `98.29%` en Train y `73.73%` en Test, debido a que el 98.3% de sus pesos se concentraban en `Flatten → Dense(128)`), se aplicaron las siguientes técnicas en **`CNN_Mejorada`**:
* **Data Augmentation en línea:** `RandomFlip("horizontal")`, `RandomRotation(0.05)` y `RandomZoom(0.1)` activos solo durante entrenamiento.
* **Batch Normalization:** Estabilización de gradientes tras cada capa convolucional.
* **GlobalAveragePooling2D:** Eliminó el cuello de botella de `5.3M` de parámetros de `Flatten`, reduciendo el modelo a `424.006` parámetros.
* **Regularización L2 (`1e-4`) + Dropout (`0.3`) + Label Smoothing (`0.05`):** Evita predicciones sobreconfiadas y memorización.
* **Callbacks adaptativos:** `ReduceLROnPlateau(factor=0.5, patience=4)` y `EarlyStopping(patience=10, restore_best_weights=True)` con `Adam(1e-3)`.

---

## 9. Evaluación de Resultados

### 9.1 Tabla Comparativa Maestra (Test: `n = 3.000`)

| Modelo | Parámetros | Peso (MB) | Tiempo (s) | Train Acc | Test Acc | Brecha | Precision Macro | Recall Macro | F1-Score Macro |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. MLP Base (64×64)** | 13.281.414 | 152.05 | 394.1 | 77.92% | 68.10% | 9.82 pts | 0.6803 | 0.6795 | 0.6786 |
| **2. CNN Base (150×150)** | 5.402.566 | 61.87 | 174.9 | 98.29% | 73.73% | 24.56 pts | 0.7509 | 0.7364 | 0.7360 |
| **3. CNN Mejorada (150×150)** | **424.006** | **4.95** | 854.4 | 90.62% | **85.50%** | **5.12 pts** | **0.8574** | **0.8577** | **0.8549** |

### 9.2 Desempeño por Clase (`CNN_Mejorada`)
* `forest`: F1 **0.9588** | `street`: F1 **0.8869** | `sea`: F1 **0.8515** | `buildings`: F1 **0.8456** | `glacier`: F1 **0.8284** | `mountain`: F1 **0.7583**.

![Curvas Comparativas](images/outputs/curvas_comparativas.png)
![Matrices de Confusión](images/outputs/matrices_confusion.png)

### 9.3 Análisis de Errores, Explicabilidad (Grad-CAM) y Prototipo
* **Confusiones dominantes:** La clase `mountain` presenta el mayor desafío (87 casos predichos como `glacier` y 66 como `sea` debido a nieve, roca y tonos azules compartidos), junto con confusiones mutuas entre `buildings` y `street` (42–47 casos).
* **Auditoría visual y Grad-CAM (`relu_4`):** Se verificó que la red atiende coherentemente las fachadas en `buildings`, el horizonte marino en `sea` y el corredor urbano en `street`. Además, se detectó **ruido de etiquetado en el dataset original** (ej. fauna en bosque etiquetada como `glacier`) y escenas multietiqueta (ej. cabaña sobre el mar).
* **Prototipo funcional:** El modelo guardado (`models/cnn_mejorada.keras`) clasificó muestras de prueba con **89.7% – 97.4% de confianza** y latencias de **~70–74 ms** por imagen tras la carga inicial.

![Auditoría de Errores](images/outputs/analisis_errores_aleatorio.png)
![Explicabilidad Grad-CAM](images/outputs/gradcam_explicabilidad.png)
![Prototipo Funcional](images/outputs/prototipo_predicciones.png)

---

## 10. Conclusiones, Limitaciones y Recomendaciones para el Negocio

### Conclusiones
* La **CNN Mejorada** superó todos los KPIs (`85.50%` Accuracy, `0.8549` F1 Macro), elevando en **+17.40 puntos** el desempeño del MLP Base (`68.10%`) con un **96.8% menos de parámetros** (`4.95 MB`).
* La combinación de `GlobalAveragePooling2D`, *Data Augmentation*, `BatchNormalization`, `L2` y `Callbacks` redujo el sobreajuste de **24.56 puntos** (`CNN_Base`) a **5.12 puntos**.

### Limitaciones y Recomendaciones
* **Limitaciones:** Ambigüedad en escenas multietiqueta (`buildings` + `street`, `buildings` + `sea`), solapamiento espectral entre `mountain` y `glacier`, y ruido puntual de etiquetas en el dataset de origen.
* **Recomendaciones para el Negocio:**
  1. Desplegar el modelo como **pre-etiquetador asistido**: aceptar automáticamente predicciones con confianza $\ge 80\%$ y derivar a revisión humana las de menor confianza (especialmente `mountain`/`glacier`).
  2. Evolucionar en una segunda fase hacia **Transfer Learning** (`MobileNetV2` / `EfficientNetB0`) o **etiquetado multietiqueta** para superar el 90% de exactitud.

---

## 11. Estructura del Proyecto y Reproducibilidad

```text
EFT_TLY1102_Intel_Scenes/
├── data/                        # Descarga automática vía kagglehub al ejecutar el notebook
├── notebooks/
│   └── EFT_TLY1102_GGonzalez_SCornejo.ipynb
├── models/
│   ├── mlp_base.keras
│   ├── cnn_base.keras
│   └── cnn_mejorada.keras
├── images/
│   ├── outputs/                 # Gráficos generados automáticamente
│   └── test_externas/           # Imágenes de entrada para el prototipo
└── README.md
```

**Instrucciones de ejecución:** Abrir `notebooks/EFT_TLY1102_GGonzalez_SCornejo.ipynb` en Google Colab (GPU T4 recomendada) o Jupyter local y ejecutar todas las celdas en orden (`Restart & Run All`). El notebook resuelve las rutas relativas y descarga los datos automáticamente sin modificaciones manuales.

---

## 12. Anexo de Trazabilidad

| Etapa / Iteración | Decisión Técnica / Cambio Aplicado | Justificación y Evidencia |
| :--- | :--- | :--- |
| **0. Autenticidad y Rutas** | Definición de `SEED = 25112026` y rutas relativas portables (sin dependencia de Drive). | Reproducibilidad total en Colab o local sin modificaciones manuales ni *warnings*. |
| **1. EDA y Pipeline** | Detección de 9 variantes de tamaño y unificación `tf.data` (`150x150x3`) 80/20/Test. | Garantiza que los 3 modelos entrenen y validen sobre exactamente las mismas imágenes. |
| **2. `MLP_Base`** | `Resizing(64x64)`, 4 bloques densos, `BatchNorm`, `Dropout`, `Label Smoothing`. | Techo representacional de **68.10%** (`13.28M` params) por pérdida de topología 2D. |
| **3. `CNN_Base`** | 3 bloques `Conv2D` (`150x150x3`) + `Flatten` sin regularización avanzada. | Alcanzó **73.73%**, pero evidenció **24.56 pts** de sobreajuste (98.29% Train). |
| **4. `CNN_Mejorada`** | 4 bloques (`32→64→128→256`) + `GAP` + `BatchNorm` + `Data Aug.` + `L2` + `Dropout` + `Callbacks`. | Subió a **85.50%** (`F1: 0.8549`), **424.006 params** y brecha reducida a **5.12 pts**. |
| **5. Explicabilidad y Prototipo** | Implementación de **Grad-CAM (`relu_4`)** e inferencia independiente desde `.keras`. | Confirmó foco espacial coherente y latencia ~70–74 ms sobre nuevas entradas. |
