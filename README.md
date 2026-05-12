# FSS-CNN

Predicción de temperatura a partir de patrones speckle de FSS usando una CNN de regresión.

Este repo toma imágenes TIFF de speckle, extrae la temperatura desde el nombre del archivo y entrena un modelo para estimar esa temperatura de forma reproducible. Las notebooks originales siguen disponibles, pero el flujo recomendado ahora está en `scripts/` y `fss_cnn/`.

![Regression result](figures/Reg3.png)

## Por qué es útil

- Carga los TIFF en orden estable, así los índices y splits son reproducibles.
- Usa el mismo preprocesamiento en entrenamiento y predicción.
- Reporta métricas de regresión reales: MAE, RMSE, MSE, error máximo y R2.
- Incluye scripts, tests, CI y empaquetado básico para salir del modo "solo notebook".

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
git lfs pull
```

Los modelos, pesos e imágenes TIFF se manejan con Git LFS. Si `model.h5` aparece como un archivo de texto pequeño que empieza por `version https://git-lfs.github.com/spec/v1`, falta ejecutar `git lfs pull`.

## Entrenar

```bash
python scripts/train.py --data-dir dataset --epochs 300 --model-out artifacts/model.keras
```

Prueba rápida de desarrollo:

```bash
python scripts/train.py --data-dir dataset --epochs 1 --limit 16 --model-out artifacts/smoke.keras
```

## Predecir

Por índice del dataset ordenado:

```bash
python scripts/predict.py --data-dir dataset --model artifacts/model.keras --index 40
```

Con pesos existentes:

```bash
python scripts/predict.py --data-dir dataset --weights weights.h5 --index 40
```

## Desarrollo

Para correr tests sin instalar TensorFlow:

```bash
pip install -e ".[test]"
python -m pytest -q
```

## Estructura

```text
fss_cnn/        Código reusable: datos, modelo y artefactos
scripts/        Entrenamiento y predicción por CLI
tests/          Tests de parsing y preprocesamiento
dataset/        Specklegrams TIFF
figures/        Resultados visuales del entrenamiento
```

## Notas

- La etiqueta se extrae del valor de temperatura después de `mm_` en el nombre del TIFF.
- El preprocesamiento convierte a escala de grises, redimensiona a `126x126`, normaliza a `[0, 1]` y replica a 3 canales.
- El formato recomendado para nuevos modelos es `.keras`; los `.h5` heredados se conservan por compatibilidad.
