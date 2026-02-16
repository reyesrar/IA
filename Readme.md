# Deteccion y Clasificacion de Residuos con IA y Vision Artificial

Este proyecto implementa un sistema de clasificación automática de residuos utilizando técnicas de Deep Learning y Transfer Learning.

El modelo fue entrenado sobre el dataset TrashNet y permite clasificar imágenes en seis categorías:

- Cardboard (Cartón)
- Glass (Vidrio)
- Metal
- Paper (Papel)
- Plastic (Plástico)
- Trash (Basura general)

## Modelo

Transfer Learning con MobileNetV2 preentrenado en ImageNet como extractor de caracteristicas

## Resultados Obtenidos

- Precision en entrenamiento: 94.6%
- Precision en test: 78.5%

## Estructura

- train.py → Entrenamiento del modelo
- model.py → Arquitectura del modelo
- preprocessing.py → Preprocesamiento y división de datos
- app.py → Interfaz con Streamlit
- modelo_residuos.h5 → Modelo entrenado
- informe.pdf → Documento final del proyecto

## Uso

Una vez clonado el reporsitorio y desde terminal

```bash
python venv/bin/activate #python venv/Script/activate para Windows
```

Se recomienda una version anterior a python 3.14 debido a que ciertas librerias no son compatibles por el momento

installar dependencias:

```bash
pip install -r requirements.txt
```

ejecutar:

```bash
streamlit run app.py
```

## Dataset

El dataset TrashNet fue descargado en local y, debido a su tamano, no fue incluido entre los archivos del repositorio.

## Ejemplos de imagenes clasificadas

![Papel] (images/paper_example.png)
![Carton] (images/cardboard_example.png)
![Vidrio] (images/glass_example.png)
![Metal] (images/metal_example.png)
![Plastico] (images/plastic_example.png)
![Basura] (images/trash_example.png)
