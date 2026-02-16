import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
from PIL import Image

#Configuración de la pagina
st.set_page_config(page_title="Clasificación de Residuos", layout="centered")

st.title("Clasificación de Residuos")
st.write("Sube una imagen de un residuo para clasificarlo en una de las siguientes categorías: cartón, vidrio, metal, papel, plástico o basura.")

#Cargado del modelo entrenado
def load_model():
    return tf.keras.models.load_model('residuos_model.h5')

model = load_model()

CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
IMG_SIZE = 224

#Subida de imagen
uploaded_file = st.file_uploader("Elige una imagen...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    #Mostrar la imagen subida
    image = Image.open(uploaded_file)
    st.image(image, caption='Imagen subida', use_container_width=True)

    #Preprocesamiento de la imagen
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    #Prediccion
    prediction = model.predict(img_array)[0]
    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = float(np.max(prediction))

    st.subheader("Resultado:")
    st.write(f"**Clase Predicha:** {predicted_class}")
    st.write(f"**Confianza:** {confidence*100:.2f}%")
    
    # Crear DataFrame con nombres de clase
    df = pd.DataFrame({
        "Clase": CLASS_NAMES,
        "Probabilidad": prediction
    })

    df = df.set_index("Clase")

    st.subheader("Probabilidades por Clase")
    st.bar_chart(df)