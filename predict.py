import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

#Clases
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

IMG_SIZE = 224

#Cargado del modelo entrenado
model = tf.keras.models.load_model('residuos_model.h5')

def predict_image(img_path):
    #Carga y preprocesamiento de la imagen
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Agrega una dimensión para el batch
    img_array /= 255.0  # Normaliza la imagen

    #Prediccion
    predictions = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = np.max(predictions)

    return predicted_class, confidence