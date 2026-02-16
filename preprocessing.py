from tensorflow.keras.preprocessing.image import ImageDataGenerator

#Parametros
IMG_SIZE = 224
BATCH_SIZE = 32
DATASET_PATH = 'dataset/'

def preprocess_data():
    
    #Generador de datos con aumento de datos para el conjunto de entrenamiento
    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    #Dataset de entrenamiento
    train_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    #Dataset de testeo
    test_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    return train_generator, test_generator