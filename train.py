from preprocessing import preprocess_data
from model import create_model
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

EPOCHS = 10

#Cargar datos
train_generator, test_generator = preprocess_data()

#Crear modelo
model = create_model(num_classes=6)

#Entrenar modelo
history = model.fit(
    train_generator,
    epochs=EPOCHS
)

#Guardar modelo entrenado
model.save('residuos_model.h5')

#Evaluar modelo
test_loss, test_acc = model.evaluate(test_generator)
print("Test accuracy:", test_acc)

#Predicciones
predictions = model.predict(test_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes

#Reporte
print("\nClassification Report:\n")
print(classification_report(
    y_true,
    y_pred,
    target_names=test_generator.class_indices.keys()
))

#Matriz de confusion
cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:\n", cm)

#Graficas
plt.figure()
plt.plot(history.history['accuracy'])
plt.title('Precision durante el entrenamiento')
plt.xlabel('Épocas')
plt.ylabel('Accuracy')
plt.savefig("accuracy.png")
plt.close()

plt.figure()
plt.plot(history.history['loss'])
plt.title('Perdida durante el entrenamiento')
plt.xlabel('Épocas')
plt.ylabel('Loss')
plt.savefig("loss.png")
plt.close()

#Visualizacion de la matriz

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=test_generator.class_indices.keys(),
            yticklabels=test_generator.class_indices.keys())

plt.title("Matriz de Confusión")
plt.xlabel("Predicción")
plt.ylabel("Valor Real")
plt.savefig("confusion_matrix.png")
plt.close()