# Pronóstico de series temporales con regresor de vectores de soporte

En la lección anterior, aprendiste a usar el modelo ARIMA para hacer predicciones de series temporales. Ahora conocerás el modelo de regresor de vectores de soporte, que se utiliza para predecir datos continuos.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introducción

En esta lección, descubrirás una forma específica de crear modelos con [**SVM**: **S**oporte **V**ector **M**áquina](https://en.wikipedia.org/wiki/Support-vector_machine) para regresión, o **SVR: regresor de vectores de soporte**. 

### SVR en el contexto de las series temporales [^1]

Antes de entender la importancia de SVR en la predicción de series temporales, estos son algunos conceptos importantes que debes conocer:

- **Regresión:** Técnica de aprendizaje supervisado para predecir valores continuos a partir de un conjunto determinado de entradas. La idea es ajustar una curva (o una línea) en el espacio de características que incluya el mayor número posible de puntos de datos. [Haz clic aquí](https://en.wikipedia.org/wiki/Regression_analysis) para obtener más información.
- **Máquina de vectores de soporte (SVM):** Tipo de modelo de aprendizaje automático supervisado que se utiliza para la clasificación, la regresión y la detección de valores atípicos. El modelo es un hiperplano en el espacio de características que, en el caso de la clasificación, actúa como límite y, en el caso de la regresión, como la línea de mejor ajuste. En SVM, generalmente se utiliza una función kernel para transformar el conjunto de datos en un espacio con un mayor número de dimensiones, de modo que se puedan separar fácilmente. [Haz clic aquí](https://en.wikipedia.org/wiki/Support-vector_machine) para obtener más información sobre SVM.
- **Regresor de vectores de soporte (SVR):** Tipo de SVM que encuentra la línea de mejor ajuste (que, en el caso de SVM, es un hiperplano) que incluye el mayor número de puntos de datos.

### ¿Por qué SVR? [^1]

En la última lección aprendiste sobre ARIMA, un método estadístico lineal muy eficaz para pronosticar datos de series temporales. Sin embargo, en muchos casos, los datos de series temporales presentan *no linealidad*, que los modelos lineales no pueden representar. En esos casos, la capacidad de SVM para tener en cuenta la no linealidad de los datos en tareas de regresión hace que SVR sea eficaz para pronosticar series temporales.

## Ejercicio: crear un modelo SVR

Los primeros pasos para preparar los datos son los mismos que en la lección anterior sobre [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Abre la [_/carpeta de trabajo_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) de esta lección y busca el archivo [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Ejecuta el notebook e importa las bibliotecas necesarias:  [^2]

   ```python
   import sys
   sys.path.append('../../')
   ```

   ```python
   import os
   import warnings
   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   import datetime as dt
   import math
   
   from sklearn.svm import SVR
   from sklearn.preprocessing import MinMaxScaler
   from common.utils import load_data, mape
   ```

2. Carga los datos del `/data/energy.csv` archivo en un dataframe de Pandas y examínalos:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Representa todos los datos de energía disponibles desde enero de 2012 hasta diciembre de 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![datos completos](../../../../translated_images/es/full-data.a82ec9957e580e97.webp)

   Ahora, creemos nuestro modelo SVR.

### Crear conjuntos de entrenamiento y prueba

Divide las lecturas horarias según el tiempo antes de crear las ventanas de entrada. Entrena con las lecturas más antiguas y prueba con las posteriores. Si mezclas las lecturas antes de dividirlas, el modelo podría aprender a partir de fechas que aún estaban en el futuro cuando se habría hecho un pronóstico. [^2]

1. Usa el periodo del 1 de noviembre al 29 de diciembre de 2014 para el entrenamiento. Reserva las últimas 48 horas, correspondientes al 30 y 31 de diciembre, para las pruebas: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualiza las diferencias: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![datos de entrenamiento y prueba](../../../../translated_images/es/train-test.ead0cecbfc341921.webp)



### Preparar los datos para el entrenamiento

Ahora debes preparar los datos para el entrenamiento aplicando filtros y escalando los datos. Filtra el conjunto de datos para incluir solo los periodos y las columnas que necesitas, y escálalo para que los datos queden dentro del intervalo de 0 a 1.

1. Filtra el conjunto de datos original para incluir únicamente los periodos mencionados para cada conjunto y solo la columna necesaria, 'load', además de la fecha: [^2]

   ```python
   train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
   test = energy.copy()[energy.index >= test_start_dt][['load']]
   
   print('Training data shape: ', train.shape)
   print('Test data shape: ', test.shape)
   ```

   ```output
   Training data shape:  (1416, 1)
   Test data shape:  (48, 1)
   ```
   
2. Escala los datos de entrenamiento para que estén en el intervalo (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Ahora, escala los datos de prueba: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Crear datos con pasos temporales [^1]

Para SVR, transforma los datos de entrada para que tengan la forma `[batch, timesteps]`. Así, remodelas los datos existentes `train_data` y `test_data` para que haya una nueva dimensión que corresponda a los pasos temporales. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

En este ejemplo, tomamos `timesteps = 5`. Así, las entradas del modelo son los datos de los primeros 4 pasos temporales y la salida será la del quinto paso temporal.

```python
timesteps=5
```

Convertir los datos de entrenamiento en un tensor 2D mediante una comprensión de listas anidada:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Convertir los datos de prueba en un tensor 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Seleccionar las entradas y salidas de los datos de entrenamiento y prueba:

```python
x_train, y_train = train_data_timesteps[:,:timesteps-1],train_data_timesteps[:,[timesteps-1]]
x_test, y_test = test_data_timesteps[:,:timesteps-1],test_data_timesteps[:,[timesteps-1]]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

```output
(1412, 4) (1412, 1)
(44, 4) (44, 1)
```

### Implementar SVR [^1]

Ahora es el momento de implementar SVR. Para obtener más información sobre esta implementación, puedes consultar [esta documentación](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Para nuestra implementación, seguimos estos pasos:

  1. Define el modelo llamando a `SVR()` y pasando los hiperparámetros del modelo: kernel, gamma, c y epsilon
  2. Prepara el modelo para los datos de entrenamiento llamando a la `fit()` función
  3. Haz predicciones llamando a la `predict()` función

Ahora creamos un modelo SVR. Aquí usamos el [kernel RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), y establecemos los hiperparámetros gamma, C y epsilon en 0.5, 10 y 0.05, respectivamente.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Ajustar el modelo con los datos de entrenamiento [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Hacer predicciones con el modelo [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` contiene valores ajustados: predicciones para las mismas ventanas con las que aprendió el modelo. `y_test_pred` contiene 44 pronósticos independientes de una hora por adelantado. Cada uno utiliza las cuatro cargas **observadas** anteriores, así que no se trata de un único pronóstico de 44 horas.

### Evaluar el modelo [^1]

Para la evaluación, primero devolveremos los datos a su escala original. Después, para comprobar el rendimiento, representaremos las series temporales originales y predichas, y también mostraremos el resultado de MAPE.

Devuelve las salidas predichas y originales a su escala original:

```python
# Scaling the predictions
y_train_pred = scaler.inverse_transform(y_train_pred)
y_test_pred = scaler.inverse_transform(y_test_pred)

print(len(y_train_pred), len(y_test_pred))
```

```python
# Scaling the original values
y_train = scaler.inverse_transform(y_train)
y_test = scaler.inverse_transform(y_test)

print(len(y_train), len(y_test))
```

#### Comprobar el rendimiento del modelo con los datos de entrenamiento y prueba [^1]

Extraemos las marcas de tiempo del conjunto de datos para mostrarlas en el eje x del gráfico. Ten en cuenta que usamos los primeros ```timesteps-1``` valores como entrada para la primera salida, así que las marcas de tiempo de la salida empezarán después de esos valores.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Representa las predicciones para los datos de entrenamiento:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![predicción de los datos de entrenamiento](../../../../translated_images/es/train-data-predict.3c4ef4e78553104f.webp)

Imprime MAPE para los datos de entrenamiento

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Representa las predicciones para los datos de prueba

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![predicción de los datos de prueba](../../../../translated_images/es/test-data-predict.8afc47ee7e52874f.webp)

Imprime MAPE para los datos de prueba

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

¿Bastaría con predecir la carga más reciente? Para cada ventana de prueba, usa su cuarta carga para predecir la quinta. Compara el MAPE de esta referencia con el MAPE de SVR en las mismas 44 horas de prueba, usando las unidades de carga originales.

### Comprobar el rendimiento del modelo con el conjunto de datos completo [^1]

```python
# Extracting load values as numpy array
data = energy.copy().values

# Scaling
data = scaler.transform(data)

# Transforming to 2D tensor as per model input requirement
data_timesteps=np.array([[j for j in data[i:i+timesteps]] for i in range(0,len(data)-timesteps+1)])[:,:,0]
print("Tensor shape: ", data_timesteps.shape)

# Selecting inputs and outputs from data
X, Y = data_timesteps[:,:timesteps-1],data_timesteps[:,[timesteps-1]]
print("X shape: ", X.shape,"\nY shape: ", Y.shape)
```

```output
Tensor shape:  (26300, 5)
X shape:  (26300, 4) 
Y shape:  (26300, 1)
```

```python
# Make model predictions
Y_pred = model.predict(X).reshape(-1,1)

# Inverse scale and reshape
Y_pred = scaler.inverse_transform(Y_pred)
Y = scaler.inverse_transform(Y)
```

```python
plt.figure(figsize=(30,8))
plt.plot(Y, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(Y_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![predicción de los datos completos](../../../../translated_images/es/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



El gráfico de toda la serie te ayuda a detectar los periodos en los que el modelo no acierta los cambios de carga. Su MAPE incluye los datos de entrenamiento, así que usa la puntuación de prueba por separado para evaluar qué tan bien pronosticó el modelo las horas posteriores.

---

## 🚀Desafío

- Para probar distintos ajustes, reserva la última parte del periodo de entrenamiento para la validación. Ajusta el modelo con la parte anterior y usa las horas de validación para elegir gamma, C y epsilon. Después de elegir los ajustes, conserva el periodo de prueba para una comprobación final. [Obtén más información sobre estos hiperparámetros](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Prueba distintas funciones kernel para el modelo y analiza su rendimiento con el conjunto de datos. Puedes encontrar un documento útil [aquí](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Prueba distintos valores de `timesteps` para que el modelo retroceda en el tiempo al hacer predicciones.

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Repaso y estudio autónomo

Esta lección presentó la aplicación de SVR al pronóstico de series temporales. Para obtener más información sobre SVR, puedes consultar [esta publicación](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Esta [documentación de scikit-learn](https://scikit-learn.org/stable/modules/svm.html) ofrece una explicación más completa sobre SVM en general, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) y también otros detalles de implementación, como las distintas [funciones kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) que se pueden utilizar y sus parámetros.

## Tarea

[Un nuevo modelo SVR](assignment.md)



## Créditos


[^1]: El texto, el código y los resultados de esta sección fueron aportados por [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: El texto, el código y los resultados de esta sección se tomaron de [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->