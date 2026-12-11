# Prévision de séries temporelles avec un régresseur à vecteurs de support

Dans la leçon précédente, vous avez appris à utiliser le modèle ARIMA pour effectuer des prévisions de séries temporelles. Vous allez maintenant découvrir le modèle de régresseur à vecteurs de support, un modèle de régression utilisé pour prédire des données continues.

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introduction

Dans cette leçon, vous allez découvrir une méthode particulière pour créer des modèles avec [**SVM** : **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) pour la régression, ou **SVR : Support Vector Regressor**. 

### Les SVR dans le contexte des séries temporelles [^1]

Avant de comprendre l’importance des SVR dans la prédiction de séries temporelles, voici quelques concepts importants que vous devez connaître :

- **Régression :** technique d’apprentissage supervisé permettant de prédire des valeurs continues à partir d’un ensemble donné d’entrées. L’idée consiste à ajuster une courbe (ou une droite) dans l’espace des caractéristiques qui passe par le plus grand nombre possible de points de données. [Cliquez ici](https://en.wikipedia.org/wiki/Regression_analysis) pour en savoir plus.
- **Machine à vecteurs de support (SVM) :** type de modèle d’apprentissage automatique supervisé utilisé pour la classification, la régression et la détection des valeurs aberrantes. Le modèle est un hyperplan dans l’espace des caractéristiques qui, dans le cas de la classification, sert de frontière et, dans le cas de la régression, de droite d’ajustement optimal. Dans les SVM, une fonction noyau est généralement utilisée pour transformer le jeu de données en un espace de plus grande dimension, afin de faciliter sa séparation. [Cliquez ici](https://en.wikipedia.org/wiki/Support-vector_machine) pour en savoir plus sur les SVM.
- **Régresseur à vecteurs de support (SVR) :** type de SVM qui permet de trouver la droite d’ajustement optimal (qui, dans le cas des SVM, est un hyperplan) passant par le plus grand nombre possible de points de données.

### Pourquoi les SVR ? [^1]

Dans la dernière leçon, vous avez découvert ARIMA, une méthode statistique linéaire très efficace pour prévoir des données de séries temporelles. Cependant, dans de nombreux cas, les données de séries temporelles présentent une *non-linéarité* que les modèles linéaires ne peuvent pas représenter. Dans ce cas, la capacité des SVM à prendre en compte la non-linéarité des données pour les tâches de régression rend les SVR efficaces pour la prévision de séries temporelles.

## Exercice - créer un modèle SVR

Les premières étapes de la préparation des données sont les mêmes que dans la leçon précédente sur [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Ouvrez le dossier [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) de cette leçon et trouvez le fichier [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb).[^2]

1. Exécutez le notebook et importez les bibliothèques nécessaires :  [^2]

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

2. Chargez les données du fichier `/data/energy.csv` dans un dataframe Pandas et examinez-les :  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Tracez toutes les données énergétiques disponibles de janvier 2012 à décembre 2014 : [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![données complètes](../../../../translated_images/fr/full-data.a82ec9957e580e97.webp)

   Maintenant, créons notre modèle SVR.

### Créer les jeux de données d’entraînement et de test

Maintenant que vos données sont chargées, vous pouvez les séparer en jeux d’entraînement et de test. Vous allez ensuite remodeler les données pour créer un jeu de données basé sur des pas de temps, nécessaire au SVR. Vous entraînerez votre modèle sur le jeu d’entraînement. Une fois l’entraînement terminé, vous évaluerez sa précision sur les jeux d’entraînement et de test, puis sur l’ensemble des données afin d’observer ses performances globales. Vous devez vous assurer que le jeu de test couvre une période ultérieure à celle du jeu d’entraînement, afin que le modèle ne dispose pas d’informations sur les périodes à venir [^2] (situation appelée *surapprentissage*).

1. Affectez au jeu d’entraînement une période de deux mois, du 1er septembre au 31 octobre 2014. Le jeu de test couvrira la période de deux mois allant du 1er novembre au 31 décembre 2014 : [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualisez les différences : [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![données d’entraînement et de test](../../../../translated_images/fr/train-test.ead0cecbfc341921.webp)



### Préparer les données pour l’entraînement

Vous devez maintenant préparer les données pour l’entraînement en les filtrant et en les mettant à l’échelle. Filtrez votre jeu de données pour ne conserver que les périodes et les colonnes nécessaires, puis mettez les données à l’échelle afin qu’elles soient projetées dans l’intervalle 0,1.

1. Filtrez le jeu de données d’origine afin de ne conserver que les périodes mentionnées précédemment pour chaque jeu, ainsi que la colonne nécessaire « load » et la date : [^2]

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
   
2. Mettez les données d’entraînement à l’échelle pour qu’elles se situent dans l’intervalle (0, 1) : [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Mettez maintenant les données de test à l’échelle : [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Créer des données avec des pas de temps [^1]

Pour le SVR, vous transformez les données d’entrée pour leur donner la forme `[batch, timesteps]`. Vous remodelez donc les `train_data` et `test_data` existants de façon à ajouter une dimension correspondant aux pas de temps. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Dans cet exemple, nous prenons `timesteps = 5`. Les entrées du modèle sont donc les données des 4 premiers pas de temps, et la sortie correspond aux données du 5e pas de temps.

```python
timesteps=5
```

Conversion des données d’entraînement en tenseur 2D à l’aide d’une compréhension de liste imbriquée :

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Conversion des données de test en tenseur 2D :

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Sélection des entrées et des sorties à partir des données d’entraînement et de test :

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

### Implémenter le SVR [^1]

Il est maintenant temps d’implémenter le SVR. Pour en savoir plus sur cette implémentation, vous pouvez consulter [cette documentation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Pour notre implémentation, nous suivons ces étapes :

  1. Définissez le modèle en appelant `SVR()` et en lui transmettant les hyperparamètres du modèle : kernel, gamma, c et epsilon
  2. Préparez le modèle pour les données d’entraînement en appelant la fonction `fit()`
  3. Effectuez des prédictions en appelant la fonction `predict()`

Créons maintenant un modèle SVR. Nous utilisons ici le [noyau RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel) et définissons les hyperparamètres gamma, C et epsilon respectivement à 0.5, 10 et 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Ajuster le modèle aux données d’entraînement [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Effectuer des prédictions avec le modèle [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

Vous avez créé votre SVR ! Nous devons maintenant l’évaluer.

### Évaluer votre modèle [^1]

Pour l’évaluation, nous allons d’abord remettre les données à leur échelle d’origine. Ensuite, pour vérifier les performances, nous tracerons les séries temporelles d’origine et prédites, et afficherons également le résultat MAPE.

Remettez la sortie prédite et la sortie d’origine à leur échelle initiale :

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

#### Vérifier les performances du modèle sur les données d’entraînement et de test [^1]

Nous extrayons les horodatages du jeu de données pour les afficher sur l’axe des x de notre graphique. Notez que nous utilisons les premières valeurs ```timesteps-1``` comme entrée pour la première sortie ; les horodatages des sorties commencent donc après celles-ci.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Tracez les prédictions pour les données d’entraînement :

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![prédiction sur les données d’entraînement](../../../../translated_images/fr/train-data-predict.3c4ef4e78553104f.webp)

Affichez le MAPE pour les données d’entraînement

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Tracez les prédictions pour les données de test

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![prédiction sur les données de test](../../../../translated_images/fr/test-data-predict.8afc47ee7e52874f.webp)

Affichez le MAPE pour les données de test

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

🏆 Vous obtenez un très bon résultat sur le jeu de données de test !

### Vérifier les performances du modèle sur l’ensemble des données [^1]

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

![prédiction sur l’ensemble des données](../../../../translated_images/fr/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



🏆 Très beaux graphiques, qui montrent un modèle offrant une bonne précision. Bravo !

---

## 🚀Défi

- Essayez de modifier les hyperparamètres (gamma, C, epsilon) lors de la création du modèle, puis évaluez-le sur les données pour déterminer quelle combinaison d’hyperparamètres donne les meilleurs résultats sur les données de test. Pour en savoir plus sur ces hyperparamètres, consultez le document [ici](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel). 
- Essayez différentes fonctions noyau pour le modèle et analysez leurs performances sur le jeu de données. Vous trouverez un document utile [ici](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Essayez différentes valeurs pour `timesteps`, afin de déterminer la période passée à examiner par le modèle pour effectuer une prédiction.

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Révision et étude autonome

Cette leçon présentait l’application des SVR à la prévision de séries temporelles. Pour en savoir plus sur les SVR, consultez [ce blog](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Cette [documentation sur scikit-learn](https://scikit-learn.org/stable/modules/svm.html) fournit une explication plus complète des SVM en général, des [SVR](https://scikit-learn.org/stable/modules/svm.html#regression), ainsi que d’autres détails d’implémentation, comme les différentes [fonctions noyau](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) utilisables et leurs paramètres.

## Devoir

[Un nouveau modèle SVR](assignment.md)



## Crédits


[^1]: Le texte, le code et les résultats de cette section ont été fournis par [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Le texte, le code et les résultats de cette section proviennent de [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->