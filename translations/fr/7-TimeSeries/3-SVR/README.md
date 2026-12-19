# Prévision de séries chronologiques avec un régresseur à vecteurs de support

Dans la leçon précédente, vous avez appris à utiliser le modèle ARIMA pour effectuer des prévisions de séries chronologiques. Vous allez maintenant découvrir le modèle Support Vector Regressor, un modèle de régression utilisé pour prévoir des données continues.

## [Quiz avant la leçon](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introduction

Dans cette leçon, vous découvrirez une méthode particulière pour créer des modèles avec [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) pour la régression, ou **SVR : Support Vector Regressor**. 

### Le SVR dans le contexte des séries chronologiques [^1]

Avant de comprendre l’importance du SVR dans la prévision de séries chronologiques, voici quelques concepts importants à connaître :

- **Régression:** Technique d’apprentissage supervisé permettant de prédire des valeurs continues à partir d’un ensemble donné d’entrées. L’idée consiste à ajuster une courbe (ou une droite) dans l’espace des caractéristiques, de façon à ce qu’elle passe au plus près du plus grand nombre de points de données. [Cliquez ici](https://en.wikipedia.org/wiki/Regression_analysis) pour en savoir plus.
- **Machine à vecteurs de support (SVM):** Type de modèle d’apprentissage automatique supervisé utilisé pour la classification, la régression et la détection des valeurs aberrantes. Le modèle est un hyperplan dans l’espace des caractéristiques qui, dans le cas de la classification, sert de frontière et, dans le cas de la régression, de droite d’ajustement optimale. Dans les SVM, une fonction noyau est généralement utilisée pour transformer l’ensemble de données en un espace de dimension supérieure, afin de faciliter sa séparation. [Cliquez ici](https://en.wikipedia.org/wiki/Support-vector_machine) pour en savoir plus sur les SVM.
- **Régresseur à vecteurs de support (SVR):** Type de SVM visant à trouver la droite d’ajustement optimale (qui, dans le cas d’un SVM, est un hyperplan) passant au plus près du plus grand nombre de points de données.

### Pourquoi le SVR ? [^1]

Dans la dernière leçon, vous avez découvert ARIMA, une méthode linéaire statistique très efficace pour prévoir des séries chronologiques. Cependant, dans de nombreux cas, les données de séries chronologiques présentent une *non-linéarité*, que les modèles linéaires ne peuvent pas représenter. Dans ces cas, la capacité du SVM à prendre en compte la non-linéarité des données pour les tâches de régression rend le SVR efficace pour la prévision de séries chronologiques.

## Exercice : créer un modèle SVR

Les premières étapes de la préparation des données sont les mêmes que dans la leçon précédente sur [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Ouvrez le dossier [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) de cette leçon et trouvez le fichier [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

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

2. Chargez les données du `/data/energy.csv` fichier dans un DataFrame Pandas et examinez-les :  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Tracez toutes les données énergétiques disponibles, de janvier 2012 à décembre 2014 : [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![données complètes](../../../../translated_images/fr/full-data.a82ec9957e580e97.webp)

   Construisons maintenant notre modèle SVR.

### Créer les ensembles d’entraînement et de test

Séparez les relevés horaires selon le temps avant de créer les fenêtres d’entrée. Entraînez le modèle sur les relevés les plus anciens et testez-le sur les plus récents. Mélanger les relevés avant la séparation pourrait amener le modèle à apprendre à partir de dates qui se situaient encore dans le futur au moment où une prévision aurait été faite. [^2]

1. Utilisez la période du 1er novembre au 29 décembre 2014 pour l’entraînement. Réservez les 48 dernières heures, celles des 30 et 31 décembre, pour le test : [^2]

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

Vous devez maintenant préparer les données pour l’entraînement en les filtrant et en les mettant à l’échelle. Filtrez votre ensemble de données pour ne conserver que les périodes et les colonnes nécessaires, puis mettez les données à l’échelle pour que leurs valeurs se situent dans l’intervalle 0,1.

1. Filtrez l’ensemble de données d’origine pour ne conserver, pour chaque ensemble, que les périodes mentionnées précédemment et la colonne nécessaire, « load », ainsi que la date : [^2]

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
   
2. Mettez les données d’entraînement à l’échelle pour qu’elles se situent dans l’intervalle (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Mettez maintenant les données de test à l’échelle : [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Créer des données avec des pas de temps [^1]

Pour le SVR, vous transformez les données d’entrée afin qu’elles prennent la forme `[batch, timesteps]`. Vous remodelez donc les données existantes `train_data` et `test_data` de façon à ajouter une nouvelle dimension correspondant aux pas de temps. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Dans cet exemple, nous prenons `timesteps = 5`. Les entrées du modèle correspondent donc aux données des 4 premiers pas de temps, et la sortie aux données du 5e pas de temps.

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

 Sélection des entrées et des sorties des données d’entraînement et de test :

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

Il est maintenant temps d’implémenter le SVR. Pour en savoir plus sur cette implémentation, consultez [cette documentation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Pour notre implémentation, nous suivons les étapes suivantes :

  1. Définissez le modèle en appelant `SVR()` et en indiquant les hyperparamètres du modèle : kernel, gamma, c et epsilon
  2. Préparez le modèle avec les données d’entraînement en appelant la `fit()` fonction
  3. Effectuez les prédictions en appelant la `predict()` fonction

Nous créons maintenant un modèle SVR. Ici, nous utilisons le [noyau RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)et définissons les hyperparamètres gamma, C et epsilon à 0,5, 10 et 0,05, respectivement.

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

`y_train_pred` contient les valeurs ajustées : les prédictions pour les mêmes fenêtres que celles à partir desquelles le modèle a appris. `y_test_pred` contient 44 prévisions distinctes à une heure d’avance. Chacune utilise les quatre valeurs de charge précédentes **observées** , il ne s’agit donc pas d’une prévision unique sur 44 heures.

### Évaluer votre modèle [^1]

Pour l’évaluation, nous allons d’abord ramener les données à leur échelle d’origine. Ensuite, pour vérifier les performances, nous tracerons les séries chronologiques d’origine et prédites, puis afficherons le résultat MAPE.

Ramenez les sorties prédites et d’origine à leur échelle initiale :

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

Nous extrayons les horodatages de l’ensemble de données pour les afficher sur l’axe des x de notre graphique. Notez que nous utilisons les premières ```timesteps-1``` valeurs comme entrées pour la première sortie ; les horodatages des sorties commenceront donc après celles-ci.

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

Une simple prédiction de la charge la plus récente serait-elle aussi efficace ? Pour chaque fenêtre de test, utilisez la quatrième valeur de charge pour prédire la cinquième. Comparez le MAPE de cette référence à celui du SVR sur les mêmes 44 heures de test, dans les unités d’origine de la charge.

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

![prédiction sur les données complètes](../../../../translated_images/fr/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Le graphique de la série complète vous aide à repérer les périodes où le modèle ne parvient pas à suivre les variations de charge. Son MAPE inclut les données d’entraînement ; utilisez donc le score de test séparé pour évaluer la qualité des prévisions sur les heures ultérieures.

---

## 🚀Défi

- Pour essayer différents réglages, réservez la dernière partie de la période d’entraînement pour la validation. Ajustez le modèle sur la partie antérieure et utilisez les heures de validation pour choisir gamma, C et epsilon. Après avoir choisi vos réglages, gardez la période de test pour une vérification finale. [En savoir plus sur ces hyperparamètres](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Essayez différentes fonctions noyau pour le modèle et analysez leurs performances sur l’ensemble de données. Vous trouverez un document utile [ici](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Essayez différentes valeurs de `timesteps` pour que le modèle détermine combien de pas en arrière considérer pour faire une prédiction.

## [Quiz après la leçon](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Révision et étude personnelle

Cette leçon avait pour objectif de présenter l’application du SVR à la prévision de séries chronologiques. Pour en savoir plus sur le SVR, consultez [cet article de blog](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Cette [documentation sur scikit-learn](https://scikit-learn.org/stable/modules/svm.html) fournit une explication plus complète des SVM en général, [des SVR](https://scikit-learn.org/stable/modules/svm.html#regression) ainsi que d’autres détails d’implémentation, notamment les différentes [fonctions noyau](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) utilisables et leurs paramètres.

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