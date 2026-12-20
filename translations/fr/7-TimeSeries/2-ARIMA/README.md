# Prévision de séries temporelles avec ARIMA

Dans la leçon précédente, vous avez découvert quelques notions de prévision de séries temporelles et chargé un jeu de données montrant les fluctuations de la charge électrique sur une période donnée.

[![Introduction à ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : une brève introduction aux modèles ARIMA. L’exemple est réalisé en R, mais les concepts sont universels.

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Introduction

Dans cette leçon, vous découvrirez une méthode particulière pour créer des modèles avec [ARIMA : *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Les modèles ARIMA sont particulièrement adaptés aux données qui présentent une [non-stationnarité](https://wikipedia.org/wiki/Stationary_process).

## Concepts généraux

Pour pouvoir travailler avec ARIMA, vous devez connaître quelques concepts :

- 🎓 **Stationnarité**. Dans un contexte statistique, la stationnarité désigne des données dont la distribution ne change pas lorsqu’on les décale dans le temps. Les données non stationnaires présentent donc des fluctuations dues à des tendances, qu’il faut transformer pour pouvoir les analyser. La saisonnalité, par exemple, peut entraîner des fluctuations dans les données et être éliminée par un processus de « différenciation saisonnière ».

- 🎓 **[Différenciation](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Dans un contexte statistique, la différenciation des données désigne le processus qui consiste à transformer des données non stationnaires pour les rendre stationnaires, en supprimant leur tendance non constante. « La différenciation supprime les variations de niveau d’une série temporelle, éliminant les tendances et la saisonnalité et stabilisant ainsi la moyenne de la série temporelle. » [Article de Shixiong et al.](https://arxiv.org/abs/1904.07632)

## ARIMA dans le contexte des séries temporelles

Examinons les différentes composantes d’ARIMA afin de mieux comprendre comment cette méthode nous aide à modéliser les séries temporelles et à effectuer des prévisions.

- **AR — pour AutoRegressive (autorégressif)**. Comme leur nom l’indique, les modèles autorégressifs remontent dans le temps pour analyser les valeurs précédentes de vos données et formuler des hypothèses à leur sujet. Ces valeurs précédentes sont appelées des « retards ». Par exemple, des données peuvent représenter les ventes mensuelles de crayons. Le total des ventes de chaque mois serait considéré comme une « variable évolutive » dans le jeu de données. Ce modèle est construit de sorte que « la variable évolutive d’intérêt est régressée sur ses propres valeurs retardées (c.-à-d. les valeurs antérieures) ». [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — pour Integrated (intégré)**. Contrairement aux modèles « ARMA » similaires, le « I » d’ARIMA désigne son aspect *[intégré](https://wikipedia.org/wiki/Order_of_integration)* . Les données sont « intégrées » lorsque des étapes de différenciation sont appliquées afin d’éliminer la non-stationnarité.

- **MA — pour Moving Average (moyenne mobile)**. L’aspect [moyenne mobile](https://wikipedia.org/wiki/Moving-average_model) de ce modèle désigne la variable de sortie, déterminée en observant les valeurs actuelles et passées des retards.

En résumé : ARIMA sert à ajuster un modèle aussi étroitement que possible à la forme particulière des données de séries temporelles.

## Exercice — construire un modèle ARIMA

Ouvrez le dossier [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) de cette leçon et trouvez le fichier [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Exécutez le notebook pour charger la `statsmodels` bibliothèque Python ; vous en aurez besoin pour les modèles ARIMA.

1. Chargez les bibliothèques nécessaires

1. Chargez maintenant plusieurs autres bibliothèques utiles pour tracer les données :

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. Chargez les données du fichier `/data/energy.csv` dans un dataframe Pandas et examinez-les :

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Tracez toutes les données énergétiques disponibles de janvier 2012 à décembre 2014. Il ne devrait pas y avoir de surprise : nous avons vu ces données dans la leçon précédente :

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Construisons maintenant un modèle!

### Créer des jeux de données d’entraînement et de test

Séparez les relevés horaires selon le temps, sans les mélanger. Commencez par les relevés les plus anciens pour l’entraînement, puis comparez les prévisions aux relevés ultérieurs qui n’étaient pas encore disponibles au moment de chaque prévision.

1. Utilisez la période du 1er novembre au 29 décembre 2014 pour l’entraînement. Réservez les 48 dernières heures, les 30 et 31 décembre, aux tests :

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Visualisez les différences :

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![données d’entraînement et de test](../../../../translated_images/fr/train-test.8928d14e5b91fc94.webp)

### Préparer les données pour l’entraînement

Vous devez maintenant préparer les données pour l’entraînement en les filtrant et en les mettant à l’échelle. Filtrez votre jeu de données pour ne conserver que les périodes et les colonnes nécessaires, puis mettez les données à l’échelle afin de les ramener dans l’intervalle 0,1.

1. Filtrez le jeu de données d’origine pour ne conserver que les périodes mentionnées précédemment pour chaque ensemble, ainsi que la colonne nécessaire « load » et la date :

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Vous pouvez voir la forme des données :

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Ramenez les données dans l’intervalle (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualisez les données d’origine et les données mises à l’échelle :

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![d’origine](../../../../translated_images/fr/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/fr/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Maintenant que vous avez ajusté la mise à l’échelle des données, vous pouvez mettre les données de test à l’échelle :

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implémenter ARIMA

Il est temps d’implémenter ARIMA! Vous allez maintenant utiliser la bibliothèque `statsmodels` que vous avez installée précédemment.

Vous devez maintenant suivre plusieurs étapes

   1. Définissez le modèle en appelant `SARIMAX()` et en lui transmettant les paramètres du modèle : p, d et q, ainsi que P, D et Q.
   2. Préparez le modèle avec les données d’entraînement en appelant la fonction fit() .
   3. Effectuez des prédictions en appelant la fonction `forecast()` et en spécifiant le nombre d’étapes (à `horizon`) prévoir.

> 🎓 À quoi servent tous ces paramètres ? Dans un modèle ARIMA, trois paramètres servent à modéliser les principales caractéristiques d’une série temporelle : la saisonnalité, la tendance et le bruit. Ces paramètres sont :

`p`: le paramètre associé à la composante autorégressive du modèle, qui prend en compte les valeurs *passées* .
`d`: le paramètre associé à la composante intégrée du modèle, qui détermine le degré de *différenciation* (🎓 Vous vous souvenez de la différenciation 👆 ?) à appliquer à une série temporelle.
`q`: le paramètre associé à la composante de moyenne mobile du modèle.

> Remarque : si vos données présentent une composante saisonnière — ce qui est le cas ici —, nous utilisons un modèle ARIMA saisonnier (SARIMA). Dans ce cas, vous devez utiliser un autre ensemble de paramètres : `P`, `D`, et `Q` qui décrivent les mêmes associations que `p`, `d`, et `q`, mais correspondent aux composantes saisonnières du modèle.

1. Commencez par définir la valeur de l’horizon souhaitée. Essayons 3 heures :

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Choisir les meilleures valeurs pour les paramètres d’un modèle ARIMA peut être difficile, car cette tâche est quelque peu subjective et prend du temps. Vous pouvez envisager d’utiliser une fonction `auto_arima()` de la bibliothèque [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Pour l’instant, essayez quelques réglages manuels afin de trouver un bon modèle.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Un tableau de résultats est affiché.

Vous avez créé votre premier modèle! Nous devons maintenant trouver comment l’évaluer.

### Évaluer votre modèle

Le résumé ci-dessus décrit un ajustement aux données d’entraînement. Pour voir dans quelle mesure le modèle prévoit les heures suivantes, utilisez l’ **évaluation à fenêtre glissante**. La boucle ci-dessous ajuste un modèle aux 720 relevés horaires les plus récents, puis prévoit les trois heures suivantes avant de connaître leur charge.

Après chaque prévision, ajoutez uniquement la première charge nouvellement observée et supprimez le relevé le plus ancien. La prévision suivante commence une heure plus tard, et non trois heures plus tard. La taille de la fenêtre d’entraînement reste ainsi constante, même si le réajustement à chaque étape prend du temps.

1. Commencez par créer un point de données de test pour chaque étape HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | charge | charge+1 | charge+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Effectuez des prédictions sur vos données de test à l’aide de cette approche à fenêtre glissante, dans une boucle dont la taille correspond à la longueur des données de test :

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    Vous pouvez observer l’entraînement en cours :

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Comparez les prédictions à la charge réelle :

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Sortie
    |     |            | horodatage | h   | prédiction | réel   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Vérifier la précision du modèle

Vérifiez la précision de votre modèle en calculant son erreur absolue moyenne en pourcentage (MAPE) pour l’ensemble des prédictions.

> **🧮 Montrez-moi les calculs**
>
> ![MAPE](../../../../translated_images/fr/mape.fd87bbaf4d346846.webp)
>
>  [La MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) sert à exprimer la précision des prédictions sous forme de ratio, défini par la formule ci-dessus. La différence entre la valeur réelle<sub>t</sub> et la valeur prédite<sub>t</sub> est divisée par la valeur réelle<sub>t</sub>. « La valeur absolue de ce calcul est additionnée pour chaque point temporel prévu, puis divisée par le nombre de points ajustés n. » [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Exprimez l’équation en code :

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Calculez la MAPE pour une étape :

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE de la prévision à une étape : 0.5570581332313952 %

1. Affichez la MAPE de la prévision à plusieurs étapes :

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Plus la MAPE est faible, mieux c’est. À titre de référence, essayez de prédire la dernière charge observée pour les trois heures de chaque prévision. Comparez son erreur à celle du modèle pour les mêmes heures de test, horizon de prévision par horizon de prévision.

1. Mais, comme toujours, il est plus facile de visualiser ce type de mesure de précision ; traçons donc les résultats :

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![un modèle de série temporelle](../../../../translated_images/fr/accuracy.2c47fe1bf15f44b3.webp)

À quels endroits la prévision suit-elle étroitement la charge, et où manque-t-elle un pic ?

---

## 🚀 Défi

Explorez les différentes façons de tester la précision d’un modèle de série temporelle. Nous abordons la MAPE dans cette leçon, mais existe-t-il d’autres méthodes ? Faites des recherches et annotez-les. Vous trouverez un document utile [ici](https://otexts.com/fpp2/accuracy.html)

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Révision et étude autonome

Cette leçon n’aborde que les bases de la prévision des séries temporelles avec ARIMA. Prenez le temps d’approfondir vos connaissances en explorant [ce dépôt](https://microsoft.github.io/forecasting/) et ses différents types de modèles pour découvrir d’autres façons de créer des modèles de séries temporelles.

## Exercice

[Un nouveau modèle ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->