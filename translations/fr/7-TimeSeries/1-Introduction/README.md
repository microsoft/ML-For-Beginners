# Introduction à la prévision des séries temporelles

![Résumé des séries temporelles sous forme de sketchnote](../../../../translated_images/fr/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote réalisée par [Tomomi Imura](https://www.twitter.com/girlie_mac)

Dans cette leçon et la suivante, vous découvrirez un peu la prévision des séries temporelles, un domaine intéressant et précieux du répertoire d’un spécialiste du ML, mais moins connu que d’autres sujets. La prévision des séries temporelles est une sorte de « boule de cristal » : à partir des performances passées d’une variable comme le prix, vous pouvez prédire sa valeur potentielle future.

[![Introduction à la prévision des séries temporelles](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo sur la prévision des séries temporelles

## [Quiz préliminaire](https://ff-quizzes.netlify.app/en/ml/quiz/41)

C’est un domaine utile et intéressant, qui présente une réelle valeur pour les entreprises en raison de ses applications directes aux problèmes de tarification, de gestion des stocks et de chaîne d’approvisionnement. Bien que les techniques d’apprentissage profond aient commencé à être utilisées pour obtenir davantage d’informations et mieux prédire les performances futures, la prévision des séries temporelles reste un domaine largement influencé par les techniques classiques de ML.

> Vous trouverez ici le programme utile de Penn State sur les séries temporelles [ici](https://online.stat.psu.edu/stat510/lesson/1)

## Introduction

Supposons que vous gériez un réseau de parcmètres intelligents qui fournissent des données sur la fréquence et la durée de leur utilisation au fil du temps.

> Et si, en vous fondant sur les performances passées du parcmètre, vous pouviez prédire sa valeur future selon les lois de l’offre et de la demande ?

Prédire avec précision le moment où intervenir pour atteindre votre objectif est un défi que la prévision des séries temporelles peut aider à relever. Les gens n’apprécieraient pas de payer plus cher aux heures de pointe, quand ils cherchent une place de stationnement, mais ce serait un moyen sûr de générer des revenus pour nettoyer les rues!

Explorons certains types d’algorithmes de séries temporelles et commençons un notebook pour nettoyer et préparer des données. Les données que vous allez analyser proviennent du concours de prévision GEFCom2014. Elles comprennent trois années de valeurs horaires de charge électrique et de température, de 2012 à 2014. À partir des tendances historiques de la charge électrique et de la température, vous pouvez prédire les valeurs futures de la charge électrique.

Dans cet exemple, vous apprendrez à prévoir un pas de temps à l’avance en utilisant uniquement les données historiques de charge. Avant de commencer, il est toutefois utile de comprendre ce qui se passe en coulisses.

## Quelques définitions

Lorsque vous rencontrez le terme « série temporelle », vous devez comprendre qu’il est utilisé dans plusieurs contextes différents.

🎓 **Série temporelle**

En mathématiques, « une série temporelle est une série de points de données indexés (ou répertoriés ou représentés graphiquement) dans l’ordre chronologique. Le plus souvent, une série temporelle est une séquence relevée à des instants successifs équidistants dans le temps. » Un exemple de série temporelle est la valeur de clôture quotidienne du [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). L’utilisation de graphiques de séries temporelles et de modèles statistiques est fréquente en traitement du signal, en prévision météorologique, en prédiction des séismes et dans d’autres domaines où des événements se produisent et où des points de données peuvent être représentés au fil du temps.

🎓 **Analyse des séries temporelles**

L’analyse des séries temporelles consiste à analyser les données de séries temporelles mentionnées ci-dessus. Ces données peuvent prendre différentes formes, notamment celle de « séries temporelles interrompues », qui permettent de détecter des tendances dans l’évolution d’une série temporelle avant et après un événement perturbateur. Le type d’analyse nécessaire dépend de la nature des données. Les données de séries temporelles peuvent elles-mêmes prendre la forme de séries de nombres ou de caractères.

L’analyse à effectuer fait appel à diverses méthodes, notamment celles du domaine fréquentiel et du domaine temporel, linéaires et non linéaires, entre autres. [En savoir plus](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) sur les nombreuses façons d’analyser ce type de données.

🎓 **Prévision des séries temporelles**

La prévision des séries temporelles consiste à utiliser un modèle pour prédire des valeurs futures en fonction des tendances observées dans les données recueillies précédemment. Bien qu’il soit possible d’utiliser des modèles de régression pour explorer les données de séries temporelles, en utilisant les indices temporels comme variables x dans un graphique, ces données sont mieux analysées à l’aide de types de modèles spécifiques.

Les données de séries temporelles sont une liste d’observations ordonnées, contrairement aux données qui peuvent être analysées par régression linéaire. La méthode la plus courante est ARIMA, un acronyme qui signifie « moyenne mobile intégrée autorégressive ».

[Les modèles ARIMA](https://online.stat.psu.edu/stat510/lesson/1/1.1) « relient la valeur actuelle d’une série à ses valeurs passées et aux erreurs de prédiction passées ». Ils sont particulièrement adaptés à l’analyse des données du domaine temporel, où les données sont ordonnées dans le temps.

> Il existe plusieurs types de modèles ARIMA, que vous pouvez découvrir [ici](https://people.duke.edu/~rnau/411arim.htm) et que vous aborderez dans la prochaine leçon.

Dans la prochaine leçon, vous construirez un modèle ARIMA à l’aide de [Séries temporelles univariées](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), qui se concentre sur une seule variable dont la valeur évolue au fil du temps. Un exemple de ce type de données est [ce jeu de données](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) qui enregistre la concentration mensuelle de C02 à l’observatoire de Mauna Loa :

|  CO2   | AnnéeMois | Année  | Mois |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Identifiez la variable qui évolue au fil du temps dans ce jeu de données

## Caractéristiques des séries temporelles à prendre en compte

Lorsque vous examinez des données de séries temporelles, vous remarquerez peut-être qu’elles présentent [certaines caractéristiques](https://online.stat.psu.edu/stat510/lesson/1/1.1) dont vous devez tenir compte et qu’il vous faut atténuer pour mieux comprendre leurs tendances. Si vous considérez les données de séries temporelles comme un « signal » potentiel que vous souhaitez analyser, ces caractéristiques peuvent être considérées comme du « bruit ». Vous devrez souvent réduire ce « bruit » en compensant certaines de ces caractéristiques à l’aide de techniques statistiques.

Voici quelques concepts à connaître pour travailler avec des séries temporelles :

🎓 **Tendances**

Les tendances se définissent par des augmentations et des diminutions mesurables au fil du temps. [Pour en savoir plus](https://machinelearningmastery.com/time-series-trends-in-python). Dans le contexte des séries temporelles, il s’agit de savoir comment utiliser les tendances et, si nécessaire, les éliminer de votre série temporelle.

🎓 **[Saisonnalité](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

La saisonnalité se définit par des fluctuations périodiques, comme les pics d’activité pendant les fêtes, qui peuvent par exemple avoir une incidence sur les ventes. [Découvrez](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) comment différents types de graphiques représentent la saisonnalité dans les données.

🎓 **Valeurs aberrantes**

Les valeurs aberrantes sont très éloignées de la variance habituelle des données.

🎓 **Cycle à long terme**

Indépendamment de la saisonnalité, les données peuvent présenter un cycle à long terme, comme un ralentissement économique qui dure plus d’un an.

🎓 **Variance constante**

Au fil du temps, certaines données présentent des fluctuations constantes, comme la consommation d’énergie de jour et de nuit.

🎓 **Changements brusques**

Les données peuvent présenter un changement brusque qui nécessite une analyse plus approfondie. Par exemple, la fermeture soudaine d’entreprises due à la COVID a entraîné des changements dans les données.

✅ Voici un [graphique d’exemple d’une série temporelle](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) montrant les dépenses quotidiennes en monnaie virtuelle dans un jeu sur plusieurs années. Pouvez-vous repérer dans ces données certaines des caractéristiques énumérées ci-dessus ?

![Dépenses en monnaie virtuelle dans le jeu](../../../../translated_images/fr/currency.e7429812bfc8c608.webp)

## Exercice – démarrer avec les données de consommation électrique

Commençons à créer un modèle de séries temporelles pour prédire la consommation électrique future à partir de la consommation passée.

> Les données de cet exemple proviennent du concours de prévision GEFCom2014. Elles comprennent trois années de valeurs horaires de charge électrique et de température, de 2012 à 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli et Rob J. Hyndman, « Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond », International Journal of Forecasting, vol. 32, no 3, p. 896-913, juillet-septembre 2016.

1. Dans le `working` dossier de cette leçon, ouvrez le _notebook.ipynb_ fichier. Commencez par ajouter des bibliothèques qui vous aideront à charger et à visualiser les données

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Remarque : vous utilisez les fichiers du `common` dossier inclus, qui configure votre environnement et gère le téléchargement des données.

2. Ensuite, examinez les données sous forme de dataframe en appelant `load_data()` et `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Vous pouvez voir qu’il y a deux colonnes représentant la date et la charge :

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Maintenant, tracez les données en appelant `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![graphique énergétique](../../../../translated_images/fr/energy-plot.5fdac3f397a910bc.webp)

4. Tracez maintenant la première semaine de juillet 2014 en la fournissant comme entrée à `energy` dans le `[from date]: [to date]` format :

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![juillet](../../../../translated_images/fr/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Dans la prochaine leçon, vous créerez un modèle ARIMA pour produire des prévisions.

---

## 🚀Défi

Dressez une liste de tous les secteurs et domaines de recherche qui, selon vous, pourraient tirer parti de la prévision des séries temporelles. Pouvez-vous imaginer une application de ces techniques dans les arts ? En économétrie ? En écologie ? Dans la vente au détail ? Dans l’industrie ? En finance ? Dans quels autres domaines ?

## [Quiz de fin de cours](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Révision et étude personnelle

Même si nous ne les aborderons pas ici, les réseaux neuronaux sont parfois utilisés pour améliorer les méthodes classiques de prévision des séries temporelles. Pour en savoir plus [dans cet article](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Devoir

[Visualisez d’autres séries temporelles](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->