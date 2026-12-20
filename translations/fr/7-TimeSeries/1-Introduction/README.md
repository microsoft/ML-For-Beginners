# Introduction à la prévision des séries temporelles

![Résumé des séries temporelles sous forme de sketchnote](../../../../translated_images/fr/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote réalisée par [Tomomi Imura](https://www.twitter.com/girlie_mac)

Dans cette leçon et la suivante, vous découvrirez un peu la prévision des séries temporelles, un domaine intéressant et précieux du répertoire d’un scientifique en apprentissage automatique, mais moins connu que d’autres sujets. La prévision des séries temporelles est une sorte de « boule de cristal » : à partir des performances passées d’une variable comme le prix, vous pouvez prédire sa valeur potentielle future.

[![Introduction à la prévision des séries temporelles](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo sur la prévision des séries temporelles

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/41)

C’est un domaine utile et intéressant, qui présente une réelle valeur pour les entreprises en raison de ses applications directes aux problèmes de tarification, de gestion des stocks et de chaîne d’approvisionnement. Bien que les techniques d’apprentissage profond commencent à être utilisées pour obtenir davantage d’informations et mieux prédire les performances futures, la prévision des séries temporelles reste un domaine largement fondé sur les techniques classiques d’apprentissage automatique.

> Vous trouverez [ici](https://online.stat.psu.edu/stat510/Lesson01)

## Introduction

Supposons que vous gériez un ensemble de parcmètres intelligents qui fournissent des données sur la fréquence et la durée de leur utilisation au fil du temps.

> Et si vous pouviez prédire, à partir des performances passées du parcmètre, sa valeur future en fonction des lois de l’offre et de la demande ?

Prédire avec précision le moment où agir pour atteindre votre objectif est un défi que la prévision des séries temporelles peut aider à relever. Les gens n’apprécieraient pas de payer davantage aux heures de forte affluence, lorsqu’ils cherchent une place de stationnement, mais ce serait un moyen sûr de générer des revenus pour nettoyer les rues!

Explorons quelques types d’algorithmes de séries temporelles et commençons un notebook pour nettoyer et préparer des données. Les données que vous analyserez proviennent du concours de prévision GEFCom2014. Elles comprennent trois années de valeurs horaires de charge électrique et de température, de 2012 à 2014. À partir des tendances historiques de la charge électrique et de la température, vous pouvez prédire les valeurs futures de la charge électrique.

Dans cette leçon, vous représenterez la charge historique plutôt que de produire une prévision. Pour une prévision simple à une heure d’avance, vous pourriez utiliser la charge de cette heure pour prédire celle de l’heure suivante. Cela vous donne une **référence**: prévision simple à laquelle comparer un modèle.

## Quelques définitions

Lorsque vous rencontrez le terme « série temporelle », vous devez comprendre son emploi dans plusieurs contextes différents.

🎓 **Série temporelle**

En mathématiques, « une série temporelle est une série de points de données indexés (ou répertoriés ou représentés graphiquement) dans l’ordre chronologique. Le plus souvent, une série temporelle est une séquence relevée à des moments successifs régulièrement espacés. » Un exemple de série temporelle est la valeur de clôture quotidienne du [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Les graphiques de séries temporelles et la modélisation statistique sont souvent utilisés en traitement du signal, en prévision météorologique, en prédiction des séismes et dans d’autres domaines où des événements se produisent et où les points de données peuvent être représentés au fil du temps.

🎓 **Analyse des séries temporelles**

L’analyse des séries temporelles consiste à analyser les données de séries temporelles mentionnées ci-dessus. Les données de séries temporelles peuvent prendre différentes formes, notamment celle de « séries temporelles interrompues », qui permettent de détecter des tendances dans l’évolution d’une série avant et après un événement perturbateur. Le type d’analyse nécessaire dépend de la nature des données. Les données de séries temporelles peuvent elles-mêmes prendre la forme de séries de nombres ou de caractères.

L’analyse à effectuer fait appel à diverses méthodes, notamment dans les domaines fréquentiel et temporel, linéaire et non linéaire, entre autres. [En savoir plus](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) sur les nombreuses façons d’analyser ce type de données.

🎓 **Prévision des séries temporelles**

La prévision des séries temporelles consiste à utiliser un modèle pour prédire des valeurs futures à partir de tendances révélées par des données recueillies par le passé. Il est possible d’utiliser des modèles de régression pour explorer les données de séries temporelles, en représentant les indices temporels comme variables x dans un graphique, mais ces données s’analysent mieux à l’aide de types de modèles spécialisés.

Les données de séries temporelles sont une liste d’observations ordonnées, contrairement aux données analysables par régression linéaire. Le modèle le plus courant est ARIMA, sigle de « moyenne mobile intégrée autorégressive ».

[Les modèles ARIMA](https://online.stat.psu.edu/stat510/Lesson01) « établissent un lien entre la valeur actuelle d’une série et ses valeurs passées ainsi que les erreurs de prévision passées ». Ils conviennent surtout à l’analyse de données temporelles, où les données sont ordonnées dans le temps.

> Il existe plusieurs types de modèles ARIMA, que vous pouvez découvrir [ici](https://people.duke.edu/~rnau/411arim.htm) et que vous aborderez dans la prochaine leçon.

Dans la prochaine leçon, vous construirez un modèle ARIMA à l’aide des [Séries temporelles univariées](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), qui portent sur une seule variable dont la valeur change au fil du temps. Un exemple de ce type de données est [ce jeu de données](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) qui enregistre la concentration mensuelle de CO2 à l’observatoire de Mauna Loa :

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

✅ Identifiez la variable qui change au fil du temps dans ce jeu de données

## Caractéristiques des séries temporelles à prendre en compte

En examinant des données de séries temporelles, vous remarquerez peut-être qu’elles présentent [certaines caractéristiques](https://online.stat.psu.edu/stat510/Lesson01) dont vous devez tenir compte et que vous devez atténuer pour mieux comprendre leurs tendances. Si vous considérez les données de séries temporelles comme un « signal » potentiel à analyser, ces caractéristiques peuvent être assimilées à du « bruit ». Vous devrez souvent réduire ce « bruit » en compensant certaines de ces caractéristiques à l’aide de techniques statistiques.

Voici quelques concepts à connaître pour travailler avec des séries temporelles :

🎓 **Tendances**

Les tendances se définissent comme des augmentations et des diminutions mesurables au fil du temps. [Pour en savoir plus](https://machinelearningmastery.com/time-series-trends-in-python). Dans le contexte des séries temporelles, il s’agit de savoir comment utiliser les tendances de votre série temporelle et, si nécessaire, les supprimer.

🎓 **[Saisonnalité](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

La saisonnalité se définit comme des fluctuations périodiques, telles que les hausses de fréquentation pendant les fêtes, susceptibles d’influer sur les ventes, par exemple. [Découvrez](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) comment différents types de graphiques représentent la saisonnalité des données.

🎓 **Valeurs aberrantes**

Les valeurs aberrantes sont très éloignées de la variance habituelle des données.

🎓 **Cycle à long terme**

Indépendamment de la saisonnalité, les données peuvent présenter un cycle à long terme, comme un ralentissement économique qui dure plus d’un an.

🎓 **Variance constante**

Au fil du temps, certaines données présentent des fluctuations constantes, comme la consommation d’énergie entre le jour et la nuit.

🎓 **Changements brusques**

Les données peuvent présenter un changement brusque qui mérite une analyse plus approfondie. Par exemple, la fermeture soudaine d’entreprises en raison de la COVID a entraîné des changements dans les données.

✅ Voici un [exemple de graphique de série temporelle](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) montrant les dépenses quotidiennes en monnaie virtuelle dans un jeu sur plusieurs années. Pouvez-vous repérer dans ces données certaines des caractéristiques énumérées ci-dessus ?

![Dépenses en monnaie virtuelle dans le jeu](../../../../translated_images/fr/currency.e7429812bfc8c608.webp)

## Exercice - démarrer avec les données de consommation électrique

Recherchons des tendances dans la consommation électrique passée qui pourraient nous aider à prédire la consommation future.

> Les données de cet exemple proviennent du concours de prévision GEFCom2014. Elles comprennent trois années de valeurs horaires de charge électrique et de température, de 2012 à 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli et Rob J. Hyndman, « Prévision probabiliste de l’énergie : Global Energy Forecasting Competition 2014 et au-delà », International Journal of Forecasting, vol. 32, no 3, p. 896-913, juillet-septembre 2016.

1. Dans le `working` dossier de cette leçon, ouvrez le fichier _notebook.ipynb_ . Commencez par ajouter les bibliothèques qui vous aideront à charger et à visualiser les données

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

4. Tracez maintenant la première semaine de juillet 2014 en la transmettant comme entrée à `energy` selon le `[from date]: [to date]` modèle :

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

Dressez une liste de toutes les industries et de tous les domaines d’étude qui, selon vous, pourraient bénéficier de la prévision des séries temporelles. Pouvez-vous imaginer une application de ces techniques dans les arts ? En économétrie ? En écologie ? Dans le commerce de détail ? Dans l’industrie ? En finance ? Dans quels autres domaines ?

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Révision et étude autonome

Bien que nous ne les abordions pas ici, les réseaux neuronaux sont parfois utilisés pour améliorer les méthodes classiques de prévision des séries temporelles. Pour en savoir plus, lisez [cet article](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Devoir

[Visualisez d’autres séries temporelles](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->