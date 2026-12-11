# Introduction à la classification

Dans ces quatre leçons, vous découvrirez un domaine fondamental de l’apprentissage automatique classique : la _classification_. Nous verrons comment utiliser divers algorithmes de classification avec un jeu de données consacré aux brillantes cuisines d’Asie et d’Inde. J’espère que vous avez faim!

![juste une pincée!](../../../../translated_images/fr/pinch.1b035ec9ba7e0d40.webp)

> Célébrez les cuisines panasiatiques dans ces leçons! Image de [Jen Looper](https://twitter.com/jenlooper)

La classification est une forme d’ [apprentissage supervisé](https://wikipedia.org/wiki/Supervised_learning) qui a beaucoup en commun avec les techniques de régression. Si l’apprentissage automatique consiste à prédire des valeurs ou des noms à partir de jeux de données, la classification se divise généralement en deux catégories : _classification binaire_ et _classification multiclasse_.

[![Introduction à la classification](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Cliquez sur l’image ci-dessus pour visionner une vidéo : John Guttag, du MIT, présente la classification

À retenir :

- **La régression linéaire** vous a aidé à prédire les relations entre les variables et à faire des prédictions précises sur la position d’un nouveau point de données par rapport à cette ligne. Vous pouviez donc prédire _le prix d’une citrouille en septembre par rapport à décembre_, par exemple.
- **La régression logistique** vous a aidé à découvrir les « catégories binaires » : à ce niveau de prix, _cette citrouille est-elle orange ou non ?_?

La classification utilise divers algorithmes pour déterminer d’autres façons d’attribuer une étiquette ou une classe à un point de données. Travaillons avec ces données sur les cuisines pour voir si, en observant un ensemble d’ingrédients, nous pouvons déterminer de quelle cuisine il provient.

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Cette leçon est disponible en R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introduction

La classification est l’une des activités fondamentales des chercheurs en apprentissage automatique et des spécialistes des données. Qu’il s’agisse d’une classification élémentaire d’une valeur binaire (« ce courriel est-il un courrier indésirable ou non ? »), ou d’une classification et segmentation complexes d’images par vision par ordinateur, il est toujours utile de pouvoir répartir les données en classes et de leur poser des questions.

Pour décrire le processus de manière plus scientifique, votre méthode de classification crée un modèle prédictif qui vous permet de faire correspondre les variables d’entrée aux variables de sortie.

![classification binaire ou multiclasse](../../../../translated_images/fr/binary-multiclass.b56d0c86c81105a6.webp)

> Problèmes binaires ou multiclasses que les algorithmes de classification doivent traiter. Infographie de [Jen Looper](https://twitter.com/jenlooper)

Avant de commencer à nettoyer nos données, à les visualiser et à les préparer pour nos tâches d’apprentissage automatique, découvrons quelques-unes des différentes façons dont l’apprentissage automatique peut servir à classifier des données.

Issue des [statistiques](https://wikipedia.org/wiki/Statistical_classification), la classification par apprentissage automatique classique utilise des caractéristiques, telles que `smoker`, `weight`, et `age` pour déterminer la _probabilité de développer la maladie X_. Comme dans les exercices de régression réalisés précédemment, cette technique d’apprentissage supervisé s’appuie sur des données étiquetées, et les algorithmes d’apprentissage automatique utilisent ces étiquettes pour classifier les données et prédire les classes (ou « caractéristiques ») d’un jeu de données et les affecter à un groupe ou à un résultat.

✅ Prenez un instant pour imaginer un jeu de données sur les cuisines. À quelles questions un modèle multiclasse pourrait-il répondre ? Et un modèle binaire ? Et si vous vouliez déterminer si une cuisine donnée était susceptible d’utiliser du fenugrec ? Et si vous vouliez savoir si, à partir d’un sac de courses rempli de badiane, d’artichauts, de chou-fleur et de raifort, vous pourriez préparer un plat indien typique ?

[![Paniers mystérieux complètement fous](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Cliquez sur l’image ci-dessus pour visionner une vidéo. Le principe de l’émission « Chopped » repose sur le « panier mystère » : les chefs doivent préparer un plat à partir d’un assortiment d’ingrédients choisi au hasard. Un modèle d’apprentissage automatique aurait certainement pu les aider!

## Bonjour, « classifieur »

La question que nous voulons poser à propos de ce jeu de données sur les cuisines est en fait une question **multiclasse**, car nous avons plusieurs cuisines nationales possibles à étudier. Étant donné un assortiment d’ingrédients, à quelle classe parmi toutes celles-ci les données correspondent-elles ?

Scikit-learn propose plusieurs algorithmes différents pour classifier des données, selon le type de problème que vous souhaitez résoudre. Dans les deux prochaines leçons, vous découvrirez plusieurs de ces algorithmes.

## Exercice : nettoyer et équilibrer vos données

La première tâche à accomplir, avant de commencer ce projet, consiste à nettoyer et à **équilibrer** vos données afin d’obtenir de meilleurs résultats. Commencez par le fichier _notebook.ipynb_ vierge à la racine de ce dossier.

La première chose à installer est [imblearn](https://imbalanced-learn.org/stable/). Il s’agit d’un paquet Scikit-learn qui vous permettra de mieux équilibrer les données (vous en apprendrez davantage sur cette tâche dans un instant).

1. Pour installer `imblearn`, exécutez `pip install`, comme ceci :

    ```python
    pip install imblearn
    ```

1. Importez les paquets nécessaires pour importer vos données et les visualiser, puis importez également `SMOTE` depuis `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Vous êtes maintenant prêt à lire et importer les données.

1. La tâche suivante consiste à importer les données :

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   En utilisant `read_csv()` vous lirez le contenu du fichier csv _cusines.csv_ et le placerez dans la variable `df`.

1. Vérifiez la forme des données :

    ```python
    df.head()
    ```

   Voici à quoi ressemblent les cinq premières lignes :

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Obtenez des informations sur ces données en appelant `info()`:

    ```python
    df.info()
    ```

    Votre sortie ressemble à ceci :

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Exercice : découvrir les cuisines

Les choses deviennent plus intéressantes. Découvrons la distribution des données pour chaque cuisine 

1. Tracez les données sous forme de barres en appelant `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![distribution des données sur les cuisines](../../../../translated_images/fr/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Découvrez la quantité de données disponible pour chaque cuisine et affichez-la :

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    la sortie ressemble à ceci :

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## À la découverte des ingrédients

Vous pouvez maintenant approfondir l’exploration des données et découvrir les ingrédients typiques de chaque cuisine. Il faut supprimer les données récurrentes qui créent de la confusion entre les cuisines. Examinons donc ce problème.

1. Créez une fonction `create_ingredient()` en Python pour créer un dataframe d’ingrédients. Cette fonction commencera par supprimer une colonne inutile, puis triera les ingrédients selon leur nombre d’occurrences :

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Vous pouvez maintenant utiliser cette fonction pour obtenir les dix ingrédients les plus populaires par cuisine.

1. Appelez `create_ingredient()` et tracez les données en appelant `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thaïe](../../../../translated_images/fr/thai.0269dbab2e78bd38.webp)

1. Faites de même pour les données japonaises :

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japonaise](../../../../translated_images/fr/japanese.30260486f2a05c46.webp)

1. Passons maintenant aux ingrédients chinois :

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![chinoise](../../../../translated_images/fr/chinese.e62cafa5309f111a.webp)

1. Tracez les ingrédients indiens :

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indienne](../../../../translated_images/fr/indian.2c4292002af1a1f9.webp)

1. Enfin, tracez les ingrédients coréens :

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![coréenne](../../../../translated_images/fr/korean.4a4f0274f3d9805a.webp)

1. Supprimez maintenant les ingrédients les plus courants qui créent de la confusion entre les différentes cuisines en appelant `drop()`: 

   Tout le monde aime le riz, l’ail et le gingembre!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Équilibrer le jeu de données

Maintenant que vous avez nettoyé les données, utilisez [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) — « Synthetic Minority Over-sampling Technique » — pour les équilibrer.

1. Appelez `fit_resample()`, cette stratégie génère de nouveaux échantillons par interpolation.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    En équilibrant vos données, vous obtiendrez de meilleurs résultats lors de leur classification. Pensez à une classification binaire. Si la plupart de vos données appartiennent à une classe, un modèle d’apprentissage automatique prédira cette classe plus fréquemment, simplement parce qu’elle est davantage représentée. L’équilibrage des données corrige toute répartition biaisée et contribue à réduire ce déséquilibre. 

1. Vous pouvez maintenant vérifier le nombre d’étiquettes par ingrédient :

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Votre sortie ressemble à ceci :

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Les données sont propres et équilibrées, et elles ont l’air délicieuses! 

1. La dernière étape consiste à enregistrer vos données équilibrées, y compris les étiquettes et les caractéristiques, dans un nouveau dataframe qui pourra être exporté dans un fichier :

    ```python
    transformed_df = pd.concat([transformed_label_df,transformed_feature_df],axis=1, join='outer')
    ```

1. Vous pouvez examiner une dernière fois les données à l’aide de `transformed_df.head()` et de `transformed_df.info()`. Enregistrez une copie de ces données pour les utiliser dans les prochaines leçons :

    ```python
    transformed_df.head()
    transformed_df.info()
    transformed_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Ce nouveau fichier CSV se trouve maintenant dans le dossier data à la racine.

---

## 🚀Défi

Ce programme contient plusieurs jeux de données intéressants. Parcourez les `data` dossiers et voyez s’ils contiennent des jeux de données adaptés à une classification binaire ou multiclasse. Quelles questions poseriez-vous à propos de ces données ?

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Révision et étude personnelle

Explorez l’API de SMOTE. Pour quels cas d’utilisation est-elle la plus adaptée ? Quels problèmes résout-elle ?

## Devoir 

[Explorez les méthodes de classification](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->