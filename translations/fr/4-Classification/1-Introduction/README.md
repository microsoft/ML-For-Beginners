# Introduction à la classification

Dans ces quatre leçons, vous allez explorer un domaine fondamental de l’apprentissage automatique classique : la _classification_. Nous allons découvrir comment utiliser divers algorithmes de classification avec un jeu de données sur toutes les brillantes cuisines d’Asie et d’Inde. J’espère que vous avez faim!

![une pincée!](../../../../translated_images/fr/pinch.1b035ec9ba7e0d40.webp)

> Célébrez les cuisines panasiatiques dans ces leçons! Image de [Jen Looper](https://twitter.com/jenlooper)

La classification est une forme d’ [apprentissage supervisé](https://wikipedia.org/wiki/Supervised_learning) qui a beaucoup de points communs avec les techniques de régression. Si l’apprentissage automatique consiste à prédire des valeurs ou des noms à partir de jeux de données, la classification se divise généralement en deux catégories : _classification binaire_ et _classification multiclasse_.

[![Introduction à la classification](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : John Guttag, du MIT, présente la classification

À retenir :

- **La régression linéaire** vous a aidé à prédire les relations entre les variables et à faire des prédictions précises sur la position d’un nouveau point de données par rapport à cette droite. Vous pouviez donc prédire _quel serait le prix d’une citrouille en septembre plutôt qu’en décembre_, par exemple.
- **La régression logistique** vous a aidé à découvrir des « catégories binaires » : à ce prix, _cette citrouille est-elle orange ou non_?

La classification utilise divers algorithmes pour déterminer d’autres façons d’attribuer une étiquette ou une classe à un point de données. Travaillons avec ces données sur les cuisines pour voir si, en observant un groupe d’ingrédients, nous pouvons déterminer sa cuisine d’origine.

## [Quiz avant la leçon](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Cette leçon est disponible en R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introduction

La classification est l’une des activités fondamentales des chercheurs en apprentissage automatique et des spécialistes en science des données. De la classification élémentaire d’une valeur binaire (« Ce courriel est-il un pourriel ou non ? »)à la classification et à la segmentation complexes d’images par vision par ordinateur, il est toujours utile de pouvoir trier les données en classes et de leur poser des questions.

Pour décrire le processus de manière plus scientifique, votre méthode de classification crée un modèle prédictif qui vous permet de cartographier la relation entre les variables d’entrée et les variables de sortie.

![classification binaire ou multiclasse](../../../../translated_images/fr/binary-multiclass.b56d0c86c81105a6.webp)

> Problèmes binaires et multiclasse que les algorithmes de classification doivent traiter. Infographie de [Jen Looper](https://twitter.com/jenlooper)

Avant de commencer à nettoyer nos données, à les visualiser et à les préparer pour nos tâches d’apprentissage automatique, découvrons quelques-unes des différentes façons dont l’apprentissage automatique peut être utilisé pour classer les données.

Issue des [statistiques](https://wikipedia.org/wiki/Statistical_classification)la classification par apprentissage automatique classique utilise des caractéristiques telles que `smoker`, `weight`et `age` pour déterminer la _probabilité de développer la maladie X_. Comme dans les exercices de régression que vous avez effectués précédemment, cette technique d’apprentissage supervisé utilise des données étiquetées, et les algorithmes d’apprentissage automatique se servent de ces étiquettes pour classer les données et prédire les classes (ou « caractéristiques ») d’un jeu de données et les attribuer à un groupe ou à un résultat.

✅ Prenez un instant pour imaginer un jeu de données sur les cuisines. À quelles questions un modèle multiclasse pourrait-il répondre ? Et un modèle binaire ? Et si vous vouliez déterminer si une cuisine donnée était susceptible d’utiliser du fenugrec ? Et si vous vouliez savoir si, avec un sac de courses contenant de l’anis étoilé, des artichauts, du chou-fleur et du raifort, vous pourriez préparer un plat indien typique ?

[![Paniers mystères insolites](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo. Le principe de l’émission « Chopped » repose sur le « panier mystère », à partir duquel les chefs doivent préparer un plat avec une sélection aléatoire d’ingrédients. Un modèle d’apprentissage automatique aurait certainement pu les aider!

## Bonjour, « classificateur »

La question que nous voulons poser à propos de ce jeu de données sur les cuisines est en fait une question **multiclasse**, car nous avons plusieurs cuisines nationales possibles. Avec un lot d’ingrédients, à quelle classe parmi toutes celles-ci les données correspondront-elles ?

Scikit-learn propose plusieurs algorithmes différents pour classer les données, selon le type de problème que vous souhaitez résoudre. Dans les deux prochaines leçons, vous découvrirez plusieurs de ces algorithmes.

## Exercice : nettoyer et équilibrer vos données

La première tâche à accomplir avant de commencer ce projet consiste à nettoyer vos données et à découvrir comment les **équilibrer** Commencez par le fichier vierge _notebook.ipynb_ à la racine de ce dossier.

Le premier élément à installer est [imblearn](https://imbalanced-learn.org/stable/). Il s’agit d’un package Scikit-learn qui vous permettra de mieux équilibrer les données (vous en apprendrez davantage sur cette tâche dans un instant).

1. Pour installer `imblearn`, exécutez `pip install`, comme ceci :

    ```python
    pip install imblearn
    ```

1. Importez les packages nécessaires pour importer vos données et les visualiser ; importez également `SMOTE` depuis `imblearn`.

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

   En utilisant `read_csv()` vous lirez le contenu du fichier CSV _cusines.csv_ et le placerez dans la variable `df`.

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

    Le résultat ressemble à ceci :

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Exercice : découvrir les cuisines

Les choses deviennent maintenant plus intéressantes. Découvrons la répartition des données par cuisine 

1. Représentez les données sous forme d’histogramme en appelant `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![répartition des données par cuisine](../../../../translated_images/fr/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Découvrez le nombre de données disponibles pour chaque cuisine et affichez-le :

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

    le résultat ressemble à ceci :

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Découvrir les ingrédients

Vous pouvez maintenant examiner les données de plus près et découvrir quels sont les ingrédients typiques de chaque cuisine. Vous devriez supprimer les données récurrentes qui prêtent à confusion entre les cuisines. Intéressons-nous donc à ce problème.

1. Créez une fonction `create_ingredient()` en Python pour créer un dataframe d’ingrédients. Cette fonction commencera par supprimer une colonne inutile et triera les ingrédients selon leur fréquence :

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Vous pouvez maintenant utiliser cette fonction pour obtenir les dix ingrédients les plus populaires dans chaque cuisine.

1. Appelez `create_ingredient()` et tracez le graphique en appelant `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thaïlandaise](../../../../translated_images/fr/thai.0269dbab2e78bd38.webp)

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

1. Tracez le graphique des ingrédients indiens :

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indienne](../../../../translated_images/fr/indian.2c4292002af1a1f9.webp)

1. Enfin, tracez le graphique des ingrédients coréens :

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![coréenne](../../../../translated_images/fr/korean.4a4f0274f3d9805a.webp)

1. Supprimez maintenant les ingrédients les plus courants qui prêtent à confusion entre les différentes cuisines en appelant `drop()`: 

   Tout le monde aime le riz, l’ail et le gingembre!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Équilibrer le jeu de données

Maintenant que vous avez nettoyé les données, utilisez [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) — « Synthetic Minority Over-sampling Technique » — pour les équilibrer.

Il s’agit uniquement d’une démonstration : nous enregistrerons les données nettoyées d’origine, et non ces échantillons synthétiques. Dans les prochaines leçons, séparez d’abord les données, puis appliquez SMOTE uniquement à l’ensemble d’entraînement. Le rééchantillonnage avant la séparation entraîne une fuite d’informations entre les échantillons d’entraînement et de test et peut gonfler les scores d’évaluation. L’ensemble de test ne doit contenir que les échantillons d’origine, avec leur répartition naturelle par classe. Pour la validation croisée, utilisez un `imblearn` pipeline afin que SMOTE ne s’exécute qu’à l’intérieur de chaque pli d’entraînement.

1. Appelez `fit_resample()`; cette stratégie génère de nouveaux échantillons par interpolation.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    En équilibrant vos données, vous obtiendrez de meilleurs résultats lors de leur classification. Pensez à une classification binaire. Si la plupart de vos données appartiennent à une seule classe, un modèle d’apprentissage automatique prédira cette classe plus souvent, simplement parce qu’elle est davantage représentée. L’équilibrage des données corrige toute distribution asymétrique et contribue à réduire ce déséquilibre. 

1. Vous pouvez maintenant vérifier le nombre d’étiquettes pour chaque ingrédient :

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Le résultat ressemble à ceci :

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

1. La dernière étape consiste à combiner les étiquettes d’origine et les caractéristiques nettoyées, tout en préservant les données non équilibrées pour les prochaines leçons :

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Vous pouvez examiner une dernière fois les données à l’aide de `cleaned_df.head()` et de `cleaned_df.info()`. Enregistrez une copie de ces données pour les prochaines leçons :

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Ce nouveau fichier CSV se trouve maintenant dans le dossier data à la racine.

---

## 🚀Défi

Ce programme contient plusieurs jeux de données intéressants. Parcourez les `data` dossiers et voyez si certains contiennent des jeux de données adaptés à une classification binaire ou multiclasse. Quelles questions poseriez-vous à propos de ce jeu de données ?

## [Quiz après la leçon](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Révision et autoformation

Explorez l’API de SMOTE. À quels cas d’utilisation convient-elle le mieux ? Quels problèmes permet-elle de résoudre ?

## Devoir 

[Explorez les méthodes de classification](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->