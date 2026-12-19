# Régression logistique pour prédire des catégories

![Infographie sur la régression logistique et la régression linéaire](../../../../translated_images/fr/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Cette leçon est disponible en R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Introduction

Dans cette dernière leçon sur la régression, nous allons examiner l’une des _techniques classiques_ de ML de base : la régression logistique. Cette technique permet de découvrir des motifs afin de prédire des catégories binaires. Ce bonbon est-il au chocolat ou non ? Cette maladie est-elle contagieuse ou non ? Ce client choisira-t-il ce produit ou non ? 

Dans cette leçon, vous apprendrez :

- Une nouvelle bibliothèque de visualisation des données
- Des techniques de régression logistique

✅ Approfondissez votre compréhension de cette forme de régression dans ce [module d’apprentissage](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Prérequis

Après avoir travaillé avec les données sur les citrouilles, nous les connaissons maintenant suffisamment pour constater qu’il existe une catégorie binaire que nous pouvons utiliser : `Color`.

Construisons un modèle de régression logistique pour prédire, à partir de certaines variables, _la couleur probable d’une citrouille donnée_ (orange 🎃 ou blanche 👻).

> Pourquoi parlons-nous de classification binaire dans une série de leçons consacrée à la régression ? Uniquement pour des raisons de commodité linguistique, car la régression logistique est [en réalité une méthode de classification](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), même si elle est fondée sur un modèle linéaire. Découvrez d’autres méthodes de classification des données dans la prochaine série de leçons.

## Définir la question

Pour nos besoins, nous exprimerons cela sous forme binaire : « Blanche » ou « Pas blanche ». Notre jeu de données comporte également une catégorie « rayée », mais elle est peu représentée ; nous ne l’utiliserons donc pas. De toute façon, elle disparaît lorsque nous supprimons les valeurs nulles du jeu de données.

> 🎃 Anecdote : nous appelons parfois les citrouilles blanches des citrouilles « fantômes ». Elles ne sont pas très faciles à sculpter, et sont donc moins populaires que les citrouilles orange, mais elles ont un bel aspect! Nous pourrions donc aussi reformuler notre question ainsi : « Fantôme » ou « Pas fantôme ». 👻

## À propos de la régression logistique

La régression logistique diffère de la régression linéaire, que vous avez étudiée précédemment, de plusieurs façons importantes.

[![ML pour les débutants – Comprendre la régression logistique pour la classification par apprentissage automatique](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une courte présentation vidéo de la régression logistique.

### Classification binaire

La régression logistique n’offre pas les mêmes fonctionnalités que la régression linéaire. La première prédit une catégorie binaire (« blanche ou pas blanche ») tandis que la seconde peut prédire des valeurs continues ; par exemple, en fonction de l’origine d’une citrouille et de la période de récolte, _de combien son prix augmentera_.

![Modèle de classification des citrouilles](../../../../translated_images/fr/pumpkin-classifier.562771f104ad5436.webp)
> Infographie par [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Autres types de classification

Il existe d’autres types de régression logistique, notamment la régression multinomiale et la régression ordinale :

- **Multinomiale**, qui comporte plus d’une catégorie : « Orange, blanche et rayée ».
- **Ordinale**, qui comporte des catégories ordonnées, utile si nous voulions classer nos résultats de façon logique, comme nos citrouilles, classées selon un nombre fini de tailles (mini,sm,med,lg,xl,xxl).

![Régression multinomiale et régression ordinale](../../../../translated_images/fr/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Les variables n’ont PAS besoin d’être corrélées

Vous vous souvenez que la régression linéaire fonctionnait mieux avec des variables davantage corrélées ? C’est l’inverse avec la régression logistique : les variables n’ont pas besoin d’être liées. Cela convient à ces données, qui présentent des corrélations assez faibles.

### Il vous faut beaucoup de données propres

La régression logistique donnera des résultats plus précis avec davantage de données. Notre petit jeu de données n’est pas optimal pour cette tâche ; gardez-le donc à l’esprit.

[![ML pour les débutants – Analyse et préparation des données pour la régression logistique](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une courte présentation vidéo de la préparation des données pour la régression linéaire

✅ Réfléchissez aux types de données qui se prêtent bien à la régression logistique

## Exercice – nettoyer les données

Commençons par nettoyer un peu les données, en supprimant les valeurs nulles et en ne sélectionnant que certaines colonnes :

1. Ajoutez le code suivant :

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Vous pouvez toujours jeter un coup d’œil à votre nouveau dataframe :

    ```python
    pumpkins.info
    ```

### Visualisation – graphique catégoriel

À présent, vous avez chargé à nouveau le [notebook de départ](./notebook.ipynb) contenant les données sur les citrouilles et vous les avez nettoyées afin de conserver un jeu de données comprenant quelques variables, notamment `Color`. Visualisons le dataframe dans le notebook à l’aide d’une autre bibliothèque : [Seaborn](https://seaborn.pydata.org/index.html), qui repose sur Matplotlib, que nous avons utilisé précédemment. 

Seaborn propose des méthodes pratiques pour visualiser vos données. Vous pouvez, par exemple, comparer la distribution des données pour chaque `Variety` et `Color` dans un graphique catégoriel.

1. Créez un tel graphique à l’aide de la `catplot` fonction, en utilisant nos données sur les citrouilles `pumpkins`et en indiquant une correspondance de couleurs pour chaque catégorie de citrouille (orange ou blanche):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Une grille de données visualisées](../../../../translated_images/fr/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Prétraitement des données : encodage des caractéristiques et des étiquettes
Toutes les colonnes de notre jeu de données sur les citrouilles contiennent des valeurs de type chaîne. Les humains comprennent intuitivement les données catégorielles, mais pas les machines. Les algorithmes d’apprentissage automatique fonctionnent bien avec des nombres. C’est pourquoi l’encodage est une étape très importante du prétraitement des données : il permet de convertir les données catégorielles en données numériques sans perdre d’informations. Un bon encodage permet de construire un bon modèle.

Il existe deux principaux types d’encodeurs pour encoder les caractéristiques :

1. Encodeur ordinal : il convient aux variables ordinales, c’est-à-dire aux variables catégorielles dont les données suivent un ordre logique, comme la colonne `Item Size` de notre jeu de données. Il établit une correspondance où chaque catégorie est représentée par un nombre correspondant à son rang dans la colonne.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Encodeur catégoriel : il convient aux variables nominales, c’est-à-dire aux variables catégorielles dont les données ne suivent pas d’ordre logique, comme toutes les caractéristiques autres que `Item Size` dans notre jeu de données. Il s’agit d’un encodage one-hot, ce qui signifie que chaque catégorie est représentée par une colonne binaire : la variable encodée vaut 1 si la citrouille appartient à cette variété, et 0 dans le cas contraire.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Ensuite, `ColumnTransformer` sert à combiner plusieurs encodeurs en une seule étape et à les appliquer aux colonnes appropriées.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
En revanche, pour encoder l’étiquette, nous utilisons la classe `LabelEncoder` de scikit-learn, une classe utilitaire qui permet de normaliser les étiquettes afin qu’elles ne contiennent que des valeurs comprises entre 0 et n_classes-1 (ici, 0 et 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Une fois les caractéristiques et l’étiquette encodées, nous pouvons les fusionner dans un nouveau dataframe `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Quels sont les avantages d’utiliser un encodeur ordinal pour la colonne `Item Size` ?

### Analyser les relations entre les variables

Maintenant que nous avons prétraité nos données, nous pouvons analyser les relations entre les caractéristiques et l’étiquette afin d’évaluer dans quelle mesure le modèle pourra prédire l’étiquette à partir des caractéristiques.
La meilleure façon d’effectuer ce type d’analyse consiste à représenter les données sur un graphique. Nous utiliserons à nouveau la fonction `catplot` de Seaborn pour visualiser les relations entre `Item Size`,  `Variety` et `Color` dans un graphique catégoriel. Pour mieux représenter les données, nous utiliserons la colonne encodée `Item Size` et la colonne non encodée `Variety` .

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Un catplot de données visualisées](../../../../translated_images/fr/pumpkins_catplot_2.87a354447880b388.webp)

### Utiliser un graphique en essaim

Puisque Color est une catégorie binaire (Blanche ou pas), il faut adopter une « approche [spécialisée](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) pour la visualisation ». Il existe d’autres façons de visualiser la relation entre cette catégorie et les autres variables. 

Vous pouvez visualiser des variables côte à côte avec les graphiques de Seaborn.

1. Essayez un graphique en essaim pour montrer la distribution des valeurs :

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Un essaim de données visualisées](../../../../translated_images/fr/swarm_2.efeacfca536c2b57.webp)

**Attention**: le code ci-dessus peut générer un avertissement, car seaborn ne parvient pas à représenter autant de points de données dans un graphique en essaim. Une solution possible consiste à réduire la taille du marqueur à l’aide du paramètre « size ». Sachez toutefois que cela affecte la lisibilité du graphique.


> **🧮 Place aux maths**
>
> La régression logistique repose sur le concept du « maximum de vraisemblance » et utilise des [fonctions sigmoïdes](https://wikipedia.org/wiki/Sigmoid_function). Sur un graphique, une « fonction sigmoïde » a la forme d’un « S ». Elle prend une valeur et la transforme en une valeur comprise entre 0 et 1. Sa courbe est également appelée « courbe logistique ». Sa formule est la suivante :
>
> ![fonction logistique](../../../../translated_images/fr/sigmoid.8b7ba9d095c789cf.webp)
>
> où le point médian de la sigmoïde se situe à la valeur 0 de x, L est la valeur maximale de la courbe et k représente sa pente. Si le résultat de la fonction est supérieur à 0,5, la classe « 1 » du choix binaire est attribuée à l’étiquette en question. Sinon, elle est classée comme « 0 ».

## Construire votre modèle

Construire un modèle pour effectuer une classification binaire est étonnamment simple avec Scikit-learn.

[![ML pour les débutants – Régression logistique pour la classification des données](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une courte présentation vidéo de la création d’un modèle de régression linéaire

1. Sélectionnez les variables que vous souhaitez utiliser dans votre modèle de classification, puis divisez les jeux d’entraînement et de test en appelant `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Vous pouvez maintenant entraîner votre modèle en appelant `fit()` avec vos données d’entraînement, puis afficher son résultat :

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Consultez le tableau de bord de votre modèle. Le résultat n’est pas mauvais, compte tenu des quelque 1 000 lignes de données dont vous disposez :

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Mieux comprendre grâce à une matrice de confusion

Vous pouvez obtenir un rapport récapitulatif des [termes](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) en affichant les éléments ci-dessus, mais vous comprendrez peut-être plus facilement votre modèle en utilisant une [matrice de confusion](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) pour nous aider à comprendre ses performances.

> 🎓 Une «[matrice de confusion](https://wikipedia.org/wiki/Confusion_matrix)' (ou « matrice d’erreurs ») est un tableau qui indique les faux et vrais positifs et négatifs de votre modèle, permettant ainsi d’évaluer la précision de ses prédictions.

1. Pour utiliser une matrice de confusion, appelez `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Examinez la matrice de confusion de votre modèle :

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Dans Scikit-learn, les lignes des matrices de confusion (de l’axe 0) correspondent aux étiquettes réelles et les colonnes de (l’axe 1) aux étiquettes prédites.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  VN   |  FP   |
|   1   |  FN   |  VP   |

Que se passe-t-il ici ? Supposons que notre modèle doive classer les citrouilles dans l’une de deux catégories binaires : « blanche » et « pas blanche ».

- Si votre modèle prédit qu’une citrouille n’est pas blanche et qu’elle appartient réellement à la catégorie « pas blanche », on parle de vrai négatif, représenté par le nombre en haut à gauche.
- Si votre modèle prédit qu’une citrouille est blanche alors qu’elle appartient en réalité à la catégorie « pas blanche », on parle de faux négatif, représenté par le nombre en bas à gauche. 
- Si votre modèle prédit qu’une citrouille n’est pas blanche alors qu’elle appartient en réalité à la catégorie « blanche », on parle de faux positif, représenté par le nombre en haut à droite. 
- Si votre modèle prédit qu’une citrouille est blanche et qu’elle appartient réellement à la catégorie « blanche », on parle de vrai positif, représenté par le nombre en bas à droite.

Comme vous l’avez peut-être deviné, il est préférable d’avoir davantage de vrais positifs et de vrais négatifs, et moins de faux positifs et de faux négatifs : cela signifie que le modèle est plus performant.

Quel est le lien entre la matrice de confusion, la précision et le rappel ? Rappelez-vous que le rapport de classification affiché plus haut indiquait la précision (0.85) et le rappel (0.67).

Précision = vp / (vp + fp) = 22 / (22 + 4) = 0.8461538461538461

Rappel = vp / (vp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ Q : D’après la matrice de confusion, quels sont les résultats du modèle ? R : Pas mal ; il y a un bon nombre de vrais négatifs, mais aussi quelques faux négatifs. 

Revenons aux termes que nous avons vus plus tôt, à l’aide de la correspondance de la matrice de confusion entre TP/TN et FP/FN :

🎓 Précision : TP/(TP + FP) La proportion d’instances pertinentes parmi les instances récupérées (p. ex., les étiquettes correctement attribuées)

🎓 Rappel : TP/(TP + FN) La proportion d’instances pertinentes qui ont été récupérées, qu’elles aient été correctement étiquetées ou non

🎓 Score F1 : (2 * précision * rappel)/(précision + rappel) Une moyenne pondérée de la précision et du rappel, la meilleure valeur étant 1 et la pire 0

🎓 Support : le nombre d’occurrences de chaque étiquette récupérée

🎓 Exactitude : (TP + TN)/(TP + TN + FP + FN) Le pourcentage d’étiquettes prédites correctement pour un échantillon.

🎓 Moyenne macro : calcul de la moyenne non pondérée des métriques pour chaque étiquette, sans tenir compte du déséquilibre des étiquettes.

🎓 Moyenne pondérée : calcul de la moyenne des métriques pour chaque étiquette, en tenant compte du déséquilibre des étiquettes en les pondérant par leur support (le nombre d’instances réelles pour chaque étiquette).

✅ À votre avis, quelle métrique devriez-vous surveiller si vous voulez que votre modèle réduise le nombre de faux négatifs ?

## Visualiser la courbe ROC de ce modèle

[![ML pour les débutants - Analyser les performances d’une régression logistique à l’aide des courbes ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Cliquez sur l’image ci-dessus pour voir une courte présentation vidéo des courbes ROC

Réalisons une visualisation de plus pour observer la fameuse courbe « ROC » :

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

À l’aide de Matplotlib, tracez la courbe [caractéristique de fonctionnement du récepteur](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) ou ROC. Les courbes ROC sont souvent utilisées pour obtenir un aperçu des résultats d’un classificateur en matière de vrais et de faux positifs. « Les courbes ROC représentent généralement le taux de vrais positifs sur l’axe Y et le taux de faux positifs sur l’axe X. » L’inclinaison de la courbe et l’espace entre la ligne médiane et la courbe sont donc importants : la courbe doit rapidement monter et dépasser la ligne. Dans notre cas, il y a d’abord des faux positifs, puis la ligne monte et dépasse correctement la ligne :

![ROC](../../../../translated_images/fr/ROC_2.777f20cdfc4988ca.webp)

Enfin, utilisez l’API de [`roc_auc_score` Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) pour calculer la véritable « aire sous la courbe » (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Le résultat est `0.9749908725812341`. Puisque l’AUC varie de 0 à 1, vous souhaitez obtenir un score élevé : un modèle dont les prédictions sont correctes à 100 % aurait une AUC de 1 ; dans ce cas, le modèle est _plutôt bon_. 

Dans les prochaines leçons sur la classification, vous apprendrez à améliorer progressivement les scores de votre modèle. Mais pour l’instant, félicitations! Vous avez terminé ces leçons sur la régression!

---
## 🚀Défi

Il y a encore beaucoup à explorer au sujet de la régression logistique! Mais la meilleure façon d’apprendre est d’expérimenter. Trouvez un jeu de données adapté à ce type d’analyse et construisez un modèle avec celui-ci. Qu’apprenez-vous ? Conseil : essayez [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) pour trouver des jeux de données intéressants.

## [Quiz de fin de cours](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Révision et étude personnelle

Lisez les premières pages de [cet article de Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) sur quelques applications pratiques de la régression logistique. Réfléchissez aux tâches qui conviennent mieux à l’un ou l’autre des types de régression que nous avons étudiés jusqu’à présent. Quelle méthode serait la plus adaptée ?

## Devoir 

[Réessayer cette régression](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->