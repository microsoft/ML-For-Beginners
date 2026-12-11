# Régression logistique pour prédire des catégories

![Infographie sur la régression logistique et linéaire](../../../../translated_images/fr/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Cette leçon est disponible en R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Introduction

Dans cette dernière leçon sur la régression, l’une des techniques de ML _classiques_ de base, nous allons examiner la régression logistique. Cette technique permet de découvrir des schémas afin de prédire des catégories binaires. Ce bonbon est-il au chocolat ou non ? Cette maladie est-elle contagieuse ou non ? Ce client choisira-t-il ce produit ou non ? 

Dans cette leçon, vous apprendrez :

- Une nouvelle bibliothèque de visualisation des données
- Des techniques de régression logistique

✅ Approfondissez votre compréhension de ce type de régression dans ce [module d’apprentissage](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Prérequis

Après avoir travaillé avec les données sur les citrouilles, nous les connaissons suffisamment pour constater qu’il existe une catégorie binaire avec laquelle nous pouvons travailler : `Color`.

Construisons un modèle de régression logistique pour prédire, à partir de certaines variables, _la couleur probable d’une citrouille donnée_ (orange 🎃 ou blanche 👻).

> Pourquoi parlons-nous de classification binaire dans une leçon consacrée à la régression ? C’est uniquement par commodité linguistique, car la régression logistique est [en réalité une méthode de classification](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), même si elle repose sur une approche linéaire. Découvrez d’autres façons de classer les données dans le prochain groupe de leçons.

## Définir la question

Pour nos besoins, nous exprimerons cela sous forme binaire : « Blanche » ou « Pas blanche ». Notre jeu de données comporte également une catégorie « rayée », mais il n’y en a que quelques exemples, donc nous ne l’utiliserons pas. Elle disparaît de toute façon une fois les valeurs nulles retirées du jeu de données.

> 🎃 Le saviez-vous ? Les citrouilles blanches sont parfois appelées citrouilles « fantômes ». Elles ne sont pas très faciles à sculpter, donc elles sont moins populaires que les oranges, mais elles sont jolies! Nous pourrions donc aussi reformuler notre question ainsi : « Fantôme » ou « Pas fantôme ». 👻

## À propos de la régression logistique

La régression logistique diffère de la régression linéaire, que vous avez étudiée précédemment, à quelques égards importants.

[![ML pour débutants - Comprendre la régression logistique pour la classification en apprentissage automatique](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Cliquez sur l’image ci-dessus pour visionner une courte présentation vidéo de la régression logistique.

### Classification binaire

La régression logistique n’offre pas les mêmes fonctionnalités que la régression linéaire. La première prédit une catégorie binaire (« blanche ou pas blanche ») tandis que la seconde peut prédire des valeurs continues, par exemple, en fonction de la provenance d’une citrouille et de la période de récolte, _de combien son prix va augmenter_.

![Modèle de classification des citrouilles](../../../../translated_images/fr/pumpkin-classifier.562771f104ad5436.webp)
> Infographie de [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Autres classifications

Il existe d’autres types de régression logistique, notamment la régression multinomiale et la régression ordinale :

- **Multinomiale**, qui comporte plus de deux catégories : « orange, blanche et rayée ».
- **Ordinale**, qui comporte des catégories ordonnées ; elle est utile si nous souhaitons ordonner logiquement nos résultats, comme nos citrouilles classées selon un nombre fini de tailles (mini, petite, moyenne, grande, très grande, très très grande).

![Régression multinomiale et ordinale](../../../../translated_images/fr/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Les variables NE DOIVENT PAS être corrélées

Vous vous souvenez que la régression linéaire fonctionnait mieux avec des variables davantage corrélées ? La régression logistique, c’est l’inverse : les variables n’ont pas besoin d’être liées. Cela convient à ces données, qui présentent des corrélations plutôt faibles.

### Il faut beaucoup de données propres

La régression logistique donne des résultats plus précis si vous utilisez davantage de données. Notre petit jeu de données n’est pas optimal pour cette tâche, gardez-le donc à l’esprit.

[![ML pour débutants - Analyse et préparation des données pour la régression logistique](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Cliquez sur l’image ci-dessus pour visionner une courte présentation vidéo de la préparation des données pour la régression linéaire

✅ Réfléchissez aux types de données qui se prêtent bien à la régression logistique

## Exercice - nettoyer les données

Tout d’abord, nettoyez un peu les données en supprimant les valeurs nulles et en ne sélectionnant que certaines colonnes :

1. Ajoutez le code suivant :

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins.dropna(inplace=True)
    ```

    Vous pouvez toujours jeter un coup d’œil à votre nouveau dataframe :

    ```python
    pumpkins.info
    ```

### Visualisation - graphique catégoriel

À présent, vous avez chargé à nouveau le [notebook de démarrage](./notebook.ipynb) contenant les données sur les citrouilles et vous les avez nettoyées afin de conserver un jeu de données comprenant quelques variables, dont `Color`. Visualisons le dataframe dans le notebook à l’aide d’une autre bibliothèque : [Seaborn](https://seaborn.pydata.org/index.html), construite sur Matplotlib, que nous avons utilisée précédemment. 

Seaborn propose des façons ingénieuses de visualiser vos données. Par exemple, vous pouvez comparer les distributions des données pour chaque `Variety` et `Color` dans un graphique catégoriel.

1. Créez un tel graphique à l’aide de la `catplot` fonction, avec nos données sur les citrouilles `pumpkins`, et en spécifiant une association de couleurs pour chaque catégorie de citrouilles (orange ou blanche):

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
Notre jeu de données sur les citrouilles contient des valeurs de type chaîne dans toutes ses colonnes. Travailler avec des données catégorielles est intuitif pour les humains, mais pas pour les machines. Les algorithmes d’apprentissage automatique fonctionnent bien avec des nombres. C’est pourquoi l’encodage est une étape très importante de la phase de prétraitement des données : il permet de convertir les données catégorielles en données numériques sans perdre d’informations. Un bon encodage permet de construire un bon modèle.

Il existe deux principaux types d’encodeurs pour l’encodage des caractéristiques :

1. Encodeur ordinal : il convient aux variables ordinales, c’est-à-dire aux variables catégorielles dont les données suivent un ordre logique, comme la colonne `Item Size` dans notre jeu de données. Il crée une correspondance dans laquelle chaque catégorie est représentée par un nombre correspondant à sa position dans l’ordre des catégories de la colonne.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Encodeur catégoriel : il convient aux variables nominales, c’est-à-dire aux variables catégorielles dont les données ne suivent pas d’ordre logique, comme toutes les caractéristiques autres que `Item Size` dans notre jeu de données. Il s’agit d’un encodage one-hot : chaque catégorie est représentée par une colonne binaire. La variable encodée vaut 1 si la citrouille appartient à cette variété, et 0 sinon.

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
D’autre part, pour encoder l’étiquette, nous utilisons la classe scikit-learn `LabelEncoder` qui est une classe utilitaire permettant de normaliser les étiquettes afin qu’elles ne contiennent que des valeurs comprises entre 0 et n_classes-1 (ici, 0 et 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Une fois les caractéristiques et l’étiquette encodées, nous pouvons les fusionner dans un nouveau dataframe `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Quels sont les avantages de l’utilisation d’un encodeur ordinal pour la colonne `Item Size` ?

### Analyser les relations entre les variables

Maintenant que nous avons prétraité nos données, nous pouvons analyser les relations entre les caractéristiques et l’étiquette afin d’avoir une idée de la capacité du modèle à prédire l’étiquette à partir des caractéristiques.
La meilleure façon de réaliser ce type d’analyse est de représenter les données graphiquement. Nous allons à nouveau utiliser la fonction Seaborn `catplot` pour visualiser les relations entre `Item Size`,  `Variety` et `Color` dans un graphique catégoriel. Pour mieux représenter les données, nous utiliserons la colonne encodée `Item Size` et la colonne non encodée `Variety` .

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

Comme Color est une catégorie binaire (Blanche ou pas), elle nécessite une « approche [spécialisée](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) de visualisation ». Il existe d’autres façons de visualiser la relation entre cette catégorie et d’autres variables. 

Vous pouvez visualiser côte à côte des variables à l’aide des graphiques Seaborn.

1. Essayez un graphique en essaim pour montrer la distribution des valeurs :

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Un essaim de données visualisées](../../../../translated_images/fr/swarm_2.efeacfca536c2b57.webp)

**Attention**: le code ci-dessus peut générer un avertissement, car seaborn ne parvient pas à représenter autant de points de données dans un graphique en essaim. Une solution possible consiste à réduire la taille des marqueurs en utilisant le paramètre 'size'. Cependant, sachez que cela affecte la lisibilité du graphique.


> **🧮 Place aux maths**
>
> La régression logistique repose sur le concept de « maximum de vraisemblance », à l’aide de [fonctions sigmoïdes](https://wikipedia.org/wiki/Sigmoid_function). Sur un graphique, une « fonction sigmoïde » a la forme d’un « S ». Elle prend une valeur et la transforme en une valeur comprise entre 0 et 1. Sa courbe est également appelée « courbe logistique ». Sa formule est la suivante :
>
> ![fonction logistique](../../../../translated_images/fr/sigmoid.8b7ba9d095c789cf.webp)
>
> où le point médian de la sigmoïde se trouve à la valeur 0 de x, L correspond à la valeur maximale de la courbe et k à sa pente. Si le résultat de la fonction est supérieur à 0,5, la classe « 1 » du choix binaire sera attribuée à l’étiquette concernée. Sinon, elle sera classée comme « 0 ».

## Construire votre modèle

La construction d’un modèle permettant d’effectuer cette classification binaire est étonnamment simple avec Scikit-learn.

[![ML pour débutants - Régression logistique pour la classification des données](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Cliquez sur l’image ci-dessus pour visionner une courte présentation vidéo de la construction d’un modèle de régression linéaire

1. Sélectionnez les variables que vous souhaitez utiliser dans votre modèle de classification, puis séparez les ensembles d’entraînement et de test en appelant `train_test_split()`:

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

    Jetez un coup d’œil au tableau de bord de votre modèle. Ce n’est pas mal, sachant que vous n’avez qu’environ 1 000 lignes de données :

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

Vous pouvez obtenir un rapport de synthèse [des termes](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) en affichant les éléments ci-dessus, mais vous comprendrez peut-être plus facilement votre modèle en utilisant une [matrice de confusion](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) pour nous aider à comprendre ses performances.

> 🎓 Une «[matrice de confusion](https://wikipedia.org/wiki/Confusion_matrix)' (ou « matrice d’erreurs ») est un tableau qui présente les vrais et faux positifs et négatifs de votre modèle, afin d’évaluer la précision de ses prédictions.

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

Dans Scikit-learn, les lignes des matrices de confusion (de l’axe 0) correspondent aux étiquettes réelles et les colonnes (de l’axe 1) aux étiquettes prédites.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  VN   |  FP   |
|   1   |  FN   |  VP   |

Que se passe-t-il ici ? Supposons que l’on demande à notre modèle de classer des citrouilles dans deux catégories binaires : « blanche » et « pas blanche ».

- Si votre modèle prédit qu’une citrouille n’est pas blanche et qu’elle appartient effectivement à la catégorie « pas blanche », on parle de vrai négatif, représenté par le nombre en haut à gauche.
- Si votre modèle prédit qu’une citrouille est blanche et qu’elle appartient en réalité à la catégorie « pas blanche », on parle de faux négatif, représenté par le nombre en bas à gauche. 
- Si votre modèle prédit qu’une citrouille n’est pas blanche et qu’elle appartient en réalité à la catégorie « blanche », on parle de faux positif, représenté par le nombre en haut à droite. 
- Si votre modèle prédit qu’une citrouille est blanche et qu’elle appartient effectivement à la catégorie « blanche », on parle de vrai positif, représenté par le nombre en bas à droite.

Comme vous l’avez probablement deviné, il est préférable d’avoir un nombre plus élevé de vrais positifs et de vrais négatifs, et un nombre plus faible de faux positifs et de faux négatifs, ce qui signifie que le modèle est plus performant.

Quel est le lien entre la matrice de confusion, la précision et le rappel ? Souvenez-vous : le rapport de classification affiché ci-dessus indiquait la précision (0.85) et le rappel (0.67).

Précision = vp / (vp + fp) = 22 / (22 + 4) = 0.8461538461538461

Rappel = vp / (vp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ Q : D'après la matrice de confusion, comment le modèle s'est-il comporté ? R : Pas mal ; il y a un bon nombre de vrais négatifs, mais aussi quelques faux négatifs. 

Revenons sur les termes vus précédemment à l'aide de la correspondance de la matrice de confusion entre TP/TN et FP/FN :

🎓 Précision : TP/(TP + FP) La fraction des instances pertinentes parmi les instances récupérées (p. ex. quelles étiquettes ont été correctement attribuées)

🎓 Rappel : TP/(TP + FN) La fraction des instances pertinentes qui ont été récupérées, qu'elles aient été correctement étiquetées ou non

🎓 Score F1 : (2 * précision * rappel)/(précision + rappel) Une moyenne pondérée de la précision et du rappel, où le meilleur score est 1 et le pire 0

🎓 Support : le nombre d'occurrences récupérées pour chaque étiquette

🎓 Exactitude : (TP + TN)/(TP + TN + FP + FN) Le pourcentage d'étiquettes prédites correctement pour un échantillon.

🎓 Moyenne macro : calcul de la moyenne non pondérée des métriques pour chaque étiquette, sans tenir compte du déséquilibre entre les étiquettes.

🎓 Moyenne pondérée : calcul de la moyenne des métriques pour chaque étiquette, en tenant compte du déséquilibre entre les étiquettes en les pondérant selon leur support (le nombre d'instances réelles pour chaque étiquette).

✅ À votre avis, quelle métrique devriez-vous surveiller si vous voulez que votre modèle réduise le nombre de faux négatifs ?

## Visualiser la courbe ROC de ce modèle

[![Apprentissage automatique pour les débutants - Analyse des performances de la régression logistique à l'aide des courbes ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Cliquez sur l'image ci-dessus pour voir une courte présentation vidéo des courbes ROC

Faisons une autre visualisation pour voir la courbe dite « ROC » :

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

À l'aide de Matplotlib, tracez la [caractéristique de fonctionnement du récepteur](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) ou ROC. Les courbes ROC sont souvent utilisées pour visualiser les résultats d'un classificateur en termes de vrais positifs et de faux positifs. « Les courbes ROC présentent généralement le taux de vrais positifs sur l'axe Y et le taux de faux positifs sur l'axe X. » La pente de la courbe et l'espace entre la ligne médiane et la courbe sont donc importants : vous voulez une courbe qui monte rapidement et dépasse cette ligne. Dans notre cas, il y a d'abord des faux positifs, puis la courbe monte et dépasse correctement la ligne :

![ROC](../../../../translated_images/fr/ROC_2.777f20cdfc4988ca.webp)

Enfin, utilisez l' [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) de Scikit-learn pour calculer la véritable « aire sous la courbe » (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Le résultat est `0.9749908725812341`. Comme l'AUC varie de 0 à 1, vous voulez obtenir un score élevé, car un modèle dont les prédictions sont correctes à 100 % aura une AUC de 1 ; dans ce cas, le modèle est _plutôt bon_. 

Dans les prochaines leçons sur la classification, vous apprendrez à améliorer les scores de votre modèle par itérations. Mais pour l'instant, félicitations! Vous avez terminé ces leçons sur la régression!

---
## 🚀Défi

Il y a encore beaucoup à explorer au sujet de la régression logistique! Mais la meilleure façon d'apprendre est d'expérimenter. Trouvez un jeu de données adapté à ce type d'analyse et créez un modèle à partir de celui-ci. Qu'apprenez-vous ? Astuce : essayez [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) pour trouver des jeux de données intéressants.

## [Quiz de fin de cours](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Révision et étude autonome

Lisez les premières pages de [cet article de Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) sur quelques applications pratiques de la régression logistique. Réfléchissez aux tâches qui conviennent mieux à l'un ou l'autre des types de régression étudiés jusqu'à présent. Lequel serait le plus approprié ?

## Devoir 

[Recommencer cette leçon sur la régression](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->