# Premiers pas avec Python et Scikit-learn pour les modèles de régression

![Résumé des régressions sous forme de sketchnote](../../../../translated_images/fr/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote par [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz préalable à la leçon](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Cette leçon est disponible en R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introduction

Dans ces quatre leçons, vous découvrirez comment créer des modèles de régression. Nous expliquerons bientôt à quoi ils servent. Mais avant de commencer, assurez-vous de disposer des outils nécessaires pour vous lancer!

Dans cette leçon, vous apprendrez à :

- Configurer votre ordinateur pour effectuer des tâches d’apprentissage automatique localement.
- Travailler avec des notebooks Jupyter.
- Utiliser Scikit-learn, notamment en l’installant.
- Explorer la régression linéaire à l’aide d’un exercice pratique.

## Installations et configurations

[![ML pour débutants - Préparez vos outils pour créer des modèles d’apprentissage automatique](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Cliquez sur l’image ci-dessus pour voir une courte vidéo expliquant comment configurer votre ordinateur pour l’apprentissage automatique.

1. **Installer Python**. Assurez-vous que [Python](https://www.python.org/downloads/) est installé sur votre ordinateur. Vous utiliserez Python pour de nombreuses tâches de science des données et d’apprentissage automatique. La plupart des systèmes informatiques disposent déjà d’une installation de Python. Pour suivre un guide d’installation, consultez le [Tutoriel Python pour Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Cependant, certains usages de Python nécessitent une version du logiciel, tandis que d’autres en nécessitent une autre. C’est pourquoi il est utile de travailler dans un [environnement virtuel](https://docs.python.org/3/library/venv.html).

2. **Installer Visual Studio Code**. Assurez-vous que Visual Studio Code est installé sur votre ordinateur. Suivez ces instructions pour [installer Visual Studio Code](https://code.visualstudio.com/) en suivant la procédure d’installation de base. Dans ce cours, vous utiliserez Python dans Visual Studio Code ; vous voudrez peut-être donc apprendre à [utiliser Python dans Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Familiarisez-vous avec Python en parcourant cette série de [modules d’apprentissage](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Configurer Python avec Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Cliquez sur l’image ci-dessus pour voir une vidéo sur l’utilisation de Python dans VS Code.

3. **Installer Scikit-learn**, en suivant [ces instructions](https://scikit-learn.org/stable/install.html). Comme vous devez utiliser Python 3, il est recommandé de travailler dans un environnement virtuel. À noter : si vous installez cette bibliothèque sur un Mac M1, des instructions particulières sont disponibles sur la page indiquée ci-dessus.

1. **Installer Jupyter Notebook**. Vous devrez [installer le package Jupyter](https://pypi.org/project/jupyter/).

## Votre environnement de développement pour l’apprentissage automatique

Vous allez utiliser des **notebooks** pour développer votre code Python et créer des modèles d’apprentissage automatique. Ce type de fichier est un outil courant chez les spécialistes de la science des données ; on peut le reconnaître à son suffixe ou à son extension `.ipynb`.

Les notebooks constituent un environnement interactif qui permet au développeur d’écrire du code, d’ajouter des notes et de rédiger de la documentation autour du code, ce qui est très utile pour les projets expérimentaux ou axés sur la recherche.

[![ML pour débutants - Configurer des notebooks Jupyter pour commencer à créer des modèles de régression](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Cliquez sur l’image ci-dessus pour voir une courte vidéo présentant cet exercice.

### Exercice - travailler avec un notebook

Dans ce dossier, vous trouverez le fichier _notebook.ipynb_.

1. Ouvrez _notebook.ipynb_ dans Visual Studio Code.

   Un serveur Jupyter démarrera avec Python 3 ou une version ultérieure. Vous trouverez dans le notebook des zones qui peuvent être `run`, c’est-à-dire des morceaux de code. Vous pouvez exécuter un bloc de code en sélectionnant l’icône qui ressemble à un bouton de lecture.

1. Sélectionnez l’ `md` icône et ajoutez un peu de Markdown, puis le texte suivant **# Bienvenue dans votre notebook**.

   Ensuite, ajoutez du code Python.

1. Saisissez **print('hello notebook')** dans le bloc de code.
1. Sélectionnez la flèche pour exécuter le code.

   Vous devriez voir l’instruction affichée :

    ```output
    hello notebook
    ```

![VS Code avec un notebook ouvert](../../../../translated_images/fr/notebook.4a3ee31f396b8832.webp)

Vous pouvez intercaler des commentaires dans votre code pour documenter le notebook.

✅ Prenez un instant pour réfléchir à la différence entre l’environnement de travail d’un développeur Web et celui d’un spécialiste de la science des données.

## Premiers pas avec Scikit-learn

Maintenant que Python est configuré dans votre environnement local et que vous êtes à l’aise avec les notebooks Jupyter, familiarisons-nous tout autant avec Scikit-learn (prononcez-le `sci` comme dans `science`). Scikit-learn fournit une [API complète](https://scikit-learn.org/stable/modules/classes.html#api-ref) pour vous aider à effectuer des tâches d’apprentissage automatique.

D’après leur [site Web](https://scikit-learn.org/stable/getting_started.html), « Scikit-learn est une bibliothèque d’apprentissage automatique libre qui prend en charge l’apprentissage supervisé et non supervisé. Elle fournit également divers outils d’ajustement de modèles, de prétraitement des données, de sélection et d’évaluation de modèles, ainsi que de nombreux autres utilitaires. »

Dans ce cours, vous utiliserez Scikit-learn et d’autres outils pour créer des modèles d’apprentissage automatique et effectuer ce que l’on appelle des tâches d’« apprentissage automatique traditionnel ». Nous avons délibérément laissé de côté les réseaux neuronaux et l’apprentissage profond, qui seront mieux abordés dans notre prochain programme « IA pour débutants ».

Scikit-learn permet de créer facilement des modèles et d’en évaluer l’utilisation. La bibliothèque est principalement axée sur les données numériques et contient plusieurs jeux de données prêts à l’emploi pour l’apprentissage. Elle comprend également des modèles prédéfinis que les étudiants peuvent essayer. Découvrons comment charger des données préemballées et utiliser un estimateur intégré pour créer votre premier modèle d’apprentissage automatique avec Scikit-learn à partir de données simples.

## Exercice - votre premier notebook Scikit-learn

> Ce tutoriel s’inspire de l’ [exemple de régression linéaire](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) sur le site Web de Scikit-learn.


[![ML pour débutants - Votre premier projet de régression linéaire en Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Cliquez sur l’image ci-dessus pour voir une courte vidéo présentant cet exercice.

Dans le fichier _notebook.ipynb_ associé à cette leçon, supprimez toutes les cellules en cliquant sur l’icône de la « corbeille ».

Dans cette section, vous allez travailler avec un petit jeu de données sur le diabète, intégré à Scikit-learn à des fins d’apprentissage. Imaginez que vous souhaitiez tester un traitement pour des patients diabétiques. Les modèles d’apprentissage automatique pourraient vous aider à déterminer quels patients répondraient le mieux au traitement, en fonction de différentes combinaisons de variables. Même un modèle de régression très simple, lorsqu’il est représenté visuellement, pourrait révéler des informations sur des variables qui vous aideraient à organiser vos essais cliniques théoriques.

✅ Il existe de nombreuses méthodes de régression ; celle que vous choisirez dépend de la réponse recherchée. Si vous souhaitez prédire la taille probable d’une personne d’un âge donné, vous utiliserez la régression linéaire, car vous cherchez une **valeur numérique**. Si vous souhaitez savoir si un type de cuisine doit être considéré comme végane ou non, vous cherchez à effectuer une **classification par catégorie** et vous utiliserez donc la régression logistique. Vous en apprendrez davantage sur la régression logistique plus tard. Réfléchissez à quelques questions que vous pourriez poser à propos de données, et à la méthode qui conviendrait le mieux pour y répondre.

Commençons cette tâche.

### Importer les bibliothèques

Pour cette tâche, nous allons importer quelques bibliothèques :

- **matplotlib**. C’est un outil de [visualisation graphique](https://matplotlib.org/) que nous utiliserons pour créer un graphique linéaire.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) est une bibliothèque utile pour manipuler des données numériques en Python.
- **sklearn**. Il s’agit de la bibliothèque [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Importez quelques bibliothèques pour vous aider à effectuer vos tâches.

1. Ajoutez les imports en saisissant le code suivant :

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Ci-dessus, vous importez `matplotlib`, `numpy` et vous importez `datasets`, `linear_model` ainsi que `model_selection` de `sklearn`. `model_selection` sert à répartir les données entre des ensembles d’entraînement et de test.

### Le jeu de données sur le diabète

Le jeu de données intégré sur le [diabète](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) comprend 442 échantillons de données sur le diabète et 10 variables de caractéristiques, dont certaines sont :

- âge : âge en années
- bmi : indice de masse corporelle
- bp : pression artérielle moyenne
- s1 tc : lymphocytes T (un type de globules blancs)

✅ Ce jeu de données comprend la variable « sexe » comme caractéristique importante pour la recherche sur le diabète. De nombreux jeux de données médicaux utilisent ce type de classification binaire. Réfléchissez à la façon dont des catégorisations de ce genre pourraient exclure certaines parties de la population des traitements.

Chargez maintenant les données X et y.

> 🎓 N’oubliez pas qu’il s’agit d’apprentissage supervisé et que nous avons besoin d’une cible nommée « y ».

Dans une nouvelle cellule de code, chargez le jeu de données sur le diabète en appelant `load_diabetes()`. L’entrée `return_X_y=True` indique que `X` sera une matrice de données et que `y` sera la cible de régression.

1. Ajoutez quelques commandes d’affichage pour montrer la forme de la matrice de données et son premier élément :

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    La réponse obtenue est un tuple. Vous affectez les deux premières valeurs du tuple à `X` et à `y` respectivement. Pour en savoir plus, consultez les informations [sur les tuples](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Réfléchissez au lien entre les données et la cible de régression. La régression linéaire prédit les relations entre la caractéristique X et la variable cible y. Pouvez-vous trouver la [cible](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) du jeu de données sur le diabète dans la documentation ? Que montre ce jeu de données, compte tenu de cette cible ?

2. Ensuite, sélectionnez une partie de ce jeu de données à représenter en choisissant sa troisième colonne. Pour ce faire, utilisez l’opérateur `:` pour sélectionner toutes les lignes, puis sélectionnez la troisième colonne à l’aide de l’index (2). Vous pouvez également remodeler les données pour en faire un tableau à deux dimensions, comme l’exige la représentation graphique, à l’aide de `reshape(n_rows, n_columns)`. Si l’un des paramètres vaut -1, la dimension correspondante est calculée automatiquement.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Vous pouvez afficher les données à tout moment pour vérifier leur forme.

3. Maintenant que vos données sont prêtes à être représentées, vous pouvez voir si une machine peut aider à déterminer une séparation logique entre les nombres de ce jeu de données. Pour cela, vous devez répartir à la fois les données (X) et la cible (y) entre des ensembles de test et d’entraînement. Scikit-learn permet de le faire facilement ; vous pouvez séparer vos données de test à un point donné.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Vous êtes maintenant prêt à entraîner votre modèle! Chargez le modèle de régression linéaire et entraînez-le avec vos ensembles d’entraînement X et y à l’aide de `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` est une fonction que vous retrouverez dans de nombreuses bibliothèques d’apprentissage automatique, comme TensorFlow

5. Ensuite, créez une prédiction à partir des données de test en utilisant la fonction `predict()`. Elle servira à tracer la ligne entre les groupes de données

    ```python
    y_pred = model.predict(X_test)
    ```

6. Il est maintenant temps d’afficher les données dans un graphique. Matplotlib est un outil très utile pour cette tâche. Créez un nuage de points avec toutes les données de test X et y, puis utilisez la prédiction pour tracer une ligne à l’endroit le plus approprié, entre les groupes de données du modèle.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![un nuage de points montrant des données sur le diabète](../../../../translated_images/fr/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Réfléchissez à ce qui se passe ici. Une ligne droite traverse de nombreux petits points de données, mais que fait-elle exactement ? Voyez-vous comment cette ligne pourrait vous permettre de prédire où se situerait un nouveau point de données, encore jamais observé, par rapport à l’axe y du graphique ? Essayez de décrire l’utilité pratique de ce modèle.

Félicitations, vous avez créé votre premier modèle de régression linéaire, effectué une prédiction avec celui-ci et affiché le résultat dans un graphique!

---
## 🚀Défi

Représentez une autre variable de ce jeu de données. Indice : modifiez cette ligne : `X = X[:,2]`. Compte tenu de la cible de ce jeu de données, que pouvez-vous découvrir sur l’évolution du diabète ?
## [Quiz de fin de leçon](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Révision et travail personnel

Dans ce tutoriel, vous avez travaillé avec une régression linéaire simple, plutôt qu’avec une régression linéaire univariée ou multiple. Lisez quelques informations sur les différences entre ces méthodes, ou regardez [cette vidéo](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Pour en savoir plus sur le concept de régression et réfléchir aux types de questions auxquelles cette technique peut répondre, suivez ce [tutoriel](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) pour approfondir votre compréhension.

## Exercice

[Un jeu de données différent](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->