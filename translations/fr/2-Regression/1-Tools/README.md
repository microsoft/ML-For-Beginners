# Démarrer avec Python et Scikit-learn pour les modèles de régression

![Résumé des régressions sous forme de sketchnote](../../../../translated_images/fr/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote par [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Cette leçon est disponible en R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introduction

Dans ces quatre leçons, vous découvrirez comment créer des modèles de régression. Nous expliquerons bientôt à quoi ils servent. Mais avant de commencer, assurez-vous de disposer des bons outils pour vous lancer!

Dans cette leçon, vous apprendrez à :

- Configurer votre ordinateur pour effectuer des tâches d’apprentissage automatique en local.
- Utiliser Jupyter Notebooks.
- Utiliser Scikit-learn, notamment en l’installant.
- Explorer la régression linéaire au moyen d’un exercice pratique.

## Installations et configurations

[![ML pour les débutants - Préparez vos outils pour créer des modèles d’apprentissage automatique](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une courte vidéo qui vous guide dans la configuration de votre ordinateur pour l’apprentissage automatique.

1. **Installer Python**. Assurez-vous que [Python](https://www.python.org/downloads/) est installé sur votre ordinateur. Vous utiliserez Python pour de nombreuses tâches liées à la science des données et à l’apprentissage automatique. La plupart des systèmes informatiques incluent déjà une installation de Python. Il existe également des [packs de programmation Python](https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott) qui facilitent la configuration pour certains utilisateurs.

   Certaines utilisations de Python nécessitent toutefois une version du logiciel, tandis que d’autres en requièrent une autre. C’est pourquoi il est utile de travailler dans un [environnement virtuel](https://docs.python.org/3/library/venv.html).

2. **Installer Visual Studio Code**. Assurez-vous que Visual Studio Code est installé sur votre ordinateur. Suivez ces instructions pour [installer Visual Studio Code](https://code.visualstudio.com/) avec l’installation de base. Vous allez utiliser Python dans Visual Studio Code pendant ce cours ; vous voudrez peut-être donc revoir comment [configurer Visual Studio Code](https://docs.microsoft.com/learn/modules/python-install-vscode?WT.mc_id=academic-77952-leestott) pour le développement Python.

   > Familiarisez-vous avec Python en parcourant cette collection de [modules Learn](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Configurer Python avec Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo sur l’utilisation de Python dans VS Code.

3. **Installer Scikit-learn**, en suivant [ces instructions](https://scikit-learn.org/stable/install.html). Comme vous devez utiliser Python 3, nous vous recommandons d’utiliser un environnement virtuel. Remarque : si vous installez cette bibliothèque sur un Mac M1, la page liée ci-dessus contient des instructions particulières.

1. **Installer Jupyter Notebook**. Vous devrez [installer le paquet Jupyter](https://pypi.org/project/jupyter/).

## Votre environnement de développement ML

Vous allez utiliser des **notebooks** pour développer votre code Python et créer des modèles d’apprentissage automatique. Ce type de fichier est couramment utilisé par les spécialistes de la science des données et se reconnaît à son suffixe ou à son extension `.ipynb`.

Les notebooks constituent un environnement interactif qui permet au développeur d’écrire du code, d’ajouter des notes et de documenter le code, ce qui est très utile pour les projets expérimentaux ou axés sur la recherche.

[![ML pour les débutants - Configurer Jupyter Notebooks pour commencer à créer des modèles de régression](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une courte vidéo qui vous guide dans cet exercice.

### Exercice - travailler avec un notebook

Dans ce dossier, vous trouverez le fichier _notebook.ipynb_.

1. Ouvrez _notebook.ipynb_ dans Visual Studio Code.

   Un serveur Jupyter démarrera avec Python 3 ou une version ultérieure. Vous trouverez dans le notebook des cellules qui peuvent être `run`, des blocs de code. Vous pouvez exécuter un bloc de code en sélectionnant l’icône représentant un bouton de lecture.

1. Sélectionnez l’ `md` icône et ajoutez un peu de Markdown, puis le texte suivant **# Bienvenue dans votre notebook**.

   Ensuite, ajoutez du code Python.

1. Saisissez **print('hello notebook')** dans le bloc de code.
1. Sélectionnez la flèche pour exécuter le code.

   Vous devriez voir le texte affiché :

    ```output
    hello notebook
    ```

![VS Code avec un notebook ouvert](../../../../translated_images/fr/notebook.4a3ee31f396b8832.webp)

Vous pouvez entrecouper votre code de commentaires pour documenter le notebook.

✅ Prenez un instant pour réfléchir aux différences entre l’environnement de travail d’un développeur web et celui d’un spécialiste de la science des données.

## Bien démarrer avec Scikit-learn

Maintenant que Python est configuré dans votre environnement local et que vous êtes à l’aise avec Jupyter Notebooks, familiarisons-nous tout autant avec Scikit-learn (prononcez-le `sci` comme dans `science`). Scikit-learn fournit une [API complète](https://scikit-learn.org/stable/modules/classes.html#api-ref) pour vous aider à effectuer des tâches de ML.

Selon leur [site Web](https://scikit-learn.org/stable/getting_started.html), « Scikit-learn est une bibliothèque d’apprentissage automatique open source qui prend en charge l’apprentissage supervisé et non supervisé. Elle fournit également divers outils d’ajustement de modèles, de prétraitement des données, de sélection et d’évaluation des modèles, ainsi que de nombreux autres utilitaires. »

Dans ce cours, vous utiliserez Scikit-learn et d’autres outils pour créer des modèles d’apprentissage automatique et accomplir ce que nous appelons des tâches d’« apprentissage automatique traditionnel ». Nous avons délibérément laissé de côté les réseaux neuronaux et l’apprentissage profond, qui seront mieux abordés dans notre prochain programme « IA pour les débutants ».

Scikit-learn permet facilement de créer des modèles et d’évaluer leur utilité. La bibliothèque est principalement axée sur l’utilisation de données numériques et contient plusieurs jeux de données prêts à l’emploi, destinés à l’apprentissage. Elle comprend également des modèles préconstruits que les étudiants peuvent essayer. Explorons comment charger des données préemballées et utiliser un estimateur intégré pour créer votre premier modèle de ML avec Scikit-learn à partir de données simples.

## Exercice - votre premier notebook Scikit-learn

> Ce tutoriel s’inspire de l’ [exemple de régression linéaire](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) présenté sur le site Web de Scikit-learn.


[![ML pour les débutants - Votre premier projet de régression linéaire en Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une courte vidéo qui vous guide dans cet exercice.

Dans le fichier _notebook.ipynb_ associé à cette leçon, effacez toutes les cellules en cliquant sur l’icône de la « corbeille ».

Dans cette section, vous travaillerez avec un petit jeu de données sur le diabète, intégré à Scikit-learn à des fins d’apprentissage. Imaginez que vous souhaitiez tester un traitement pour des patients diabétiques. Les modèles d’apprentissage automatique pourraient vous aider à déterminer quels patients répondraient le mieux au traitement, en fonction de différentes combinaisons de variables. Même un modèle de régression très simple, une fois visualisé, pourrait révéler des informations sur les variables qui vous aideraient à organiser vos essais cliniques théoriques.

✅ Il existe de nombreux types de méthodes de régression, et le choix dépend de la réponse que vous recherchez. Si vous voulez prédire la taille probable d’une personne d’un âge donné, vous utiliserez la régression linéaire, car vous cherchez une **valeur numérique**. Si vous voulez savoir si un type de cuisine doit être considéré comme végétalien ou non, vous cherchez à effectuer une **attribution de catégorie** et vous utiliserez donc la régression logistique. Vous en apprendrez davantage sur la régression logistique plus tard. Réfléchissez aux questions que vous pourriez poser à partir de données et à la méthode qui conviendrait le mieux.

Commençons cette tâche.

### Importer les bibliothèques

Pour cette tâche, nous allons importer quelques bibliothèques :

- **matplotlib**. C’est un outil de [visualisation graphique](https://matplotlib.org/) utile que nous utiliserons pour créer un graphique linéaire.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) est une bibliothèque utile pour manipuler des données numériques en Python.
- **sklearn**. Il s’agit de la bibliothèque [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Importez quelques bibliothèques qui vous aideront dans vos tâches.

1. Ajoutez les importations en saisissant le code suivant :

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Ci-dessus, vous importez `matplotlib`, `numpy` et vous importez `datasets`, `linear_model` et `model_selection` depuis `sklearn`. `model_selection` sert à répartir les données entre des ensembles d’entraînement et de test.

### Le jeu de données sur le diabète

Le jeu de données intégré sur le [diabète](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) contient 442 échantillons de données sur le diabète, avec 10 variables de caractéristiques, dont certaines sont :

- age : âge en années
- bmi : indice de masse corporelle
- bp : pression artérielle moyenne
- s1 tc : lymphocytes T (un type de globules blancs)

✅ Ce jeu de données utilise le concept de « sexe » comme variable de caractéristique importante pour la recherche sur le diabète. De nombreux jeux de données médicaux incluent ce type de classification binaire. Réfléchissez à la manière dont des catégorisations de ce genre pourraient exclure certaines parties de la population des traitements.

Chargez maintenant les données X et y.

> 🎓 N’oubliez pas qu’il s’agit d’apprentissage supervisé et que nous avons besoin d’une cible nommée « y ».

Dans une nouvelle cellule de code, chargez le jeu de données sur le diabète en appelant `load_diabetes()`. L’entrée `return_X_y=True` indique que `X` sera une matrice de données et que `y` sera la cible de régression.

1. Ajoutez quelques commandes d’affichage pour montrer la forme de la matrice de données et son premier élément :

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    La réponse obtenue est un tuple. Vous affectez les deux premières valeurs du tuple à `X` et `y` respectivement. Pour en savoir plus, consultez [la page sur les tuples](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Réfléchissez au lien entre les données et la cible de régression. La régression linéaire prédit les relations entre les caractéristiques X et la variable cible y. Pouvez-vous trouver la [cible](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) du jeu de données sur le diabète dans la documentation ? Que montre ce jeu de données, compte tenu de cette cible ?

2. Ensuite, sélectionnez une partie de ce jeu de données à tracer en choisissant sa troisième colonne. Pour cela, vous pouvez utiliser l’ `:` opérateur pour sélectionner toutes les lignes, puis choisir la troisième colonne à l’aide de l’index (2). Vous pouvez également remodeler les données en tableau à deux dimensions, comme l’exige le tracé, à l’aide de `reshape(n_rows, n_columns)`. Si l’un des paramètres vaut -1, la dimension correspondante est calculée automatiquement.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ À tout moment, affichez les données pour vérifier leur forme.

3. Maintenant que vos données sont prêtes à être tracées, vous pouvez vérifier si une machine peut aider à déterminer une séparation logique entre les nombres de ce jeu de données. Pour ce faire, vous devez répartir les données (X) et la cible (y) entre des ensembles d’entraînement et de test. Scikit-learn propose une méthode simple pour cela : vous pouvez diviser vos données de test à un point donné.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Vous êtes maintenant prêt à entraîner votre modèle! Chargez le modèle de régression linéaire et entraînez-le avec vos ensembles d’entraînement X et y à l’aide de `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` est une fonction que vous retrouverez dans de nombreuses bibliothèques de ML, comme TensorFlow

5. Ensuite, créez une prédiction à partir des données de test en utilisant la fonction `predict()`. Elle servira à tracer la ligne entre les groupes de données

    ```python
    y_pred = model.predict(X_test)
    ```

6. Il est maintenant temps de représenter les données dans un graphique. Matplotlib est un outil très utile pour cette tâche. Créez un nuage de points avec toutes les données de test X et y, puis utilisez la prédiction pour tracer une ligne à l’endroit le plus approprié, entre les groupes de données du modèle.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![un nuage de points montrant des données sur le diabète](../../../../translated_images/fr/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Réfléchissez à ce qui se passe ici. Une ligne droite traverse de nombreux petits points de données, mais que fait-elle exactement ? Voyez-vous comment cette ligne peut vous aider à prédire où se placerait un nouveau point de données, encore jamais observé, par rapport à l’axe y du graphique ? Essayez de décrire l’utilité pratique de ce modèle.

Félicitations, vous avez créé votre premier modèle de régression linéaire, produit une prédiction avec celui-ci et l’affiché dans un graphique!

---
## 🚀Défi

Tracez une autre variable de ce jeu de données. Indice : modifiez cette ligne : `X = X[:,2]`. Compte tenu de la cible de ce jeu de données, que pouvez-vous découvrir sur l’évolution du diabète ?
## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Révision et étude autonome

Dans ce tutoriel, vous avez travaillé avec une régression linéaire simple plutôt qu’avec une régression linéaire univariée ou multiple. Lisez quelques explications sur les différences entre ces méthodes ou regardez [cette vidéo](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Lisez-en davantage sur le concept de régression et réfléchissez aux types de questions auxquelles cette technique peut répondre. Suivez ce [tutoriel](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) pour approfondir votre compréhension.

## Travail à faire

[Un jeu de données différent](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->