# Techniques d’apprentissage automatique

Le processus de création, d’utilisation et de maintenance des modèles d’apprentissage automatique, ainsi que des données qu’ils utilisent, est très différent de nombreux autres flux de développement. Dans cette leçon, nous allons démystifier ce processus et présenter les principales techniques à connaître. Vous allez :

- Comprendre dans les grandes lignes les processus qui sous-tendent l’apprentissage automatique.
- Explorer les concepts de base tels que les « modèles », les « prédictions » et les « données d’entraînement ».

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![L’apprentissage automatique pour les débutants - Techniques d’apprentissage automatique](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une courte vidéo qui présente cette leçon.

## Introduction

Dans les grandes lignes, la création de processus d’apprentissage automatique (ML) comprend plusieurs étapes :

1. **Déterminer la question**. La plupart des processus de ML commencent par une question à laquelle on ne peut pas répondre à l’aide d’un simple programme conditionnel ou d’un moteur fondé sur des règles. Ces questions portent souvent sur des prédictions basées sur un ensemble de données.
2. **Collecter et préparer les données**. Pour pouvoir répondre à votre question, vous avez besoin de données. La qualité et, parfois, la quantité de vos données détermineront dans quelle mesure vous pourrez répondre à votre question initiale. La visualisation des données est un aspect important de cette étape, qui comprend également la séparation des données en groupes d’entraînement et de test afin de créer un modèle.
3. **Choisir une méthode d’entraînement**. En fonction de votre question et de la nature de vos données, vous devez choisir la manière dont vous souhaitez entraîner un modèle afin qu’il reflète au mieux vos données et produise des prédictions précises. Cette partie de votre processus de ML nécessite une expertise spécifique et souvent beaucoup d’expérimentation.
4. **Entraîner le modèle**. À l’aide de vos données d’entraînement, vous utiliserez divers algorithmes pour entraîner un modèle à reconnaître les motifs dans les données. Le modèle peut s’appuyer sur des poids internes ajustables, qui permettent d’accorder plus d’importance à certaines parties des données qu’à d’autres afin de créer un meilleur modèle.
5. **Évaluer le modèle**. Vous utilisez des données encore jamais vues (vos données de test) provenant de l’ensemble que vous avez collecté, afin d’évaluer les performances du modèle.
6. **Ajuster les paramètres**. En fonction des performances de votre modèle, vous pouvez reprendre le processus en utilisant différents paramètres, ou variables, qui contrôlent le comportement des algorithmes employés pour entraîner le modèle.
7. **Prédire**. Utilisez de nouvelles données en entrée pour tester la précision de votre modèle.

## Quelle question poser

Les ordinateurs sont particulièrement doués pour découvrir des motifs cachés dans les données. Cette capacité est très utile aux chercheurs qui se posent des questions dans un domaine donné auxquelles il est difficile de répondre en créant un moteur de règles conditionnelles. Par exemple, dans le cadre d’une tâche actuarielle, un scientifique des données pourrait élaborer des règles à la main concernant la mortalité des fumeurs par rapport à celle des non-fumeurs.

Cependant, lorsque de nombreuses autres variables entrent en jeu, un modèle de ML peut s’avérer plus efficace pour prédire les taux de mortalité futurs à partir des antécédents médicaux. Un exemple plus réjouissant serait de prévoir le temps qu’il fera au mois d’avril dans un lieu donné, à partir de données comprenant la latitude, la longitude, le changement climatique, la proximité de l’océan, les courants-jets, et bien plus encore.

✅ Ce [diaporama](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) sur les modèles météorologiques offre un aperçu historique de l’utilisation du ML dans l’analyse météorologique.  

## Travaux préliminaires

Avant de commencer à créer votre modèle, vous devez effectuer plusieurs tâches. Pour tester votre question et formuler une hypothèse à partir des prédictions d’un modèle, vous devez identifier et configurer plusieurs éléments.

### Données

Pour pouvoir répondre à votre question avec une certaine certitude, vous avez besoin d’une quantité suffisante de données du bon type. À cette étape, vous devez faire deux choses :

- **Collecter les données**. En gardant à l’esprit la leçon précédente sur l’équité dans l’analyse des données, collectez vos données avec soin. Soyez attentif aux sources de ces données, aux biais qu’elles peuvent comporter, et consignez leur provenance.
- **Préparer les données**. La préparation des données comporte plusieurs étapes. Vous devrez peut-être regrouper les données et les normaliser si elles proviennent de sources diverses. Vous pouvez améliorer la qualité et la quantité des données grâce à diverses méthodes, comme la conversion de chaînes de caractères en nombres (comme nous le faisons dans [Clustering](../../5-Clustering/1-Visualize/README.md)). Vous pouvez également générer de nouvelles données à partir des données d’origine, (comme nous le faisons dans [Classification](../../4-Classification/1-Introduction/README.md)). Vous pouvez nettoyer et modifier les données (comme nous le ferons avant la leçon sur l’ [Web App](../../3-Web-App/README.md) application). Enfin, selon vos techniques d’entraînement, vous devrez peut-être aussi les rendre aléatoires et les mélanger.

✅ Après avoir collecté et traité vos données, prenez un instant pour vérifier si leur structure vous permettra de répondre à la question que vous vous posez. Il se peut que les données ne conviennent pas à la tâche envisagée, comme nous le découvrons dans nos leçons de [Clustering](../../5-Clustering/1-Visualize/README.md) !!

### Caractéristiques et cible

Une [caractéristique](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) est une propriété mesurable de vos données. Dans de nombreux jeux de données, elle est exprimée par un nom de colonne comme « date », « taille » ou « couleur ». Votre variable caractéristique, généralement représentée par `X` dans le code, correspond à la variable d’entrée utilisée pour entraîner un modèle.

Une cible est ce que vous essayez de prédire. La cible, généralement représentée par `y` dans le code, correspond à la réponse à la question que vous posez à vos données : en décembre, quelle **couleur** de citrouilles sera la moins chère ? À San Francisco, quels quartiers auront les meilleurs **prix**? ? On parle parfois aussi de la cible comme d’un attribut d’étiquette.

### Choisir votre variable caractéristique

🎓 **Sélection et extraction de caractéristiques** Comment savoir quelle variable choisir lors de la création d’un modèle ? Vous suivrez probablement un processus de sélection ou d’extraction de caractéristiques afin de choisir les bonnes variables pour obtenir le modèle le plus performant. Toutefois, il ne s’agit pas de la même chose : « L’extraction de caractéristiques crée de nouvelles caractéristiques à partir de fonctions des caractéristiques d’origine, tandis que la sélection de caractéristiques renvoie un sous-ensemble des caractéristiques. » ([source](https://wikipedia.org/wiki/Feature_selection))

### Visualiser vos données

La capacité à visualiser les données à l’aide d’excellentes bibliothèques telles que Seaborn ou MatPlotLib est un outil important dans la trousse du scientifique des données. La représentation visuelle de vos données peut vous permettre de découvrir des corrélations cachées que vous pourrez exploiter. Vos visualisations peuvent aussi vous aider à repérer des biais ou des données déséquilibrées (comme nous le découvrons dans [Classification](../../4-Classification/2-Classifiers-1/README.md)).

### Diviser votre jeu de données

Avant l’entraînement, vous devez diviser votre jeu de données en deux parties ou plus, de tailles différentes, qui représentent néanmoins bien les données.

- **Entraînement**. Cette partie du jeu de données est utilisée pour entraîner votre modèle. Elle constitue la majeure partie du jeu de données d’origine.
- **Test**. Un jeu de données de test est un ensemble indépendant de données, souvent extrait des données d’origine, que vous utilisez pour confirmer les performances du modèle créé.
- **Validation**. Un jeu de validation est un ensemble indépendant plus petit d’exemples que vous utilisez pour ajuster les hyperparamètres ou l’architecture du modèle afin de l’améliorer. Selon la taille de vos données et la question que vous posez, vous n’aurez peut-être pas besoin de créer ce troisième ensemble (comme nous le signalons dans [Time Series Forecasting](../../7-TimeSeries/1-Introduction/README.md)).

## Créer un modèle

À l’aide de vos données d’entraînement, votre objectif est de créer un modèle, ou représentation statistique de vos données, en utilisant divers algorithmes pour l’ **entraîner** . L’entraînement d’un modèle l’expose aux données et lui permet de formuler des hypothèses sur les motifs qu’il perçoit, découvre, valide et accepte ou rejette.

### Choisir une méthode d’entraînement

En fonction de votre question et de la nature de vos données, vous choisirez une méthode pour entraîner votre modèle. En parcourant [la documentation de Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — que nous utilisons dans ce cours —, vous pourrez découvrir de nombreuses façons d’entraîner un modèle. Selon votre expérience, vous devrez peut-être essayer plusieurs méthodes différentes pour créer le meilleur modèle. Vous suivrez probablement un processus au cours duquel les scientifiques des données évaluent les performances d’un modèle en lui fournissant des données jamais vues, en vérifiant sa précision, ses biais et d’autres problèmes qui nuisent à sa qualité, puis en choisissant la méthode d’entraînement la mieux adaptée à la tâche.

### Entraîner un modèle

Une fois vos données d’entraînement en main, vous êtes prêt à les « ajuster » pour créer un modèle. Vous remarquerez que dans de nombreuses bibliothèques de ML, on trouve le code « model.fit » : c’est à ce moment que vous transmettez votre variable caractéristique sous forme de tableau de valeurs (généralement « X ») et une variable cible (généralement « y »).

### Évaluer le modèle

Une fois le processus d’entraînement terminé (l’entraînement d’un grand modèle peut nécessiter de nombreuses itérations, ou « époques »), vous pourrez évaluer la qualité du modèle en utilisant des données de test pour mesurer ses performances. Ces données constituent un sous-ensemble des données d’origine que le modèle n’a pas encore analysé. Vous pouvez afficher un tableau de mesures sur la qualité de votre modèle.

🎓 **Ajustement du modèle**

Dans le contexte de l’apprentissage automatique, l’ajustement d’un modèle désigne la précision de sa fonction sous-jacente lorsqu’il tente d’analyser des données qui lui sont inconnues.

🎓 **Le sous-apprentissage** et le **surapprentissage** sont des problèmes courants qui nuisent à la qualité du modèle : celui-ci ne s’ajuste pas assez bien ou s’ajuste trop bien. Le modèle produit alors des prédictions trop proches ou trop éloignées de ses données d’entraînement. Un modèle en surapprentissage prédit trop bien les données d’entraînement, car il a trop bien appris leurs détails et leur bruit. Un modèle en sous-apprentissage manque de précision, car il ne peut analyser correctement ni ses données d’entraînement ni les données qu’il n’a pas encore « vues ».

![modèle en surapprentissage](../../../../translated_images/fr/overfitting.1c132d92bfd93cb6.webp)
> Infographie de [Jen Looper](https://twitter.com/jenlooper)

## Ajuster les paramètres

Une fois l’entraînement initial terminé, observez la qualité du modèle et envisagez de l’améliorer en modifiant ses « hyperparamètres ». Pour en savoir plus sur ce processus, consultez [la documentation](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Prédiction

C’est à ce stade que vous pouvez utiliser des données entièrement nouvelles pour tester la précision de votre modèle. Dans un contexte de ML « appliqué », où vous créez des éléments web qui utiliseront le modèle en production, ce processus peut impliquer la collecte de données saisies par l’utilisateur (par exemple, un clic sur un bouton) pour définir une variable et la transmettre au modèle afin qu’il effectue une inférence ou une évaluation.

Dans ces leçons, vous découvrirez comment utiliser ces étapes pour préparer, créer, tester, évaluer et prédire : autant de tâches de scientifique des données, et bien plus encore, au fil de votre parcours pour devenir ingénieur en ML « full stack ».

---

## 🚀Défi

Dessinez un organigramme illustrant les étapes suivies par un praticien du ML. Où en êtes-vous actuellement dans le processus ? Où pensez-vous rencontrer des difficultés ? Qu’est-ce qui vous semble facile ?

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Révision et étude autonome

Recherchez en ligne des entretiens avec des scientifiques des données qui parlent de leur travail quotidien. En voici [un](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Devoir

[Interrogez un scientifique des données](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->