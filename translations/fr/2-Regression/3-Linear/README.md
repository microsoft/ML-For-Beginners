# Créer un modèle de régression avec Scikit-learn : quatre méthodes de régression

## Note pour débutants

La régression linéaire est utilisée lorsque nous voulons prédire une **valeur numérique** (par exemple, le prix d’une maison, la température ou les ventes).
Elle fonctionne en trouvant une droite qui représente au mieux la relation entre les caractéristiques d’entrée et la sortie.

Dans cette leçon, nous nous concentrons sur la compréhension du concept avant d’explorer des techniques de régression plus avancées.
![Infographie sur la régression linéaire et polynomiale](../../../../translated_images/fr/linear-polynomial.5523c7cb6576ccab.webp)
> Infographie par [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Cette leçon est disponible en R !](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Introduction 

Jusqu’à présent, vous avez exploré le concept de régression à l’aide d’exemples de données provenant du jeu de données sur les prix des citrouilles que nous utiliserons tout au long de cette leçon. Vous l’avez également visualisé avec Matplotlib.

Vous êtes maintenant prêt à approfondir la régression en apprentissage automatique. La visualisation vous permet de donner du sens aux données, mais la véritable puissance du Machine Learning vient de l’_entraînement de modèles_. Les modèles sont entraînés sur des données historiques afin de capturer automatiquement les dépendances entre les données. Ils vous permettent ainsi de prédire les résultats de nouvelles données que le modèle n’a encore jamais vues.

Dans cette leçon, vous en apprendrez davantage sur deux types de régression : la _régression linéaire de base_ et la _régression polynomiale_, ainsi que sur certaines notions mathématiques qui sous-tendent ces techniques. Ces modèles nous permettront de prédire le prix des citrouilles en fonction de différentes données d’entrée. 

[![ML pour débutants - Comprendre la régression linéaire](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML pour débutants - Comprendre la régression linéaire")

> 🎥 Cliquez sur l’image ci-dessus pour une brève présentation vidéo de la régression linéaire.

> Tout au long de ce cursus, nous supposons que vos connaissances en mathématiques sont limitées et nous cherchons à rendre le contenu accessible aux étudiants issus d’autres domaines. Repérez donc les notes, les encadrés 🧮, les diagrammes et les autres outils pédagogiques qui faciliteront votre compréhension.

### Prérequis

Vous devriez maintenant connaître la structure des données sur les citrouilles que nous examinons. Elles sont déjà chargées et prétraitées dans le fichier _notebook.ipynb_ de cette leçon. Dans ce fichier, le prix des citrouilles est indiqué par boisseau dans un nouveau bloc de données. Assurez-vous de pouvoir exécuter ces notebooks dans des noyaux sous Visual Studio Code.

### Préparation

Pour rappel, vous chargez ces données afin de leur poser des questions. 

- Quel est le meilleur moment pour acheter des citrouilles ? 
- À quel prix puis-je m’attendre pour une caisse de citrouilles miniatures ?
- Devrais-je les acheter dans des paniers d’un demi-boisseau ou dans une caisse de 1 1/9 boisseau ?
Continuons à explorer ces données.

Dans la leçon précédente, vous avez créé un bloc de données Pandas et l’avez rempli avec une partie du jeu de données d’origine, en normalisant les prix au boisseau. Cependant, vous n’avez ainsi pu recueillir qu’environ 400 points de données, et uniquement pour les mois d’automne. 

Examinez les données préchargées dans le notebook qui accompagne cette leçon. Les données sont préchargées et un premier nuage de points a été créé pour afficher les données par mois. Nous pourrons peut-être mieux comprendre la nature des données en les nettoyant davantage.

## Une droite de régression linéaire

Comme vous l’avez appris dans la leçon 1, l’objectif d’un exercice de régression linéaire est de pouvoir tracer une droite afin de :

- **Montrer les relations entre les variables**. Montrer la relation entre les variables
- **Faire des prédictions**. Prédire avec précision où se situerait un nouveau point de données par rapport à cette droite. 
 
La **régression des moindres carrés** sert généralement à tracer ce type de droite. L’expression « moindres carrés » désigne le processus qui consiste à minimiser l’erreur totale de notre modèle. Pour chaque point de données, nous mesurons la distance verticale (appelée résidu) entre le point réel et notre droite de régression.  

Nous élevons ces distances au carré pour deux raisons principales :  

1. **Privilégier l’amplitude à la direction :** nous voulons traiter une erreur de -5 de la même manière qu’une erreur de +5. Le carré rend toutes les valeurs positives.  

2. **Pénaliser les valeurs aberrantes :** le carré accorde plus de poids aux erreurs importantes, ce qui force la droite à rester plus proche des points éloignés.  

Nous additionnons ensuite toutes ces valeurs au carré. Notre objectif est de trouver la droite pour laquelle cette somme finale est la plus faible (la plus petite valeur possible) — d’où le nom de « moindres carrés ».  

> **🧮 Montrez-moi les mathématiques** 
> 
> Cette droite, appelée _droite de meilleur ajustement_, peut être exprimée par [une équation](https://en.wikipedia.org/wiki/Simple_linear_regression) : 
> 
> ```
> Y = a + bX
> ```
>
> `X` est la « variable explicative ». `Y` est la « variable dépendante ». La pente de la droite est `b` et `a` est l’ordonnée à l’origine, qui correspond à la valeur de `Y` lorsque `X = 0`. 
>
>![calculer la pente](../../../../translated_images/fr/slope.f3c9d5910ddbfcf9.webp)
>
> Tout d’abord, calculez la pente `b`. Infographie par [Jen Looper](https://twitter.com/jenlooper)
>
> En d’autres termes, pour répondre à la question initiale sur nos données de citrouilles — « prédire le prix d’une citrouille par boisseau selon le mois » —, `X` désignerait le prix et `Y` désignerait le mois de vente. 
>
>![compléter l’équation](../../../../translated_images/fr/calculation.a209813050a1ddb1.webp)
>
> Calculez la valeur de Y. Si vous payez environ 4 $, nous sommes en avril ! Infographie par [Jen Looper](https://twitter.com/jenlooper)
>
> Les calculs qui déterminent la droite doivent prendre en compte sa pente, qui dépend également de l’ordonnée à l’origine, c’est-à-dire de la position de `Y` lorsque `X = 0`.
>
> Vous pouvez consulter la méthode de calcul de ces valeurs sur le site Web [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html). Visitez également [ce calculateur des moindres carrés](https://www.mathsisfun.com/data/least-squares-calculator.html) pour voir comment les valeurs des nombres influent sur la droite.

## Corrélation

Un autre terme à comprendre est le **coefficient de corrélation** entre les variables X et Y données. À l’aide d’un nuage de points, vous pouvez visualiser rapidement ce coefficient. Un graphique où les points de données sont répartis le long d’une ligne régulière indique une forte corrélation, tandis qu’un graphique où les points de données sont dispersés partout entre X et Y indique une faible corrélation.

Un bon modèle de régression linéaire aura un coefficient de corrélation élevé (plus proche de 1 que de 0), obtenu par la méthode des moindres carrés avec une droite de régression.

✅ Exécutez le notebook qui accompagne cette leçon et examinez le nuage de points Mois-Prix. D’après votre interprétation visuelle du nuage de points, les données associant le mois au prix des ventes de citrouilles semblent-elles présenter une forte ou une faible corrélation ? Cela change-t-il si vous utilisez une mesure plus précise que `Month`, par exemple le *jour de l’année* (c’est-à-dire le nombre de jours écoulés depuis le début de l’année) ?

Dans le code ci-dessous, nous supposerons que nous avons nettoyé les données et obtenu un bloc de données appelé `new_pumpkins`, similaire à ce qui suit :

ID | Mois | JourDeLAnnée | Variété | Ville | Emballage | Prix bas | Prix élevé | Prix
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> Le code de nettoyage des données est disponible dans [`notebook.ipynb`](notebook.ipynb). Nous avons effectué les mêmes étapes de nettoyage que dans la leçon précédente et calculé la colonne `DayOfYear` à l’aide de l’expression suivante : 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Maintenant que vous comprenez les mathématiques derrière la régression linéaire, créons un modèle de régression pour voir si nous pouvons prédire quel emballage de citrouilles offrira le meilleur prix. Une personne qui achète des citrouilles pour décorer son jardin à l’occasion d’une fête pourrait avoir besoin de ces informations afin d’optimiser l’achat des emballages de citrouilles destinés à son jardin.

## Rechercher une corrélation

[![ML pour débutants - Rechercher une corrélation : la clé de la régression linéaire](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML pour débutants - Rechercher une corrélation : la clé de la régression linéaire")

> 🎥 Cliquez sur l’image ci-dessus pour une brève présentation vidéo de la corrélation.

Vous avez probablement vu dans la leçon précédente que le prix moyen varie selon les mois comme suit :

<img alt="Prix moyen par mois" src="../../../../translated_images/fr/barchart.a833ea9194346d76.webp" width="50%"/>

Cela suggère qu’il devrait y avoir une certaine corrélation, et nous pouvons essayer d’entraîner un modèle de régression linéaire pour prédire la relation entre `Month` et `Price`, ou entre `DayOfYear` et `Price`. Voici le nuage de points qui montre cette dernière relation :

<img alt="Nuage de points du prix en fonction du jour de l’année" src="../../../../translated_images/fr/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Voyons s’il existe une corrélation à l’aide de la fonction `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

La corrélation semble assez faible : -0.15 selon `Month` et -0.17 selon `DayOfYear`, mais il pourrait exister une autre relation importante. Il semble que différents groupes de prix correspondent à différentes variétés de citrouilles. Pour confirmer cette hypothèse, traçons chaque catégorie de citrouille dans une couleur différente. En transmettant un paramètre `ax` à la fonction de traçage `scatter`, nous pouvons afficher tous les points sur le même graphique :

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Nuage de points du prix en fonction du jour de l’année" src="../../../../translated_images/fr/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Notre analyse suggère que la variété a davantage d’effet sur le prix global que la date de vente elle-même. Nous pouvons le constater avec un diagramme à barres :

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Diagramme à barres du prix en fonction de la variété" src="../../../../translated_images/fr/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Concentrons-nous pour le moment sur une seule variété de citrouille, le « type à tarte », et observons l’effet de la date sur le prix :

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Nuage de points du prix en fonction du jour de l’année" src="../../../../translated_images/fr/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Si nous calculons maintenant la corrélation entre `Price` et `DayOfYear` à l’aide de la fonction `corr`, nous obtiendrons quelque chose comme `-0.27` — ce qui signifie qu’il est pertinent d’entraîner un modèle prédictif.

> Avant d’entraîner un modèle de régression linéaire, il est important de vérifier que nos données sont propres. La régression linéaire ne fonctionne pas bien avec des valeurs manquantes ; il est donc judicieux de supprimer toutes les cellules vides :

```python
pie_pumpkins.dropna(inplace=True)
pie_pumpkins.info()
```

Une autre approche consisterait à remplir ces valeurs manquantes avec les valeurs moyennes de la colonne correspondante.

## Régression linéaire simple

[![ML pour débutants - Régression linéaire et polynomiale avec Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML pour débutants - Régression linéaire et polynomiale avec Scikit-learn")

> 🎥 Cliquez sur l’image ci-dessus pour une brève présentation vidéo de la régression linéaire et polynomiale.

Pour entraîner notre modèle de régression linéaire, nous utiliserons la bibliothèque **Scikit-learn**.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Nous commençons par séparer les valeurs d’entrée (caractéristiques) et la sortie attendue (étiquette) dans des tableaux numpy distincts :

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Notez que nous avons dû appliquer `reshape` aux données d’entrée pour que le module de régression linéaire puisse les interpréter correctement. La régression linéaire attend un tableau 2D en entrée, où chaque ligne du tableau correspond à un vecteur de caractéristiques d’entrée. Dans notre cas, comme nous n’avons qu’une seule entrée, nous avons besoin d’un tableau de forme N&times;1, où N correspond à la taille du jeu de données.

Ensuite, nous devons diviser les données en jeux d’entraînement et de test afin de pouvoir valider notre modèle après l’entraînement :

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Enfin, l’entraînement du modèle de régression linéaire proprement dit ne prend que deux lignes de code. Nous définissons l’objet `LinearRegression`, puis nous l’ajustons à nos données à l’aide de la méthode `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

L’ `LinearRegression` objet après `fit`contient tous les coefficients de la régression, auxquels on peut accéder à l’aide de `.coef_` propriété. Dans notre cas, il n’y a qu’un seul coefficient, qui devrait être d’environ `-0.017`. Cela signifie que les prix semblent baisser légèrement au fil du temps, mais pas beaucoup : environ 2 cents par jour. On peut également accéder au point d’intersection de la régression avec l’axe Y à l’aide de `lin_reg.intercept_` — il sera d’environ `21` dans notre cas, ce qui indique le prix au début de l’année.

Pour déterminer la précision de notre modèle, nous pouvons prédire les prix sur un jeu de données de test, puis mesurer à quel point nos prédictions sont proches des valeurs attendues. Pour cela, on peut utiliser l’erreur quadratique moyenne de la racine (RMSE) , qui correspond à la racine de la moyenne des différences au carré entre les valeurs attendues et les valeurs prédites.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Notre erreur semble être d’environ 2 points, soit ~17 %. Ce n’est pas très bon. Un autre indicateur de la qualité du modèle est le **coefficient de détermination**, , que l’on peut obtenir ainsi :

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Si sa valeur est égale à 0, cela signifie que le modèle ne tient pas compte des données d’entrée et qu’il agit comme le *plus mauvais prédicteur linéaire*, , c’est-à-dire simplement comme la moyenne du résultat. Une valeur de 1 signifie que l’on peut prédire parfaitement toutes les sorties attendues. Dans notre cas, le coefficient est d’environ 0,06, ce qui est assez faible.

On peut également tracer les données de test avec la droite de régression pour mieux voir comment fonctionne la régression dans notre cas :

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/fr/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Régression polynomiale

La régression polynomiale est un autre type de régression linéaire. Il existe parfois une relation linéaire entre les variables — plus la citrouille est volumineuse, plus son prix est élevé —, mais ces relations ne peuvent parfois pas être représentées par un plan ou une droite. 

✅ Voici [quelques exemples supplémentaires](https://online.stat.psu.edu/stat501/lesson/9/9.8) de données auxquelles la régression polynomiale pourrait s’appliquer

Regardez à nouveau la relation entre la date et le prix. Ce nuage de points doit-il nécessairement être analysé à l’aide d’une droite ? Les prix ne peuvent-ils pas fluctuer ? Dans ce cas, vous pouvez essayer la régression polynomiale.

✅ Les polynômes sont des expressions mathématiques qui peuvent comporter une ou plusieurs variables et coefficients

La régression polynomiale crée une courbe afin de mieux ajuster les données non linéaires. Dans notre cas, si nous ajoutons une variable au carré `DayOfYear` aux données d’entrée, nous devrions pouvoir ajuster nos données à une courbe parabolique, qui aura un minimum à un moment donné de l’année.

Scikit-learn inclut une API pratique, [l’API de pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) pour combiner différentes étapes de traitement des données. Un **pipeline** est une chaîne d’ **estimateurs**. Dans notre cas, nous allons créer un pipeline qui ajoute d’abord des caractéristiques polynomiales à notre modèle, puis entraîne la régression :

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

En utilisant `PolynomialFeatures(2)` cela signifie que nous inclurons tous les polynômes de degré deux issus des données d’entrée. Dans notre cas, cela signifie simplement `DayOfYear`<sup>2</sup>, mais avec deux variables d’entrée X et Y, on ajouterait X<sup>2</sup>, XY et Y<sup>2</sup>. On peut également utiliser des polynômes de degré supérieur si on le souhaite.

Les pipelines peuvent être utilisés de la même manière que l’objet `LinearRegression` d’origine, c’est-à-dire qu’on peut `fit` le pipeline, puis utiliser `predict` pour obtenir les résultats de prédiction :

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Pour tracer la courbe d’approximation lisse, nous utilisons `np.linspace` afin de créer une plage uniforme de valeurs d’entrée, plutôt que de tracer directement les données de test non triées, (ce qui produirait une ligne en zigzag):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Voici le graphique des données de test et de la courbe d’approximation :

<img alt="Polynomial regression" src="../../../../translated_images/fr/poly-results.ee587348f0f1f60b.webp" width="50%" />

Avec la régression polynomiale, on obtient un RMSE légèrement plus faible et un coefficient de détermination plus élevé, mais l’amélioration n’est pas significative. Nous devons tenir compte d’autres caractéristiques!

> On peut voir que les prix minimums des citrouilles sont observés aux alentours d’Halloween. Comment l’expliquer ? 

🎃 Félicitations, vous venez de créer un modèle qui peut aider à prédire le prix des citrouilles à tarte. Vous pouvez probablement répéter la même procédure pour tous les types de citrouilles, mais ce serait fastidieux. Voyons maintenant comment prendre en compte la variété des citrouilles dans notre modèle!

## Caractéristiques catégorielles

Dans l’idéal, nous voulons pouvoir prédire les prix de différentes variétés de citrouilles à l’aide du même modèle. Cependant, la colonne `Variety` est quelque peu différente de colonnes telles que `Month`, car elle contient des valeurs non numériques. Ces colonnes sont dites **catégorielles**.

[![Apprentissage automatique pour les débutants — Prédire des caractéristiques catégorielles avec la régression linéaire](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Cliquez sur l’image ci-dessus pour voir une courte présentation vidéo de l’utilisation des caractéristiques catégorielles.

Vous pouvez voir ici comment le prix moyen varie selon la variété :

<img alt="Average price by variety" src="../../../../translated_images/fr/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Pour tenir compte de la variété, nous devons d’abord la convertir en valeurs numériques, autrement dit l’ **encoder** . Il existe plusieurs façons de procéder :

* Un encodage **numérique simple** créera une table des différentes variétés, puis remplacera le nom de chaque variété par un indice dans cette table. Ce n’est pas la meilleure solution pour la régression linéaire, car celle-ci utilise la valeur numérique réelle de l’indice et l’ajoute au résultat après l’avoir multipliée par un coefficient. Dans notre cas, la relation entre le numéro d’indice et le prix est clairement non linéaire, même si l’on veille à ordonner les indices d’une certaine façon.
* **L’encodage one-hot** remplacera la colonne `Variety` par 4 colonnes différentes, une pour chaque variété. Chaque colonne contiendra `1` si la ligne correspondante désigne une variété donnée, et `0` dans le cas contraire. Cela signifie que la régression linéaire comportera quatre coefficients, un pour chaque variété de citrouille, qui détermineront le « prix de départ » (ou plutôt le « supplément de prix ») pour cette variété particulière.

Le code ci-dessous montre comment effectuer un encodage one-hot d’une variété :

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | VARIÉTÉS ANCIENNES MÉLANGÉES | POUR TARTE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Pour entraîner une régression linéaire en utilisant la variété encodée en one-hot comme donnée d’entrée, il suffit d’initialiser `X` et de préparer correctement les `y` données :

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Le reste du code est identique à celui utilisé plus haut pour entraîner la régression linéaire. Si vous l’essayez, vous verrez que l’erreur quadratique moyenne est à peu près la même, mais que le coefficient de détermination est beaucoup plus élevé (~77%). Pour obtenir des prédictions encore plus précises, nous pouvons tenir compte d’autres caractéristiques catégorielles ainsi que de caractéristiques numériques, telles que `Month` ou `DayOfYear`. Pour obtenir un grand tableau de caractéristiques, nous pouvons utiliser `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Ici, nous tenons également compte du `City` et du `Package` , ce qui nous donne un RMSE de 2,84 (10.5%)et un coefficient de détermination de 0,94!

## Récapitulatif

Pour créer le meilleur modèle, nous pouvons combiner les données (catégorielles encodées en one-hot et numériques) de l’exemple ci-dessus avec la régression polynomiale. Voici le code complet, pour plus de commodité :

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Cela devrait nous donner le meilleur coefficient de détermination, de presque 97 %, et un RMSE de 2,23 (~d’erreur de prédiction de 8 %).

| Modèle | RMSE | Coefficient de détermination |
|-------|-----|---------------|
| `DayOfYear` Linéaire | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynomiale | 2.73 (17.0%) | 0.08 |
| `Variety` Linéaire | 5.24 (19.7%) | 0.77 |
| Linéaire avec toutes les caractéristiques | 2.84 (10.5%) | 0.94 |
| Polynomiale avec toutes les caractéristiques | 2.23 (8.25%) | 0.97 |

🏆 Bravo! Vous avez créé quatre modèles de régression au cours d’une seule leçon et amélioré la qualité du modèle jusqu’à 97 %. Dans la dernière partie sur la régression, vous découvrirez la régression logistique, qui permet de déterminer des catégories. 

---
## 🚀Défi

Testez plusieurs variables différentes dans ce notebook pour voir comment la corrélation correspond à la précision du modèle.

## [Quiz de fin de cours](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Révision et étude autonome

Dans cette leçon, nous avons étudié la régression linéaire. Il existe d’autres types de régression importants. Découvrez les techniques Stepwise, Ridge, Lasso et Elasticnet. Un bon cours pour approfondir le sujet est le [cours de Statistical Learning de Stanford](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Devoir 

[Créer un modèle](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->