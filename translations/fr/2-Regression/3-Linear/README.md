# Créer un modèle de régression avec Scikit-learn : quatre façons de faire de la régression

## Note pour les débutants

La régression linéaire est utilisée lorsque nous voulons prédire une **valeur numérique** (par exemple, le prix d’une maison, la température ou les ventes).
Elle consiste à trouver une droite qui représente au mieux la relation entre les caractéristiques d’entrée et la sortie.

Dans cette leçon, nous nous concentrons sur la compréhension du concept avant d’explorer des techniques de régression plus avancées.
![Infographie sur la régression linéaire et polynomiale](../../../../translated_images/fr/linear-polynomial.5523c7cb6576ccab.webp)
> Infographie par [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz préparatoire](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Cette leçon est disponible en R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Introduction 

Jusqu’à présent, vous avez découvert ce qu’est la régression à l’aide d’exemples de données tirés du jeu de données sur les prix des citrouilles, que nous utiliserons tout au long de cette leçon. Vous avez également visualisé ces données à l’aide de Matplotlib.

Vous êtes maintenant prêt à approfondir la régression en apprentissage automatique. La visualisation vous permet de donner du sens aux données, mais la véritable puissance de l’apprentissage automatique vient de l’ _entraînement des modèles_. Les modèles sont entraînés sur des données historiques pour saisir automatiquement les dépendances entre les données, et ils vous permettent de prédire les résultats pour de nouvelles données qu’ils n’ont encore jamais vues.

Dans cette leçon, vous en apprendrez davantage sur deux types de régression : _la régression linéaire de base_ et _la régression polynomiale_, ainsi que sur certains principes mathématiques qui sous-tendent ces techniques. Ces modèles nous permettront de prédire les prix des citrouilles en fonction de différentes données d’entrée. 

[![ML pour les débutants - Comprendre la régression linéaire](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Cliquez sur l’image ci-dessus pour voir une courte présentation vidéo de la régression linéaire.

> Dans tout ce programme, nous supposons que vos connaissances en mathématiques sont minimales et cherchons à rendre le contenu accessible aux étudiants venant d’autres domaines. Soyez donc attentif aux notes, aux encadrés 🧮, aux diagrammes et aux autres outils pédagogiques qui facilitent la compréhension.

### Prérequis

Vous devriez maintenant connaître la structure des données sur les citrouilles que nous étudions. Elles sont préchargées et déjà nettoyées dans le fichier _notebook.ipynb_ . Dans ce fichier, le prix des citrouilles est indiqué par boisseau dans un nouveau dataframe. Assurez-vous de pouvoir exécuter ces notebooks dans des noyaux de Visual Studio Code.

### Préparation

Pour rappel, vous chargez ces données afin de leur poser des questions. 

- Quel est le meilleur moment pour acheter des citrouilles ? 
- Quel prix puis-je prévoir pour une caisse de mini-citrouilles ?
- Devrais-je les acheter dans des paniers d’un demi-boisseau ou dans une boîte de 1 1/9 boisseaux ?
Continuons à explorer ces données.

Dans la leçon précédente, vous avez créé un dataframe Pandas et l’avez rempli avec une partie du jeu de données original, en normalisant le prix par boisseau. Cependant, vous n’avez ainsi pu recueillir qu’environ 400 points de données, et uniquement pour les mois d’automne. 

Examinez les données préchargées dans le notebook qui accompagne cette leçon. Les données sont préchargées et un nuage de points initial est tracé pour présenter les données par mois. Nous pourrions peut-être mieux comprendre la nature des données en les nettoyant davantage.

## Une droite de régression linéaire

Comme vous l’avez appris dans la leçon 1, l’objectif d’un exercice de régression linéaire est de pouvoir tracer une droite afin de :

- **Montrer les relations entre les variables**. Montrer la relation entre les variables
- **Faire des prédictions**. Prédire avec précision où se situerait un nouveau point de données par rapport à cette droite. 
 
Il est courant que la **régression des moindres carrés** trace ce type de droite. Le terme « moindres carrés » désigne le processus qui consiste à minimiser l’erreur totale de notre modèle. Pour chaque point de données, nous mesurons la distance verticale, (appelée résidu,) entre le point réel et notre droite de régression.  

Nous élevons ces distances au carré pour deux raisons principales :  

1. **La grandeur plutôt que le sens:** Nous voulons traiter une erreur de -5 de la même manière qu’une erreur de +5. L’élévation au carré rend toutes les valeurs positives.  

2. **Pénaliser les valeurs aberrantes:** L’élévation au carré accorde plus de poids aux erreurs importantes, ce qui oblige la droite à rester plus proche des points éloignés.  

Nous additionnons ensuite toutes ces valeurs au carré. Notre objectif est de trouver la droite précise pour laquelle cette somme finale est la plus faible (la plus petite valeur possible)— d’où le nom « moindres carrés ».  

> **🧮 Montrez-moi les mathématiques** 
> 
> Cette droite, appelée _droite d’ajustement optimale,_ peut être exprimée par [une équation](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` est la « variable explicative ». `Y` est la « variable dépendante ». La pente de la droite est `b` et `a` est l’ordonnée à l’origine, qui correspond à la valeur de `Y` lorsque `X = 0`. 
>
>![calculer la pente](../../../../translated_images/fr/slope.f3c9d5910ddbfcf9.webp)
>
> Tout d’abord, calculer la pente `b`. Infographie par [Jen Looper](https://twitter.com/jenlooper)
>
> Autrement dit, en reprenant la question initiale posée à propos de nos données sur les citrouilles : « prédire le prix d’une citrouille par boisseau en fonction du mois », `X` correspondrait au prix et `Y` correspondrait au mois de vente. 
>
>![compléter l’équation](../../../../translated_images/fr/calculation.a209813050a1ddb1.webp)
>
> Calculez la valeur de Y. Si vous payez environ $4, il doit s’agir d’avril! Infographie par [Jen Looper](https://twitter.com/jenlooper)
>
> Le calcul de la droite doit faire apparaître sa pente, qui dépend également de l’ordonnée à l’origine, c’est-à-dire de l’endroit où `Y` se trouve lorsque `X = 0`.
>
> Vous pouvez consulter la méthode de calcul de ces valeurs sur le site [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Consultez également [ce calculateur des moindres carrés](https://www.mathsisfun.com/data/least-squares-calculator.html) pour voir comment les valeurs des nombres influent sur la droite.

## Corrélation

Un autre terme à comprendre est le **coefficient de corrélation** entre les variables X et Y données. À l’aide d’un nuage de points, vous pouvez rapidement visualiser ce coefficient. Un graphique où les points de données sont dispersés le long d’une droite présente une forte corrélation, tandis qu’un graphique où les points sont dispersés partout entre X et Y présente une faible corrélation.

Un bon modèle de régression linéaire aura un (plus proche de 1 que de 0) coefficient de corrélation, calculé à l’aide de la méthode des moindres carrés avec une droite de régression.

✅ Exécutez le notebook qui accompagne cette leçon et examinez le nuage de points représentant le mois et le prix. Selon votre interprétation visuelle du nuage de points, les données reliant le mois au prix des citrouilles semblent-elles présenter une forte ou une faible corrélation ? Cela change-t-il si vous utilisez une mesure plus détaillée, comme le `Month`, par ex. *jour de l’année* (c’est-à-dire le nombre de jours écoulés depuis le début de l’année)?

Dans le code ci-dessous, nous supposerons que nous avons nettoyé les données et obtenu un dataframe appelé `new_pumpkins`, similaire à celui-ci :

ID | Mois | Jour de l’année | Variété | Ville | Emballage | Prix minimum | Prix maximum | Prix
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> Le code de nettoyage des données est disponible dans [`notebook.ipynb`](notebook.ipynb). Nous avons effectué les mêmes étapes de nettoyage que dans la leçon précédente et calculé la `DayOfYear` colonne à l’aide de l’expression suivante : 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Maintenant que vous comprenez les mathématiques qui sous-tendent la régression linéaire, créons un modèle de régression pour voir si nous pouvons prédire quel emballage de citrouilles offrira les meilleurs prix. Une personne qui achète des citrouilles pour une fête pourrait avoir besoin de ces informations afin d’optimiser ses achats d’emballages de citrouilles.

## Rechercher une corrélation

[![ML pour les débutants - Rechercher une corrélation : la clé de la régression linéaire](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Cliquez sur l’image ci-dessus pour voir une courte présentation vidéo de la corrélation.

Dans la leçon précédente, vous avez probablement vu que le prix moyen pour les différents mois ressemble à ceci :

<img alt="Average price by month" src="../../../../translated_images/fr/barchart.a833ea9194346d76.webp" width="50%"/>

Cela laisse penser qu’il devrait y avoir une certaine corrélation, et nous pouvons essayer d’entraîner un modèle de régression linéaire pour prédire la relation entre `Month` et `Price`, ou entre `DayOfYear` et `Price`. Voici le nuage de points qui montre cette dernière relation :

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/fr/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Voyons s’il existe une corrélation à l’aide de la fonction `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

La corrélation semble assez faible, -0,15 selon `Month` et -0,17 selon `DayOfYear`, mais il pourrait y avoir une autre relation importante. Il semble que différents groupes de prix correspondent à différentes variétés de citrouilles. Pour vérifier cette hypothèse, traçons chaque catégorie de citrouilles dans une couleur différente. En passant un paramètre `ax` à la fonction `scatter` de tracé, nous pouvons représenter tous les points sur le même graphique :

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/fr/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Notre analyse suggère que la variété a plus d’effet sur le prix global que la date de vente proprement dite. Nous pouvons le constater à l’aide d’un diagramme en barres :

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/fr/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Pour le moment, concentrons-nous uniquement sur une variété de citrouille, le « type tarte », et observons l’effet de la date sur le prix :

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/fr/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Si nous calculons maintenant la corrélation entre `Price` et `DayOfYear` à l’aide de la fonction `corr` , nous obtiendrons quelque chose comme `-0.27` — ce qui signifie qu’il est judicieux d’entraîner un modèle prédictif.

> Avant d’entraîner un modèle de régression linéaire, il est important de vérifier que nos données sont propres. La régression linéaire ne fonctionne pas bien avec les valeurs manquantes ; il est donc logique de supprimer toutes les cellules vides :

```python
pie_pumpkins.dropna(inplace=True)
pie_pumpkins.info()
```

Une autre approche consisterait à remplacer ces valeurs manquantes par les valeurs moyennes de la colonne correspondante.

## Régression linéaire simple

[![ML pour les débutants - Régression linéaire et polynomiale avec Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Cliquez sur l’image ci-dessus pour voir une courte présentation vidéo de la régression linéaire et polynomiale.

Pour entraîner notre modèle de régression linéaire, nous utiliserons la bibliothèque **Scikit-learn** .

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

> Notez que nous avons dû effectuer `reshape` sur les données d’entrée pour que le module de régression linéaire puisse les interpréter correctement. La régression linéaire attend un tableau 2D en entrée, où chaque ligne du tableau correspond à un vecteur de caractéristiques d’entrée. Dans notre cas, comme nous n’avons qu’une seule entrée, nous avons besoin d’un tableau de forme N&times;× 1, où N correspond à la taille du jeu de données.

Ensuite, nous devons répartir les données entre les jeux d’entraînement et de test, afin de pouvoir valider notre modèle après l’entraînement :

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Enfin, l’entraînement du modèle de régression linéaire proprement dit ne nécessite que deux lignes de code. Nous définissons l’objet `LinearRegression` , puis nous l’ajustons à nos données à l’aide de la méthode `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

L’objet `LinearRegression` après `fit`contient tous les coefficients de la régression, auxquels on peut accéder à l’aide de `.coef_` propriété. Dans notre cas, il n’y a qu’un seul coefficient, qui devrait être d’environ `-0.017`. Cela signifie que les prix semblent baisser un peu avec le temps, mais pas beaucoup : environ 2 cents par jour. Nous pouvons également accéder au point d’intersection de la régression avec l’axe des Y à l’aide de `lin_reg.intercept_` il sera d’environ `21` dans notre cas, ce qui indique le prix au début de l’année.

Pour voir à quel point notre modèle est précis, nous pouvons prédire les prix sur un jeu de données de test, puis mesurer la proximité entre nos prédictions et les valeurs attendues. Pour cela, on peut utiliser l’erreur quadratique moyenne (RMSE) , qui correspond à la racine de la moyenne des différences au carré entre les valeurs attendues et les valeurs prédites.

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
Si la valeur est égale à 0, cela signifie que le modèle ne tient pas compte des données d’entrée et se comporte comme le *plus mauvais prédicteur linéaire*, , qui correspond simplement à la valeur moyenne du résultat. Une valeur de 1 signifie que nous pouvons prédire parfaitement toutes les valeurs de sortie attendues. Dans notre cas, le coefficient est d’environ 0,06, ce qui est assez faible.

Nous pouvons également représenter les données de test avec la droite de régression afin de mieux voir comment la régression fonctionne dans notre cas :

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/fr/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Régression polynomiale

La régression polynomiale est un autre type de régression linéaire. Il arrive parfois que les variables aient une relation linéaire — plus la citrouille est volumineuse, plus son prix est élevé —, mais ces relations ne peuvent pas toujours être représentées par un plan ou une droite. 

✅ Voici [quelques autres exemples](https://online.stat.psu.edu/stat501/lesson/9/9.8) de données pour lesquelles une régression polynomiale pourrait être utile

Examinez à nouveau la relation entre la date et le prix. Ce nuage de points doit-il nécessairement être analysé à l’aide d’une droite ? Les prix ne peuvent-ils pas fluctuer ? Dans ce cas, vous pouvez essayer la régression polynomiale.

✅ Les polynômes sont des expressions mathématiques qui peuvent comporter une ou plusieurs variables et coefficients

La régression polynomiale crée une courbe afin de mieux ajuster des données non linéaires. Dans notre cas, si nous incluons une variable au carré `DayOfYear` dans les données d’entrée, nous devrions pouvoir ajuster nos données à l’aide d’une courbe parabolique, qui aura un minimum à un certain moment de l’année.

Scikit-learn propose une API pratique de [pipelines](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) pour combiner différentes étapes de traitement des données. Un **pipeline** est une chaîne d’ **estimateurs**. Dans notre cas, nous allons créer un pipeline qui ajoute d’abord des caractéristiques polynomiales à notre modèle, puis entraîne la régression :

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

En utilisant `PolynomialFeatures(2)` , nous allons inclure tous les polynômes de degré deux issus des données d’entrée. Dans notre cas, cela signifie simplement `DayOfYear`<sup>2</sup>, mais avec deux variables d’entrée X et Y, cela ajoutera X<sup>2</sup>, XY et Y<sup>2</sup>. Nous pouvons également utiliser des polynômes de degré supérieur, si nécessaire.

Les pipelines peuvent être utilisés de la même manière que l’objet `LinearRegression` d’origine, c’est-à-dire que nous pouvons `fit` le pipeline, puis utiliser `predict` pour obtenir les résultats des prédictions :

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Pour tracer la courbe d’approximation lisse, nous utilisons `np.linspace` afin de créer une plage uniforme de valeurs d’entrée, plutôt que de tracer directement les données de test non ordonnées (ce qui produirait une ligne en zigzag):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Voici le graphique montrant les données de test et la courbe d’approximation :

<img alt="Polynomial regression" src="../../../../translated_images/fr/poly-results.ee587348f0f1f60b.webp" width="50%" />

Avec la régression polynomiale, nous obtenons une RMSE légèrement plus faible et un coefficient de détermination plus élevé, mais l’amélioration n’est pas significative. Nous devons tenir compte d’autres caractéristiques!

> On peut voir que les prix minimaux des citrouilles sont observés aux alentours d’Halloween. Comment l’expliquer ? 

🎃 Félicitations, vous venez de créer un modèle qui peut aider à prédire le prix des citrouilles à tarte. Vous pouvez probablement répéter la même procédure pour tous les types de citrouilles, mais ce serait fastidieux. Voyons maintenant comment tenir compte de la variété des citrouilles dans notre modèle!

## Caractéristiques catégorielles

Dans l’idéal, nous voulons pouvoir prédire les prix de différentes variétés de citrouilles à l’aide du même modèle. Cependant, la colonne `Variety` est quelque peu différente des colonnes telles que `Month`, car elle contient des valeurs non numériques. Ces colonnes sont appelées **catégorielles**.

[![Apprentissage automatique pour débutants - Prédictions à partir de caractéristiques catégorielles avec la régression linéaire](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Cliquez sur l’image ci-dessus pour visionner une courte présentation de l’utilisation des caractéristiques catégorielles.

Voici la dépendance du prix moyen à la variété :

<img alt="Average price by variety" src="../../../../translated_images/fr/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Pour tenir compte de la variété, nous devons d’abord la convertir en valeurs numériques, autrement dit l’ **encoder** . Il existe plusieurs façons de procéder :

* Un encodage **numérique** crée un tableau des différentes variétés, puis remplace le nom de chaque variété par un indice de ce tableau. Ce n’est pas la meilleure idée pour la régression linéaire, car celle-ci utilise la valeur numérique réelle de l’indice et l’ajoute au résultat en la multipliant par un coefficient. Dans notre cas, la relation entre le numéro d’indice et le prix est clairement non linéaire, même si nous veillons à ordonner les indices d’une manière particulière.
* **L’encodage one-hot** remplace la colonne `Variety` par 4 colonnes différentes, une pour chaque variété. Chaque colonne contiendra `1` si la ligne correspondante est de la variété concernée, et `0` dans le cas contraire. La régression linéaire aura donc quatre coefficients, un pour chaque variété de citrouille, correspondant au « prix de base » (ou plutôt au « prix supplémentaire ») pour cette variété particulière.

Le code ci-dessous montre comment encoder une variété en one-hot :

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Pour entraîner une régression linéaire en utilisant la variété encodée en one-hot comme donnée d’entrée, il suffit d’initialiser `X` et les `y` données correctement :

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Le reste du code est identique à celui utilisé plus haut pour entraîner une régression linéaire. Si vous l’essayez, vous verrez que l’erreur quadratique moyenne est à peu près la même, mais que nous obtenons un coefficient de détermination beaucoup plus élevé (~77%). Pour obtenir des prédictions encore plus précises, nous pouvons tenir compte d’autres caractéristiques catégorielles, ainsi que de caractéristiques numériques, telles que `Month` ou `DayOfYear`. Pour obtenir un grand tableau de caractéristiques, nous pouvons utiliser `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Ici, nous tenons également compte de `City` et du `Package` , ce qui donne une RMSE de 2,84 (10.5%)et un coefficient de détermination de 0,94!

## Pour tout mettre ensemble

Pour obtenir le meilleur modèle, nous pouvons combiner les données (catégorielles encodées en one-hot et numériques) de l’exemple ci-dessus avec la régression polynomiale. Voici le code complet, pour plus de commodité :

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

Cela devrait nous donner le meilleur coefficient de détermination, près de 97 %, et une RMSE de 2,23 (~d’erreur de prédiction de 8 %).

| Modèle | RMSE | Coefficient de détermination |
|-------|-----|---------------|
| `DayOfYear` Linéaire | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynomial | 2.73 (17.0%) | 0.08 |
| `Variety` Linéaire | 5.24 (19.7%) | 0.77 |
| Linéaire avec toutes les caractéristiques | 2.84 (10.5%) | 0.94 |
| Polynomial avec toutes les caractéristiques | 2.23 (8.25%) | 0.97 |

🏆 Bravo! Vous avez créé quatre modèles de régression au cours d’une seule leçon et amélioré la qualité du modèle jusqu’à 97 %. Dans la dernière partie consacrée à la régression, vous découvrirez la régression logistique pour déterminer des catégories. 

---
## 🚀Défi

Testez plusieurs variables différentes dans ce notebook pour voir comment la corrélation influe sur la précision du modèle.

## [Quiz de fin de leçon](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Révision et étude autonome

Dans cette leçon, nous avons étudié la régression linéaire. Il existe d’autres types importants de régression. Découvrez les techniques Stepwise, Ridge, Lasso et Elasticnet. Pour approfondir le sujet, le cours [Stanford sur l’apprentissage statistique](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Exercice 

[Construire un modèle](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->