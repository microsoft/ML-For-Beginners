# Analyse des sentiments à partir des avis sur les hôtels

Maintenant que vous avez exploré le jeu de données en détail, il est temps de filtrer les colonnes, puis d'utiliser des techniques de TAL sur le jeu de données afin d'obtenir de nouvelles informations sur les hôtels.

## [Quiz préalable au cours](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Opérations de filtrage et d'analyse des sentiments

Comme vous l'avez probablement remarqué, le jeu de données présente quelques problèmes. Certaines colonnes contiennent des informations inutiles, d'autres semblent incorrectes. Si elles sont exactes, on ne sait pas comment elles ont été calculées, et il est impossible de vérifier les réponses indépendamment à l'aide de vos propres calculs.

## Exercice : un peu plus de traitement des données

Nettoyez encore un peu les données. Ajoutez des colonnes qui seront utiles plus tard, modifiez les valeurs d'autres colonnes et supprimez complètement certaines colonnes.

1. Traitement initial des colonnes

   1. Supprimez `lat` et `lng`

   2. Remplacez `Hotel_Address` les valeurs par les valeurs suivantes (si l'adresse contient le nom de la ville et du pays, remplacez-la par simplement la ville et le pays).

      Voici les seules villes et pays présents dans le jeu de données :

      Amsterdam, Pays-Bas

      Barcelone, Espagne

      Londres, Royaume-Uni

      Milan, Italie

      Paris, France

      Vienne, Autriche 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      Vous pouvez maintenant interroger les données à l'échelle nationale :

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Pays-Bas |    105     |
      | Barcelone, Espagne       |    211     |
      | Londres, Royaume-Uni |    400     |
      | Milan, Italie           |    162     |
      | Paris, France          |    458     |
      | Vienne, Autriche        |    158     |

2. Traitez les colonnes de méta-évaluation des hôtels

  1. Supprimez `Additional_Number_of_Scoring`

  1. Remplacez `Total_Number_of_Reviews` par le nombre total d'avis sur cet hôtel qui figurent réellement dans le jeu de données 

  1. Remplacez `Average_Score` par le score calculé par nos soins

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Traitez les colonnes des avis

   1. Supprimez `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` et `days_since_review`

   2. Conservez `Reviewer_Score`, `Negative_Review`, ainsi que `Positive_Review` telles quelles,
     
   3. Conservez `Tags` pour le moment

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Traitez les colonnes des auteurs d'avis

  1. Supprimez `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Conservez `Reviewer_Nationality`

### Colonnes d'étiquettes

La colonne `Tag` pose problème, car il s'agit d'une liste (sous forme de texte) stockée dans la colonne. Malheureusement, l'ordre et le nombre de sous-sections de cette colonne ne sont pas toujours les mêmes. Il est difficile pour une personne de repérer les expressions pertinentes, car il y a 515 000 lignes et 1 427 hôtels, chacun proposant des options légèrement différentes parmi lesquelles les auteurs d'avis peuvent choisir. C'est là que le TAL excelle. Vous pouvez parcourir le texte pour trouver les expressions les plus fréquentes et les compter.

Malheureusement, ce ne sont pas les mots isolés qui nous intéressent, mais les expressions composées de plusieurs mots (par ex. *Voyage d'affaires*). L'exécution d'un algorithme de distribution de fréquence sur des expressions de plusieurs mots et sur une telle quantité de données (6 762 646 mots) pourrait prendre énormément de temps, mais sans examiner les données, cela semblerait être une dépense nécessaire. C'est là que l'analyse exploratoire des données devient utile, car vous avez déjà vu un échantillon d'étiquettes telles que `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , vous pouvez commencer à vous demander s'il est possible de réduire considérablement le traitement nécessaire. Heureusement, oui, mais vous devez d'abord suivre quelques étapes pour déterminer quelles étiquettes vous intéressent.

### Filtrage des étiquettes

N'oubliez pas que l'objectif du jeu de données est d'ajouter des informations sur les sentiments et des colonnes qui vous aideront à choisir le meilleur hôtel (pour vous-même ou, éventuellement, pour un client qui vous demande de créer un robot de recommandation d'hôtels). Vous devez vous demander si les étiquettes sont utiles ou non dans le jeu de données final. Voici une interprétation possible (si vous aviez besoin du jeu de données pour d'autres raisons, d'autres étiquettes pourraient être conservées/ou exclues de la sélection):

1. Le type de voyage est pertinent et doit être conservé
2. Le type de groupe de voyageurs est important et doit être conservé
3. Le type de chambre, de suite ou de studio occupé par le client n'est pas pertinent (tous les hôtels ont essentiellement les mêmes chambres)
4. L'appareil utilisé pour envoyer l'avis n'est pas pertinent
5. Le nombre de nuits passées par l'auteur de l'avis *pourrait* être pertinent si vous considériez les séjours plus longs comme un signe que la personne a davantage apprécié l'hôtel, mais c'est tiré par les cheveux et probablement sans intérêt

En résumé, **conservez 2 types d'étiquettes et supprimez les autres**.

Tout d'abord, vous ne voulez pas compter les étiquettes avant qu'elles soient dans un format plus adapté ; il faut donc supprimer les crochets et les guillemets. Il existe plusieurs façons de procéder, mais il vous faut la plus rapide, car le traitement d'une grande quantité de données peut prendre longtemps. Heureusement, pandas permet d'effectuer facilement chacune de ces étapes.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Chaque étiquette devient quelque chose comme : `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Ensuite, nous rencontrons un problème. Certains avis, ou certaines lignes, comportent 5 colonnes, d'autres 3, d'autres encore 6. Cela vient de la façon dont le jeu de données a été créé et il est difficile d'y remédier. Vous voulez compter la fréquence de chaque expression, mais leur ordre varie d'un avis à l'autre ; le décompte risque donc d'être erroné, et un hôtel pourrait ne pas recevoir une étiquette qu'il aurait méritée.

Vous allez plutôt tirer parti de l'ordre variable, car chaque étiquette est composée de plusieurs mots, mais séparée des autres par une virgule! La méthode la plus simple consiste à créer 6 colonnes temporaires et à insérer chaque étiquette dans la colonne correspondant à son ordre dans la liste. Vous pouvez ensuite fusionner les 6 colonnes en une seule grande colonne et appliquer la méthode `value_counts()` à la colonne obtenue. En affichant le résultat, vous verrez qu'il y avait 2 428 étiquettes distinctes. En voici un petit échantillon :

| Étiquette                            | Nombre  |
| ------------------------------ | ------ |
| Voyage d'agrément                   | 417778 |
| Envoyé depuis un appareil mobile | 307640 |
| Couple                         | 252294 |
| Séjour d'une nuit                 | 193645 |
| Séjour de 2 nuits                | 133937 |
| Voyageur seul                  | 108545 |
| Séjour de 3 nuits                | 95821  |
| Voyage d'affaires                  | 82939  |
| Groupe                          | 65392  |
| Famille avec de jeunes enfants     | 61015  |
| Séjour de 4 nuits                | 47817  |
| Chambre double                    | 35207  |
| Chambre double standard           | 32248  |
| Chambre double supérieure           | 31393  |
| Famille avec des enfants plus âgés     | 26349  |
| Chambre double de luxe             | 24823  |
| Chambre double ou lits jumeaux            | 22393  |
| Séjour de 5 nuits                | 20845  |
| Chambre double ou lits jumeaux standard   | 17483  |
| Chambre double classique            | 16989  |
| Chambre double ou lits jumeaux supérieure   | 13570  |
| 2 chambres                        | 12393  |

Certaines étiquettes courantes, comme `Submitted from a mobile device` ne nous sont d'aucune utilité. Il serait donc judicieux de les supprimer avant de compter la fréquence des expressions, mais l'opération est si rapide que vous pouvez aussi les conserver et les ignorer.

### Suppression des étiquettes indiquant la durée du séjour

La suppression de ces étiquettes constitue la première étape et réduit légèrement le nombre total d'étiquettes à prendre en compte. Notez que vous ne les supprimez pas du jeu de données, vous choisissez simplement de ne pas les compter parmi les valeurs à/conserver dans le jeu de données des avis.

| Durée du séjour   | Nombre  |
| ---------------- | ------ |
| Séjour d'une nuit   | 193645 |
| Séjour de 2 nuits | 133937 |
| Séjour de 3 nuits  | 95821  |
| Séjour de 4 nuits | 47817  |
| Séjour de 5 nuits  | 20845  |
| Séjour de 6 nuits | 9776   |
| Séjour de 7 nuits  | 7399   |
| Séjour de 8 nuits | 2502   |
| Séjour de 9 nuits  | 1293   |
| ...              | ...    |

Il existe une très grande variété de chambres, de suites, de studios, d'appartements, etc. Tout cela signifie à peu près la même chose et n'est pas pertinent pour vous ; excluez donc ces éléments de la sélection.

| Type de chambre                  | Nombre |
| ----------------------------- | ----- |
| Chambre double                   | 35207 |
| Chambre double standard         | 32248 |
| Chambre double supérieure          | 31393 |
| Chambre double de luxe           | 24823 |
| Chambre double ou lits jumeaux           | 22393 |
| Chambre double ou lits jumeaux standard | 17483 |
| Chambre double classique           | 16989 |
| Chambre double ou lits jumeaux supérieure | 13570 |

Enfin, et c'est une excellente nouvelle (car le traitement nécessaire était minime), il ne vous restera que les *étiquettes* utiles suivantes :

| Étiquette                                           | Nombre  |
| --------------------------------------------- | ------ |
| Voyage d'agrément                                  | 417778 |
| Couple                                        | 252294 |
| Voyageur seul                                | 108545 |
| Voyage d'affaires                                 | 82939  |
| Groupe (combiné avec Voyageurs avec des amis) | 67535  |
| Famille avec de jeunes enfants                    | 61015  |
| Famille avec des enfants plus âgés                   | 26349  |
| Avec un animal de compagnie                                   | 1405   |

On pourrait soutenir que `Travellers with friends` revient plus ou moins au même que `Group` , et il serait tout à fait raisonnable de fusionner les deux, comme ci-dessus. Le code permettant d'identifier les bonnes étiquettes se trouve dans [le notebook Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

La dernière étape consiste à créer une nouvelle colonne pour chacune de ces étiquettes. Ensuite, pour chaque ligne d'avis, si la colonne `Tag` correspond à l'une des nouvelles colonnes, ajoutez 1 ; sinon, ajoutez 0. Au final, vous obtiendrez le nombre d'auteurs d'avis qui ont choisi cet hôtel (au total) pour un voyage d'affaires ou d'agrément, par exemple, ou pour y séjourner avec un animal de compagnie. Ces informations sont utiles pour recommander un hôtel.

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### Enregistrez votre fichier

Enfin, enregistrez le jeu de données dans son état actuel sous un nouveau nom.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Opérations d'analyse des sentiments

Dans cette dernière section, vous appliquerez l'analyse des sentiments aux colonnes d'avis et enregistrerez les résultats dans un jeu de données.

## Exercice : charger et enregistrer les données filtrées

Notez que vous chargez maintenant le jeu de données filtré qui a été enregistré dans la section précédente, **et non** le jeu de données d'origine.

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### Suppression des mots vides

L'analyse des sentiments appliquée aux colonnes d'avis négatifs et positifs pourrait prendre beaucoup de temps. Lors d'un test sur un ordinateur portable de test puissant doté d'un processeur rapide, elle a pris entre 12 et 14 minutes, selon la bibliothèque d'analyse des sentiments utilisée. C'est un délai (relativement) long ; il vaut donc la peine de chercher s'il est possible de l'accélérer. 

La première étape consiste à supprimer les mots vides, c'est-à-dire les mots anglais courants qui ne modifient pas le sentiment d'une phrase. En les supprimant, l'analyse des sentiments devrait être plus rapide sans être moins précise (car les mots vides n'influencent pas le sentiment, mais ralentissent l'analyse). 

L'avis négatif le plus long comptait 395 mots, mais n'en compte plus que 195 après suppression des mots vides.

La suppression des mots vides est également rapide : supprimer ces mots de 2 colonnes d'avis couvrant 515 000 lignes a pris 3,3 secondes sur l'appareil de test. Le temps peut être légèrement plus ou moins long selon la vitesse du processeur de votre appareil, sa mémoire vive, la présence ou non d'un SSD et d'autres facteurs. Comme cette opération est relativement courte, elle vaut la peine si elle accélère l'analyse des sentiments.

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### Réalisation de l'analyse des sentiments

Vous devez maintenant calculer l'analyse des sentiments pour les colonnes d'avis négatifs et positifs, puis enregistrer le résultat dans 2 nouvelles colonnes. Pour tester l'analyse des sentiments, vous comparerez son résultat à la note attribuée par l'auteur au même avis. Par exemple, si l'analyse des sentiments estime que l'avis négatif exprime un sentiment de 1 (extrêmement positif) et que l'avis positif obtient un sentiment de 1, mais que l'auteur a attribué à l'hôtel la note la plus basse possible, alors le texte de l'avis ne correspond pas à la note ou l'analyseur de sentiments n'a pas correctement reconnu le sentiment. Certains scores de sentiment seront forcément complètement erronés, et cela s'expliquera souvent ; par exemple, l'avis pourrait être extrêmement sarcastique : « Bien sûr, j'ai ADORÉ dormir dans une chambre sans chauffage », et l'analyseur de sentiments le considérerait comme positif, alors qu'une personne comprendrait qu'il s'agit de sarcasme. 

NLTK fournit différents analyseurs de sentiments à découvrir. Vous pouvez les remplacer et voir si les résultats sont plus ou moins précis. L'analyse des sentiments VADER est utilisée ici.

> Hutto, C.J. et Gilbert, E.E. (2014). VADER : un modèle parcimonieux fondé sur des règles pour l’analyse des sentiments dans les textes des réseaux sociaux. Huitième conférence internationale sur les weblogs et les médias sociaux (ICWSM-14). Ann Arbor, Michigan, juin 2014.

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

Plus tard dans votre programme, lorsque vous serez prêt à calculer les sentiments, vous pouvez l’appliquer à chaque avis comme suit :

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Cela prend environ 120 secondes sur mon ordinateur, mais la durée variera d’un ordinateur à l’autre. Si vous souhaitez afficher les résultats et vérifier si le sentiment correspond à l’avis :

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

La toute dernière chose à faire avec le fichier avant de l’utiliser pour le défi est de l’enregistrer! Vous devriez également envisager de réorganiser toutes vos nouvelles colonnes afin qu’elles soient faciles à manipuler (pour une personne, c’est un changement esthétique).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Vous devriez exécuter l’intégralité du code du [bloc-notes d’analyse](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (après avoir exécuté [votre bloc-notes de filtrage](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) pour générer le fichier Hotel_Reviews_Filtered.csv).

Pour récapituler, voici les étapes :

1. Le fichier du jeu de données d’origine **Hotel_Reviews.csv** est exploré dans la leçon précédente avec [le bloc-notes d’exploration](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv est filtré par [le bloc-notes de filtrage](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ce qui produit **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv est traité par [le bloc-notes d’analyse des sentiments](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) ce qui produit **Hotel_Reviews_NLP.csv**
4. Utilisez Hotel_Reviews_NLP.csv dans le défi de NLP ci-dessous

### Conclusion

Au départ, vous disposiez d’un jeu de données contenant des colonnes et des données, mais tout ne pouvait pas être vérifié ni utilisé. Vous avez exploré les données, éliminé ce dont vous n’aviez pas besoin, converti les balises en éléments utiles, calculé vos propres moyennes, ajouté des colonnes de sentiment et, espérons-le, appris des choses intéressantes sur le traitement du langage naturel.

## [Quiz de fin de cours](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Défi

Maintenant que vous avez analysé le sentiment de votre jeu de données, voyez si vous pouvez utiliser les stratégies apprises dans ce programme (le regroupement, peut-être ?) pour déterminer les tendances liées au sentiment. 

## Révision et étude personnelle

Suivez [ce module Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) pour en apprendre davantage et utiliser différents outils afin d’explorer le sentiment dans les textes.
## Devoir 

[Essayez un autre jeu de données](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->