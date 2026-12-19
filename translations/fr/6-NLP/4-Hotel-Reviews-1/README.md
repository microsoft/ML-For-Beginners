# Analyse des sentiments à partir d’avis sur des hôtels – traitement des données

Dans cette section, vous utiliserez les techniques des leçons précédentes pour effectuer une analyse exploratoire des données d’un vaste jeu de données. Une fois que vous aurez bien compris l’utilité des différentes colonnes, vous apprendrez : 

- à supprimer les colonnes inutiles
- à calculer de nouvelles données à partir des colonnes existantes
- à enregistrer le jeu de données obtenu pour l’utiliser dans le défi final

## [Quiz préliminaire](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introduction

Jusqu’à présent, vous avez appris que les données textuelles sont très différentes des données numériques. Lorsqu’un texte a été écrit ou prononcé par une personne, on peut l’analyser pour en dégager des tendances et des fréquences, ainsi que des sentiments et du sens. Cette leçon vous propose de travailler sur un véritable jeu de données et de relever un vrai défi : **[515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** et est diffusé sous une [licence CC0 : domaine public](https://creativecommons.org/publicdomain/zero/1.0/). Il a été récupéré sur Booking.com à partir de sources publiques. Le créateur du jeu de données est Jiashen Liu.

### Préparation

Vous aurez besoin de :

* la possibilité d’exécuter des notebooks .ipynb avec Python 3
* pandas
* NLTK, [que vous devez installer localement](https://www.nltk.org/install.html)
* du jeu de données disponible sur Kaggle [515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Il fait environ 230 Mo une fois décompressé. Téléchargez-le dans le dossier racine `/data` associé à ces leçons sur le TALN.

## Analyse exploratoire des données

Ce défi part du principe que vous créez un robot de recommandation d’hôtels à l’aide de l’analyse des sentiments et des notes attribuées par les clients. Le jeu de données que vous utiliserez contient des avis sur 1 493 hôtels répartis dans 6 villes. 

Avec Python, un jeu de données d’avis sur des hôtels et l’analyse des sentiments de NLTK, vous pourriez découvrir :

* Quels sont les mots et expressions les plus fréquemment utilisés dans les avis ?
* Les *étiquettes* officielles décrivant un hôtel sont-elles corrélées aux notes des avis (par exemple, les avis les plus négatifs pour un hôtel donné sont-ils rédigés par des  *familles avec de jeunes enfants* plutôt que par des *voyageurs en solo*, ce qui indiquerait peut-être que l’hôtel convient mieux aux *voyageurs en solo*?)
* Les scores de sentiment de NLTK « concordent-ils » avec la note numérique attribuée par l’auteur de l’avis ?

#### Jeu de données

Explorons le jeu de données que vous avez téléchargé et enregistré localement. Ouvrez le fichier dans un éditeur comme VS Code ou même dans Excel.

Les en-têtes du jeu de données sont les suivants :

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Les voici regroupés d’une manière qui pourrait faciliter leur examen : 
##### Colonnes relatives aux hôtels

* `Hotel_Name`, `Hotel_Address`, `lat` (latitude), `lng` (longitude)
  * À l’aide de *lat* et de *lng* vous pourriez créer avec Python une carte indiquant l’emplacement des hôtels (éventuellement en utilisant une couleur différente pour les avis négatifs et positifs)
  * Hotel_Address ne nous semble pas particulièrement utile, et nous la remplacerons probablement par un pays pour faciliter le tri et la recherche

**Colonnes de méta-évaluation des hôtels**

* `Average_Score`
  * Selon le créateur du jeu de données, cette colonne correspond à la *note moyenne de l’hôtel, calculée à partir du commentaire le plus récent de l’année écoulée*. Cette méthode de calcul de la note semble inhabituelle, mais il s’agit des données récupérées ; nous pouvons donc pour le moment les prendre telles quelles. 
  
  ✅ À partir des autres colonnes de ces données, pouvez-vous trouver une autre façon de calculer la note moyenne ?

* `Total_Number_of_Reviews`
  * Le nombre total d’avis reçus par cet hôtel — on ne sait pas clairement, (sans écrire de code) si cela fait référence aux avis du jeu de données.
* `Additional_Number_of_Scoring`
  * Cela signifie qu’une note a été attribuée, mais que l’auteur de l’avis n’a rédigé aucun commentaire positif ou négatif

**Colonnes relatives aux avis**

- `Reviewer_Score`
  - Il s’agit d’une valeur numérique comportant au maximum une décimale et comprise entre les valeurs minimale et maximale de 2,5 et 10
  - La raison pour laquelle 2,5 est la note minimale possible n’est pas expliquée
- `Negative_Review`
  - Si l’auteur d’un avis n’a rien écrit, ce champ contiendra "**Aucun avis négatif**"
  - Notez qu’un auteur peut rédiger un avis positif dans la colonne des avis négatifs (par exemple : « Il n’y a rien de mauvais dans cet hôtel »)
- `Review_Total_Negative_Word_Counts`
  - Un nombre plus élevé de mots négatifs indique une note plus basse (sans tenir compte du sentiment)
- `Positive_Review`
  - Si l’auteur d’un avis n’a rien écrit, ce champ contiendra "**Aucun avis positif**"
  - Notez qu’un auteur peut rédiger un avis négatif dans la colonne des avis positifs (par exemple : « Il n’y a rien de bien dans cet hôtel »)
- `Review_Total_Positive_Word_Counts`
  - Un nombre plus élevé de mots positifs indique une note plus élevée (sans tenir compte du sentiment)
- `Review_Date` et `days_since_review`
  - On pourrait appliquer une mesure de fraîcheur ou d’ancienneté à un avis (les avis plus anciens sont peut-être moins pertinents que les plus récents, car la direction de l’hôtel a pu changer, des rénovations ont pu être réalisées ou une piscine a pu être ajoutée, etc.)
- `Tags`
  - Il s’agit de courtes descriptions que l’auteur d’un avis peut sélectionner pour indiquer le type de client qu’il était (par exemple, voyageur seul ou famille), le type de chambre occupée, la durée du séjour et la manière dont l’avis a été envoyé. 
  - Malheureusement, l’utilisation de ces étiquettes pose problème ; consultez la section ci-dessous qui examine leur utilité

**Colonnes relatives aux auteurs des avis**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Cela pourrait être un facteur dans un modèle de recommandation. Par exemple, vous pourriez déterminer que les auteurs d’avis plus prolifiques, qui en ont rédigé des centaines, sont plus susceptibles de laisser des avis négatifs que positifs. Cependant, l’auteur d’un avis donné n’est pas identifié par un code unique et ne peut donc pas être associé à un ensemble d’avis. Trente auteurs ont rédigé au moins 100 avis, mais il est difficile de voir comment cela pourrait aider le modèle de recommandation.
- `Reviewer_Nationality`
  - Certaines personnes pourraient penser que certaines nationalités sont plus susceptibles de donner un avis positif ou négatif en raison d’une tendance nationale. Veillez à ne pas intégrer de telles idées anecdotiques dans vos modèles. Il s’agit de stéréotypes nationaux (et parfois raciaux) , et chaque auteur était une personne à part entière qui a rédigé un avis fondé sur son expérience. Cette expérience a pu être filtrée par de nombreux facteurs, comme ses séjours précédents à l’hôtel, la distance parcourue et son tempérament personnel. Il est difficile de justifier l’idée que sa nationalité explique la note attribuée.

##### Exemples

| Note moyenne | Nombre total d’avis | Note de l’auteur | Avis négatif <br />Avis                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Avis positif                 | Étiquettes                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Ce n’est actuellement pas un hôtel, mais un chantier. J’ai été terrorisé dès le petit matin et toute la journée par un bruit de travaux inacceptable, alors que je me reposais après un long voyage et travaillais dans ma chambre. Des ouvriers travaillaient toute la journée, avec des marteaux-piqueurs dans les chambres voisines. J’ai demandé à changer de chambre, mais aucune chambre calme n’était disponible. Pour ne rien arranger, on m’a facturé un montant excessif. J’ai quitté l’hôtel le soir, car je devais prendre un vol très tôt, et j’ai reçu une facture correcte. Le lendemain, l’hôtel m’a facturé un montant supplémentaire sans mon consentement, dépassant le prix réservé. C’est un endroit terrible. Ne vous infligez pas ça, ne réservez pas ici. | Rien. Un endroit horrible. À éviter. | Voyage d’affaires                                Couple Chambre double standard  Séjour de 2 nuits |

Comme vous pouvez le constater, ce client n’a pas passé un séjour agréable dans cet hôtel. L’hôtel affiche une bonne note moyenne de 7,8 et compte 1 945 avis, mais cet auteur lui a attribué 2,5 et a écrit 115 mots pour décrire la mauvaise expérience de son séjour. S’il n’avait rien écrit dans la colonne Positive_Review des avis positifs, vous pourriez supposer qu’il n’y avait rien de positif, mais il a tout de même écrit 7 mots pour mettre en garde les autres. Si nous comptions simplement les mots au lieu de tenir compte de leur sens ou du sentiment qu’ils expriment, nous risquerions d’avoir une vision faussée de l’intention de l’auteur. Étrangement, sa note de 2,5 est déroutante : si son séjour à l’hôtel était si mauvais, pourquoi lui attribuer des points ? En examinant attentivement le jeu de données, vous verrez que la note minimale possible est 2,5, et non 0. La note maximale possible est 10.

##### Étiquettes

Comme indiqué plus haut, à première vue, l’idée d’utiliser `Tags` pour catégoriser les données semble logique. Malheureusement, ces étiquettes ne sont pas normalisées, ce qui signifie que, pour un hôtel donné, les options peuvent être *Chambre simple*, *Chambre à deux lits*, et *Chambre double*, alors que, pour l’hôtel suivant, elles sont *Chambre simple de luxe*, *Chambre queen classique*, et *Chambre king exécutive*. Il peut s’agir des mêmes choses, mais les variantes sont si nombreuses que les options sont les suivantes :

1. Essayer de remplacer tous les termes par une norme unique, ce qui est très difficile, car la correspondance à appliquer dans chaque cas n’est pas évidente (par exemple, *Chambre simple classique* correspond à *Chambre simple* mais *Chambre queen supérieure avec vue sur la cour intérieure ou la ville* est beaucoup plus difficile à faire correspondre)

1. Nous pouvons adopter une approche de TALN et mesurer la fréquence de certains termes comme *Voyageur solo*, *Voyageur d’affaires*, ou *Famille avec de jeunes enfants* pour chaque hôtel, puis en tenir compte dans les recommandations  

Les étiquettes sont généralement (mais pas toujours) regroupées dans un seul champ sous la forme d’une liste de 5 à 6 valeurs séparées par des virgules, correspondant au *type de séjour*, *type de clients*, *type de chambre*, *nombre de nuits*, et au *type d’appareil utilisé pour envoyer l’avis*. Cependant, certains auteurs ne renseignent pas tous les champs (ils peuvent en laisser un vide); les valeurs ne sont donc pas toujours dans le même ordre.

Prenons par exemple le *type de groupe*. Ce champ contient 1 025 valeurs distinctes dans la `Tags` colonne, et malheureusement, seules certaines d’entre elles désignent un groupe (d’autres indiquent le type de chambre, etc.). Si vous ne sélectionnez que les valeurs qui mentionnent la famille, les résultats contiennent de nombreux résultats de type *Chambre familiale* . Si vous incluez le terme *avec*, c’est-à-dire si vous comptabilisez les valeurs *Famille avec* , les résultats sont meilleurs : plus de 80 000 des 515 000 résultats contiennent l’expression « Famille avec de jeunes enfants » ou « Famille avec des enfants plus âgés ».

Cela signifie que la colonne des étiquettes ne nous est pas complètement inutile, mais qu’il faudra travailler un peu pour la rendre utile.

##### Note moyenne des hôtels

Le jeu de données présente plusieurs anomalies ou incohérences que je ne parviens pas à expliquer. Elles sont illustrées ici afin que vous en soyez informé lors de la création de vos modèles. Si vous trouvez une explication, faites-le-nous savoir dans la section de discussion!

Le jeu de données contient les colonnes suivantes relatives à la note moyenne et au nombre d’avis : 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

L’hôtel qui compte le plus d’avis dans ce jeu de données est *Britannia International Hotel Canary Wharf* avec 4 789 avis sur 515 000. Mais si nous examinons la valeur `Total_Number_of_Reviews` pour cet hôtel, elle est de 9 086. On pourrait supposer qu’il existe beaucoup plus de notes sans avis ; nous devrions donc peut-être ajouter la valeur de la colonne `Additional_Number_of_Scoring` . Cette valeur est de 2 682 et, en l’ajoutant aux 4 789, on obtient 7 471, soit toujours 1 615 de moins que le nombre d’avis `Total_Number_of_Reviews`. 

Si vous examinez les `Average_Score` colonnes, vous pourriez supposer qu’il s’agit de la moyenne des avis du jeu de données, mais la description sur Kaggle est la suivante : "*Note moyenne de l’hôtel, calculée à partir du commentaire le plus récent de l’année écoulée*". Cela ne semble pas très utile, mais nous pouvons calculer notre propre moyenne à partir des notes des avis du jeu de données. Prenons le même hôtel en exemple : sa note moyenne est indiquée comme étant de 7,1, mais la note calculée (moyenne des avis *dans* le jeu de données) est de 6,8. C’est proche, mais ce n’est pas la même valeur, et nous pouvons seulement supposer que les notes attribuées dans les `Additional_Number_of_Scoring` avis ont fait passer la moyenne à 7,1. Malheureusement, sans moyen de tester ou de prouver cette hypothèse, il est difficile d’utiliser ces valeurs ou de s’y fier `Average_Score`, `Additional_Number_of_Scoring` et `Total_Number_of_Reviews` lorsqu’elles reposent sur des données que nous ne possédons pas ou y font référence.

Pour compliquer encore les choses, l’hôtel qui arrive en deuxième position pour le nombre d’avis a une note moyenne calculée de 8,12, et le jeu de données `Average_Score` indique 8,1. Cette note est-elle exacte par coïncidence, ou le premier hôtel présente-t-il une anomalie ? 

Dans l’hypothèse où cet hôtel serait une valeur aberrante et où la plupart des valeurs concorderaient (mais où certaines ne concorderaient pas, pour une raison quelconque) nous allons écrire un court programme dans la prochaine étape pour examiner les valeurs du jeu de données et déterminer comment les utiliser correctement (ou ne pas les utiliser) .

> 🚨 Mise en garde
>
> Lorsque vous travaillez avec cet ensemble de données, vous écrirez du code qui calcule quelque chose à partir du texte sans avoir à le lire ni à l’analyser vous-même. C’est là l’essence du traitement automatique du langage naturel (TALN) : interpréter le sens ou le sentiment sans qu’une personne ait à le faire. Il est toutefois possible que vous lisiez certains avis négatifs. Je vous conseille de ne pas le faire, car ce n’est pas nécessaire. Certains sont absurdes ou portent sur des aspects négatifs sans rapport avec l’hôtel, comme « Le temps n’était pas très beau », une chose qui échappe au contrôle de l’hôtel et même de qui que ce soit. Mais certains avis ont aussi un côté sombre. Il arrive que les avis négatifs soient racistes, sexistes ou âgistes. C’est regrettable, mais prévisible pour un ensemble de données extrait d’un site web public. Certains auteurs laissent des avis que vous pourriez trouver de mauvais goût, dérangeants ou bouleversants. Mieux vaut laisser le code mesurer le sentiment plutôt que de les lire et d’en être affecté. Cela dit, seule une minorité écrit de telles choses, mais elles existent bel et bien. 

## Exercice – Exploration des données
### Charger les données

Ça suffit d’examiner les données visuellement ; vous allez maintenant écrire du code et obtenir des réponses! Cette section utilise la bibliothèque pandas. Votre toute première tâche consiste à vérifier que vous pouvez charger et lire les données CSV. La bibliothèque pandas dispose d’un chargeur CSV rapide, et le résultat est placé dans un dataframe, comme dans les leçons précédentes. Le fichier CSV que nous chargeons contient plus d’un demi-million de lignes, mais seulement 17 colonnes. Pandas offre de nombreuses façons puissantes d’interagir avec un dataframe, notamment la possibilité d’effectuer des opérations sur chaque ligne. 

À partir de maintenant, cette leçon présentera des extraits de code, des explications du code et des discussions sur la signification des résultats. Utilisez le fichier inclus _notebook.ipynb_ pour votre code.

Commençons par charger le fichier de données que vous allez utiliser :

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

Maintenant que les données sont chargées, nous pouvons effectuer certaines opérations. Gardez ce code en haut de votre programme pour la suite.

## Explorer les données

Dans ce cas, les données sont déjà *nettoyées*, cela signifie qu’elles sont prêtes à être utilisées et qu’elles ne contiennent pas de caractères dans d’autres langues susceptibles de perturber les algorithmes qui s’attendent à ne trouver que des caractères anglais. 

✅ Vous devrez peut-être travailler avec des données qui nécessitent un prétraitement pour les mettre en forme avant d’appliquer des techniques de TALN, mais ce n’est pas le cas cette fois-ci. Si vous deviez le faire, comment géreriez-vous les caractères non anglais ?

Prenez un instant pour vérifier qu’une fois les données chargées, vous pouvez les explorer avec du code. Il est très tentant de se concentrer sur les colonnes `Negative_Review` et `Positive_Review` . Elles contiennent du texte naturel que vos algorithmes de TALN peuvent traiter. Mais attendez! Avant de vous lancer dans le TALN et l’analyse des sentiments, suivez le code ci-dessous pour vérifier si les valeurs indiquées dans l’ensemble de données correspondent à celles que vous calculez avec pandas.

## Opérations sur les dataframes

La première tâche de cette leçon consiste à vérifier si les affirmations suivantes sont correctes en écrivant du code qui examine le dataframe (sans le modifier).

> Comme pour de nombreuses tâches de programmation, plusieurs façons de procéder sont possibles, mais il est conseillé de choisir la méthode la plus simple et la plus facile, surtout si le code sera plus facile à comprendre lorsque vous y reviendrez plus tard. Les dataframes disposent d’une API complète qui propose souvent un moyen efficace de faire ce que vous souhaitez.

Considérez les questions suivantes comme des exercices de programmation et essayez d’y répondre sans consulter la solution. 

1. Affichez la *forme* du dataframe que vous venez de charger (la forme correspond au nombre de lignes et de colonnes)
2. Calculez la fréquence des nationalités des évaluateurs :
   1. Combien de valeurs distinctes la colonne contient-elle `Reviewer_Nationality` et quelles sont-elles ?
   2. Quelle nationalité d’évaluateur est la plus fréquente dans l’ensemble de données (affichez le pays et le nombre d’avis)?
   3. Quelles sont les 10 nationalités suivantes les plus fréquentes, et combien d’occurrences chacune compte-t-elle ?
3. Quel hôtel a reçu le plus d’avis pour chacune des 10 nationalités d’évaluateurs les plus fréquentes ?
4. Combien d’avis y a-t-il par hôtel (fréquence des hôtels) dans l’ensemble de données ?
5. Bien qu’il existe une `Average_Score` colonne pour chaque hôtel de l’ensemble de données, vous pouvez également calculer une note moyenne (en faisant la moyenne de toutes les notes attribuées par les évaluateurs de l’ensemble de données pour chaque hôtel). Ajoutez une nouvelle colonne à votre dataframe, avec comme en-tête `Calc_Average_Score` et contenant cette moyenne calculée. 
6. Certains hôtels ont-ils la même (arrondie à une décimale) `Average_Score` et `Calc_Average_Score`?
   1. Essayez d’écrire une fonction Python qui prend une Series (ligne) en argument et compare les valeurs, en affichant un message lorsqu’elles ne sont pas égales. Utilisez ensuite la méthode `.apply()` pour appliquer la fonction à chaque ligne.
7. Calculez et affichez le nombre de lignes dont la colonne `Negative_Review` a pour valeur « No Negative » 
8. Calculez et affichez le nombre de lignes dont la colonne `Positive_Review` a pour valeur « No Positive »
9. Calculez et affichez le nombre de lignes dont la colonne `Positive_Review` a pour valeur « No Positive » **et** `Negative_Review` a pour valeur « No Negative »
### Solutions en code

1. Affichez la *forme* du dataframe que vous venez de charger (la forme correspond au nombre de lignes et de colonnes)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Calculez la fréquence des nationalités des évaluateurs :

   1. Combien de valeurs distinctes la colonne contient-elle `Reviewer_Nationality` et quelles sont-elles ?
   2. Quelle nationalité d’évaluateur est la plus fréquente dans l’ensemble de données (affichez le pays et le nombre d’avis)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. Quelles sont les 10 nationalités suivantes les plus fréquentes, et combien d’occurrences chacune compte-t-elle ?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. Quel hôtel a reçu le plus d’avis pour chacune des 10 nationalités d’évaluateurs les plus fréquentes ?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. Combien d’avis y a-t-il par hôtel (fréquence des hôtels) dans l’ensemble de données ?

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   Vous remarquerez peut-être que le nombre *comptabilisé dans l’ensemble de données* ne correspond pas à la valeur indiquée dans `Total_Number_of_Reviews`. On ne sait pas si cette valeur de l’ensemble de données représentait le nombre total d’avis reçus par l’hôtel, dont seuls certains ont été extraits, ou si elle résultait d’un autre calcul. `Total_Number_of_Reviews` n’est pas utilisée dans le modèle en raison de cette incertitude.

5. Bien qu’il existe une `Average_Score` colonne pour chaque hôtel de l’ensemble de données, vous pouvez également calculer une note moyenne (en faisant la moyenne de toutes les notes attribuées par les évaluateurs de l’ensemble de données pour chaque hôtel). Ajoutez une nouvelle colonne à votre dataframe, avec comme en-tête `Calc_Average_Score` et contenant cette moyenne calculée. Affichez les colonnes `Hotel_Name`, `Average_Score`, et `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   Vous vous demandez peut-être aussi quelle est la valeur de `Average_Score` et pourquoi elle diffère parfois de la note moyenne calculée. Puisque nous ne pouvons pas savoir pourquoi certaines valeurs correspondent alors que d’autres présentent un écart, le plus sûr est ici de calculer nous-mêmes la moyenne à partir des notes des avis dont nous disposons. Cela dit, les écarts sont généralement très faibles. Voici les hôtels présentant les plus grands écarts entre la moyenne de l’ensemble de données et la moyenne calculée :

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   Comme un seul hôtel présente un écart de note supérieur à 1, nous pouvons probablement ignorer ces différences et utiliser la note moyenne calculée.

6. Calculez et affichez le nombre de lignes dont la colonne `Negative_Review` a pour valeur « No Negative » 

7. Calculez et affichez le nombre de lignes dont la colonne `Positive_Review` a pour valeur « No Positive »

8. Calculez et affichez le nombre de lignes dont la colonne `Positive_Review` a pour valeur « No Positive » **et** `Negative_Review` a pour valeur « No Negative »

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## Une autre méthode

Une autre façon de compter les éléments consiste à se passer des lambdas et à utiliser sum pour compter les lignes :

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   Vous avez peut-être remarqué qu’il y a 127 lignes dont les colonnes `Negative_Review` et `Positive_Review` ont respectivement les valeurs « No Negative » et « No Positive ». Cela signifie que l’évaluateur a attribué une note numérique à l’hôtel, mais n’a rédigé ni avis positif ni avis négatif. Heureusement, ces lignes sont peu nombreuses (127 sur 515738, soit 0,02 %), et elles ne devraient donc probablement pas biaiser notre modèle ni nos résultats dans un sens particulier. Vous ne vous attendiez peut-être pas à ce qu’un ensemble de données d’avis contienne des lignes sans avis ; il est donc utile d’explorer les données pour repérer ce genre de cas.

Maintenant que vous avez exploré l’ensemble de données, vous filtrerez les données et ajouterez une analyse des sentiments dans la prochaine leçon.

---
## 🚀 Défi

Cette leçon montre, comme nous l’avons vu dans les leçons précédentes, à quel point il est essentiel de bien comprendre vos données et leurs particularités avant d’effectuer des opérations. Les données textuelles, en particulier, méritent un examen attentif. Explorez divers ensembles de données riches en texte et voyez si vous pouvez repérer des éléments susceptibles d’introduire un biais ou de fausser le sentiment dans un modèle. 

## [Quiz de fin de cours](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Révision et étude personnelle

Suivez [ce parcours d’apprentissage sur le TALN](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) pour découvrir des outils à essayer lors de la création de modèles traitant de la parole et de textes abondants.

## Devoir 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->