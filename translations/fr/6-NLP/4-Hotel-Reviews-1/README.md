# Analyse des sentiments à partir d'avis sur des hôtels - traitement des données

Dans cette section, vous utiliserez les techniques des leçons précédentes pour effectuer une analyse exploratoire des données d'un grand jeu de données. Une fois que vous aurez bien compris l'utilité des différentes colonnes, vous apprendrez :

- comment supprimer les colonnes inutiles
- comment calculer de nouvelles données à partir des colonnes existantes
- comment enregistrer le jeu de données obtenu afin de l'utiliser pour le défi final

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introduction

Jusqu'à présent, vous avez appris en quoi les données textuelles diffèrent considérablement des données numériques. Si le texte a été écrit ou prononcé par un être humain, il peut être analysé afin d'y trouver des tendances et des fréquences, des sentiments et du sens. Cette leçon vous plonge dans un jeu de données réel avec un véritable défi : **[515K avis sur des hôtels en Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** et inclut une [licence CC0 : domaine public](https://creativecommons.org/publicdomain/zero/1.0/). Les données ont été extraites de sources publiques de Booking.com. Le créateur du jeu de données est Jiashen Liu.

### Préparation

Vous aurez besoin :

* De pouvoir exécuter des notebooks .ipynb avec Python 3
* de pandas
* de NLTK, [que vous devriez installer localement](https://www.nltk.org/install.html)
* du jeu de données disponible sur Kaggle [515K avis sur des hôtels en Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Il pèse environ 230 Mo une fois décompressé. Téléchargez-le dans le dossier racine `/data` associé à ces leçons sur le TALN.

## Analyse exploratoire des données

Ce défi suppose que vous créez un bot de recommandation d'hôtels à l'aide de l'analyse des sentiments et des notes laissées dans les avis des clients. Le jeu de données que vous utiliserez comprend des avis sur 1493 hôtels différents dans 6 villes.

Avec Python, un jeu de données d'avis sur des hôtels et l'analyse des sentiments de NLTK, vous pourriez découvrir :

* Quels sont les mots et expressions les plus fréquemment utilisés dans les avis ?
* Les *tags* officiels décrivant un hôtel sont-ils corrélés aux notes des avis (par exemple, les avis sont-ils plus négatifs pour un hôtel donné lorsqu'ils proviennent de *Familles avec de jeunes enfants* que de *Voyageurs seuls*, ce qui pourrait indiquer qu'il convient mieux aux *Voyageurs seuls* ?)
* Les scores de sentiment de NLTK « concordent-ils » avec la note numérique attribuée par les personnes ayant laissé un avis sur l'hôtel ?

#### Jeu de données

Explorons le jeu de données que vous avez téléchargé et enregistré localement. Ouvrez le fichier dans un éditeur comme VS Code ou même Excel.

Les en-têtes du jeu de données sont les suivants :

*Adresse de l'hôtel, Nombre supplémentaire de notes, Date de l'avis, Note moyenne, Nom de l'hôtel, Nationalité de la personne ayant laissé l'avis, Avis négatif, Nombre total de mots de l'avis négatif, Nombre total d'avis, Avis positif, Nombre total de mots de l'avis positif, Nombre total d'avis laissés par la personne, Note attribuée, Tags, jours depuis l'avis, lat, lng*

Voici un regroupement qui pourrait faciliter leur examen :
##### Colonnes de l'hôtel

* `Hotel_Name`, `Hotel_Address`, `lat` (latitude), `lng` (longitude)
  * À l'aide de *lat* et *lng*, vous pourriez tracer une carte avec Python montrant l'emplacement des hôtels (avec éventuellement un code couleur pour les avis positifs et négatifs)
  * Hotel_Address ne nous est pas manifestement utile, et nous le remplacerons probablement par un pays pour faciliter le tri et la recherche

**Colonnes de méta-avis sur l'hôtel**

* `Average_Score`
  * Selon le créateur du jeu de données, cette colonne correspond à la *note moyenne de l'hôtel, calculée à partir du dernier commentaire de l'année écoulée*. Cela semble être une façon inhabituelle de calculer la note, mais ce sont les données extraites ; nous pouvons donc les prendre telles quelles pour le moment.

  ✅ À partir des autres colonnes de ces données, pouvez-vous imaginer une autre façon de calculer la note moyenne ?

* `Total_Number_of_Reviews`
  * Le nombre total d'avis reçus par cet hôtel — il n'est pas clair (sans écrire de code) si cela correspond aux avis présents dans le jeu de données.
* `Additional_Number_of_Scoring`
  * Cela signifie qu'une note a été attribuée, mais que la personne n'a rédigé aucun avis positif ni négatif

**Colonnes des avis**

- `Reviewer_Score`
  - Il s'agit d'une valeur numérique comportant au plus une décimale et comprise entre les valeurs minimale et maximale de 2.5 et 10
  - Il n'est pas expliqué pourquoi 2.5 est la note minimale possible
- `Negative_Review`
  - Si la personne n'a rien écrit, ce champ contiendra « **No Negative** »
  - Notez qu'une personne peut rédiger un avis positif dans la colonne des avis négatifs (par exemple, « il n'y a rien de mauvais dans cet hôtel »)
- `Review_Total_Negative_Word_Counts`
  - Un nombre plus élevé de mots négatifs indique une note plus basse (sans vérifier le sentiment)
- `Positive_Review`
  - Si la personne n'a rien écrit, ce champ contiendra « **No Positive** »
  - Notez qu'une personne peut rédiger un avis négatif dans la colonne des avis positifs (par exemple, « il n'y a absolument rien de bien dans cet hôtel »)
- `Review_Total_Positive_Word_Counts`
  - Un nombre plus élevé de mots positifs indique une note plus élevée (sans vérifier le sentiment)
- `Review_Date` et `days_since_review`
  - Une mesure de fraîcheur ou d'ancienneté peut être appliquée à un avis (les avis plus anciens peuvent être moins exacts que les plus récents, car la direction de l'hôtel a changé, des rénovations ont été effectuées, une piscine a été ajoutée, etc.)
- `Tags`
  - Il s'agit de courtes descriptions qu'une personne peut sélectionner pour indiquer le type de voyageur qu'elle était (par exemple, seule ou en famille), le type de chambre occupée, la durée du séjour et le mode de soumission de l'avis.
  - Malheureusement, l'utilisation de ces tags pose problème ; consultez la section ci-dessous qui traite de leur utilité

**Colonnes des personnes ayant laissé un avis**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Cela pourrait être un facteur dans un modèle de recommandation, par exemple si vous pouviez déterminer que les personnes ayant laissé de nombreux avis, parfois des centaines, étaient plus susceptibles d'être négatives que positives. Cependant, l'identité de la personne ayant laissé un avis donné n'est pas indiquée par un code unique et ne peut donc pas être associée à un ensemble d'avis. Il y a 30 personnes ayant laissé 100 avis ou plus, mais il est difficile de voir comment cela peut aider le modèle de recommandation.
- `Reviewer_Nationality`
  - Certaines personnes pourraient penser que certaines nationalités sont plus susceptibles de laisser un avis positif ou négatif en raison d'une prédisposition nationale. Veillez à ne pas intégrer de telles opinions anecdotiques dans vos modèles. Il s'agit de stéréotypes nationaux (et parfois raciaux), et chaque personne ayant laissé un avis est un individu qui l'a rédigé en fonction de son expérience. Celle-ci a pu être influencée par de nombreux facteurs, tels que ses séjours précédents à l'hôtel, la distance parcourue et son tempérament personnel. Il est difficile de justifier l'idée que sa nationalité soit la raison de la note attribuée.

##### Exemples

| Note moyenne | Nombre total d'avis | Note attribuée | Avis négatif <br />Avis                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Avis positif                 | Tags                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Ce n'est actuellement pas un hôtel mais un chantier. J'ai été terrorisé dès le petit matin et toute la journée par des bruits de travaux inacceptables, alors que je me reposais après un long voyage et travaillais dans ma chambre. Les gens travaillaient toute la journée, par exemple avec des marteaux-piqueurs dans les chambres adjacentes. J'ai demandé à changer de chambre, mais aucune chambre calme n'était disponible. Pour ne rien arranger, on m'a surfacturé. J'ai quitté l'hôtel le soir, car je devais prendre un vol très tôt, et j'ai reçu une facture correcte. Un jour plus tard, l'hôtel a effectué un autre prélèvement sans mon consentement, dépassant le prix réservé. C'est un endroit terrible. Ne vous punissez pas en réservant ici | Rien. Endroit terrible. À éviter | Voyage d'affaires                                Couple Chambre double standard  Séjour de 2 nuits |

Comme vous pouvez le constater, ce client n'a pas passé un séjour agréable dans cet hôtel. L'hôtel a une bonne note moyenne de 7.8 et 1945 avis, mais cette personne lui a attribué 2.5 et a écrit 115 mots pour décrire à quel point son séjour avait été négatif. Si elle n'avait rien écrit du tout dans la colonne Positive_Review, vous pourriez supposer qu'il n'y avait rien de positif, mais elle a tout de même écrit 7 mots d'avertissement. Si nous comptions simplement les mots au lieu d'en examiner le sens ou le sentiment, nous risquerions d'avoir une vision déformée de l'intention de cette personne. Étrangement, sa note de 2.5 prête à confusion, car si le séjour à l'hôtel était si mauvais, pourquoi lui attribuer des points ? En examinant attentivement le jeu de données, vous verrez que la note minimale possible est 2.5, et non 0. La note maximale possible est 10.

##### Tags

Comme indiqué plus haut, à première vue, l'idée d'utiliser `Tags` pour catégoriser les données semble logique. Malheureusement, ces tags ne sont pas normalisés ; cela signifie que, dans un hôtel donné, les choix peuvent être *Chambre simple*, *Chambre à deux lits* et *Chambre double*, tandis que dans l'hôtel suivant, il s'agit de *Chambre simple de luxe*, *Chambre classique avec lit queen size* et *Chambre exécutive avec lit king size*. Il peut s'agir des mêmes choses, mais il existe tellement de variantes que le choix devient :

1. Essayer de convertir tous les termes à une norme unique, ce qui est très difficile, car le chemin de conversion n'est pas évident dans chaque cas (par exemple, *Chambre simple classique* correspond à *Chambre simple*, mais *Chambre supérieure avec lit queen size et vue sur la cour-jardin ou la ville* est beaucoup plus difficile à faire correspondre)

1. Nous pouvons adopter une approche de TALN et mesurer la fréquence de certains termes, comme *Voyageur seul*, *Voyageur d'affaires* ou *Famille avec de jeunes enfants*, pour chaque hôtel, et en tenir compte dans la recommandation

Les tags constituent généralement (mais pas toujours) un seul champ contenant une liste de 5 à 6 valeurs séparées par des virgules, correspondant au *Type de voyage*, au *Type de voyageurs*, au *Type de chambre*, au *Nombre de nuits* et au *Type d'appareil depuis lequel l'avis a été soumis*. Cependant, comme certaines personnes ne remplissent pas tous les champs (elles peuvent en laisser un vide), les valeurs ne sont pas toujours dans le même ordre.

Prenons comme exemple le *Type de groupe*. Ce champ contient 1025 possibilités uniques dans la colonne `Tags` et, malheureusement, seules certaines d'entre elles font référence à un groupe (certaines désignent le type de chambre, etc.). Si vous ne filtrez que celles qui mentionnent une famille, les résultats contiennent de nombreux cas de type *Chambre familiale*. Si vous incluez le terme *avec*, c'est-à-dire si vous comptez les valeurs *Famille avec*, les résultats sont meilleurs : plus de 80 000 des 515 000 résultats contiennent l'expression « Famille avec de jeunes enfants » ou « Famille avec des enfants plus âgés ».

Cela signifie que la colonne des tags ne nous est pas complètement inutile, mais qu'il faudra un peu de travail pour la rendre utile.

##### Note moyenne de l'hôtel

Le jeu de données présente plusieurs bizarreries ou incohérences que je ne parviens pas à expliquer, mais je les illustre ici afin que vous en soyez conscient lors de la création de vos modèles. Si vous trouvez l'explication, merci de nous la communiquer dans la section de discussion !

Le jeu de données comporte les colonnes suivantes relatives à la note moyenne et au nombre d'avis :

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score

L'hôtel ayant le plus grand nombre d'avis dans ce jeu de données est le *Britannia International Hotel Canary Wharf*, avec 4789 avis sur 515 000. Mais si nous examinons la valeur `Total_Number_of_Reviews` pour cet hôtel, elle est de 9086. On pourrait supposer qu'il existe beaucoup plus de notes sans avis, et qu'il faudrait donc ajouter la valeur de la colonne `Additional_Number_of_Scoring`. Cette valeur est de 2682, et en l'ajoutant aux 4789, on obtient 7 471, soit encore 1615 de moins que la valeur `Total_Number_of_Reviews`.

Si vous examinez les colonnes `Average_Score`, vous pourriez supposer qu'il s'agit de la moyenne des avis du jeu de données, mais la description de Kaggle indique : « *Note moyenne de l'hôtel, calculée à partir du dernier commentaire de l'année écoulée* ». Cela ne semble pas très utile, mais nous pouvons calculer notre propre moyenne à partir des notes des avis du jeu de données. En prenant le même hôtel comme exemple, la note moyenne de l'hôtel est indiquée comme étant de 7.1, mais la note calculée (la moyenne des notes attribuées *dans* le jeu de données) est de 6.8. C'est proche, mais ce n'est pas la même valeur, et nous ne pouvons que supposer que les notes attribuées dans les avis `Additional_Number_of_Scoring` ont fait monter la moyenne à 7.1. Malheureusement, faute de moyen de vérifier ou de prouver cette affirmation, il est difficile d'utiliser ou de considérer comme fiables `Average_Score`, `Additional_Number_of_Scoring` et `Total_Number_of_Reviews` lorsqu'ils sont fondés sur des données que nous n'avons pas, ou qu'ils y font référence.

Pour compliquer encore les choses, l'hôtel ayant le deuxième plus grand nombre d'avis a une note moyenne calculée de 8.12, et la valeur `Average_Score` du jeu de données est de 8.1. Cette note exacte est-elle une coïncidence ou le premier hôtel présente-t-il une incohérence ?

Puisqu'il est possible que ces hôtels soient des valeurs aberrantes et que la plupart des valeurs concordent (mais que certaines ne concordent pas pour une raison ou une autre), nous allons écrire un petit programme pour examiner les valeurs du jeu de données et déterminer l'utilisation correcte (ou l'absence d'utilisation) de ces valeurs.

> 🚨 Mise en garde
>
> Lorsque vous travaillerez avec cet ensemble de données, vous écrirez du code qui calcule quelque chose à partir du texte sans avoir à le lire ni à l’analyser vous-même. C’est l’essence même du TAL : interpréter le sens ou le sentiment sans qu’un humain ait à le faire. Il est toutefois possible que vous lisiez certaines critiques négatives. Je vous le déconseille, car ce n’est pas nécessaire. Certaines sont absurdes ou portent sur des aspects négatifs sans rapport avec l’hôtel, comme « Il ne faisait pas très beau », un élément indépendant de la volonté de l’hôtel ou de qui que ce soit d’autre. Mais certaines critiques ont aussi un côté sombre. Les critiques négatives sont parfois racistes, sexistes ou discriminatoires envers les personnes âgées. C’est regrettable, mais prévisible dans un ensemble de données extrait d’un site Web public. Certains auteurs laissent des avis que vous pourriez trouver de mauvais goût, dérangeants ou bouleversants. Mieux vaut laisser le code mesurer le sentiment plutôt que de les lire et d’en être affecté. Cela dit, seule une minorité de personnes écrit ce genre de choses, mais elles existent bel et bien. 

## Exercice - Exploration des données
### Charger les données

C’est assez pour l’examen visuel des données ; maintenant, vous allez écrire du code et obtenir des réponses! Cette section utilise la bibliothèque pandas. Votre toute première tâche consiste à vérifier que vous pouvez charger et lire les données CSV. La bibliothèque pandas dispose d’un chargeur CSV rapide, et le résultat est placé dans un dataframe, comme dans les leçons précédentes. Le fichier CSV que nous chargeons contient plus d’un demi-million de lignes, mais seulement 17 colonnes. Pandas vous offre de nombreux moyens puissants d’interagir avec un dataframe, notamment la possibilité d’effectuer des opérations sur chaque ligne. 

À partir de maintenant, dans cette leçon, vous trouverez des extraits de code, des explications sur le code et une discussion sur la signification des résultats. Utilisez le fichier inclus _notebook.ipynb_ pour votre code.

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

Maintenant que les données sont chargées, nous pouvons effectuer des opérations dessus. Gardez ce code en haut de votre programme pour la partie suivante.

## Explorer les données

Dans ce cas, les données sont déjà *nettoyées*, ce qui signifie qu’elles sont prêtes à être utilisées et qu’elles ne contiennent pas de caractères dans d’autres langues susceptibles de perturber les algorithmes qui s’attendent à ne trouver que des caractères anglais. 

✅ Vous devrez peut-être travailler avec des données qui nécessitent un prétraitement pour les mettre en forme avant d’appliquer des techniques de TAL, mais ce n’est pas le cas cette fois-ci. Si vous deviez le faire, comment traiteriez-vous les caractères non anglais ?

Prenez un moment pour vérifier qu’une fois les données chargées, vous pouvez les explorer à l’aide de code. Il est très facile de vouloir se concentrer sur les colonnes `Negative_Review` et `Positive_Review` . Elles contiennent du texte naturel que vos algorithmes de TAL pourront traiter. Mais attendez! Avant de passer au TAL et à l’analyse des sentiments, suivez le code ci-dessous pour vérifier si les valeurs indiquées dans l’ensemble de données correspondent à celles que vous calculez avec pandas.

## Opérations sur les dataframes

La première tâche de cette leçon consiste à vérifier si les affirmations suivantes sont correctes en écrivant du code qui examine le dataframe (sans le modifier).

> Comme pour de nombreuses tâches de programmation, il existe plusieurs façons de procéder, mais un bon conseil est de choisir la méthode la plus simple et la plus facile possible, surtout si le code sera plus facile à comprendre lorsque vous y reviendrez plus tard. Les dataframes disposent d’une API complète qui propose souvent un moyen efficace d’effectuer l’opération souhaitée.

Traitez les questions suivantes comme des tâches de programmation et essayez d’y répondre sans consulter la solution. 

1. Affichez la *shape* du dataframe que vous venez de charger (la forme correspond au nombre de lignes et de colonnes)
2. Calculez les fréquences des nationalités des auteurs des avis :
   1. Combien de valeurs distinctes la colonne contient-elle `Reviewer_Nationality` et quelles sont-elles ?
   2. Quelle est la nationalité d’auteur d’avis la plus fréquente dans l’ensemble de données (affichez le pays et le nombre d’avis)?
   3. Quelles sont les 10 nationalités suivantes les plus fréquentes, et à quelle fréquence apparaissent-elles ?
3. Quel est l’hôtel ayant reçu le plus d’avis pour chacune des 10 nationalités d’auteurs d’avis les plus représentées ?
4. Combien d’avis y a-t-il par hôtel (fréquence des avis par hôtel) dans l’ensemble de données ?
5. Bien qu’il existe une colonne `Average_Score` pour chaque hôtel dans l’ensemble de données, vous pouvez aussi calculer une note moyenne (en faisant la moyenne de toutes les notes attribuées par les auteurs d’avis pour chaque hôtel dans l’ensemble de données). Ajoutez à votre dataframe une nouvelle colonne portant l’en-tête `Calc_Average_Score` qui contient cette moyenne calculée. 
6. Certains hôtels ont-ils la même (arrondie à une décimale) `Average_Score` et `Calc_Average_Score`?
   1. Essayez d’écrire une fonction Python qui prend une Series (ligne) en argument et compare les valeurs, en affichant un message lorsqu’elles ne sont pas égales. Utilisez ensuite la méthode `.apply()` pour traiter chaque ligne avec cette fonction.
7. Calculez et affichez le nombre de lignes dont les valeurs de la colonne `Negative_Review` sont « No Negative » 
8. Calculez et affichez le nombre de lignes dont les valeurs de la colonne `Positive_Review` sont « No Positive »
9. Calculez et affichez le nombre de lignes dont les valeurs de la colonne `Positive_Review` sont « No Positive » **et** `Negative_Review` sont « No Negative »
### Solutions de code

1. Affichez la *shape* du dataframe que vous venez de charger (la forme correspond au nombre de lignes et de colonnes)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Calculez les fréquences des nationalités des auteurs des avis :

   1. Combien de valeurs distinctes la colonne contient-elle `Reviewer_Nationality` et quelles sont-elles ?
   2. Quelle est la nationalité d’auteur d’avis la plus fréquente dans l’ensemble de données (affichez le pays et le nombre d’avis)?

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

   3. Quelles sont les 10 nationalités suivantes les plus fréquentes, et à quelle fréquence apparaissent-elles ?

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

3. Quel est l’hôtel ayant reçu le plus d’avis pour chacune des 10 nationalités d’auteurs d’avis les plus représentées ?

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

4. Combien d’avis y a-t-il par hôtel (fréquence des avis par hôtel) dans l’ensemble de données ?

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
   
   Vous remarquerez peut-être que le nombre *comptabilisé dans l’ensemble de données* ne correspond pas à la valeur dans `Total_Number_of_Reviews`. Il est difficile de savoir si cette valeur dans l’ensemble de données représente le nombre total d’avis reçus par l’hôtel, dont certains n’ont pas été extraits, ou si elle résulte d’un autre calcul. `Total_Number_of_Reviews` n’est pas utilisé dans le modèle en raison de cette incertitude.

5. Bien qu’il existe une colonne `Average_Score` pour chaque hôtel dans l’ensemble de données, vous pouvez aussi calculer une note moyenne (en faisant la moyenne de toutes les notes attribuées par les auteurs d’avis pour chaque hôtel dans l’ensemble de données). Ajoutez à votre dataframe une nouvelle colonne portant l’en-tête `Calc_Average_Score` qui contient cette moyenne calculée. Affichez les colonnes `Hotel_Name`, `Average_Score`, et `Calc_Average_Score`.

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

   Vous vous demandez peut-être aussi pourquoi la valeur `Average_Score` diffère parfois de la note moyenne calculée. Comme nous ne pouvons pas savoir pourquoi certaines valeurs correspondent tandis que d’autres diffèrent, le plus sûr est ici de calculer nous-mêmes la moyenne à partir des notes des avis dont nous disposons. Cela dit, les écarts sont généralement très faibles. Voici les hôtels pour lesquels l’écart entre la moyenne de l’ensemble de données et la moyenne calculée est le plus important :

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

   Comme un seul hôtel présente un écart de note supérieur à 1, nous pouvons probablement ignorer cette différence et utiliser la note moyenne calculée.

6. Calculez et affichez le nombre de lignes dont les valeurs de la colonne `Negative_Review` sont « No Negative » 

7. Calculez et affichez le nombre de lignes dont les valeurs de la colonne `Positive_Review` sont « No Positive »

8. Calculez et affichez le nombre de lignes dont les valeurs de la colonne `Positive_Review` sont « No Positive » **et** `Negative_Review` sont « No Negative »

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

Une autre méthode consiste à compter les éléments sans utiliser de fonctions lambda et à utiliser sum pour compter les lignes :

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

   Vous avez peut-être remarqué que 127 lignes contiennent à la fois les valeurs « No Negative » et « No Positive » dans les colonnes `Negative_Review` et `Positive_Review` respectivement. Cela signifie que l’auteur de l’avis a attribué une note numérique à l’hôtel, mais n’a rédigé ni avis positif ni avis négatif. Heureusement, cela ne concerne qu’un petit nombre de lignes (127 sur 515738, soit 0,02 %), et cela ne devrait donc probablement pas fausser notre modèle ni nos résultats dans un sens particulier. Toutefois, vous ne vous attendiez peut-être pas à trouver dans un ensemble de données d’avis des lignes sans avis ; il est donc utile d’explorer les données pour repérer ce genre de cas.

Maintenant que vous avez exploré l’ensemble de données, dans la prochaine leçon, vous filtrerez les données et ajouterez une analyse des sentiments.

---
## 🚀Défi

Comme nous l’avons vu dans les leçons précédentes, cette leçon montre à quel point il est essentiel de bien comprendre vos données et leurs particularités avant d’effectuer des opérations dessus. Les données textuelles, en particulier, méritent un examen attentif. Explorez divers ensembles de données riches en texte et voyez si vous pouvez repérer des éléments susceptibles d’introduire un biais ou de fausser les sentiments dans un modèle. 

## [Quiz de fin de leçon](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Révision et étude autonome

Suivez [ce parcours d’apprentissage sur le TAL](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) pour découvrir des outils à essayer lors de la création de modèles reposant sur la parole et le texte.

## Devoir 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->