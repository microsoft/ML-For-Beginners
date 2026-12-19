# Sentimentanalyse van hotelbeoordelingen

Nu je de dataset in detail hebt verkend, is het tijd om de kolommen te filteren en vervolgens NLP-technieken op de dataset toe te passen om nieuwe inzichten over de hotels te verkrijgen.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filter- en sentimentanalysebewerkingen

Zoals je waarschijnlijk hebt gemerkt, bevat de dataset enkele problemen. Sommige kolommen bevatten nutteloze informatie, andere lijken onjuist. Als ze wel kloppen, is het onduidelijk hoe ze zijn berekend en kunnen de antwoorden niet onafhankelijk worden gecontroleerd met je eigen berekeningen.

## Oefening: nog wat gegevens verwerken

Maak de gegevens nog iets schoner. Voeg kolommen toe die later van pas komen, wijzig de waarden in andere kolommen en verwijder bepaalde kolommen volledig.

1. Eerste verwerking van de kolommen

   1. Verwijder `lat` en `lng`

   2. Vervang `Hotel_Address` de waarden door de volgende waarden (als het adres zowel de stad als het land bevat, verander het dan in alleen de stad en het land).

      Dit zijn de enige steden en landen in de dataset:

      Amsterdam, Nederland

      Barcelona, Spanje

      Londen, Verenigd Koninkrijk

      Milaan, Italië

      Parijs, Frankrijk

      Wenen, Oostenrijk 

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

      Nu kun je gegevens op landniveau opvragen:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Nederland |    105     |
      | Barcelona, Spanje       |    211     |
      | Londen, Verenigd Koninkrijk |    400     |
      | Milaan, Italië           |    162     |
      | Parijs, Frankrijk          |    458     |
      | Wenen, Oostenrijk        |    158     |

2. Verwerk de metakolommen met hotelbeoordelingen

  1. Verwijder `Additional_Number_of_Scoring`

  1. Vervang `Total_Number_of_Reviews` door het totale aantal beoordelingen voor dat hotel dat daadwerkelijk in de dataset staat 

  1. Vervang `Average_Score` door onze zelf berekende score

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Verwerk de beoordelingskolommen

   1. Verwijder `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` en `days_since_review`

   2. Behoud `Reviewer_Score`, `Negative_Review`, en `Positive_Review` zoals ze zijn,
     
   3. Behoud `Tags` voorlopig

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Verwerk de beoordelaarskolommen

  1. Verwijder `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Behoud `Reviewer_Nationality`

### Tagkolommen

De `Tag` kolom is problematisch, omdat het een lijst is (in tekstvorm) die in de kolom is opgeslagen. Helaas zijn de volgorde en het aantal subsecties in deze kolom niet altijd hetzelfde. Het is voor een mens lastig om de juiste zinnen te vinden die relevant zijn, omdat er 515.000 rijen en 1427 hotels zijn, en elk hotel iets andere opties heeft waaruit een beoordelaar kan kiezen. Dit is waar NLP goed van pas komt. Je kunt de tekst doorzoeken en de meest voorkomende zinnen vinden en tellen.

Helaas zijn we niet geïnteresseerd in losse woorden, maar in woordgroepen (bijv. *Zakenreis*). Een algoritme voor de frequentieverdeling van woordgroepen uitvoeren op zoveel gegevens (6.762.646 woorden) kan buitengewoon veel tijd kosten, maar zonder naar de gegevens te kijken lijkt dat misschien een noodzakelijke investering. Hier komt verkennende gegevensanalyse goed van pas: je hebt voorbeelden gezien van tags zoals `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , dus kun je je afvragen of je de hoeveelheid verwerking aanzienlijk kunt verminderen. Gelukkig kan dat, maar eerst moet je een paar stappen volgen om te bepalen welke tags relevant zijn.

### Tags filteren

Bedenk dat het doel van de dataset is om sentiment en kolommen toe te voegen die je helpen het beste hotel te kiezen (voor jezelf of misschien voor een klant die je vraagt een hoteladviesbot te maken). Je moet jezelf afvragen of de tags nuttig zijn in de uiteindelijke dataset. Een mogelijke interpretatie is (als je de dataset om andere redenen nodig had, zouden andere tags misschien behouden blijven/of buiten de selectie vallen):

1. Het type reis is relevant en moet behouden blijven
2. Het type reisgezelschap is belangrijk en moet behouden blijven
3. Het type kamer, suite of studio waarin de gast verbleef, is niet relevant (alle hotels hebben in principe dezelfde kamers)
4. Het apparaat waarmee de beoordeling is ingediend, is niet relevant
5. Het aantal nachten dat de beoordelaar verbleef *zou* relevant kunnen zijn als je een langer verblijf zou koppelen aan een grotere waardering voor het hotel, maar dat is vergezocht en waarschijnlijk niet relevant

Kortom, **behoud 2 soorten tags en verwijder de overige**.

Je wilt de tags eerst tellen nadat ze in een beter formaat zijn gezet. Dat betekent dat je de vierkante haakjes en aanhalingstekens moet verwijderen. Je kunt dit op verschillende manieren doen, maar kies de snelste, want het verwerken van veel gegevens kan lang duren. Gelukkig biedt pandas een eenvoudige manier om elk van deze stappen uit te voeren.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Elke tag wordt iets als: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Vervolgens zien we een probleem. Sommige beoordelingen, oftewel rijen, hebben 5 kolommen, sommige 3 en sommige 6. Dit komt door de manier waarop de dataset is gemaakt en is lastig op te lossen. Je wilt de frequentie van elke woordgroep tellen, maar ze staan in elke beoordeling in een andere volgorde. Daardoor kan de telling onjuist zijn en krijgt een hotel misschien niet de tag toegewezen die het verdient.

In plaats daarvan maak je gebruik van de verschillende volgordes, omdat elke tag uit meerdere woorden bestaat en de tags ook door komma's van elkaar zijn gescheiden! De eenvoudigste manier is om 6 tijdelijke kolommen te maken en elke tag in de kolom te plaatsen die overeenkomt met de volgorde van de tag. Vervolgens kun je de 6 kolommen samenvoegen tot één grote kolom en de `value_counts()` methode toepassen op de resulterende kolom. Als je die afdrukt, zie je dat er 2428 unieke tags waren. Hier is een klein voorbeeld:

| Tag                            | Aantal  |
| ------------------------------ | ------ |
| Vakantiereis                   | 417778 |
| Ingediend vanaf een mobiel apparaat | 307640 |
| Paar                         | 252294 |
| 1 nacht verbleven                 | 193645 |
| 2 nachten verbleven                | 133937 |
| Alleenreizende                  | 108545 |
| 3 nachten verbleven                | 95821  |
| Zakenreis                  | 82939  |
| Groep                          | 65392  |
| Gezin met jonge kinderen     | 61015  |
| 4 nachten verbleven                | 47817  |
| Tweepersoonskamer                    | 35207  |
| Standaard tweepersoonskamer           | 32248  |
| Superior tweepersoonskamer           | 31393  |
| Gezin met oudere kinderen     | 26349  |
| Deluxe tweepersoonskamer             | 24823  |
| Tweepersoonskamer met tweepersoonsbed of 2 aparte bedden            | 22393  |
| 5 nachten verbleven                | 20845  |
| Standaard tweepersoonskamer met tweepersoonsbed of 2 aparte bedden   | 17483  |
| Klassieke tweepersoonskamer            | 16989  |
| Superior tweepersoonskamer met tweepersoonsbed of 2 aparte bedden   | 13570  |
| 2 kamers                        | 12393  |

Sommige veelvoorkomende tags, zoals `Submitted from a mobile device` zijn voor ons niet nuttig. Het kan dus verstandig zijn ze te verwijderen voordat je het voorkomen van woordgroepen telt, maar dit gaat zo snel dat je ze ook kunt laten staan en negeren.

### Tags voor de verblijfsduur verwijderen

Het verwijderen van deze tags is stap 1 en vermindert het totale aantal tags dat moet worden overwogen enigszins. Let op: je verwijdert ze niet uit de dataset, maar kiest ervoor ze buiten beschouwing te laten bij het tellen van waarden/die in de beoordelingsdataset behouden blijven.

| Verblijfsduur   | Aantal  |
| ---------------- | ------ |
| 1 nacht verbleven   | 193645 |
| 2 nachten verbleven | 133937 |
| 3 nachten verbleven  | 95821  |
| 4 nachten verbleven | 47817  |
| 5 nachten verbleven  | 20845  |
| 6 nachten verbleven | 9776   |
| 7 nachten verbleven  | 7399   |
| 8 nachten verbleven | 2502   |
| 9 nachten verbleven  | 1293   |
| ...              | ...    |

Er zijn enorm veel verschillende kamers, suites, studio's, appartementen enzovoort. Ze betekenen allemaal ongeveer hetzelfde en zijn voor jou niet relevant, dus laat ze buiten beschouwing.

| Kamertype                  | Aantal |
| ----------------------------- | ----- |
| Tweepersoonskamer                   | 35207 |
| Standaard tweepersoonskamer         | 32248 |
| Superior tweepersoonskamer          | 31393 |
| Deluxe tweepersoonskamer           | 24823 |
| Tweepersoonskamer met tweepersoonsbed of 2 aparte bedden           | 22393 |
| Standaard tweepersoonskamer met tweepersoonsbed of 2 aparte bedden | 17483 |
| Klassieke tweepersoonskamer           | 16989 |
| Superior tweepersoonskamer met tweepersoonsbed of 2 aparte bedden | 13570 |

Tot slot, en dit is prettig (omdat het nauwelijks verwerking kostte), houd je de volgende *nuttige* tags over:

| Tag                                           | Aantal  |
| --------------------------------------------- | ------ |
| Vakantiereis                                  | 417778 |
| Paar                                        | 252294 |
| Alleenreizende                                | 108545 |
| Zakenreis                                 | 82939  |
| Groep (gecombineerd met Reizigers met vrienden) | 67535  |
| Gezin met jonge kinderen                    | 61015  |
| Gezin met oudere kinderen                   | 26349  |
| Met een huisdier                                   | 1405   |

Je zou kunnen stellen dat `Travellers with friends` hetzelfde is als `Group` ongeveer, en dat het dus redelijk zou zijn om ze zoals hierboven samen te voegen. De code om de juiste tags te identificeren staat in [het Tags-notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

De laatste stap is om voor elk van deze tags een nieuwe kolom te maken. Voeg vervolgens voor elke beoordelingsrij een 1 toe als de `Tag` kolom overeenkomt met een van de nieuwe kolommen, en anders een 0. Het eindresultaat is een telling van het aantal beoordelaars dat dit hotel heeft gekozen (in totaal) bijvoorbeeld voor zakenreizen versus vakanties, of om een huisdier mee te nemen. Dit is nuttige informatie bij het aanbevelen van een hotel.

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

### Sla je bestand op

Sla de dataset ten slotte op zoals die nu is, onder een nieuwe naam.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Sentimentanalysebewerkingen

In dit laatste gedeelte pas je sentimentanalyse toe op de beoordelingskolommen en sla je de resultaten op in een dataset.

## Oefening: de gefilterde gegevens laden en opslaan

Houd er rekening mee dat je nu de gefilterde dataset laadt die in het vorige gedeelte is opgeslagen, **niet** de oorspronkelijke dataset.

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

### Stopwoorden verwijderen

Sentimentanalyse uitvoeren op de negatieve en positieve beoordelingskolommen kan lang duren. Een test op een krachtige testlaptop met een snelle CPU duurde 12 tot 14 minuten, afhankelijk van de gebruikte sentimentbibliotheek. Dat is een (relatief) lange tijd, dus het is de moeite waard om te onderzoeken of dit sneller kan. 

Stopwoorden verwijderen, oftewel veelvoorkomende Engelse woorden die het sentiment van een zin niet veranderen, is de eerste stap. Door ze te verwijderen, zou de sentimentanalyse sneller moeten verlopen, zonder minder nauwkeurig te worden (omdat de stopwoorden het sentiment niet beïnvloeden, maar de analyse wel vertragen). 

De langste negatieve beoordeling telde 395 woorden, maar na het verwijderen van de stopwoorden zijn dat er 195.

Stopwoorden verwijderen gaat ook snel: het verwijderen ervan uit 2 beoordelingskolommen met meer dan 515.000 rijen duurde op het testapparaat 3,3 seconden. Afhankelijk van de CPU-snelheid van je apparaat, het RAM-geheugen, of je een SSD hebt en enkele andere factoren kan het iets korter of langer duren. Omdat de bewerking relatief weinig tijd kost, is het de moeite waard als ze de sentimentanalyse versnelt.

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

### Sentimentanalyse uitvoeren

Bereken nu de sentimentanalyse voor zowel de negatieve als de positieve beoordelingskolommen en sla het resultaat op in 2 nieuwe kolommen. Je kunt de resultaten van de sentimentanalyse vergelijken met de score die de beoordelaar aan dezelfde beoordeling heeft gegeven. Als de sentimentanalyse bijvoorbeeld aangeeft dat de negatieve beoordeling een sentimentwaarde van 1 heeft (een extreem positief sentiment) en de positieve beoordeling een sentimentwaarde van 1 heeft, maar de beoordelaar het hotel de laagst mogelijke score heeft gegeven, dan komt de beoordelingstekst niet overeen met de score of heeft de sentimentanalysator het sentiment niet goed herkend. Je kunt ervan uitgaan dat sommige sentimentscores helemaal verkeerd zijn, en vaak is daar een verklaring voor. De beoordeling kan bijvoorbeeld uitermate sarcastisch zijn: "Natuurlijk vond ik het HEERLIJK om in een kamer zonder verwarming te slapen". De sentimentanalysator ziet dit dan als een positief sentiment, hoewel een mens die de tekst leest begrijpt dat het sarcasme is. 

NLTK biedt verschillende sentimentanalysatoren om mee te leren. Je kunt ze vervangen en nagaan of de sentimentanalyse min of meer nauwkeurig is. Hier wordt de VADER-sentimentanalyse gebruikt.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, juni 2014.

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

Later in je programma, wanneer je klaar bent om het sentiment te berekenen, kun je dit als volgt op elke recensie toepassen:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Dit duurt ongeveer 120 seconden op mijn computer, maar de duur verschilt per computer. Als je de resultaten wilt afdrukken en wilt zien of het sentiment overeenkomt met de recensie:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Het allerlaatste wat je met het bestand moet doen voordat je het in de uitdaging gebruikt, is het opslaan! Je kunt ook overwegen al je nieuwe kolommen anders te ordenen, zodat ze gemakkelijker te gebruiken zijn (voor een mens is dit een cosmetische aanpassing).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Je moet de volledige code uitvoeren voor [het analyse-notitieboek](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (nadat je [je filternotitieboek hebt uitgevoerd](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) om het Hotel_Reviews_Filtered.csv-bestand te genereren).

Samengevat zijn de stappen:

1. Het oorspronkelijke datasetbestand **Hotel_Reviews.csv** wordt in de vorige les verkend met [het verkenningsnotitieboek](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv wordt gefilterd met [het filternotitieboek](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) wat resulteert in **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv wordt verwerkt met [het sentimentanalyse-notitieboek](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) wat resulteert in **Hotel_Reviews_NLP.csv**
4. Gebruik Hotel_Reviews_NLP.csv in de onderstaande NLP Challenge

### Conclusie

Toen je begon, had je een dataset met kolommen en gegevens, maar niet alles daarvan kon worden geverifieerd of gebruikt. Je hebt de gegevens verkend, weggefilterd wat je niet nodig had, tags omgezet in iets bruikbaars, je eigen gemiddelden berekend en enkele sentimentkolommen toegevoegd. Hopelijk heb je ook interessante dingen geleerd over het verwerken van natuurlijke tekst.

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Uitdaging

Nu je dataset is geanalyseerd op sentiment, kun je proberen strategieën te gebruiken die je in dit curriculum hebt geleerd (misschien clustering?) om patronen in het sentiment vast te stellen. 

## Herhaling en zelfstudie

Volg [deze Learn-module](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) om meer te leren en verschillende tools te gebruiken om sentiment in tekst te verkennen.
## Opdracht 

[Probeer een andere dataset](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->