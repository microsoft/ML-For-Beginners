# Sentimentanalyse af hotelanmeldelser

Nu hvor du har undersøgt datasættet grundigt, er det tid til at filtrere kolonnerne og derefter bruge NLP-teknikker på datasættet for at få ny indsigt i hotellerne.

## [Quiz før undervisningen](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtrering og sentimentanalyse

Som du sikkert har bemærket, har datasættet nogle problemer. Nogle kolonner er fyldt med ubrugelige oplysninger, mens andre ser ud til at være forkerte. Hvis de er korrekte, er det uklart, hvordan de blev beregnet, og svarene kan ikke verificeres uafhængigt ved hjælp af dine egne beregninger.

## Øvelse: lidt mere databehandling

Rens dataene lidt mere. Tilføj kolonner, der bliver nyttige senere, ændr værdierne i andre kolonner, og fjern nogle kolonner helt.

1. Indledende behandling af kolonner

   1. Fjern `lat` og `lng`

   2. Erstat `Hotel_Address` værdier med følgende værdier (hvis adressen indeholder både byens og landets navn, skal den ændres til kun at indeholde byen og landet).

      Dette er de eneste byer og lande i datasættet:

      Amsterdam, Nederlandene

      Barcelona, Spanien

      London, Storbritannien

      Milano, Italien

      Paris, Frankrig

      Wien, Østrig 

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

      Nu kan du forespørge på data på landeniveau:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Nederlandene |    105     |
      | Barcelona, Spanien       |    211     |
      | London, Storbritannien |    400     |
      | Milano, Italien           |    162     |
      | Paris, Frankrig          |    458     |
      | Wien, Østrig        |    158     |

2. Behandl kolonnerne med hotelmetadata og -anmeldelser

  1. Fjern `Additional_Number_of_Scoring`

  1. Erstat `Total_Number_of_Reviews` med det samlede antal anmeldelser af hotellet, der faktisk findes i datasættet 

  1. Erstat `Average_Score` med vores egen beregnede score

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Behandl anmeldelseskolonner

   1. Fjern `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` og `days_since_review`

   2. Behold `Reviewer_Score`, `Negative_Review`, og `Positive_Review` som de er,
     
   3. Behold `Tags` indtil videre

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Behandl kolonner med oplysninger om anmelderen

  1. Fjern `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Behold `Reviewer_Nationality`

### Tagkolonner

Kolonnen `Tag` er problematisk, fordi den er en liste (i tekstform) gemt i kolonnen. Desværre er rækkefølgen og antallet af underafsnit i denne kolonne ikke altid det samme. Det er svært for et menneske at identificere de relevante udtryk, fordi der er 515.000 rækker og 1.427 hoteller, og hvert hotel har lidt forskellige valgmuligheder, som en anmelder kan vælge. Det er her, NLP virkelig kommer til sin ret. Du kan gennemgå teksten, finde de mest almindelige udtryk og tælle dem.

Desværre er vi ikke interesserede i enkelte ord, men i flerordsudtryk (f.eks. *Forretningsrejse*). Det kan tage usædvanligt lang tid at køre en algoritme til frekvensfordeling af flerordsudtryk på så mange data (6.762.646 ord) uden at undersøge dataene ville det dog virke som en nødvendig omkostning. Her er eksplorativ dataanalyse nyttig, for når du har set et udvalg af tags som `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , kan du begynde at overveje, om det er muligt at reducere den nødvendige behandling betydeligt. Heldigvis er det muligt, men først skal du følge nogle få trin for at finde frem til de relevante tags.

### Filtrering af tags

Husk, at formålet med datasættet er at tilføje sentiment og kolonner, der kan hjælpe dig med at vælge det bedste hotel (til dig selv eller måske til en kunde, der har bedt dig om at lave en bot, som anbefaler hoteller). Du skal overveje, om tags er nyttige i det endelige datasæt. Her er én mulig fortolkning (hvis du skulle bruge datasættet til andre formål, kunne andre tags blive bevaret/i udvalget):

1. Rejsetypen er relevant, og den bør bevares
2. Gæstegruppens type er vigtig, og den bør bevares
3. Værelsetypen, suiten eller studiet, som gæsten boede i, er irrelevant (alle hoteller har stort set de samme værelser)
4. Enheden, som anmeldelsen blev indsendt fra, er irrelevant
5. Antallet af nætter, anmelderen boede på hotellet *kunne* være relevant, hvis man antog, at længere ophold betød, at gæsterne bedre kunne lide hotellet, men det er en strækning, og sandsynligvis irrelevant

Kort sagt: **behold to slags tags, og fjern de øvrige**.

For det første skal du vente med at tælle tags, indtil de har et bedre format. Det betyder, at du skal fjerne de kantede parenteser og anførselstegnene. Det kan gøres på flere måder, men du bør vælge den hurtigste, da det kan tage lang tid at behandle mange data. Heldigvis har pandas en nem måde at udføre hvert af disse trin på.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Hvert tag bliver til noget i retning af: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Dernæst støder vi på et problem. Nogle anmeldelser eller rækker har 5 kolonner, nogle 3 og nogle 6. Det skyldes, hvordan datasættet blev oprettet, og det er svært at rette. Du vil gerne tælle forekomsten af hvert udtryk, men de står i forskellig rækkefølge i hver anmeldelse, så optællingen kan blive forkert, og et hotel får måske ikke tildelt et tag, som det burde have haft.

I stedet udnytter du de forskellige rækkefølger til din fordel, fordi hvert tag består af flere ord, men også er adskilt af et komma! Den enkleste måde at gøre dette på er at oprette 6 midlertidige kolonner og indsætte hvert tag i den kolonne, der svarer til taggets rækkefølge. Derefter kan du flette de 6 kolonner til én stor kolonne og køre `value_counts()` metoden på den resulterende kolonne. Hvis du udskriver resultatet, kan du se, at der var 2.428 unikke tags. Her er et lille udvalg:

| Tag                            | Antal  |
| ------------------------------ | ------ |
| Fritidsrejse                   | 417778 |
| Indsendt fra en mobilenhed | 307640 |
| Par                         | 252294 |
| Boede 1 nat                 | 193645 |
| Boede 2 nætter                | 133937 |
| Solorejsende                  | 108545 |
| Boede 3 nætter                | 95821  |
| Forretningsrejse                  | 82939  |
| Gruppe                          | 65392  |
| Familie med små børn     | 61015  |
| Boede 4 nætter                | 47817  |
| Dobbeltværelse                    | 35207  |
| Standarddobbeltværelse           | 32248  |
| Superior-dobbeltværelse           | 31393  |
| Familie med større børn     | 26349  |
| Deluxe-dobbeltværelse             | 24823  |
| Dobbelt- eller twin-værelse            | 22393  |
| Boede 5 nætter                | 20845  |
| Standarddobbelt- eller twin-værelse   | 17483  |
| Klassisk dobbeltværelse            | 16989  |
| Superior-dobbelt- eller twin-værelse   | 13570  |
| 2 værelser                        | 12393  |

Nogle almindelige tags, såsom `Submitted from a mobile device` er ikke nyttige for os, så det kan være en god idé at fjerne dem, før forekomster af udtryk tælles. Det går dog så hurtigt, at du kan lade dem blive og ignorere dem.

### Fjernelse af tags for opholdets længde

Fjernelse af disse tags er trin 1 og reducerer en smule det samlede antal tags, der skal overvejes. Bemærk, at du ikke fjerner dem fra datasættet, men blot vælger ikke at medregne dem som værdier, der skal/beholdes i anmeldelsesdatasættet.

| Opholdets længde   | Antal  |
| ---------------- | ------ |
| Boede 1 nat   | 193645 |
| Boede 2 nætter | 133937 |
| Boede 3 nætter  | 95821  |
| Boede 4 nætter | 47817  |
| Boede 5 nætter  | 20845  |
| Boede 6 nætter | 9776   |
| Boede 7 nætter  | 7399   |
| Boede 8 nætter | 2502   |
| Boede 9 nætter  | 1293   |
| ...              | ...    |

Der er et stort udvalg af værelser, suiter, studier, lejligheder osv. De betyder alle stort set det samme og er ikke relevante for dig, så fjern dem fra udvalget.

| Værelsestype                  | Antal |
| ----------------------------- | ----- |
| Dobbeltværelse                   | 35207 |
| Standarddobbeltværelse         | 32248 |
| Superior-dobbeltværelse          | 31393 |
| Deluxe-dobbeltværelse           | 24823 |
| Dobbelt- eller twin-værelse           | 22393 |
| Standarddobbelt- eller twin-værelse | 17483 |
| Klassisk dobbeltværelse           | 16989 |
| Superior-dobbelt- eller twin-værelse | 13570 |

Endelig, og det er glædeligt (fordi det næsten ikke krævede nogen behandling), står du tilbage med følgende *nyttige* tags:

| Tag                                           | Antal  |
| --------------------------------------------- | ------ |
| Fritidsrejse                                  | 417778 |
| Par                                        | 252294 |
| Solorejsende                                | 108545 |
| Forretningsrejse                                 | 82939  |
| Gruppe (kombineret med Rejsende med venner) | 67535  |
| Familie med små børn                    | 61015  |
| Familie med større børn                   | 26349  |
| Med et kæledyr                                   | 1405   |

Man kan argumentere for, at `Travellers with friends` er det samme som `Group` mere eller mindre, og det ville være rimeligt at slå de to sammen som ovenfor. Koden til at identificere de korrekte tags findes i [notesbogen Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Det sidste trin er at oprette nye kolonner for hvert af disse tags. For hver anmeldelsesrække skal du derefter tilføje 1, hvis `Tag` kolonnen matcher en af de nye kolonner, og ellers tilføje 0. Resultatet bliver en optælling af, hvor mange anmeldere der valgte dette hotel (samlet set) til for eksempel forretningsrejser frem for fritidsrejser eller rejser med kæledyr. Det er nyttige oplysninger, når man skal anbefale et hotel.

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

### Gem filen

Gem til sidst datasættet, som det ser ud nu, under et nyt navn.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Sentimentanalyse

I dette sidste afsnit anvender du sentimentanalyse på anmeldelseskolonnerne og gemmer resultaterne i et datasæt.

## Øvelse: indlæs og gem de filtrerede data

Bemærk, at du nu indlæser det filtrerede datasæt, som blev gemt i det foregående afsnit, **ikke** det oprindelige datasæt.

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

### Fjernelse af stopord

Hvis du kørte sentimentanalyse på kolonnerne med negative og positive anmeldelser, kunne det tage lang tid. En test på en kraftig testbærbar med hurtig CPU tog 12-14 minutter, afhængigt af hvilket sentimentbibliotek der blev brugt. Det er (forholdsvis) lang tid, så det er værd at undersøge, om processen kan fremskyndes. 

Det første trin er at fjerne stopord, dvs. almindelige engelske ord, der ikke ændrer en sætnings sentiment. Når de fjernes, bør sentimentanalysen køre hurtigere uden at blive mindre præcis (da stopordene ikke påvirker sentimentet, men gør analysen langsommere). 

Den længste negative anmeldelse var på 395 ord, men efter fjernelse af stopordene er den på 195 ord.

Det er også hurtigt at fjerne stopordene: Det tog 3,3 sekunder at fjerne dem fra 2 anmeldelseskolonner med over 515.000 rækker på testenheden. Det kan tage lidt mere eller mindre tid for dig, afhængigt af enhedens CPU-hastighed, RAM, om den har en SSD og andre faktorer. Fordi processen er så kort, er den værd at udføre, hvis den forbedrer tiden for sentimentanalysen.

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

### Udførelse af sentimentanalyse

Nu bør du beregne sentimentanalysen for både kolonnerne med negative og positive anmeldelser og gemme resultatet i 2 nye kolonner. Sentimentet skal sammenlignes med anmelderens score for den samme anmeldelse. Hvis sentimentanalysen for eksempel vurderer, at den negative anmeldelse har et sentiment på 1 (ekstremt positivt sentiment) og sentimentet i en positiv anmeldelse også er 1, mens anmelderen har givet hotellet den lavest mulige score, så stemmer anmeldelsesteksten enten ikke overens med scoren, eller også har sentimentanalysatoren ikke genkendt sentimentet korrekt. Du må forvente, at nogle sentimentresultater er helt forkerte, og ofte kan det forklares. Anmeldelsen kan for eksempel være ekstremt sarkastisk: "Jeg ELSKEDE selvfølgelig at sove på et værelse uden varme", mens sentimentanalysatoren opfatter den som positiv, selvom et menneske, der læser den, ville kunne se, at den er sarkastisk. 

NLTK indeholder forskellige sentimentanalysatorer, som du kan lære at bruge. Du kan udskifte dem og se, om sentimentet bliver mere eller mindre præcist. Her anvendes VADER-sentimentanalyse.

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

Senere i programmet, når du er klar til at beregne sentiment, kan du anvende det på hver anmeldelse på følgende måde:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Det tager cirka 120 sekunder på min computer, men det vil variere fra computer til computer. Hvis du vil udskrive resultaterne og se, om sentimentet stemmer overens med anmeldelsen:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Det allersidste, du skal gøre med filen, før du bruger den i udfordringen, er at gemme den! Du bør også overveje at omarrangere alle dine nye kolonner, så de er nemme at arbejde med (for et menneske er det en kosmetisk ændring).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Du bør køre hele koden til [analyse-notesbogen](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (efter at du har kørt [din filtreringsnotesbog](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) for at generere Hotel_Reviews_Filtered.csv-filen).

For at opsummere er trinnene:

1. Den oprindelige datasætfil **Hotel_Reviews.csv** blev undersøgt i den foregående lektion med [udforskningsnotesbogen](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv filtreres med [filtreringsnotesbogen](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) hvilket resulterer i **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv behandles med [notesbogen til sentimentanalyse](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) hvilket resulterer i **Hotel_Reviews_NLP.csv**
4. Brug Hotel_Reviews_NLP.csv i NLP-udfordringen nedenfor

### Konklusion

Da du begyndte, havde du et datasæt med kolonner og data, men ikke alt kunne verificeres eller bruges. Du har undersøgt dataene, filtreret det fra, du ikke har brug for, omdannet tags til noget nyttigt, beregnet dine egne gennemsnit, tilføjet nogle sentimentkolonner og forhåbentlig lært nogle interessante ting om behandling af naturlig tekst.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Udfordring

Nu hvor du har analyseret sentimentet i dit datasæt, kan du se, om du kan bruge strategier, du har lært i dette pensum (klyngedannelse, måske?) til at finde mønstre i sentimentet. 

## Gennemgang og selvstudium

Tag [dette Learn-modul](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) for at lære mere og bruge forskellige værktøjer til at undersøge sentiment i tekst.
## Opgave 

[Prøv et andet datasæt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->