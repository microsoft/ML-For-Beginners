# Sentimentanalyse av hotellomtaler

Nå som du har utforsket datasettet i detalj, er det på tide å filtrere kolonnene og deretter bruke NLP-teknikker på datasettet for å få ny innsikt om hotellene.

## [Quiz før forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtrering og sentimentanalyseoperasjoner

Som du sikkert har lagt merke til, har datasettet noen problemer. Noen kolonner er fylt med ubrukelig informasjon, mens andre ser ut til å være feil. Hvis de er riktige, er det uklart hvordan de ble beregnet, og svarene kan ikke verifiseres uavhengig ved hjelp av dine egne beregninger.

## Øvelse: litt mer databehandling

Rydd opp litt mer i dataene. Legg til kolonner som blir nyttige senere, endre verdiene i andre kolonner, og fjern enkelte kolonner helt.

1. Innledende behandling av kolonner

   1. Fjern `lat` og `lng`

   2. Erstatt `Hotel_Address` verdier med følgende verdier (hvis adressen inneholder navnet på byen og landet, endrer du den til bare byen og landet).

      Dette er de eneste byene og landene i datasettet:

      Amsterdam, Nederland

      Barcelona, Spania

      London, Storbritannia

      Milano, Italia

      Paris, Frankrike

      Wien, Østerrike 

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

      Nå kan du spørre etter data på landsnivå:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Nederland |    105     |
      | Barcelona, Spania       |    211     |
      | London, Storbritannia |    400     |
      | Milano, Italia           |    162     |
      | Paris, Frankrike          |    458     |
      | Wien, Østerrike        |    158     |

2. Behandle kolonnene med hotellets metaanmeldelser

  1. Fjern `Additional_Number_of_Scoring`

  1. Erstatt `Total_Number_of_Reviews` med det totale antallet anmeldelser for hotellet som faktisk finnes i datasettet 

  1. Erstatt `Average_Score` med en poengsum vi har beregnet selv

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Behandle anmeldelseskolonnene

   1. Fjern `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` og `days_since_review`

   2. Behold `Reviewer_Score`, `Negative_Review`, og `Positive_Review` slik de er,
     
   3. Behold `Tags` foreløpig

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Behandle anmelderkolonnene

  1. Fjern `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Behold `Reviewer_Nationality`

### Taggkolonner

Kolonnen `Tag` er problematisk fordi den er en liste (i tekstformat) lagret i kolonnen. Dessverre er ikke rekkefølgen og antallet underseksjoner i denne kolonnen alltid det samme. Det er vanskelig for et menneske å identifisere de riktige uttrykkene det er verdt å se nærmere på, fordi det finnes 515 000 rader og 1427 hoteller, og hvert hotell har litt ulike alternativer som en anmelder kan velge. Det er her NLP kommer til sin rett. Du kan skanne teksten for å finne de vanligste uttrykkene og telle dem.

Dessverre er vi ikke interessert i enkeltord, men i uttrykk med flere ord (f.eks. *Forretningsreise*). Å kjøre en algoritme for frekvensfordeling av uttrykk med flere ord på så mye data (6 762 646 ord) kan ta svært lang tid, men uten å se på dataene kan det virke som en nødvendig utgift. Det er her utforskende dataanalyse er nyttig, for du har sett et utvalg av taggene, for eksempel `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , og kan begynne å spørre om det er mulig å redusere behandlingen betraktelig. Heldigvis er det mulig, men først må du følge noen trinn for å finne ut hvilke tagger som er interessante.

### Filtrering av tagger

Husk at målet med datasettet er å legge til sentiment og kolonner som hjelper deg med å velge det beste hotellet (for deg selv, eller kanskje for en kunde som ber deg lage en bot som anbefaler hoteller). Du må spørre deg selv om taggene er nyttige i det endelige datasettet. Her er én mulig tolkning (hvis du trengte datasettet av andre grunner, kunne andre tagger blitt beholdt/utenfor utvalget):

1. Reisetypen er relevant og bør beholdes
2. Gjestetypen er viktig og bør beholdes
3. Romtypen, suiten eller studioleiligheten gjesten bodde på, er irrelevant (alle hotellene har stort sett de samme rommene)
4. Enheten anmeldelsen ble sendt inn fra, er irrelevant
5. Antall netter anmelderen bodde *kan* være relevant hvis du antar at lengre opphold betyr at gjesten likte hotellet bedre, men det er en dristig antakelse og sannsynligvis irrelevant

Kort oppsummert: **behold to typer tagger og fjern de andre**.

Først bør du ikke telle taggene før de er i et bedre format. Det betyr at hakeparentesene og anførselstegnene må fjernes. Dette kan gjøres på flere måter, men du bør velge den raskeste, siden det kan ta lang tid å behandle mye data. Heldigvis har pandas en enkel måte å utføre hvert av disse trinnene på.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Hver tagg blir noe slikt som: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Deretter ser vi et problem. Noen anmeldelser, eller rader, har 5 kolonner, noen har 3 og noen har 6. Dette skyldes hvordan datasettet ble opprettet, og er vanskelig å rette opp. Du vil telle hvor ofte hvert uttrykk forekommer, men rekkefølgen er forskjellig i hver anmeldelse. Derfor kan opptellingen bli feil, og et hotell kan gå glipp av en tagg det burde fått.

I stedet kan du utnytte den ulike rekkefølgen, siden hver tagg består av flere ord, men også er atskilt med komma! Den enkleste måten å gjøre dette på er å opprette 6 midlertidige kolonner og sette hver tagg inn i kolonnen som svarer til taggens plassering. Deretter kan du slå sammen de 6 kolonnene til én stor kolonne og kjøre `value_counts()` metoden på den resulterende kolonnen. Når du skriver ut resultatet, ser du at det finnes 2428 unike tagger. Her er et lite utvalg:

| Tagg                            | Antall  |
| ------------------------------ | ------ |
| Feriereise                   | 417778 |
| Sendt inn fra en mobilenhet | 307640 |
| Par                         | 252294 |
| Opphold på 1 natt                 | 193645 |
| Opphold på 2 netter                | 133937 |
| Reisende alene                  | 108545 |
| Opphold på 3 netter                | 95821  |
| Forretningsreise                  | 82939  |
| Gruppe                          | 65392  |
| Familie med små barn     | 61015  |
| Opphold på 4 netter                | 47817  |
| Dobbeltrom                    | 35207  |
| Standard dobbeltrom           | 32248  |
| Superior-dobbeltrom           | 31393  |
| Familie med eldre barn     | 26349  |
| Deluxe-dobbeltrom             | 24823  |
| Dobbeltrom eller tomannsrom            | 22393  |
| Opphold på 5 netter                | 20845  |
| Standard dobbeltrom eller tomannsrom   | 17483  |
| Klassisk dobbeltrom            | 16989  |
| Superior-dobbeltrom eller tomannsrom   | 13570  |
| 2 rom                        | 12393  |

Noen av de vanlige taggene, som `Submitted from a mobile device` er ikke nyttige for oss, så det kan være lurt å fjerne dem før du teller hvor ofte uttrykkene forekommer. Men dette går så raskt at du kan la dem være og se bort fra dem.

### Fjerne tagger for oppholdslengde

Å fjerne disse taggene er trinn 1 og reduserer antallet tagger som skal vurderes noe. Merk at du ikke fjerner dem fra datasettet, men bare velger å ikke ta dem med når du teller verdiene som/beholdes i anmeldelsesdatasettet.

| Oppholdslengde   | Antall  |
| ---------------- | ------ |
| Opphold på 1 natt   | 193645 |
| Opphold på 2 netter | 133937 |
| Opphold på 3 netter  | 95821  |
| Opphold på 4 netter | 47817  |
| Opphold på 5 netter  | 20845  |
| Opphold på 6 netter | 9776   |
| Opphold på 7 netter  | 7399   |
| Opphold på 8 netter | 2502   |
| Opphold på 9 netter  | 1293   |
| ...              | ...    |

Det finnes et stort utvalg av rom, suiter, studioleiligheter, leiligheter og så videre. De betyr stort sett det samme og er ikke relevante for deg, så fjern dem fra utvalget.

| Romtype                  | Antall |
| ----------------------------- | ----- |
| Dobbeltrom                   | 35207 |
| Standard dobbeltrom         | 32248 |
| Superior-dobbeltrom          | 31393 |
| Deluxe-dobbeltrom           | 24823 |
| Dobbeltrom eller tomannsrom           | 22393 |
| Standard dobbeltrom eller tomannsrom | 17483 |
| Klassisk dobbeltrom           | 16989 |
| Superior-dobbeltrom eller tomannsrom | 13570 |

Til slutt, og dette er gledelig (fordi det ikke krevde særlig mye behandling), står du igjen med følgende *nyttige* tagger:

| Tagg                                           | Antall  |
| --------------------------------------------- | ------ |
| Feriereise                                  | 417778 |
| Par                                        | 252294 |
| Reisende alene                                | 108545 |
| Forretningsreise                                 | 82939  |
| Gruppe (kombinert med reisende med venner) | 67535  |
| Familie med små barn                    | 61015  |
| Familie med eldre barn                   | 26349  |
| Med kjæledyr                                   | 1405   |

Du kan hevde at `Travellers with friends` er det samme som `Group` mer eller mindre, og det er rimelig å slå de to sammen som ovenfor. Koden for å identifisere de riktige taggene finnes i [notatboken Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Det siste trinnet er å opprette nye kolonner for hver av disse taggene. Deretter legger du til 1 for hver anmeldelsesrad der `Tag` kolonnen samsvarer med en av de nye kolonnene, og 0 hvis den ikke gjør det. Resultatet blir en opptelling av hvor mange anmeldere som valgte dette hotellet (samlet sett) for eksempel for forretningsreise kontra ferie, eller for å kunne ta med et kjæledyr. Dette er nyttig informasjon når du anbefaler et hotell.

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

### Lagre filen

Til slutt lagrer du datasettet slik det er nå, med et nytt navn.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Sentimentanalyseoperasjoner

I denne siste delen bruker du sentimentanalyse på anmeldelseskolonnene og lagrer resultatene i et datasett.

## Øvelse: last inn og lagre de filtrerte dataene

Merk at du nå laster inn det filtrerte datasettet som ble lagret i forrige del, **ikke** det opprinnelige datasettet.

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

### Fjerne stoppord

Hvis du kjørte sentimentanalyse på kolonnene for negative og positive anmeldelser, kunne det ta lang tid. I en test på en kraftig testbærbar med rask CPU tok det 12–14 minutter, avhengig av hvilket sentimentbibliotek som ble brukt. Det er (relativt) lang tid, så det er verdt å undersøke om dette kan gjøres raskere. 

Det første trinnet er å fjerne stoppord, altså vanlige engelske ord som ikke endrer sentimentet i en setning. Når du fjerner dem, bør sentimentanalysen gå raskere uten å bli mindre nøyaktig (siden stoppordene ikke påvirker sentimentet, men de gjør analysen langsommere). 

Den lengste negative anmeldelsen var på 395 ord, men etter at stoppordene ble fjernet, var den på 195 ord.

Det går også raskt å fjerne stoppord. Det tok 3,3 sekunder å fjerne stoppordene fra 2 anmeldelseskolonner med over 515 000 rader på testenheten. Det kan ta litt mer eller mindre tid hos deg, avhengig av CPU-hastigheten på enheten, RAM, om du har en SSD eller ikke, og andre faktorer. Siden operasjonen er såpass kort, er den verdt å utføre hvis den gjør sentimentanalysen raskere.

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

### Utføre sentimentanalyse

Nå bør du beregne sentimentanalysen for både kolonnene med negative og positive anmeldelser og lagre resultatet i 2 nye kolonner. Testen av sentimentet går ut på å sammenligne det med anmelderens poengsum for den samme anmeldelsen. Hvis sentimentanalysen for eksempel mener at den negative anmeldelsen har sentimentverdien 1 (svært positivt sentiment) og sentimentverdien for en positiv anmeldelse er 1, men anmelderen ga hotellet den lavest mulige poengsummen, samsvarer enten ikke anmeldelsesteksten med poengsummen, eller så klarte ikke sentimentanalysatoren å gjenkjenne sentimentet riktig. Du må regne med at noen sentimentpoengsummer blir helt feil, og ofte kan det forklares. Anmeldelsen kan for eksempel være svært sarkastisk: «Selvfølgelig ELSKET jeg å sove i et rom uten oppvarming», mens sentimentanalysatoren oppfatter den som positiv, selv om et menneske som leser den, ville forstå at det var sarkasme. 

NLTK tilbyr ulike sentimentanalysatorer du kan lære med. Du kan bytte dem ut og se om sentimentet blir mer eller mindre nøyaktig. Her brukes sentimentanalysen VADER.

> Hutto, C.J. og Gilbert, E.E. (2014). VADER: En sparsom, regelbasert modell for sentimentanalyse av tekst fra sosiale medier. Den åttende internasjonale konferansen om weblogger og sosiale medier (ICWSM-14). Ann Arbor, MI, juni 2014.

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

Senere i programmet, når du er klar til å beregne sentiment, kan du bruke det på hver anmeldelse slik:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Dette tar omtrent 120 sekunder på datamaskinen min, men tiden vil variere fra datamaskin til datamaskin. Hvis du vil skrive ut resultatene og se om sentimentet stemmer overens med anmeldelsen:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Det aller siste du må gjøre med filen før du bruker den i utfordringen, er å lagre den! Du bør også vurdere å omorganisere alle de nye kolonnene dine, slik at de er enkle å arbeide med (for et menneske; det er en kosmetisk endring).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Du bør kjøre hele koden for [analyse-notatboken](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (etter at du har kjørt [filtreringsnotatboken din](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) for å generere Hotel_Reviews_Filtered.csv-filen).

For å oppsummere er trinnene:

1. Den opprinnelige datasettfilen **Hotel_Reviews.csv** utforskes i den forrige leksjonen med [utforsker-notatboken](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv filtreres av [filtreringsnotatboken](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) noe som gir **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv behandles av [sentimentanalyse-notatboken](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) noe som gir **Hotel_Reviews_NLP.csv**
4. Bruk Hotel_Reviews_NLP.csv i NLP-utfordringen nedenfor

### Konklusjon

Da du startet, hadde du et datasett med kolonner og data, men ikke alt kunne verifiseres eller brukes. Du har utforsket dataene, filtrert bort det du ikke trenger, gjort tagger om til noe nyttig, beregnet dine egne gjennomsnitt og lagt til noen sentimentkolonner. Forhåpentligvis har du også lært noe interessant om behandling av naturlig tekst.

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Utfordring

Nå som datasettet ditt er analysert med hensyn til sentiment, kan du se om du klarer å bruke strategiene du har lært i dette pensumet (klyngeanalyse, kanskje?) for å finne mønstre knyttet til sentiment. 

## Gjennomgang og selvstudium

Ta [denne Learn-modulen](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) for å lære mer og bruke ulike verktøy til å utforske sentiment i tekst.
## Oppgave 

[Prøv et annet datasett](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->