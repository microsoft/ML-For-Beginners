# Sentimentanalys av hotellrecensioner

Nu när du har utforskat datasetet i detalj är det dags att filtrera kolumnerna och sedan använda NLP-tekniker på datasetet för att få nya insikter om hotellen.

## [Förberedande quiz](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtrering och sentimentanalys

Som du säkert har märkt har datasetet några problem. Vissa kolumner är fyllda med oanvändbar information, medan andra verkar felaktiga. Om de stämmer är det oklart hur de har beräknats, och svaren kan inte verifieras oberoende genom egna beräkningar.

## Övning: lite mer databearbetning

Rensa data lite till. Lägg till kolumner som kommer att vara användbara senare, ändra värdena i andra kolumner och ta bort vissa kolumner helt.

1. Inledande kolumnbearbetning

   1. Ta bort `lat` och `lng`

   2. Ersätt `Hotel_Address` värdena med följande värden (om adressen innehåller både stadens namn och landets namn ändrar du den till endast staden och landet).

      Det här är de enda städerna och länderna i datasetet:

      Amsterdam, Nederländerna

      Barcelona, Spanien

      London, Storbritannien

      Milano, Italien

      Paris, Frankrike

      Wien, Österrike 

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

      Nu kan du söka efter data på landsnivå:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Nederländerna |    105     |
      | Barcelona, Spanien       |    211     |
      | London, Storbritannien |    400     |
      | Milano, Italien           |    162     |
      | Paris, Frankrike          |    458     |
      | Wien, Österrike        |    158     |

2. Bearbeta kolumner med hotellets metarecensioner

  1. Ta bort `Additional_Number_of_Scoring`

  1. Ersätt `Total_Number_of_Reviews` med det totala antalet recensioner för hotellet som faktiskt finns i datasetet 

  1. Ersätt `Average_Score` med vårt eget beräknade betyg

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Bearbeta recensionskolumner

   1. Ta bort `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` och `days_since_review`

   2. Behåll `Reviewer_Score`, `Negative_Review`, och `Positive_Review` som de är,
     
   3. Behåll `Tags` tills vidare

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Bearbeta recensentkolumner

  1. Ta bort `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Behåll `Reviewer_Nationality`

### Taggkolumner

Kolumnen `Tag` är problematisk eftersom den är en lista (i textform) som lagras i kolumnen. Tyvärr är ordningen och antalet underavsnitt i den här kolumnen inte alltid desamma. Det är svårt för en människa att identifiera vilka fraser som är intressanta, eftersom det finns 515 000 rader och 1 427 hotell, och varje hotell har lite olika alternativ som recensenten kan välja. Det är här NLP kommer till sin rätt. Du kan genomsöka texten, hitta de vanligaste fraserna och räkna dem.

Tyvärr är vi inte intresserade av enstaka ord, utan av fraser med flera ord (t.ex. *Business trip*). Att köra en algoritm för frekvensfördelning av fraser med flera ord på så mycket data (6 762 646 ord) skulle kunna ta oerhört lång tid, men utan att titta på data verkar det vara en nödvändig kostnad. Det är här explorativ dataanalys kommer till nytta, eftersom du har sett ett urval av taggar, till exempel `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , kan du börja fundera på om det går att minska mängden bearbetning avsevärt. Lyckligtvis går det – men först behöver du följa några steg för att fastställa vilka taggar som är intressanta.

### Filtrera taggar

Kom ihåg att målet med datasetet är att lägga till sentiment och kolumner som hjälper dig att välja det bästa hotellet (för dig själv eller kanske för en kund som har bett dig ta fram en hotellrekommendationsbot). Du behöver fråga dig själv om taggarna är användbara i det slutliga datasetet. Här är en tolkning (om du behövde datasetet av andra skäl skulle andra taggar kanske kunna ingå i/urvalet):

1. Resans typ är relevant och bör behållas
2. Typen av resesällskap är viktig och bör behållas
3. Typen av rum, svit eller studio som gästen bodde i är irrelevant (alla hotell har i princip samma rum)
4. Enheten som recensionen skickades från är irrelevant
5. Antalet nätter som recensenten bodde på hotellet *kan* vara relevant om du antar att gäster som stannar längre tycker bättre om hotellet, men det är långsökt och förmodligen irrelevant

Sammanfattningsvis **behåll två typer av taggar och ta bort de övriga**.

Först vill du inte räkna taggarna förrän de har ett bättre format, vilket innebär att hakparenteser och citattecken måste tas bort. Det finns flera sätt att göra detta på, men du vill använda det snabbaste eftersom det kan ta lång tid att bearbeta mycket data. Lyckligtvis har pandas ett enkelt sätt att utföra vart och ett av de här stegen.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Varje tagg blir något i stil med: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Sedan upptäcker vi ett problem. Vissa recensioner, eller rader, har fem kolumner, vissa tre och vissa sex. Det beror på hur datasetet skapades och är svårt att åtgärda. Du vill räkna förekomsten av varje fras, men fraserna står i olika ordning i varje recension. Därför kan räkningen bli fel, och ett hotell kanske inte får en tagg som det borde ha fått.

I stället använder du den varierande ordningen till din fördel, eftersom varje tagg består av flera ord men också avgränsas med ett kommatecken! Det enklaste sättet att göra detta är att skapa sex tillfälliga kolumner och infoga varje tagg i den kolumn som motsvarar dess ordning bland taggarna. Sedan kan du slå samman de sex kolumnerna till en stor kolumn och köra `value_counts()` metoden på den resulterande kolumnen. Om du skriver ut resultatet ser du att det finns 2 428 unika taggar. Här är ett litet urval:

| Tagg                            | Antal  |
| ------------------------------ | ------ |
| Leisure trip                   | 417778 |
| Submitted from a mobile device | 307640 |
| Couple                         | 252294 |
| Stayed 1 night                 | 193645 |
| Stayed 2 nights                | 133937 |
| Solo traveler                  | 108545 |
| Stayed 3 nights                | 95821  |
| Business trip                  | 82939  |
| Group                          | 65392  |
| Family with young children     | 61015  |
| Stayed 4 nights                | 47817  |
| Double Room                    | 35207  |
| Standard Double Room           | 32248  |
| Superior Double Room           | 31393  |
| Family with older children     | 26349  |
| Deluxe Double Room             | 24823  |
| Double or Twin Room            | 22393  |
| Stayed 5 nights                | 20845  |
| Standard Double or Twin Room   | 17483  |
| Classic Double Room            | 16989  |
| Superior Double or Twin Room   | 13570  |
| 2 rooms                        | 12393  |

Vissa vanliga taggar, som `Submitted from a mobile device` är oanvändbara för oss, så det kan vara smart att ta bort dem innan du räknar förekomsten av fraser. Men det går så snabbt att du kan låta dem vara kvar och ignorera dem.

### Ta bort taggar för vistelsens längd

Att ta bort dessa taggar är steg 1 och minskar antalet taggar som behöver beaktas en aning. Observera att du inte tar bort dem från datasetet, utan bara väljer att inte räkna dem som värden som ska/behållas i recensionsdatasetet.

| Vistelsens längd   | Antal  |
| ---------------- | ------ |
| Stayed 1 night   | 193645 |
| Stayed  2 nights | 133937 |
| Stayed 3 nights  | 95821  |
| Stayed  4 nights | 47817  |
| Stayed 5 nights  | 20845  |
| Stayed  6 nights | 9776   |
| Stayed 7 nights  | 7399   |
| Stayed  8 nights | 2502   |
| Stayed 9 nights  | 1293   |
| ...              | ...    |

Det finns mängder av olika rum, sviter, studior, lägenheter och så vidare. De betyder ungefär samma sak och är inte relevanta för dig, så ta bort dem från det som ska beaktas.

| Rumstyp                  | Antal |
| ----------------------------- | ----- |
| Double Room                   | 35207 |
| Standard  Double Room         | 32248 |
| Superior Double Room          | 31393 |
| Deluxe  Double Room           | 24823 |
| Double or Twin Room           | 22393 |
| Standard  Double or Twin Room | 17483 |
| Classic Double Room           | 16989 |
| Superior  Double or Twin Room | 13570 |

Till sist, och glädjande nog (eftersom det inte krävdes särskilt mycket bearbetning), återstår följande *användbara* taggar:

| Tagg                                           | Antal  |
| --------------------------------------------- | ------ |
| Leisure trip                                  | 417778 |
| Couple                                        | 252294 |
| Solo  traveler                                | 108545 |
| Business trip                                 | 82939  |
| Group (i kombination med Travellers with friends) | 67535  |
| Family with young children                    | 61015  |
| Family  with older children                   | 26349  |
| With a  pet                                   | 1405   |

Man kan hävda att `Travellers with friends` är samma sak som `Group` mer eller mindre, och det vore rimligt att slå ihop de två som ovan. Koden för att identifiera rätt taggar finns i [anteckningsboken Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Det sista steget är att skapa nya kolumner för var och en av dessa taggar. Sedan lägger du till en etta för varje recensionsrad om `Tag` kolumnen matchar någon av de nya kolumnerna, annars lägger du till en nolla. Resultatet blir en räkning av hur många recensenter som valde det här hotellet (sammanlagt) till exempel för affärs- respektive nöjesresor eller för att ta med ett husdjur. Det här är användbar information när du rekommenderar ett hotell.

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

### Spara filen

Spara till sist datasetet i dess nuvarande skick under ett nytt namn.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Sentimentanalys

I det här sista avsnittet tillämpar du sentimentanalys på recensionskolumnerna och sparar resultaten i ett dataset.

## Övning: läs in och spara filtrerade data

Observera att du nu läser in det filtrerade datasetet som sparades i föregående avsnitt, **inte** det ursprungliga datasetet.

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

### Ta bort stoppord

Om du kör sentimentanalys på kolumnerna för negativa och positiva recensioner kan det ta lång tid. I ett test på en kraftfull bärbar dator med snabb processor tog det 12–14 minuter, beroende på vilket sentimentbibliotek som användes. Det är en (relativt) lång tid, så det är värt att undersöka om det går att snabba upp processen. 

Att ta bort stoppord, det vill säga vanliga engelska ord som inte förändrar en menings sentiment, är det första steget. Om du tar bort dem bör sentimentanalysen gå snabbare, utan att bli mindre träffsäker (eftersom stopporden inte påverkar sentimentet, men de gör analysen långsammare). 

Den längsta negativa recensionen innehöll 395 ord, men efter att stopporden tagits bort innehåller den 195 ord.

Att ta bort stopporden går också snabbt. Det tog 3,3 sekunder att ta bort stopporden från två recensionskolumner med över 515 000 rader på testdatorn. Det kan ta lite kortare eller längre tid för dig beroende på processorns hastighet, mängden RAM, om du har en SSD och några andra faktorer. Eftersom åtgärden tar så pass kort tid är det värt att göra om den förbättrar tiden för sentimentanalysen.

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

### Utföra sentimentanalys

Nu bör du beräkna sentimentanalysen för både kolumnen med negativa recensioner och kolumnen med positiva recensioner och lagra resultaten i två nya kolumner. Sentimentet ska testas genom att jämföra det med recensentens betyg för samma recension. Om sentimentanalysen till exempel bedömer att den negativa recensionen har ett sentimentvärde på 1 (extremt positivt sentiment) och den positiva recensionen har ett sentimentvärde på 1, men recensenten gav hotellet lägsta möjliga betyg, stämmer antingen inte recensionstexten med betyget eller så kunde sentimentanalysverktyget inte identifiera sentimentet korrekt. Du bör räkna med att vissa sentimentvärden blir helt fel, och ofta går det att förklara. Recensionen kan till exempel vara extremt sarkastisk: "Självklart ÄLSKADE jag att sova i ett rum utan värme", och sentimentanalysverktyget tolkar det som positivt sentiment, trots att en människa som läser texten skulle förstå att det är sarkasm. 

NLTK innehåller olika sentimentanalysverktyg att lära sig använda. Du kan byta ut dem och se om sentimentet blir mer eller mindre träffsäkert. Här används VADER för sentimentanalysen.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: En sparsam regelbaserad modell för sentimentanalys av text i sociala medier. Åttonde internationella konferensen om webbloggar och sociala medier (ICWSM-14). Ann Arbor, MI, juni 2014.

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

Senare i programmet, när du är redo att beräkna sentiment, kan du tillämpa det på varje recension så här:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Det här tar ungefär 120 sekunder på min dator, men tiden varierar från dator till dator. Om du vill skriva ut resultaten och se om sentimentet stämmer överens med recensionen:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Det allra sista du behöver göra med filen innan du använder den i utmaningen är att spara den! Du bör också överväga att ordna om alla dina nya kolumner så att de blir enkla att arbeta med (för en människa är det en kosmetisk ändring).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Du bör köra all kod för [analysanteckningsboken](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (när du har kört [filtreringsanteckningsboken](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) för att skapa Hotel_Reviews_Filtered.csv-filen).

Sammanfattningsvis är stegen följande:

1. Den ursprungliga datauppsättningsfilen **Hotel_Reviews.csv** utforskas i föregående lektion med [utforskaranteckningsboken](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv filtreras med [filtreringsanteckningsboken](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) vilket resulterar i **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv bearbetas av [anteckningsboken för sentimentanalys](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) vilket resulterar i **Hotel_Reviews_NLP.csv**
4. Använd Hotel_Reviews_NLP.csv i NLP-utmaningen nedan

### Slutsats

När du började hade du en datauppsättning med kolumner och data, men allt kunde inte verifieras eller användas. Du har utforskat data, filtrerat bort det du inte behöver, omvandlat taggar till något användbart, beräknat egna medelvärden, lagt till några sentimentkolumner och förhoppningsvis lärt dig intressanta saker om att bearbeta naturlig text.

## [Quiz efter föreläsningen](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Utmaning

Nu när du har analyserat sentimentet i din datauppsättning kan du se om du kan använda strategierna du har lärt dig i den här kursplanen (kanske klustring?) för att hitta mönster i sentimentet. 

## Repetition och självstudier

Gå igenom [den här Learn-modulen](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) för att lära dig mer och använda olika verktyg för att utforska sentiment i text.
## Uppgift 

[Prova en annan datauppsättning](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->