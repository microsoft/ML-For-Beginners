# Sentimentanalys av hotellrecensioner – bearbetning av data

I det här avsnittet använder du teknikerna från tidigare lektioner för att göra en utforskande dataanalys av en stor datamängd. När du har fått en god förståelse för hur användbara de olika kolumnerna är får du lära dig: 

- hur du tar bort onödiga kolumner
- hur du beräknar nya data utifrån befintliga kolumner
- hur du sparar den resulterande datamängden för användning i den avslutande utmaningen

## [Frågesport före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introduktion

Hittills har du lärt dig att textdata skiljer sig mycket från numeriska data. Text som skrivits eller talats av en människa kan analyseras för att hitta mönster och frekvenser, sentiment och betydelse. I den här lektionen får du arbeta med en verklig datamängd och en verklig utmaning: **[515K hotellrecensioner i Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** och omfattas av en [CC0: Public Domain-licens](https://creativecommons.org/publicdomain/zero/1.0/). Den hämtades från offentliga källor på Booking.com. Datamängden skapades av Jiashen Liu.

### Förberedelser

Du behöver:

* möjlighet att köra .ipynb-anteckningsböcker med Python 3
* pandas
* NLTK, [som du bör installera lokalt](https://www.nltk.org/install.html)
* datamängden som finns på Kaggle [515K hotellrecensioner i Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Den är cirka 230 MB när den packats upp. Ladda ner den till rot `/data` mappen som hör till dessa NLP-lektioner.

## Utforskande dataanalys

Den här utmaningen utgår från att du bygger en hotellrekommendationsbot med hjälp av sentimentanalys och gästernas recensionsbetyg. Datamängden du ska använda innehåller recensioner av 1 493 olika hotell i 6 städer. 

Med Python, en datamängd med hotellrecensioner och NLTK:s sentimentanalys kan du ta reda på:

* Vilka ord och fraser används oftast i recensionerna?
* Stämmer hotellets officiella *taggar* som beskriver ett hotell överens med recensionsbetygen (till exempel, får ett visst hotell fler negativa recensioner från  *familjer med små barn* än från *ensamresenärer*, vilket kanske tyder på att det passar bättre för *ensamresenärer*?)
* ”Stämmer” NLTK:s sentimentspoäng överens med hotellrecensenternas numeriska betyg?

#### Datamängd

Låt oss utforska datamängden som du har laddat ner och sparat lokalt. Öppna filen i en redigerare som VS Code eller till och med Excel.

Rubrikerna i datamängden är följande:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Taggar, days_since_review, lat, lng*

Här har de grupperats på ett sätt som kanske gör dem enklare att granska: 
##### Hotellkolumner

* `Hotel_Name`, `Hotel_Address`, `lat` (latitud), `lng` (longitud)
  * Med hjälp av *lat* och *lng* skulle du kunna skapa en karta med Python som visar var hotellen ligger (kanske färgkodad efter negativa och positiva recensioner)
  * Hotel_Address är inte uppenbart användbar för oss, och vi kommer troligen att ersätta den med ett land för enklare sortering och sökning

**Kolumner med metadata om hotell**

* `Average_Score`
  * Enligt datamängdens skapare är den här kolumnen *hotellets genomsnittsbetyg, beräknat utifrån den senaste kommentaren under det senaste året*. Det här verkar vara ett ovanligt sätt att beräkna betyget, men det är den insamlade datan, så tills vidare kan vi ta den för vad den är. 
  
  ✅ Kan du, utifrån de andra kolumnerna i den här datan, komma på ett annat sätt att beräkna genomsnittsbetyget?

* `Total_Number_of_Reviews`
  * Det totala antalet recensioner hotellet har fått – det är inte tydligt (utan att skriva lite kod) om detta avser recensionerna i datamängden.
* `Additional_Number_of_Scoring`
  * Det betyder att ett recensionsbetyg har lämnats, men att recensenten inte skrev någon positiv eller negativ recension

**Recensionskolumner**

- `Reviewer_Score`
  - Det här är ett numeriskt värde med högst en decimal, mellan minimivärdet 2,5 och maximivärdet 10
  - Det förklaras inte varför 2,5 är det lägsta möjliga betyget
- `Negative_Review`
  - Om en recensent inte skrev något står det här fältet "**Inget negativt**"
  - Observera att en recensent kan skriva en positiv recension i kolumnen för negativa recensioner (till exempel ”det finns inget dåligt med det här hotellet”)
- `Review_Total_Negative_Word_Counts`
  - Ett högre antal negativa ord tyder på ett lägre betyg (utan att kontrollera sentimentet)
- `Positive_Review`
  - Om en recensent inte skrev något står det här fältet "**Inget positivt**"
  - Observera att en recensent kan skriva en negativ recension i kolumnen för positiva recensioner (till exempel ”det finns inte något bra med det här hotellet över huvud taget”)
- `Review_Total_Positive_Word_Counts`
  - Ett högre antal positiva ord tyder på ett högre betyg (utan att kontrollera sentimentet)
- `Review_Date` och `days_since_review`
  - Ett mått på hur färsk eller gammal en recension är kan användas (äldre recensioner kanske inte är lika tillförlitliga som nyare, eftersom hotellledningen kan ha bytts ut, renoveringar kan ha gjorts eller en pool kan ha tillkommit, och så vidare)
- `Tags`
  - Det här är korta beskrivningar som en recensent kan välja för att ange vilken typ av gäst hen var (till exempel ensamresenär eller familj), vilken typ av rum hen hade, vistelsens längd och hur recensionen skickades in. 
  - Tyvärr är det problematiskt att använda dessa taggar. Läs avsnittet nedan, där deras användbarhet diskuteras

**Recensentkolumner**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Det här kan vara en faktor i en rekommendationsmodell. Om du till exempel kunde fastställa att recensenter som skrivit många recensioner, kanske hundratals, oftare var negativa än positiva skulle det kunna vara användbart. Recensenten för en viss recension identifieras dock inte med en unik kod och kan därför inte kopplas till en uppsättning recensioner. Det finns 30 recensenter med minst 100 recensioner, men det är svårt att se hur detta kan hjälpa rekommendationsmodellen.
- `Reviewer_Nationality`
  - Vissa kanske tror att personer av vissa nationaliteter oftare lämnar positiva eller negativa recensioner på grund av en nationell läggning. Var försiktig så att du inte bygger in sådana anekdotiska föreställningar i dina modeller. Det här är nationella (och ibland rasistiska) stereotyper, och varje recensent var en individ som skrev en recension utifrån sin egen upplevelse. Upplevelsen kan ha påverkats av många faktorer, till exempel tidigare hotellvistelser, resans längd och personligt temperament. Det är svårt att motivera att recensentens nationalitet skulle vara orsaken till ett visst betyg.

##### Exempel

| Genomsnittligt betyg | Totalt antal recensioner | Recensentens betyg | Negativ <br />recension                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Positiv recension                 | Taggar                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Det här är för närvarande inte ett hotell utan en byggarbetsplats. Jag blev terroriserad från tidig morgon och hela dagen av oacceptabelt byggbuller medan jag vilade efter en lång resa och arbetade på rummet. Folk arbetade hela dagen, bland annat med tryckluftsborrar i de intilliggande rummen. Jag bad om att få byta rum, men det fanns inget tyst rum tillgängligt. För att göra saken värre blev jag överdebiterad. Jag checkade ut på kvällen eftersom jag hade ett mycket tidigt flyg och fick en korrekt räkning. En dag senare debiterade hotellet mig ytterligare en gång utan mitt samtycke, med ett belopp som översteg det bokade priset. Det är ett fruktansvärt ställe. Straffa inte dig själv genom att boka här | Ingenting. Fruktansvärt ställe. Håll dig borta | Affärsresa                                Par Standard dubbelrum Vistades 2 nätter |

Som du ser hade den här gästen ingen trevlig vistelse på hotellet. Hotellet har ett bra genomsnittsbetyg på 7,8 och 1 945 recensioner, men den här recensenten gav det 2,5 och skrev 115 ord om hur negativ vistelsen var. Om hen inte hade skrivit något alls i kolumnen Positive_Review Positive_Review skulle du kunna dra slutsatsen att det inte fanns något positivt, men hen skrev faktiskt sju varningsord. Om vi bara räknade orden i stället för att ta hänsyn till deras betydelse eller sentiment skulle vi kunna få en missvisande bild av recensentens avsikt. Märkligt nog är betyget 2,5 förbryllande, för om vistelsen var så dålig, varför ge hotellet några poäng alls? Om du undersöker datamängden närmare ser du att det lägsta möjliga betyget är 2,5, inte 0. Det högsta möjliga betyget är 10.

##### Taggar

Som nämnts ovan verkar det vid första anblicken rimligt att använda `Tags` för att kategorisera data. Tyvärr är taggarna inte standardiserade, vilket innebär att alternativen för ett visst hotell kan vara *Enkelrum*, *Tvåbäddsrum*, och *Dubbelrum*, men för nästa hotell kan de i stället vara *Deluxe-enkelrum*, *Klassiskt queen-rum*, och *Executive king-rum*. Det här kan vara samma saker, men variationerna är så många att man ställs inför valet att:

1. Försöka ändra alla termer till en gemensam standard, vilket är mycket svårt eftersom det inte är tydligt hur konverteringen skulle gå till i varje enskilt fall (till exempel *klassiskt enkelrum* motsvarar *enkelrum* men *Superior Queen-rum med innergårdsträdgård eller stadsutsikt* är mycket svårare att koppla till en kategori)

1. Vi kan använda ett NLP-angreppssätt och mäta hur ofta vissa termer förekommer, till exempel *Ensamresenär*, *Affärsresenär*, eller *Familj med små barn* för varje hotell och väga in det i rekommendationen  

Taggarna är vanligtvis (men inte alltid) ett enda fält med en lista på 5–6 kommaseparerade värden som motsvarar *Typ av resa*, *Typ av gäster*, *Rumstyp*, *Antal nätter*, och *Typ av enhet som recensionen skickades från*. Men eftersom vissa recensenter inte fyller i alla fält (kan de lämna något tomt), och värdena står inte alltid i samma ordning.

Som exempel kan vi ta *Gruppens typ*. Det finns 1 025 unika värden i det här fältet i kolumnen `Tags` , och tyvärr syftar bara några av dem på en grupp (andra avser till exempel rumstyp). Om du bara filtrerar fram dem som nämner familj innehåller resultaten många *familjerums* resultat. Om du tar med uttrycket *med*, det vill säga räknar *Familj med* värdena, blir resultaten bättre: över 80 000 av de 515 000 resultaten innehåller frasen ”Familj med små barn” eller ”Familj med äldre barn”.

Det innebär att taggkolumnen inte är helt oanvändbar för oss, men det krävs en del arbete för att göra den användbar.

##### Hotellens genomsnittsbetyg

Det finns flera märkligheter och avvikelser i datamängden som jag inte kan förklara. De visas här så att du känner till dem när du bygger dina modeller. Om du kommer på vad de beror på får du gärna berätta det i diskussionsavsnittet!

Datamängden innehåller följande kolumner som gäller genomsnittsbetyg och antal recensioner: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Det enskilda hotell som har flest recensioner i den här datamängden är *Britannia International Hotel Canary Wharf* med 4 789 recensioner av totalt 515 000. Men om vi tittar på värdet i kolumnen `Total_Number_of_Reviews` för det här hotellet är det 9 086. Man kan anta att det finns många fler betyg än recensioner, så kanske borde vi lägga till värdet i kolumnen `Additional_Number_of_Scoring` . Det värdet är 2 682, och om vi lägger till det till 4 789 får vi 7 471, vilket fortfarande är 1 615 färre än `Total_Number_of_Reviews`. 

Om du tittar på kolumnerna `Average_Score` kan du anta att det är genomsnittet av recensionerna i datamängden, men beskrivningen på Kaggle lyder "*Hotellets genomsnittsbetyg, beräknat utifrån den senaste kommentaren under det senaste året*". Det verkar inte särskilt användbart, men vi kan beräkna ett eget genomsnitt utifrån recensionsbetygen i datamängden. Med samma hotell som exempel anges hotellets genomsnittsbetyg till 7,1, men det beräknade betyget (recensenternas genomsnittsbetyg *i* datamängden) är 6,8. Det ligger nära, men är inte samma värde, och vi kan bara gissa att betygen i `Additional_Number_of_Scoring` recensionerna höjde genomsnittet till 7,1. Tyvärr är det svårt att använda eller lita på det antagandet eftersom det inte går att testa eller bevisa `Average_Score`, `Additional_Number_of_Scoring` och `Total_Number_of_Reviews` när de bygger på eller hänvisar till data som vi inte har.

För att göra saken ännu mer komplicerad har hotellet med näst flest recensioner ett beräknat genomsnittsbetyg på 8,12, och datamängden anger `Average_Score` 8,1. Är det korrekta betyget en tillfällighet, eller är det första hotellet en avvikelse? 

Om det är möjligt att de här hotellen är extremvärden och att de flesta värden kanske stämmer överens (men att vissa av någon anledning inte gör det) skriver vi härnäst ett kort program för att undersöka värdena i datamängden och avgöra hur de ska användas (eller inte användas) .

> 🚨 En varning
>
> När du arbetar med den här datauppsättningen skriver du kod som beräknar något utifrån texten utan att du själv behöver läsa eller analysera den. Det är själva kärnan i NLP: att tolka betydelse eller känslor utan att en människa behöver göra det. Det är dock möjligt att du kommer att läsa några av de negativa recensionerna. Jag uppmanar dig att låta bli, eftersom du inte behöver göra det. En del av dem är fåniga eller irrelevanta negativa hotellrecensioner, till exempel ”Vädret var inte så bra” – något som ligger utanför hotellets kontroll, eller faktiskt vem som helst. Men det finns också en mörkare sida av vissa recensioner. Ibland är de negativa recensionerna rasistiska, sexistiska eller åldersdiskriminerande. Det är olyckligt, men något man kan förvänta sig av en datauppsättning som hämtats från en offentlig webbplats. Vissa recensenter skriver sådant som du kan tycka är osmakligt, obehagligt eller upprörande. Det är bättre att låta koden mäta sentimentet än att läsa recensionerna själv och bli upprörd. Med det sagt är det bara en minoritet som skriver sådant, men de finns ändå. 

## Övning – utforska data
### Läs in data

Nu räcker det med att granska data visuellt. Nu ska du skriva lite kod och få fram några svar! Det här avsnittet använder pandas-biblioteket. Din allra första uppgift är att kontrollera att du kan läsa in och läsa CSV-data. pandas-biblioteket har en snabb CSV-inläsare, och resultatet placeras i en dataframe, precis som i tidigare lektioner. CSV-filen vi läser in har över en halv miljon rader, men bara 17 kolumner. pandas ger dig många kraftfulla sätt att arbeta med en dataframe, bland annat möjligheten att utföra operationer på varje rad. 

Från och med nu i lektionen kommer det att finnas kodexempel, förklaringar av koden och en diskussion om vad resultaten betyder. Använd den medföljande _notebook.ipynb_ för din kod.

Vi börjar med att läsa in datafilen som du ska använda:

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

Nu när data har lästs in kan vi utföra några operationer på den. Behåll den här koden högst upp i programmet inför nästa del.

## Utforska data

I det här fallet är data redan *rensad*, vilket betyder att den är redo att användas och inte innehåller tecken på andra språk som kan ställa till problem för algoritmer som förväntar sig enbart engelska tecken. 

✅ Du kan behöva arbeta med data som kräver viss förbehandling för att formateras innan du använder NLP-tekniker, men inte den här gången. Om du behövde göra det, hur skulle du hantera tecken som inte är engelska?

Ta en stund och kontrollera att du kan utforska data med kod när den har lästs in. Det är väldigt lätt att vilja fokusera på kolumnen `Negative_Review` och `Positive_Review` kolumnen! De innehåller naturlig text som dina NLP-algoritmer kan bearbeta. Men vänta! Innan du går vidare till NLP och sentimentanalys bör du följa koden nedan för att kontrollera om värdena i datauppsättningen stämmer överens med värdena du beräknar med pandas.

## Dataframe-operationer

Den första uppgiften i den här lektionen är att kontrollera om följande påståenden stämmer genom att skriva kod som undersöker dataframe-objektet (utan att ändra det).

> Precis som med många programmeringsuppgifter finns det flera sätt att lösa detta på, men ett gott råd är att göra det så enkelt och okomplicerat som möjligt, särskilt om det blir lättare att förstå när du återvänder till koden i framtiden. För dataframes finns det ett omfattande API som ofta erbjuder ett effektivt sätt att göra det du vill.

Betrakta följande frågor som kodningsuppgifter och försök besvara dem utan att titta på lösningen. 

1. Skriv ut *shape* för den dataframe du just har läst in (shape är antalet rader och kolumner)
2. Beräkna frekvensen för recensenternas nationaliteter:
   1. Hur många unika värden finns det i kolumnen `Reviewer_Nationality` och vilka är de?
   2. Vilken recensentnationalitet är vanligast i datauppsättningen (skriv ut land och antal recensioner)?
   3. Vilka är de tio näst vanligaste nationaliteterna, och hur ofta förekommer de?
3. Vilket hotell har fått flest recensioner för var och en av de tio vanligaste recensentnationaliteterna?
4. Hur många recensioner finns det per hotell (frekvensen för hotellet) i datauppsättningen?
5. Även om det finns en `Average_Score` kolumn för varje hotell i datauppsättningen kan du också beräkna ett genomsnittligt betyg (genom att beräkna genomsnittet av alla recensentbetyg i datauppsättningen för varje hotell). Lägg till en ny kolumn i din dataframe med kolumnrubriken `Calc_Average_Score` som innehåller det beräknade genomsnittet. 
6. Har några hotell samma (avrundat till en decimal) `Average_Score` och `Calc_Average_Score`?
   1. Försök skriva en Python-funktion som tar en Series (rad) som argument och jämför värdena och skriver ut ett meddelande när värdena inte är lika. Använd sedan metoden `.apply()` för att bearbeta varje rad med funktionen.
7. Beräkna och skriv ut hur många rader som har värdet `Negative_Review` i kolumnen "No Negative" 
8. Beräkna och skriv ut hur många rader som har värdet `Positive_Review` i kolumnen "No Positive"
9. Beräkna och skriv ut hur många rader som har värdet `Positive_Review` i kolumnen "No Positive" **och** `Negative_Review` värdet "No Negative"
### Kodlösningar

1. Skriv ut *shape* för den dataframe du just har läst in (shape är antalet rader och kolumner)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Beräkna frekvensen för recensenternas nationaliteter:

   1. Hur många unika värden finns det i kolumnen `Reviewer_Nationality` och vilka är de?
   2. Vilken recensentnationalitet är vanligast i datauppsättningen (skriv ut land och antal recensioner)?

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

   3. Vilka är de tio näst vanligaste nationaliteterna, och hur ofta förekommer de?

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

3. Vilket hotell har fått flest recensioner för var och en av de tio vanligaste recensentnationaliteterna?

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

4. Hur många recensioner finns det per hotell (frekvensen för hotellet) i datauppsättningen?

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
   
   Du kanske lägger märke till att antalet *som räknats i datauppsättningen* inte stämmer överens med värdet i `Total_Number_of_Reviews`. Det är oklart om värdet i datauppsättningen avsåg det totala antalet recensioner hotellet hade, där inte alla hämtades, eller om det byggde på någon annan beräkning. `Total_Number_of_Reviews` används inte i modellen på grund av denna oklarhet.

5. Även om det finns en `Average_Score` kolumn för varje hotell i datauppsättningen kan du också beräkna ett genomsnittligt betyg (genom att beräkna genomsnittet av alla recensentbetyg i datauppsättningen för varje hotell). Lägg till en ny kolumn i din dataframe med kolumnrubriken `Calc_Average_Score` som innehåller det beräknade genomsnittet. Skriv ut kolumnerna `Hotel_Name`, `Average_Score`, och `Calc_Average_Score`.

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

   Du kanske också undrar över värdet `Average_Score` och varför det ibland skiljer sig från det beräknade genomsnittsbetyget. Eftersom vi inte kan veta varför vissa värden stämmer överens medan andra skiljer sig åt är det säkrast att i det här fallet använda de recensionsbetyg vi har och själva beräkna genomsnittet. Skillnaderna är vanligtvis mycket små. Här är hotellen med de största avvikelserna mellan datauppsättningens genomsnitt och det beräknade genomsnittet:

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

   Eftersom bara ett hotell har en skillnad i betyg som är större än 1 kan vi förmodligen bortse från skillnaden och använda det beräknade genomsnittsbetyget.

6. Beräkna och skriv ut hur många rader som har värdet `Negative_Review` i kolumnen "No Negative" 

7. Beräkna och skriv ut hur många rader som har värdet `Positive_Review` i kolumnen "No Positive"

8. Beräkna och skriv ut hur många rader som har värdet `Positive_Review` i kolumnen "No Positive" **och** `Negative_Review` värdet "No Negative"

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

## Ett annat sätt

Ett annat sätt att räkna poster utan lambdafunktioner är att använda sum för att räkna raderna:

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

   Du kanske har lagt märke till att det finns 127 rader där kolumnerna har värdena "No Negative" och "No Positive" `Negative_Review` respektive `Positive_Review` . Det betyder att recensenten gav hotellet ett numeriskt betyg, men avstod från att skriva en positiv eller negativ recension. Lyckligtvis är det få rader (127 av 515738, eller 0,02 %), så det kommer troligen inte att påverka modellen eller resultaten i någon särskild riktning. Men du kanske inte hade väntat dig att en datauppsättning med recensioner skulle innehålla rader utan recensioner, så det är värt att utforska data för att upptäcka sådana rader.

Nu när du har utforskat datauppsättningen ska du i nästa lektion filtrera data och lägga till sentimentanalys.

---
## 🚀 Utmaning

Den här lektionen visar, precis som vi såg i tidigare lektioner, hur oerhört viktigt det är att förstå sina data och deras egenheter innan man utför operationer på dem. Textbaserade data kräver särskilt noggrann granskning. Gå igenom olika datauppsättningar med mycket text och se om du kan hitta sådant som kan skapa bias eller snedvrida sentimentet i en modell. 

## [Kunskapstest efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Repetition och självstudier

Gå igenom [den här utbildningsvägen om NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) för att upptäcka verktyg att prova när du bygger modeller med mycket tal och text.

## Uppgift 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->