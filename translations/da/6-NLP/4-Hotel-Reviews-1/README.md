# Sentimentanalyse af hotelanmeldelser – behandling af dataene

I dette afsnit bruger du teknikkerne fra de foregående lektioner til at udføre en eksplorativ dataanalyse af et stort datasæt. Når du har fået en god forståelse af, hvad de forskellige kolonner kan bruges til, lærer du: 

- hvordan du fjerner unødvendige kolonner
- hvordan du beregner nye data ud fra de eksisterende kolonner
- hvordan du gemmer det resulterende datasæt, så det kan bruges i den afsluttende udfordring

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introduktion

Indtil nu har du lært, at tekstdata er meget forskellige fra numeriske data. Tekst, der er skrevet eller sagt af et menneske, kan analyseres for at finde mønstre og hyppigheder, holdninger og betydninger. I denne lektion skal du arbejde med et virkeligt datasæt og en virkelig udfordring: **[515.000 hotelanmeldelser i Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** og har en [CC0-licens til offentlig ejendom](https://creativecommons.org/publicdomain/zero/1.0/). Det blev indsamlet fra offentligt tilgængelige kilder på Booking.com. Datasættet blev oprettet af Jiashen Liu.

### Forberedelse

Du skal bruge:

* Mulighed for at køre .ipynb-notesbøger med Python 3
* pandas
* NLTK, [som du skal installere lokalt](https://www.nltk.org/install.html)
* Datasættet, som findes på Kaggle [515.000 hotelanmeldelser i Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Det fylder cirka 230 MB udpakket. Download det til rod `/data` mappen, der hører til disse NLP-lektioner.

## Eksplorativ dataanalyse

I denne udfordring antages det, at du bygger en hotelanbefalingsbot ved hjælp af sentimentanalyse og gæsternes anmeldelsesscorer. Det datasæt, du skal bruge, indeholder anmeldelser af 1493 forskellige hoteller i 6 byer. 

Ved hjælp af Python, et datasæt med hotelanmeldelser og NLTK's sentimentanalyse kan du finde ud af:

* Hvilke ord og vendinger bruges hyppigst i anmeldelserne?
* Stemmer hotellets officielle *etiketter* til beskrivelse af hotellet overens med anmeldelsesscorerne (f.eks. om de mere negative anmeldelser af et bestemt hotel kommer fra  *Familier med små børn* snarere end fra *Rejsende alene*, hvilket måske tyder på, at hotellet er bedre egnet til *rejsende alene*?)
* Er NLTK's sentimentanalysec scorer enige med hotelanmelderens numeriske score?

#### Datasæt

Lad os undersøge det datasæt, du har downloadet og gemt lokalt. Åbn filen i et redigeringsprogram som VS Code eller endda Excel.

Kolonneoverskrifterne i datasættet er:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Her er de grupperet på en måde, der måske gør dem lettere at gennemgå: 
##### Hotelkolonner

* `Hotel_Name`, `Hotel_Address`, `lat` (breddegrad), `lng` (længdegrad)
  * Ved hjælp af *lat* og *lng* kan du tegne et kort med hotelplaceringerne i Python (eventuelt farvekodet efter negative og positive anmeldelser)
  * Hotel_Address er ikke umiddelbart nyttigt for os, så vi erstatter det sandsynligvis med et land for at gøre sortering og søgning lettere

**Kolonner med hotelmetadata**

* `Average_Score`
  * Ifølge datasættets ophavsmand er denne kolonne *hotellets gennemsnitsscore, beregnet ud fra den seneste kommentar inden for det seneste år*. Det virker som en usædvanlig måde at beregne scoren på, men det er de indsamlede data, så indtil videre må vi tage dem for pålydende. 
  
  ✅ Kan du ud fra de andre kolonner i disse data komme i tanke om en anden måde at beregne gennemsnitsscoren på?

* `Total_Number_of_Reviews`
  * Det samlede antal anmeldelser, hotellet har modtaget – det er ikke klart (uden at skrive noget kode) om dette henviser til anmeldelserne i datasættet.
* `Additional_Number_of_Scoring`
  * Det betyder, at der blev givet en anmeldelsesscore, men at anmelderen ikke skrev nogen positiv eller negativ anmeldelse

**Anmeldelseskolonner**

- `Reviewer_Score`
  - Dette er en numerisk værdi med højst én decimal, mellem minimums- og maksimumværdierne 2.5 og 10
  - Det forklares ikke, hvorfor 2.5 er den lavest mulige score
- `Negative_Review`
  - Hvis en anmelder ikke skrev noget, vil dette felt indeholde "**Ingen negativ anmeldelse**"
  - Bemærk, at en anmelder kan skrive en positiv anmeldelse i kolonnen for negative anmeldelser (f.eks. »der er ikke noget dårligt ved dette hotel«)
- `Review_Total_Negative_Word_Counts`
  - Et højere antal negative ord tyder på en lavere score (uden at kontrollere sentimentet)
- `Positive_Review`
  - Hvis en anmelder ikke skrev noget, vil dette felt indeholde "**Ingen positiv anmeldelse**"
  - Bemærk, at en anmelder kan skrive en negativ anmeldelse i kolonnen for positive anmeldelser (f.eks. »der er slet ikke noget godt ved dette hotel«)
- `Review_Total_Positive_Word_Counts`
  - Et højere antal positive ord tyder på en højere score (uden at kontrollere sentimentet)
- `Review_Date` og `days_since_review`
  - Man kan anvende et mål for en anmeldelses aktualitet eller alder (ældre anmeldelser er måske ikke lige så præcise som nyere, fordi hotellets ledelse er blevet udskiftet, der er foretaget renoveringer, eller der er blevet tilføjet en swimmingpool osv.)
- `Tags`
  - Dette er korte beskrivelser, som en anmelder kan vælge for at angive, hvilken type gæst vedkommende var (f.eks. alene eller med familie), hvilken type værelse vedkommende havde, opholdets længde, og hvordan anmeldelsen blev indsendt. 
  - Desværre er det problematisk at bruge disse etiketter. Se afsnittet nedenfor, hvor deres anvendelighed diskuteres

**Anmelderkolonner**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Dette kan være en faktor i en anbefalingsmodel. For eksempel kunne du finde ud af, om anmeldere, der skriver mange anmeldelser, oftere er negative end positive. Anmelderen bag en bestemt anmeldelse identificeres dog ikke med en unik kode og kan derfor ikke knyttes til en samling anmeldelser. Der er 30 anmeldere med 100 eller flere anmeldelser, men det er svært at se, hvordan det kan hjælpe anbefalingsmodellen.
- `Reviewer_Nationality`
  - Nogle tror måske, at visse nationaliteter er mere tilbøjelige til at skrive positive eller negative anmeldelser på grund af nationale tilbøjeligheder. Vær forsigtig med at indbygge sådanne anekdotiske forestillinger i dine modeller. Det er nationale (og undertiden racemæssige) stereotyper, og hver anmelder var et individ, der skrev en anmeldelse baseret på sine egne oplevelser. Oplevelserne kan være blevet påvirket af mange faktorer, såsom tidligere hotelophold, rejsens afstand og personligt temperament. Det er svært at begrunde, at anmelderens nationalitet skulle være årsagen til en anmeldelsesscore.

##### Eksempler

| Gennemsnits- score | Samlet antal anmeldelser | Anmelderens score | Negativ <br />anmeldelse                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Positiv anmeldelse                 | Etiketter                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Dette er i øjeblikket ikke et hotel, men en byggeplads. Jeg blev terroriseret fra tidligt om morgenen og hele dagen af uacceptabel byggestøj, mens jeg hvilede mig efter en lang rejse og arbejdede på værelset. Folk arbejdede hele dagen, f.eks. med tryklufthamre i de tilstødende værelser. Jeg bad om at få et andet værelse, men der var ikke noget stille værelse ledigt. For at gøre tingene endnu værre blev jeg opkrævet for meget. Jeg tjekkede ud om aftenen, da jeg skulle med et meget tidligt fly, og fik en passende regning. En dag senere opkrævede hotellet mig endnu et beløb uden mit samtykke, ud over den bestilte pris. Det er et forfærdeligt sted. Straf ikke dig selv ved at bestille her | Intet. Forfærdeligt sted. Hold dig væk | Forretningsrejse                                Par Standard-dobbeltværelse Opholdt sig 2 nætter |

Som du kan se, havde denne gæst ikke et behageligt ophold på hotellet. Hotellet har en god gennemsnitsscore på 7.8 og 1945 anmeldelser, men denne anmelder gav det 2.5 og skrev 115 ord om, hvor negativt opholdet var. Hvis vedkommende slet ikke havde skrevet noget i kolonnen Positive_Review Positive_Review

##### Etiketter

Som nævnt ovenfor virker det ved første øjekast fornuftigt at bruge `Tags` til at kategorisere dataene. Desværre er disse etiketter ikke standardiserede, hvilket betyder, at mulighederne på et bestemt hotel kan være *Enkeltværelse*, *To enkeltsenge*, og *Dobbeltværelse*, men på det næste hotel er de *Deluxe-enkeltværelse*, *Klassisk værelse med queensize-seng*, og *Executive-værelse med kingsize-seng*. Det kan være de samme ting, men der er så mange variationer, at man må vælge mellem at:

1. Forsøge at ændre alle betegnelser til én standard, hvilket er meget vanskeligt, fordi det ikke er klart, hvordan konverteringen skal foregå i hvert enkelt tilfælde (f.eks. *Klassisk enkeltværelse* svarer til *Enkeltværelse* men *Superior-værelse med queensize-seng og udsigt over gårdhaven eller byen* er meget sværere at omsætte)

1. Vi kan anvende en NLP-tilgang og måle hyppigheden af bestemte betegnelser som *Alene*, *Forretningsrejsende*, eller *Familie med små børn* for hvert hotel og lade det indgå i anbefalingen  

Etiketterne er som regel (men ikke altid) ét enkelt felt, der indeholder en liste med 5 til 6 kommaseparerede værdier, som svarer til *Rejsetype*, *Gæstetype*, *Værelsestype*, *Antal overnatninger*, og *Enhedstypen, som anmeldelsen blev indsendt fra*. Men fordi nogle anmeldere ikke udfylder alle felterne (kan de efterlade et felt tomt), står værdierne ikke altid i samme rækkefølge.

Tag som eksempel *Gruppetype*. Der er 1025 unikke muligheder i dette felt i `Tags` kolonnen, og desværre henviser kun nogle af dem til en gruppe (nogle angiver f.eks. værelsestypen). Hvis du kun filtrerer efter dem, der nævner familie, indeholder resultaterne mange *Familieværelse* værelsestyper. Hvis du medtager udtrykket *med*, dvs. tæller værdierne *Familie med* bliver resultaterne bedre: Over 80.000 af de 515.000 resultater indeholder udtrykket »Familie med små børn« eller »Familie med større børn«.

Det betyder, at kolonnen med etiketter ikke er helt ubrugelig for os, men det kræver lidt arbejde at gøre den nyttig.

##### Hotellets gennemsnitsscore

Der er en række mærkværdigheder eller uoverensstemmelser i datasættet, som jeg ikke kan forklare. De er vist her, så du er opmærksom på dem, når du bygger dine modeller. Hvis du finder ud af, hvad der foregår, så fortæl os det gerne i diskussionsafsnittet!

Datasættet har følgende kolonner, der vedrører gennemsnitsscoren og antallet af anmeldelser: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Det enkelte hotel med flest anmeldelser i dette datasæt er *Britannia International Hotel Canary Wharf* med 4789 anmeldelser ud af 515.000. Men hvis vi ser på `Total_Number_of_Reviews` værdien for dette hotel, er den 9086. Du kunne formode, at der findes mange flere scorer uden anmeldelser, så måske bør vi lægge værdien i kolonnen `Additional_Number_of_Scoring` Additional_Number_of_Scoring `Total_Number_of_Reviews`. 

til. Den værdi er 2682, og når vi lægger den til 4789, får vi 7.471, hvilket stadig er 1615 mindre end `Average_Score` Hvis du tager kolonnerne "*Hotel_Name, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score*". kunne du formode, at det er gennemsnittet af anmeldelserne i datasættet, men beskrivelsen på Kaggle lyder: (Hotellets gennemsnitsscore, beregnet ud fra den seneste kommentar inden for det seneste år *Det virker ikke særlig nyttigt, men vi kan beregne vores eget gennemsnit ud fra anmeldelsesscorerne i datasættet. Hvis vi bruger det samme hotel som eksempel, er hotellets gennemsnitsscore angivet til 7.1, men den beregnede score* den gennemsnitlige anmeldelsesscore) i `Additional_Number_of_Scoring` datasættet `Average_Score`, `Additional_Number_of_Scoring` er 6.8. Det er tæt på, men ikke den samme værdi, og vi kan kun gætte på, at scorerne i `Total_Number_of_Reviews` anmeldelserne øgede gennemsnittet til 7.1. Da der desværre ikke er nogen måde at teste eller bevise den påstand på, er det svært at bruge eller stole på

disse værdier `Average_Score` og 

kolonnerne (når de er baseret på eller henviser til data, vi ikke har.) For at gøre tingene endnu mere komplicerede har hotellet med det næsthøjeste antal anmeldelser en beregnet gennemsnitsscore på 8.12, og datasættets (værdi) er 8.1. Er denne korrekte score et tilfælde, eller er der en uoverensstemmelse ved det første hotel?

> 🚨 En advarsel
>
> Når du arbejder med dette datasæt, skriver du kode, der beregner noget ud fra teksten, uden at du selv behøver at læse eller analysere teksten. Det er essensen af NLP: at fortolke betydning eller sentiment uden at skulle have et menneske til at gøre det. Det er dog muligt, at du kommer til at læse nogle af de negative anmeldelser. Jeg vil opfordre dig til at lade være, for det er ikke nødvendigt. Nogle af dem er fjollede eller irrelevante negative hotelanmeldelser, f.eks. »Vejret var ikke godt«, hvilket er uden for hotellets eller faktisk nogens kontrol. Men nogle anmeldelser har også en mørk side. Nogle gange er de negative anmeldelser racistiske, sexistiske eller aldersdiskriminerende. Det er beklageligt, men forventeligt i et datasæt, der er indsamlet fra et offentligt websted. Nogle anmeldere skriver ting, som du måske finder stødende, ubehagelige eller oprørende. Det er bedre at lade koden måle sentimentet end selv at læse anmeldelserne og blive ked af det. Når det er sagt, er det kun et mindretal, der skriver den slags, men de findes alligevel. 

## Øvelse – dataudforskning
### Indlæs dataene

Nu er det nok med at undersøge dataene visuelt; nu skal du skrive noget kode og finde nogle svar! Dette afsnit bruger pandas-biblioteket. Din allerførste opgave er at sikre, at du kan indlæse og læse CSV-dataene. Pandas-biblioteket har en hurtig CSV-indlæser, og resultatet placeres i en dataframe, ligesom i tidligere lektioner. Den CSV-fil, vi indlæser, har over en halv million rækker, men kun 17 kolonner. Pandas giver dig mange effektive måder at arbejde med en dataframe på, herunder muligheden for at udføre handlinger på hver række. 

Fra nu af vil der i denne lektion være kodestykker, nogle forklaringer af koden og en diskussion af, hvad resultaterne betyder. Brug den medfølgende _notebook.ipynb_ til din kode.

Lad os begynde med at indlæse datafilen, du skal bruge:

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

Nu, hvor dataene er indlæst, kan vi udføre nogle handlinger på dem. Behold denne kode øverst i dit program til næste del.

## Udforsk dataene

I dette tilfælde er dataene allerede *rensede*, det vil sige, at de er klar til brug, og at de ikke indeholder tegn fra andre sprog, som kan forvirre algoritmer, der forventer kun engelske tegn. 

✅ Du skal måske arbejde med data, der kræver en indledende behandling for at formatere dem, før du anvender NLP-teknikker, men ikke denne gang. Hvis du skulle gøre det, hvordan ville du håndtere tegn, der ikke er engelske?

Brug et øjeblik på at sikre, at du kan udforske dataene med kode, når de er indlæst. Det er meget nemt at ville fokusere på `Negative_Review` og `Positive_Review` kolonnerne. De indeholder naturlig tekst, som dine NLP-algoritmer kan behandle. Men vent! Før du går i gang med NLP og sentimentanalyse, bør du følge koden nedenfor for at fastslå, om værdierne i datasættet stemmer overens med de værdier, du beregner med pandas.

## Dataframe-handlinger

Den første opgave i denne lektion er at kontrollere, om følgende påstande er korrekte, ved at skrive kode, der undersøger dataframe (uden at ændre den).

> Som ved mange programmeringsopgaver er der flere måder at løse opgaven på, men et godt råd er at gøre det så enkelt og let som muligt, især hvis det gør koden lettere at forstå, når du vender tilbage til den senere. Dataframes har et omfattende API, som ofte indeholder en effektiv måde at gøre det, du ønsker.

Behandl følgende spørgsmål som kodningsopgaver, og prøv at besvare dem uden at se på løsningen. 

1. Udskriv *shape* for den dataframe, du lige har indlæst (shape er antallet af rækker og kolonner)
2. Beregn hyppighedsfordelingen for anmeldernes nationaliteter:
   1. Hvor mange forskellige værdier findes der i kolonnen `Reviewer_Nationality` og hvilke er de?
   2. Hvilken nationalitet er mest almindelig blandt anmelderne i datasættet (udskriv land og antal anmeldelser)?
   3. Hvilke er de næste 10 hyppigst forekommende nationaliteter, og hvad er deres hyppighed?
3. Hvilket hotel havde flest anmeldelser for hver af de 10 hyppigste nationaliteter blandt anmelderne?
4. Hvor mange anmeldelser er der pr. hotel (hyppighed for hotellet) i datasættet?
5. Selvom der er en `Average_Score` kolonne for hvert hotel i datasættet, kan du også beregne en gennemsnitlig score (ved at beregne gennemsnittet af alle anmeldernes scorer i datasættet for hvert hotel). Tilføj en ny kolonne til din dataframe med kolonneoverskriften `Calc_Average_Score` med det beregnede gennemsnit. 
6. Har nogle hoteller samme (afrundet til 1 decimal) `Average_Score` og `Calc_Average_Score`?
   1. Prøv at skrive en Python-funktion, der tager en Series (række) som argument og sammenligner værdierne. Funktionen skal udskrive en besked, når værdierne ikke er ens. Brug derefter metoden `.apply()` til at behandle hver række med funktionen.
7. Beregn og udskriv, hvor mange rækker der har værdier i kolonnen `Negative_Review` på "No Negative" 
8. Beregn og udskriv, hvor mange rækker der har værdier i kolonnen `Positive_Review` på "No Positive"
9. Beregn og udskriv, hvor mange rækker der har værdier i kolonnen `Positive_Review` på "No Positive" **og** `Negative_Review` værdier på "No Negative"
### Løsningsforslag til koden

1. Udskriv *shape* for den dataframe, du lige har indlæst (shape er antallet af rækker og kolonner)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Beregn hyppighedsfordelingen for anmeldernes nationaliteter:

   1. Hvor mange forskellige værdier findes der i kolonnen `Reviewer_Nationality` og hvilke er de?
   2. Hvilken nationalitet er mest almindelig blandt anmelderne i datasættet (udskriv land og antal anmeldelser)?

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

   3. Hvilke er de næste 10 hyppigst forekommende nationaliteter, og hvad er deres hyppighed?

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

3. Hvilket hotel havde flest anmeldelser for hver af de 10 hyppigste nationaliteter blandt anmelderne?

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

4. Hvor mange anmeldelser er der pr. hotel (hyppighed for hotellet) i datasættet?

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
   
   Du bemærker måske, at det *antal, der er talt i datasættet* ikke stemmer overens med værdien i `Total_Number_of_Reviews`. Det er uklart, om denne værdi i datasættet repræsenterer det samlede antal anmeldelser, hotellet havde, hvoraf ikke alle blev indsamlet, eller om den er resultatet af en anden beregning. `Total_Number_of_Reviews` bruges derfor ikke i modellen på grund af denne uklarhed.

5. Selvom der er en `Average_Score` kolonne for hvert hotel i datasættet, kan du også beregne en gennemsnitlig score (ved at beregne gennemsnittet af alle anmeldernes scorer i datasættet for hvert hotel). Tilføj en ny kolonne til din dataframe med kolonneoverskriften `Calc_Average_Score` med det beregnede gennemsnit. Udskriv kolonnerne `Hotel_Name`, `Average_Score`, og `Calc_Average_Score`.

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

   Du undrer dig måske også over `Average_Score` værdien, og hvorfor den nogle gange afviger fra den beregnede gennemsnitsscore. Da vi ikke kan vide, hvorfor nogle værdier stemmer overens, mens andre afviger, er det i dette tilfælde sikrest selv at beregne gennemsnittet ud fra de anmeldelsesscorer, vi har. Når det er sagt, er forskellene som regel meget små. Her er hotellerne med de største afvigelser mellem datasættets gennemsnit og det beregnede gennemsnit:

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

   Da kun ét hotel har en forskel i scoren på mere end 1, kan vi sandsynligvis se bort fra forskellen og bruge den beregnede gennemsnitsscore.

6. Beregn og udskriv, hvor mange rækker der har værdier i kolonnen `Negative_Review` på "No Negative" 

7. Beregn og udskriv, hvor mange rækker der har værdier i kolonnen `Positive_Review` på "No Positive"

8. Beregn og udskriv, hvor mange rækker der har værdier i kolonnen `Positive_Review` på "No Positive" **og** `Negative_Review` værdier på "No Negative"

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

## En anden måde

En anden måde er at tælle elementer uden lambdafunktioner og bruge sum til at tælle rækkerne:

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

   Du har måske bemærket, at der er 127 rækker, hvor kolonnerne har både værdierne "No Negative" og "No Positive" `Negative_Review` og `Positive_Review` henholdsvis. Det betyder, at anmelderen gav hotellet en numerisk score, men undlod at skrive en positiv eller negativ anmeldelse. Heldigvis er der kun få sådanne rækker (127 ud af 515738, eller 0,02 %), så det vil sandsynligvis ikke påvirke vores model eller resultater i nogen bestemt retning. Du havde måske ikke forventet, at et datasæt med anmeldelser indeholdt rækker uden anmeldelser, så det er værd at udforske dataene for at finde sådanne rækker.

Nu, hvor du har udforsket datasættet, skal du i næste lektion filtrere dataene og tilføje sentimentanalyse.

---
## 🚀Udfordring

Denne lektion viser, ligesom vi så i tidligere lektioner, hvor vigtigt det er at forstå dine data og deres særheder, før du udfører handlinger på dem. Tekstbaserede data kræver især grundig granskning. Undersøg forskellige datasæt med meget tekst, og se, om du kan finde forhold, der kan skabe skævhed eller forvrænge sentimentet i en model. 

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Gennemgang og selvstudium

Tag [dette læringsforløb om NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) for at finde værktøjer, du kan afprøve, når du bygger modeller med tale og store mængder tekst.

## Opgave 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->