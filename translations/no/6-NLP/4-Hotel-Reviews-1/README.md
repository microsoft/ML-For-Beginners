# Sentimentanalyse av hotellanmeldelser – behandling av dataene

I denne delen skal du bruke teknikkene fra de foregående leksjonene til å utføre en utforskende dataanalyse av et stort datasett. Når du har fått en god forståelse av nytten av de ulike kolonnene, skal du lære: 

- hvordan du fjerner unødvendige kolonner
- hvordan du beregner nye data basert på eksisterende kolonner
- hvordan du lagrer det resulterende datasettet for bruk i den avsluttende utfordringen

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introduksjon

Så langt har du lært at tekstdata skiller seg ganske mye fra numeriske data. Hvis teksten er skrevet eller uttalt av et menneske, kan den analyseres for å finne mønstre og frekvenser, sentiment og mening. I denne leksjonen skal du arbeide med et ekte datasett og en reell utfordring: **[515K hotellanmeldelser i Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** og har en [CC0: lisens for offentlig eiendom](https://creativecommons.org/publicdomain/zero/1.0/). Dataene ble hentet fra offentlige kilder på Booking.com. Skaperen av datasettet var Jiashen Liu.

### Forberedelser

Du trenger:

* Mulighet til å kjøre .ipynb-notatbøker med Python 3
* pandas
* NLTK, [som du bør installere lokalt](https://www.nltk.org/install.html)
* Datasettet, som er tilgjengelig på Kaggle [515K hotellanmeldelser i Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Det er omtrent 230 MB når det er pakket ut. Last det ned til rotmappen `/data` som hører til disse NLP-leksjonene.

## Utforskende dataanalyse

Denne utfordringen forutsetter at du bygger en hotellanbefalingsbot ved hjelp av sentimentanalyse og gjestenes vurderinger. Datasettet du skal bruke, inneholder anmeldelser av 1493 forskjellige hoteller i 6 byer. 

Ved hjelp av Python, et datasett med hotellanmeldelser og sentimentanalysen i NLTK kan du finne ut:

* Hvilke ord og uttrykk forekommer oftest i anmeldelsene?
* Henger hotellets offisielle *merkelapper* sammen med anmeldelsesskårene (f.eks. får et bestemt hotell flere negative anmeldelser fra  *familier med små barn* enn fra *enslige reisende*, noe som kanskje tyder på at hotellet passer bedre for *enslige reisende*?)
* «Enes» sentimentpoengene fra NLTK med de numeriske vurderingene fra hotellgjestene?

#### Datasett

La oss utforske datasettet du har lastet ned og lagret lokalt. Åpne filen i et redigeringsprogram som VS Code eller til og med Excel.

Kolonneoverskriftene i datasettet er:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Her er de gruppert på en måte som kanskje gjør dem enklere å undersøke: 
##### Hotellkolonner

* `Hotel_Name`, `Hotel_Address`, `lat` (breddegrad), `lng` (lengdegrad)
  * Ved å bruke *lat* og *lng* kan du tegne et kart med Python som viser hvor hotellene ligger (kanskje med farger som skiller mellom positive og negative anmeldelser)
  * Hotel_Address er ikke umiddelbart nyttig for oss, og vi erstatter det sannsynligvis med et land for å gjøre sortering og søk enklere

**Kolonner med metadata om hotellet**

* `Average_Score`
  * Ifølge skaperen av datasettet er denne kolonnen *hotellets gjennomsnittsskår, beregnet ut fra den nyeste kommentaren fra det siste året*. Dette virker som en uvanlig måte å beregne skåren på, men dette er dataene som ble hentet ut, så foreløpig kan vi ta dem for god fisk. 
  
  ✅ Kan du, basert på de andre kolonnene i disse dataene, tenke deg en annen måte å beregne gjennomsnittsskåren på?

* `Total_Number_of_Reviews`
  * Det totale antallet anmeldelser hotellet har fått – det er ikke klart (uten å skrive litt kode) om dette viser til anmeldelsene i datasettet.
* `Additional_Number_of_Scoring`
  * Dette betyr at det ble gitt en anmeldelsesskår, men at anmelderen ikke skrev noen positiv eller negativ anmeldelse

**Anmeldelseskolonner**

- `Reviewer_Score`
  - Dette er en numerisk verdi med maksimalt én desimal, mellom minste- og størsteverdiene 2.5 og 10
  - Det forklares ikke hvorfor 2.5 er den lavest mulige skåren
- `Negative_Review`
  - Hvis en anmelder ikke skrev noe, vil dette feltet inneholde "**Ingen negative kommentarer**"
  - Merk at en anmelder kan skrive en positiv anmeldelse i kolonnen for negative anmeldelser (f.eks. «det er ingenting dårlig ved dette hotellet»)
- `Review_Total_Negative_Word_Counts`
  - Flere negative ord tyder på en lavere skår (hvis man ikke undersøker sentimentet)
- `Positive_Review`
  - Hvis en anmelder ikke skrev noe, vil dette feltet inneholde "**Ingen positive kommentarer**"
  - Merk at en anmelder kan skrive en negativ anmeldelse i kolonnen for positive anmeldelser (f.eks. «det er ikke noe bra ved dette hotellet i det hele tatt»)
- `Review_Total_Positive_Word_Counts`
  - Flere positive ord tyder på en høyere skår (hvis man ikke undersøker sentimentet)
- `Review_Date` og `days_since_review`
  - Et mål på hvor ny eller gammel en anmeldelse er, kan brukes (eldre anmeldelser er kanskje ikke like relevante som nyere, fordi hotellledelsen kan ha blitt byttet ut, hotellet kan ha blitt renovert eller fått et basseng osv.)
- `Tags`
  - Dette er korte beskrivelser som en anmelder kan velge for å angi hvilken type gjest vedkommende var (f.eks. alene eller med familie), hvilken type rom de hadde, hvor lenge de bodde, og hvordan anmeldelsen ble sendt inn. 
  - Dessverre er det problematisk å bruke disse merkelappene. Se avsnittet nedenfor, som drøfter hvor nyttige de er

**Kolonner om anmeldere**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Dette kan være en faktor i en anbefalingsmodell. For eksempel kan du finne ut om anmeldere som skriver mange anmeldelser, med hundrevis av anmeldelser, oftere er negative enn positive. Anmelderen bak en bestemt anmeldelse identifiseres imidlertid ikke med en unik kode og kan derfor ikke knyttes til en samling anmeldelser. Det finnes 30 anmeldere med 100 eller flere anmeldelser, men det er vanskelig å se hvordan dette kan hjelpe anbefalingsmodellen.
- `Reviewer_Nationality`
  - Noen tror kanskje at personer med visse nasjonaliteter oftere gir positive eller negative anmeldelser på grunn av nasjonale tilbøyeligheter. Vær forsiktig med å bygge slike anekdotiske antakelser inn i modellene dine. Dette er nasjonale (og iblant rasemessige) stereotypier, og hver anmelder var et individ som skrev en anmeldelse basert på sine egne opplevelser. Opplevelsen kan ha vært påvirket av mange faktorer, som tidligere hotellopphold, reiselengde og personlig temperament. Det er vanskelig å begrunne at nasjonaliteten var årsaken til en anmeldelsesskår.

##### Eksempler

| Gjennomsnittlig skår | Totalt antall anmeldelser | Anmelders skår | Negativ <br />anmeldelse                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Positiv anmeldelse                 | Merkelapper                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Dette er for øyeblikket ikke et hotell, men en byggeplass. Jeg ble terrorisert fra tidlig om morgenen og hele dagen av uakseptabel byggestøy mens jeg hvilte etter en lang reise og arbeidet på rommet. Folk jobbet hele dagen, blant annet med trykklufthammere i rommene ved siden av. Jeg ba om å få bytte rom, men det var ikke mulig å få et stille rom. For å gjøre vondt verre ble jeg overbelastet. Jeg sjekket ut om kvelden fordi jeg måtte dra svært tidlig med fly, og fikk en korrekt regning. Dagen etter trakk hotellet et nytt beløp uten mitt samtykke, utover den bestilte prisen. Det er et forferdelig sted. Ikke straff deg selv ved å bestille her | Ingenting. Forferdelig sted. Hold deg unna | Forretningsreise                                Par Standard dobbeltrom  Bodde 2 netter |

Som du ser, hadde denne gjesten ikke et hyggelig opphold på hotellet. Hotellet har en god gjennomsnittsskår på 7.8 og 1945 anmeldelser, men denne anmelderen ga det 2.5 og skrev 115 ord om hvor negativt oppholdet var. Hvis vedkommende ikke skrev noe i Positive_Review kolonnen, kunne du anta at det ikke var noe positivt, men akk, vedkommende skrev 7 advarselsord. Hvis vi bare telte ordene i stedet for å se på betydningen eller sentimentet deres, kunne vi få et skjevt bilde av anmelderens hensikt. Merkelig nok er skåren på 2.5 forvirrende, for hvis hotelloppholdet var så dårlig, hvorfor gi det noen poeng i det hele tatt? Hvis du undersøker datasettet nøye, ser du at den lavest mulige skåren er 2.5, ikke 0. Den høyest mulige skåren er 10.

##### Merkelapper

Som nevnt ovenfor virker det ved første øyekast fornuftig å bruke `Tags` til å kategorisere dataene. Dessverre er disse merkelappene ikke standardiserte, noe som betyr at alternativene for ett hotell kan være *Enkeltrom*, *Tomannsrom*, og *Dobbeltrom*, mens de for det neste hotellet er *Deluxe-enkeltrom*, *Klassisk rom med queen-size-seng*, og *Executive-rom med king-size-seng*. Dette kan være de samme tingene, men det finnes så mange varianter at valget blir:

1. Prøv å endre alle uttrykkene til én felles standard. Dette er svært vanskelig, fordi det ikke er klart hvordan konverteringen bør gjøres i hvert enkelt tilfelle (f.eks. *Klassisk enkeltrom* tilsvarer *Enkeltrom* men *Superior-rom med queen-size-seng og utsikt over gårdsplasshagen eller byen* er mye vanskeligere å mappe)

1. Vi kan bruke en NLP-tilnærming og måle hvor ofte bestemte uttrykk forekommer, som *Alene*, *Forretningsreisende*, eller *Familie med små barn* slik de forekommer for hvert hotell, og ta det med i anbefalingen  

Merkelapper er vanligvis (men ikke alltid) ett enkelt felt som inneholder en liste med 5 til 6 kommaseparerte verdier som samsvarer med *Reisetype*, *Type gjester*, *Romtype*, *Antall netter*, og *typen enhet anmeldelsen ble sendt inn fra*. Men fordi noen anmeldere ikke fyller ut alle feltene (kan de la ett felt stå tomt), og verdiene står ikke alltid i samme rekkefølge.

Ta for eksempel *Gruppetype*. Det finnes 1025 unike muligheter i dette feltet i `Tags` kolonnen, og dessverre viser bare noen av dem til en gruppe (noen angir for eksempel romtypen). Hvis du bare filtrerer etter dem som nevner familie, inneholder resultatene mange *Familierom* som romtype. Hvis du tar med uttrykket *med*, det vil si teller *Familie med* verdier, blir resultatene bedre. Over 80 000 av de 515 000 resultatene inneholder uttrykket «Familie med små barn» eller «Familie med eldre barn».

Dette betyr at kolonnen med merkelapper ikke er helt ubrukelig for oss, men det krever litt arbeid å gjøre den nyttig.

##### Gjennomsnittsskår for hotellet

Det finnes flere merkelige ting eller avvik i datasettet som jeg ikke kan forklare. De er illustrert her slik at du kjenner til dem når du bygger modellene dine. Hvis du finner ut av det, kan du si fra i diskusjonsdelen!

Datasettet har følgende kolonner knyttet til gjennomsnittsskår og antall anmeldelser: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotellet med flest anmeldelser i dette datasettet er *Britannia International Hotel Canary Wharf* med 4789 anmeldelser av totalt 515 000. Men hvis vi ser på `Total_Number_of_Reviews` verdien for dette hotellet, er den 9086. Du kan anta at det finnes mange flere skårer uten anmeldelser, så kanskje vi bør legge til verdien i `Additional_Number_of_Scoring` kolonnen. Den verdien er 2682, og hvis vi legger den til 4789, får vi 7471, som fortsatt er 1615 mindre enn `Total_Number_of_Reviews`. 

Hvis du tar `Average_Score` kolonnene, kan du anta at dette er gjennomsnittet av anmeldelsene i datasettet, men beskrivelsen fra Kaggle er "*Hotellets gjennomsnittsskår, beregnet ut fra den nyeste kommentaren fra det siste året*". Det virker ikke særlig nyttig, men vi kan beregne vårt eget gjennomsnitt basert på anmeldelsesskårene i datasettet. Hvis vi bruker det samme hotellet som eksempel, oppgis hotellets gjennomsnittsskår til 7.1, mens den beregnede skåren (gjennomsnittlige anmelderskår *i* datasettet) er 6.8. Dette er nært, men ikke den samme verdien, og vi kan bare gjette at skårene i `Additional_Number_of_Scoring` anmeldelsene økte gjennomsnittet til 7.1. Dessverre er det vanskelig å bruke eller stole på denne antakelsen når vi ikke kan teste eller bevise den `Average_Score`, `Additional_Number_of_Scoring` og `Total_Number_of_Reviews` når de er basert på eller viser til data vi ikke har.

For å gjøre det enda mer komplisert har hotellet med nest flest anmeldelser en beregnet gjennomsnittsskår på 8.12, og datasettet `Average_Score` viser 8.1. Er dette riktig skår en tilfeldighet, eller er det et avvik ved det første hotellet? 

Hvis vi antar at disse hotellene kan være avvikere, og at de fleste verdiene kanskje stemmer overens (men at noen av en eller annen grunn ikke gjør det) skal vi skrive et kort program i neste del for å utforske verdiene i datasettet og finne ut hvordan de skal brukes (eller ikke brukes) .

> 🚨 En advarsel
>
> Når du arbeider med dette datasettet, kommer du til å skrive kode som beregner noe ut fra teksten uten at du selv trenger å lese eller analysere teksten. Dette er essensen av NLP: å tolke mening eller sentiment uten at et menneske trenger å gjøre det. Det er imidlertid mulig at du kommer til å lese noen av de negative anmeldelsene. Jeg vil oppfordre deg til å la være, for det trenger du ikke. Noen av dem er tullete eller irrelevante negative hotellanmeldelser, for eksempel «Været var ikke så bra» – noe hotellet, eller egentlig noen andre, ikke kan kontrollere. Men noen anmeldelser har også en mørk side. Noen ganger er de negative anmeldelsene rasistiske, sexistiske eller aldersdiskriminerende. Dette er beklagelig, men må forventes i et datasett som er hentet fra et offentlig nettsted. Noen anmeldere skriver ting du vil synes er smakløse, ubehagelige eller opprørende. Det er bedre å la koden måle sentimentet enn å lese anmeldelsene selv og bli opprørt. Når det er sagt, er det et mindretall som skriver slike ting, men de finnes likevel. 

## Øvelse – datautforskning
### Last inn dataene

Nå har du undersøkt dataene visuelt nok; nå skal du skrive litt kode og finne noen svar! Denne delen bruker pandas-biblioteket. Den aller første oppgaven din er å forsikre deg om at du kan laste inn og lese CSV-dataene. pandas-biblioteket har en rask CSV-leser, og resultatet legges i en dataramme, som i tidligere leksjoner. CSV-filen vi laster inn, har over en halv million rader, men bare 17 kolonner. pandas gir deg mange effektive måter å arbeide med en dataramme på, blant annet muligheten til å utføre operasjoner på hver rad. 

Fra nå av i denne leksjonen vil det være kodeeksempler, noen forklaringer av koden og litt diskusjon om hva resultatene betyr. Bruk den medfølgende _notebook.ipynb_ til koden din.

La oss begynne med å laste inn datafilen du skal bruke:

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

Nå som dataene er lastet inn, kan vi utføre noen operasjoner på dem. Behold denne koden øverst i programmet til neste del.

## Utforsk dataene

I dette tilfellet er dataene allerede *renset*, det betyr at de er klare til bruk, og ikke inneholder tegn på andre språk som kan forvirre algoritmer som forventer bare engelske tegn. 

✅ Du kan måtte arbeide med data som trenger en innledende behandling og formatering før du bruker NLP-teknikker, men ikke denne gangen. Hvis du måtte gjøre det, hvordan ville du håndtert tegn som ikke er engelske?

Ta deg tid til å forsikre deg om at du kan utforske dataene med kode etter at de er lastet inn. Det er veldig lett å ville fokusere på `Negative_Review` og `Positive_Review` kolonnene. De inneholder naturlig tekst som NLP-algoritmene dine skal behandle. Men vent litt! Før du går i gang med NLP og sentimentanalyse, bør du følge koden nedenfor for å finne ut om verdiene i datasettet samsvarer med verdiene du beregner med pandas.

## Operasjoner på datarammer

Den første oppgaven i denne leksjonen er å kontrollere om følgende påstander stemmer ved å skrive kode som undersøker datarammen (uten å endre den).

> Som med mange programmeringsoppgaver finnes det flere måter å løse dette på, men et godt råd er å gjøre det på den enkleste og letteste måten du kan, særlig hvis koden blir lettere å forstå når du kommer tilbake til den senere. For datarammer finnes det et omfattende API som ofte har en effektiv måte å gjøre det du ønsker på.

Behandle følgende spørsmål som kodeoppgaver, og prøv å svare på dem uten å se på løsningen. 

1. Skriv ut *formen* til datarammen du nettopp lastet inn (formen angir antallet rader og kolonner)
2. Beregn frekvensfordelingen for anmeldernes nasjonaliteter:
   1. Hvor mange ulike verdier finnes det i kolonnen `Reviewer_Nationality` og hva er de?
   2. Hvilken anmeldernasjonalitet er vanligst i datasettet (skriv ut land og antall anmeldelser)?
   3. Hvilke er de neste 10 vanligste nasjonalitetene, og hvor ofte forekommer de?
3. Hvilket hotell har flest anmeldelser for hver av de 10 vanligste anmeldernasjonalitetene?
4. Hvor mange anmeldelser er det per hotell (frekvensfordeling for hotellet) i datasettet?
5. Selv om det finnes en `Average_Score` kolonne for hvert hotell i datasettet, kan du også beregne en gjennomsnittlig poengsum (ved å beregne gjennomsnittet av alle anmeldernes poengsummer i datasettet for hvert hotell). Legg til en ny kolonne i datarammen med kolonneoverskriften `Calc_Average_Score` som inneholder det beregnede gjennomsnittet. 
6. Har noen hoteller samme (avrundet til én desimal) `Average_Score` og `Calc_Average_Score`?
   1. Prøv å skrive en Python-funksjon som tar en Series (rad) som argument og sammenligner verdiene. Skriv ut en melding når verdiene ikke er like. Bruk deretter metoden `.apply()` til å behandle hver rad med funksjonen.
7. Beregn og skriv ut hvor mange rader som har kolonneverdier `Negative_Review` på «No Negative» 
8. Beregn og skriv ut hvor mange rader som har kolonneverdier `Positive_Review` på «No Positive»
9. Beregn og skriv ut hvor mange rader som har kolonneverdier `Positive_Review` på «No Positive» **og** `Negative_Review` på «No Negative»
### Løsningskode

1. Skriv ut *formen* til datarammen du nettopp lastet inn (formen angir antallet rader og kolonner)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Beregn frekvensfordelingen for anmeldernes nasjonaliteter:

   1. Hvor mange ulike verdier finnes det i kolonnen `Reviewer_Nationality` og hva er de?
   2. Hvilken anmeldernasjonalitet er vanligst i datasettet (skriv ut land og antall anmeldelser)?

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

   3. Hvilke er de neste 10 vanligste nasjonalitetene, og hvor ofte forekommer de?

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

3. Hvilket hotell har flest anmeldelser for hver av de 10 vanligste anmeldernasjonalitetene?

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

4. Hvor mange anmeldelser er det per hotell (frekvensfordeling for hotellet) i datasettet?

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
   
   Du vil kanskje legge merke til at *antallet i datasettet* ikke samsvarer med verdien i `Total_Number_of_Reviews`. Det er uklart om denne verdien i datasettet representerte det totale antallet anmeldelser hotellet hadde, selv om ikke alle ble hentet inn, eller om den var basert på en annen beregning. `Total_Number_of_Reviews` brukes ikke i modellen på grunn av denne uklarheten.

5. Selv om det finnes en `Average_Score` kolonne for hvert hotell i datasettet, kan du også beregne en gjennomsnittlig poengsum (ved å beregne gjennomsnittet av alle anmeldernes poengsummer i datasettet for hvert hotell). Legg til en ny kolonne i datarammen med kolonneoverskriften `Calc_Average_Score` som inneholder det beregnede gjennomsnittet. Skriv ut kolonnene `Hotel_Name`, `Average_Score`, og `Calc_Average_Score`.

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

   Du lurer kanskje også på `Average_Score` verdien og hvorfor den noen ganger er forskjellig fra den beregnede gjennomsnittlige poengsummen. Siden vi ikke vet hvorfor noen av verdiene samsvarer mens andre avviker, er det tryggest i dette tilfellet å bruke anmeldelsespoengsummene vi har til å beregne gjennomsnittet selv. Når det er sagt, er forskjellene vanligvis svært små. Her er hotellene med størst avvik mellom gjennomsnittet i datasettet og det beregnede gjennomsnittet:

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

   Siden bare ett hotell har et avvik i poengsum på mer enn 1, kan vi sannsynligvis se bort fra forskjellen og bruke den beregnede gjennomsnittlige poengsummen.

6. Beregn og skriv ut hvor mange rader som har kolonneverdier `Negative_Review` på «No Negative» 

7. Beregn og skriv ut hvor mange rader som har kolonneverdier `Positive_Review` på «No Positive»

8. Beregn og skriv ut hvor mange rader som har kolonneverdier `Positive_Review` på «No Positive» **og** `Negative_Review` på «No Negative»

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

## En annen måte

En annen måte er å telle elementer uten lambdafunksjoner og bruke sum til å telle radene:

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

   Du har kanskje lagt merke til at det er 127 rader med både verdiene «No Negative» og «No Positive» i kolonnene `Negative_Review` og `Positive_Review` henholdsvis. Det betyr at anmelderen ga hotellet en numerisk poengsum, men valgte å ikke skrive en positiv eller negativ anmeldelse. Heldigvis er dette et lite antall rader (127 av 515738, eller 0,02 %), så det vil sannsynligvis ikke påvirke modellen eller resultatene i noen bestemt retning. Du hadde kanskje ikke forventet at et datasett med anmeldelser skulle inneholde rader uten anmeldelser, så det er verdt å utforske dataene for å oppdage slike rader.

Nå som du har utforsket datasettet, skal du i neste leksjon filtrere dataene og legge til sentimentanalyse.

---
## 🚀Utfordring

Denne leksjonen viser, slik vi så i tidligere leksjoner, hvor viktig det er å forstå dataene og særegenhetene deres før du utfører operasjoner på dem. Tekstbaserte data krever særlig grundig gransking. Gå gjennom ulike datasett med mye tekst, og se om du kan finne forhold som kan føre til skjevhet eller forvrenge sentimentet i en modell. 

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Repetisjon og selvstudium

Ta [denne læringsstien om NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) for å oppdage verktøy du kan prøve når du bygger modeller som bruker tale og mye tekst.

## Oppgave 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->