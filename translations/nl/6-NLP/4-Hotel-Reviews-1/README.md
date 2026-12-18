# Sentimentanalyse met hotelbeoordelingen - de gegevens verwerken

In dit onderdeel gebruik je de technieken uit de vorige lessen om verkennende gegevensanalyse uit te voeren op een grote dataset. Zodra je goed begrijpt waarvoor de verschillende kolommen nuttig zijn, leer je: 

- hoe je de overbodige kolommen verwijdert
- hoe je nieuwe gegevens berekent op basis van de bestaande kolommen
- hoe je de resulterende dataset opslaat voor gebruik in de eindopdracht

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Inleiding

Tot nu toe heb je geleerd dat tekstgegevens heel anders zijn dan numerieke gegevens. Als het om tekst gaat die door een mens is geschreven of uitgesproken, kun je die analyseren om patronen en frequenties, sentiment en betekenis te vinden. In deze les ga je aan de slag met een echte dataset en een echte uitdaging: **[515K hotelbeoordelingen in Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** en bevat een [CC0: licentie voor het publieke domein](https://creativecommons.org/publicdomain/zero/1.0/). De gegevens zijn afkomstig van openbare bronnen op Booking.com. De maker van de dataset is Jiashen Liu.

### Voorbereiding

Je hebt het volgende nodig:

* De mogelijkheid om .ipynb-notebooks met Python 3 uit te voeren
* pandas
* NLTK, [dat je lokaal moet installeren](https://www.nltk.org/install.html)
* De dataset die beschikbaar is op Kaggle [515K hotelbeoordelingen in Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Het bestand is ongeveer 230 MB groot na uitpakken. Download het naar de hoofdmap `/data` die bij deze NLP-lessen hoort.

## Verkennende gegevensanalyse

Bij deze uitdaging ga je ervan uit dat je een hotel-aanbevelingsbot bouwt met behulp van sentimentanalyse en scores uit gastenbeoordelingen. De dataset die je gaat gebruiken bevat beoordelingen van 1493 verschillende hotels in 6 steden. 

Met Python, een dataset met hotelbeoordelingen en de sentimentanalyse van NLTK kun je achterhalen:

* Welke woorden en woordgroepen komen het vaakst voor in beoordelingen?
* Komen de officiële *labels* die een hotel beschrijven overeen met de beoordelingsscores (bijvoorbeeld: zijn er meer negatieve beoordelingen voor een bepaald hotel van  *Gezinnen met jonge kinderen* dan van *Alleenreizigers*, wat er misschien op wijst dat het hotel beter is voor *alleenreizigers*?)
* Komen de sentimenten die NLTK detecteert overeen met de numerieke score van de hotelbeoordelaar?

#### Dataset

Laten we de dataset verkennen die je hebt gedownload en lokaal hebt opgeslagen. Open het bestand in een editor zoals VS Code of zelfs Excel.

De kolomkoppen in de dataset zijn als volgt:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Hier zijn ze gegroepeerd op een manier die misschien makkelijker te bekijken is: 
##### Hotelkolommen

* `Hotel_Name`, `Hotel_Address`, `lat` (breedtegraad), `lng` (lengtegraad)
  * Met *lat* en *lng* kun je met Python een kaart maken waarop de locaties van de hotels worden weergegeven (eventueel met kleurcodering voor negatieve en positieve beoordelingen)
  * Hotel_Address is voor ons niet duidelijk nuttig, en waarschijnlijk vervangen we die door een land om makkelijker te kunnen sorteren en zoeken

**Meta-beoordelingskolommen van hotels**

* `Average_Score`
  * Volgens de maker van de dataset is deze kolom de *gemiddelde score van het hotel, berekend op basis van de meest recente opmerking in het afgelopen jaar*. Dit lijkt een ongebruikelijke manier om de score te berekenen, maar dit zijn de gegevens die zijn verzameld, dus voorlopig nemen we ze maar voor waar aan. 
  
  ✅ Kun je op basis van de andere kolommen in deze gegevens een andere manier bedenken om de gemiddelde score te berekenen?

* `Total_Number_of_Reviews`
  * Het totale aantal beoordelingen dat dit hotel heeft ontvangen — het is niet duidelijk (zonder wat code te schrijven) of dit verwijst naar de beoordelingen in de dataset.
* `Additional_Number_of_Scoring`
  * Dit betekent dat er een beoordelingsscore is gegeven, maar dat de beoordelaar geen positieve of negatieve beoordeling heeft geschreven

**Beoordelingskolommen**

- `Reviewer_Score`
  - Dit is een numerieke waarde met maximaal één decimaal, tussen de minimum- en maximumwaarden 2.5 en 10
  - Er wordt niet uitgelegd waarom 2.5 de laagst mogelijke score is
- `Negative_Review`
  - Als een beoordelaar niets heeft geschreven, bevat dit veld "**Geen negatieve beoordeling**"
  - Let op: een beoordelaar kan een positieve beoordeling schrijven in de kolom voor negatieve beoordelingen (bijvoorbeeld: "er is niets slechts aan dit hotel")
- `Review_Total_Negative_Word_Counts`
  - Hogere aantallen negatieve woorden wijzen op een lagere score (zonder het sentiment te controleren)
- `Positive_Review`
  - Als een beoordelaar niets heeft geschreven, bevat dit veld "**Geen positieve beoordeling**"
  - Let op: een beoordelaar kan een negatieve beoordeling schrijven in de kolom voor positieve beoordelingen (bijvoorbeeld: "er is helemaal niets goeds aan dit hotel")
- `Review_Total_Positive_Word_Counts`
  - Hogere aantallen positieve woorden wijzen op een hogere score (zonder het sentiment te controleren)
- `Review_Date` en `days_since_review`
  - Je kunt een maatstaf voor de actualiteit of ouderdom van een beoordeling toepassen (oudere beoordelingen zijn misschien minder nauwkeurig dan nieuwere, omdat het hotelmanagement is veranderd, er renovaties zijn uitgevoerd of er bijvoorbeeld een zwembad is aangelegd)
- `Tags`
  - Dit zijn korte beschrijvingen die een beoordelaar kan selecteren om het type gast aan te geven (bijvoorbeeld alleenreiziger of gezin), het type kamer, de verblijfsduur en de manier waarop de beoordeling is ingediend. 
  - Helaas is het problematisch om deze labels te gebruiken. Bekijk het gedeelte hieronder waarin hun bruikbaarheid wordt besproken

**Kolommen over beoordelaars**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Dit kan een factor zijn in een aanbevelingsmodel. Je zou bijvoorbeeld kunnen vaststellen dat beoordelaars die veel beoordelingen hebben geschreven vaker negatief dan positief zijn. De beoordelaar van een specifieke beoordeling wordt echter niet met een unieke code geïdentificeerd en kan daarom niet aan een reeks beoordelingen worden gekoppeld. Er zijn 30 beoordelaars met 100 of meer beoordelingen, maar het is moeilijk te zien hoe dit het aanbevelingsmodel kan helpen.
- `Reviewer_Nationality`
  - Sommige mensen denken misschien dat bepaalde nationaliteiten eerder een positieve of negatieve beoordeling geven vanwege een nationale neiging. Wees voorzichtig met het opnemen van zulke anekdotische ideeën in je modellen. Dit zijn nationale (en soms raciale) stereotypen, en elke beoordelaar is een individu dat een beoordeling schreef op basis van eigen ervaringen. Die ervaringen kunnen door allerlei factoren zijn gekleurd, zoals eerdere hotelverblijven, de afgelegde afstand en het persoonlijke temperament. Het is moeilijk te rechtvaardigen dat de nationaliteit de reden was voor een beoordelingsscore.

##### Voorbeelden

| Gemiddelde score | Totaal aantal beoordelingen | Score van beoordelaar | Negatieve <br />beoordeling                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Positieve beoordeling                 | Labels                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Dit is momenteel geen hotel maar een bouwplaats. Vanaf de vroege ochtend en de hele dag werd ik geterroriseerd door onaanvaardbaar bouwlawaai terwijl ik uitrustte na een lange reis en in de kamer werkte. Mensen waren de hele dag aan het werk, bijvoorbeeld met drilhamers in de aangrenzende kamers. Ik vroeg om een andere kamer, maar er was geen stille kamer beschikbaar. Om het nog erger te maken, werd er te veel in rekening gebracht. Ik checkte 's avonds uit omdat ik heel vroeg moest vertrekken voor mijn vlucht en kreeg een correcte rekening. Een dag later bracht het hotel zonder mijn toestemming opnieuw een bedrag in rekening, hoger dan de geboekte prijs. Het is een verschrikkelijke plek. Doe jezelf geen plezier door hier te boeken | Niets. Verschrikkelijke plek. Blijf weg | Zakenreis                                Stel Standaard tweepersoonskamer 2 nachten verbleven |

Zoals je ziet, heeft deze gast geen prettig verblijf gehad in dit hotel. Het hotel heeft een goede gemiddelde score van 7.8 en 1945 beoordelingen, maar deze beoordelaar gaf het een 2.5 en schreef 115 woorden over hoe negatief het verblijf was. Als de beoordelaar helemaal niets had geschreven in de Positive_Review kolom, zou je kunnen vermoeden dat er niets positiefs was, maar helaas schreef die 7 waarschuwende woorden. Als we alleen woorden telden in plaats van naar de betekenis of het sentiment van de woorden te kijken, zouden we een vertekend beeld kunnen krijgen van de bedoeling van de beoordelaar. Vreemd genoeg is de score van 2.5 verwarrend: als het verblijf in dat hotel zo slecht was, waarom dan toch punten geven? Als je de dataset nauwkeurig onderzoekt, zie je dat de laagst mogelijke score 2.5 is, niet 0. De hoogst mogelijke score is 10.

##### Labels

Zoals hierboven vermeld, lijkt het op het eerste gezicht logisch om `Tags` te gebruiken om de gegevens te categoriseren. Helaas zijn deze labels niet gestandaardiseerd. Dat betekent dat je bij het ene hotel bijvoorbeeld de volgende opties kunt tegenkomen: *Eenpersoonskamer*, *Tweepersoonskamer met twee bedden*, en *Tweepersoonskamer*, maar bij het volgende hotel: *Deluxe eenpersoonskamer*, *Klassieke queensize kamer*, en *Executive kingsize kamer*. Dit kan op hetzelfde neerkomen, maar er zijn zo veel variaties dat je voor de keuze staat:

1. Alle termen proberen om te zetten naar één standaard. Dat is erg moeilijk, omdat niet duidelijk is hoe de omzetting in elk geval moet plaatsvinden (bijvoorbeeld: *Klassieke eenpersoonskamer* wordt omgezet naar *Eenpersoonskamer* maar *Superior queensize kamer met uitzicht op de binnentuin of de stad* is veel moeilijker om te zetten)

1. We kunnen een NLP-benadering gebruiken en de frequentie meten van bepaalde termen, zoals *Alleenreiziger*, *Zakenreiziger*, of *Gezin met jonge kinderen* zoals die bij elk hotel voorkomen, en dit meenemen in de aanbeveling  

Labels vormen meestal (maar niet altijd) één veld met een lijst van 5 tot 6 door komma's gescheiden waarden die overeenkomen met *Type reis*, *Type gasten*, *Kamertype*, *Aantal nachten*, en *Type apparaat waarop de beoordeling is ingediend*. Omdat sommige beoordelaars echter niet elk veld invullen (kunnen ze er een leeg laten), waardoor de waarden niet altijd in dezelfde volgorde staan.

Neem als voorbeeld *Groepstype*. Er zijn 1025 unieke mogelijkheden voor dit veld in de `Tags` kolom, en helaas verwijst slechts een deel daarvan naar een groep (sommige verwijzen bijvoorbeeld naar het kamertype). Als je alleen de vermeldingen filtert waarin het woord gezin voorkomt, bevatten de resultaten veel *Gezinskamer* resultaten. Als je de term *met*, opneemt, dat wil zeggen dat je de waarden *Gezin met* meetelt, zijn de resultaten beter: meer dan 80.000 van de 515.000 resultaten bevatten de woordgroep "Gezin met jonge kinderen" of "Gezin met oudere kinderen".

Dit betekent dat de kolom met labels niet volkomen nutteloos voor ons is, maar dat het wat werk kost om die bruikbaar te maken.

##### Gemiddelde hotelscore

Er zijn een aantal vreemde zaken of verschillen in de dataset die ik niet kan verklaren. Ik laat ze hier zien zodat je ervan op de hoogte bent wanneer je je modellen bouwt. Als je erachter komt, laat het ons dan weten in het discussieonderdeel!

De dataset bevat de volgende kolommen met betrekking tot de gemiddelde score en het aantal beoordelingen: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Het hotel met de meeste beoordelingen in deze dataset is *Britannia International Hotel Canary Wharf* met 4789 beoordelingen van de 515.000. Maar als we de `Total_Number_of_Reviews` waarde voor dit hotel bekijken, is die 9086. Je zou kunnen vermoeden dat er veel meer scores zonder beoordelingen zijn, dus misschien moeten we de waarde uit de kolom `Additional_Number_of_Scoring` erbij optellen. Die waarde is 2682, en opgeteld bij 4789 komt dat op 7.471. Dat is nog steeds 1615 minder dan het `Total_Number_of_Reviews`. 

Als je de `Average_Score` kolommen bekijkt, zou je kunnen vermoeden dat het gaat om het gemiddelde van de beoordelingen in de dataset, maar de beschrijving op Kaggle luidt: "*Gemiddelde score van het hotel, berekend op basis van de meest recente opmerking in het afgelopen jaar*". Dat lijkt niet erg nuttig, maar we kunnen ons eigen gemiddelde berekenen op basis van de scores in de dataset. Als we hetzelfde hotel als voorbeeld nemen, wordt de gemiddelde hotelscore opgegeven als 7.1, maar de berekende score (gemiddelde beoordelingsscore *in* de dataset) is 6.8. Dat komt in de buurt, maar is niet dezelfde waarde. We kunnen alleen vermoeden dat de scores uit de `Additional_Number_of_Scoring` beoordelingen het gemiddelde hebben verhoogd tot 7.1. Helaas is die bewering moeilijk te gebruiken of te vertrouwen, omdat we haar niet kunnen testen of bewijzen `Average_Score`, `Additional_Number_of_Scoring` en `Total_Number_of_Reviews` wanneer ze gebaseerd zijn op of verwijzen naar gegevens waarover we niet beschikken.

Om het nog ingewikkelder te maken: het hotel met het op één na hoogste aantal beoordelingen heeft een berekende gemiddelde score van 8.12, terwijl de dataset `Average_Score` 8.1 vermeldt. Is deze correcte score toeval, of wijkt het eerste hotel af? 

Als we ervan uitgaan dat dit hotel een uitschieter kan zijn en dat misschien de meeste waarden overeenkomen (maar dat sommige om een of andere reden afwijken) schrijven we hierna een kort programma om de waarden in de dataset te onderzoeken en het juiste gebruik ervan vast te stellen (of juist het niet-gebruiken) van de waarden.

> 🚨 Een waarschuwing
>
> Wanneer je met deze dataset werkt, schrijf je code die iets uit de tekst berekent zonder dat je de tekst zelf hoeft te lezen of analyseren. Dat is de essentie van NLP: betekenis of sentiment interpreteren zonder dat een mens dat hoeft te doen. Het is echter mogelijk dat je enkele negatieve reviews zult lezen. Ik raad je aan dat niet te doen, want dat hoeft niet. Sommige reviews zijn onzinnig of bevatten irrelevante negatieve opmerkingen over hotels, zoals „Het weer was niet geweldig”—iets waar het hotel, of eigenlijk wie dan ook, geen invloed op heeft. Maar sommige reviews hebben ook een duistere kant. Soms zijn de negatieve reviews racistisch, seksistisch of leeftijdsdiscriminerend. Dat is jammer, maar te verwachten bij een dataset die van een openbare website is verzameld. Sommige reviewers schrijven dingen die je ongepast, ongemakkelijk of schokkend zou vinden. Het is beter om de code het sentiment te laten meten dan de reviews zelf te lezen en van streek te raken. Dat gezegd hebbende: het gaat om een minderheid die zulke dingen schrijft, maar ze zijn er wel. 

## Oefening - Gegevens verkennen
### De gegevens laden

Genoeg gegevens visueel onderzocht; nu ga je code schrijven en antwoorden vinden! In dit onderdeel gebruiken we de pandas-bibliotheek. Je eerste taak is ervoor te zorgen dat je de CSV-gegevens kunt laden en lezen. De pandas-bibliotheek heeft een snelle CSV-lader, die het resultaat in een dataframe plaatst, net als in eerdere lessen. De CSV die we laden bevat meer dan een half miljoen rijen, maar slechts 17 kolommen. Pandas biedt veel krachtige manieren om met een dataframe te werken, waaronder de mogelijkheid om bewerkingen op elke rij uit te voeren. 

Vanaf nu vind je in deze les codefragmenten, uitleg over de code en bespreking van de betekenis van de resultaten. Gebruik het meegeleverde _notebook.ipynb_ voor je code.

Laten we beginnen met het laden van het gegevensbestand dat je gaat gebruiken:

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

Nu de gegevens zijn geladen, kunnen we er bewerkingen op uitvoeren. Laat deze code bovenaan je programma staan voor het volgende onderdeel.

## De gegevens verkennen

In dit geval zijn de gegevens al *opgeschoond*, wat betekent dat ze klaar zijn om mee te werken en geen tekens uit andere talen bevatten die algoritmen die alleen Engelse tekens verwachten in de war kunnen brengen. 

✅ Misschien moet je werken met gegevens die eerst moesten worden voorbewerkt voordat je NLP-technieken kon toepassen, maar deze keer is dat niet nodig. Hoe zou je niet-Engelse tekens aanpakken als dat wel nodig was?

Neem even de tijd om na te gaan of je de gegevens na het laden met code kunt verkennen. Het is heel verleidelijk om je te concentreren op de `Negative_Review` en `Positive_Review` kolommen. Deze bevatten natuurlijke tekst die je NLP-algoritmen kunnen verwerken. Maar wacht even! Voordat je met NLP en sentimentanalyse aan de slag gaat, moet je de onderstaande code uitvoeren om na te gaan of de waarden in de dataset overeenkomen met de waarden die je met pandas berekent.

## Dataframebewerkingen

De eerste taak in deze les is om door code te schrijven die het dataframe onderzoekt, te controleren of de volgende beweringen kloppen (zonder het te wijzigen).

> Zoals bij veel programmeertaken zijn er verschillende manieren om dit te doen, maar het is verstandig om de eenvoudigste aanpak te kiezen, vooral als die makkelijker te begrijpen is wanneer je later terugkomt bij deze code. Dataframes hebben een uitgebreide API met vaak een efficiënte manier om te doen wat je wilt.

Beschouw de volgende vragen als programmeeropdrachten en probeer ze te beantwoorden zonder naar de oplossing te kijken. 

1. Druk de *shape* van het dataframe dat je zojuist hebt geladen af (de shape is het aantal rijen en kolommen)
2. Bereken de frequentie van de nationaliteiten van reviewers:
   1. Hoeveel verschillende waarden staan er in de kolom `Reviewer_Nationality` en welke zijn dat?
   2. Welke nationaliteit van reviewers komt het vaakst voor in de dataset (druk het land en het aantal reviews af)?
   3. Wat zijn de tien daaropvolgende nationaliteiten die het vaakst voorkomen, en hoe vaak komen ze voor?
3. Welk hotel had de meeste reviews voor elk van de tien nationaliteiten van reviewers die het vaakst voorkomen?
4. Hoeveel reviews zijn er per hotel (frequentietelling van hotels) in de dataset?
5. Hoewel er een `Average_Score` kolom is voor elk hotel in de dataset, kun je ook een gemiddelde score berekenen (door voor elk hotel het gemiddelde te nemen van alle reviewscores in de dataset). Voeg een nieuwe kolom toe aan je dataframe met als kolomkop `Calc_Average_Score` die het berekende gemiddelde bevat. 
6. Hebben hotels dezelfde (afgerond op één decimaal) `Average_Score` en `Calc_Average_Score`?
   1. Probeer een Python-functie te schrijven die een Series (rij) als argument gebruikt en de waarden vergelijkt. Laat een bericht afdrukken wanneer de waarden niet gelijk zijn. Gebruik vervolgens de `.apply()` methode om met de functie elke rij te verwerken.
7. Bereken en druk af hoeveel rijen de kolom `Negative_Review` waarden van "No Negative" heeft 
8. Bereken en druk af hoeveel rijen de kolom `Positive_Review` waarden van "No Positive" heeft
9. Bereken en druk af hoeveel rijen de kolom `Positive_Review` waarden van "No Positive" heeft **en** `Negative_Review` waarden van "No Negative"
### Antwoorden met code

1. Druk de *shape* van het dataframe dat je zojuist hebt geladen af (de shape is het aantal rijen en kolommen)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Bereken de frequentie van de nationaliteiten van reviewers:

   1. Hoeveel verschillende waarden staan er in de kolom `Reviewer_Nationality` en welke zijn dat?
   2. Welke nationaliteit van reviewers komt het vaakst voor in de dataset (druk het land en het aantal reviews af)?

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

   3. Wat zijn de tien daaropvolgende nationaliteiten die het vaakst voorkomen, en hoe vaak komen ze voor?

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

3. Welk hotel had de meeste reviews voor elk van de tien nationaliteiten van reviewers die het vaakst voorkomen?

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

4. Hoeveel reviews zijn er per hotel (frequentietelling van hotels) in de dataset?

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
   
   Je merkt misschien dat het *aantal in de dataset* resultaat niet overeenkomt met de waarde in `Total_Number_of_Reviews`. Het is onduidelijk of deze waarde in de dataset het totale aantal reviews van het hotel weergeeft, waarvan er niet allemaal zijn verzameld, of dat er een andere berekening achter zit. `Total_Number_of_Reviews` wordt vanwege deze onduidelijkheid niet in het model gebruikt.

5. Hoewel er een `Average_Score` kolom is voor elk hotel in de dataset, kun je ook een gemiddelde score berekenen (door voor elk hotel het gemiddelde te nemen van alle reviewscores in de dataset). Voeg een nieuwe kolom toe aan je dataframe met als kolomkop `Calc_Average_Score` die het berekende gemiddelde bevat. Druk de kolommen af `Hotel_Name`, `Average_Score`, en `Calc_Average_Score`.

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

   Je vraagt je misschien ook af wat de `Average_Score` waarde betekent en waarom die soms afwijkt van de berekende gemiddelde score. Omdat we niet kunnen weten waarom sommige waarden overeenkomen en andere verschillen, is het in dit geval het veiligst om zelf het gemiddelde te berekenen op basis van de reviewscores die we hebben. De verschillen zijn doorgaans erg klein. Dit zijn de hotels met de grootste afwijking tussen het datasetgemiddelde en het berekende gemiddelde:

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

   Omdat slechts één hotel een verschil in score van meer dan 1 heeft, kunnen we dat verschil waarschijnlijk negeren en de berekende gemiddelde score gebruiken.

6. Bereken en druk af hoeveel rijen de kolom `Negative_Review` waarden van "No Negative" heeft 

7. Bereken en druk af hoeveel rijen de kolom `Positive_Review` waarden van "No Positive" heeft

8. Bereken en druk af hoeveel rijen de kolom `Positive_Review` waarden van "No Positive" heeft **en** `Negative_Review` waarden van "No Negative"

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

## Een andere manier

Je kunt items ook op een andere manier tellen, zonder lambda's, door sum te gebruiken om de rijen te tellen:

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

   Je hebt misschien gemerkt dat er 127 rijen zijn met zowel "No Negative" als "No Positive" als waarde voor de kolommen `Negative_Review` en `Positive_Review` respectievelijk. Dat betekent dat de reviewer het hotel een numerieke score heeft gegeven, maar geen positieve of negatieve review heeft geschreven. Gelukkig gaat het om een klein aantal rijen (127 van de 515738, oftewel 0,02%), dus dit zal ons model of onze resultaten waarschijnlijk niet in een bepaalde richting vertekenen. Je had misschien niet verwacht dat een dataset met reviews rijen zonder reviews zou bevatten, dus het is de moeite waard de gegevens te verkennen en zulke rijen op te sporen.

Nu je de dataset hebt verkend, ga je in de volgende les de gegevens filteren en sentimentanalyse toevoegen.

---
## 🚀 Uitdaging

Deze les laat, net als eerdere lessen, zien hoe belangrijk het is om je gegevens en hun eigenaardigheden goed te begrijpen voordat je bewerkingen uitvoert. Vooral gegevens op basis van tekst verdienen een zorgvuldige beoordeling. Duik in verschillende datasets met veel tekst en kijk of je zaken kunt ontdekken die voor vertekening of een scheef sentiment in een model kunnen zorgen. 

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Herhaling en zelfstudie

Volg [dit leertraject over NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) om hulpmiddelen te ontdekken die je kunt uitproberen bij het bouwen van modellen met veel spraak- en tekstgegevens.

## Opdracht 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->