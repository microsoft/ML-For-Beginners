# Analiza sentimenta recenzija hotela – obrada podataka

U ovom ćete odjeljku primijeniti tehnike iz prethodnih lekcija kako biste proveli eksplorativnu analizu velikog skupa podataka. Nakon što dobro upoznate korisnost različitih stupaca, naučit ćete: 

- kako ukloniti nepotrebne stupce
- kako izračunati nove podatke na temelju postojećih stupaca
- kako spremiti dobiveni skup podataka za upotrebu u završnom izazovu

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Uvod

Dosad ste naučili da se tekstualni podaci prilično razlikuju od numeričkih. Ako je tekst napisao ili izgovorio čovjek, može se analizirati kako bi se pronašli obrasci i učestalosti, sentiment i značenje. U ovoj ćete lekciji raditi na stvarnom skupu podataka sa stvarnim izazovom: **[515 tisuća recenzija hotela u Europi](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** i obuhvaća licencu [CC0: javna domena](https://creativecommons.org/publicdomain/zero/1.0/). Podaci su prikupljeni s javno dostupnih izvora na Booking.comu. Autor skupa podataka je Jiashen Liu.

### Priprema

Trebat će vam:

* mogućnost pokretanja bilježnica .ipynb s Pythonom 3
* pandas
* NLTK, [koji biste trebali instalirati lokalno](https://www.nltk.org/install.html)
* skup podataka dostupan na Kaggleu [515 tisuća recenzija hotela u Europi](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Nakon raspakiravanja zauzima oko 230 MB. Preuzmite ga u korijensku `/data` mapu povezanu s ovim lekcijama o NLP-u.

## Eksplorativna analiza podataka

U ovom se izazovu pretpostavlja da izrađujete bota za preporuku hotela koji upotrebljava analizu sentimenta i ocjene recenzija gostiju. Skup podataka koji ćete koristiti sadrži recenzije 1493 različita hotela u 6 gradova. 

Pomoću Pythona, skupa podataka s recenzijama hotela i NLTK-ove analize sentimenta možete doznati:

* Koje se riječi i izrazi najčešće upotrebljavaju u recenzijama?
* Jesu li službene *oznake* koje opisuju hotel povezane s ocjenama recenzija (npr. jesu li negativnije recenzije određenog hotela napisali  *obitelji s malom djecom* nego *samostalni putnici*, što bi možda značilo da je hotel prikladniji za *samostalne putnike*?)
* Slažu li se NLTK-ove ocjene sentimenta s brojčanim ocjenama recenzenata hotela?

#### Skup podataka

Istražimo skup podataka koji ste preuzeli i spremili lokalno. Otvorite datoteku u uređivaču kao što je VS Code ili čak u Excelu.

Zaglavlja u skupu podataka su sljedeća:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Oznake, days_since_review, geografska širina, geografska dužina*

Ovdje su grupirana na način koji bi mogao olakšati pregled: 
##### Stupci o hotelu

* `Hotel_Name`, `Hotel_Address`, `lat` (geografska širina), `lng` (geografska dužina)
  * Pomoću *lat* i *lng* mogli biste u Pythonu izraditi kartu s lokacijama hotela (možda označenima različitim bojama prema negativnim i pozitivnim recenzijama)
  * Hotel_Address nam očito nije od velike koristi pa ćemo ga vjerojatno zamijeniti nazivom države radi lakšeg sortiranja i pretraživanja

**Stupci s metapodacima o hotelu**

* `Average_Score`
  * Prema autoru skupa podataka, ovaj stupac prikazuje *prosječnu ocjenu hotela izračunatu na temelju najnovijeg komentara u posljednjih godinu dana*. Ovo se čini neobičnim načinom izračunavanja ocjene, ali riječ je o podacima prikupljenima s weba pa ih zasad možemo prihvatiti takvima kakvi jesu. 
  
  ✅ Možete li na temelju ostalih stupaca u ovim podacima smisliti drugi način izračunavanja prosječne ocjene?

* `Total_Number_of_Reviews`
  * Ukupan broj recenzija koje je ovaj hotel primio – nije jasno (bez pisanja koda) odnosi li se to na recenzije u skupu podataka.
* `Additional_Number_of_Scoring`
  * To znači da je dodijeljena ocjena recenzije, ali recenzent nije napisao pozitivnu ni negativnu recenziju

**Stupci s recenzijama**

- `Reviewer_Score`
  - Brojčana vrijednost s najviše jednom decimalom, između najmanje i najveće vrijednosti 2.5 i 10
  - Nije objašnjeno zašto je 2.5 najniža moguća ocjena
- `Negative_Review`
  - Ako recenzent nije ništa napisao, ovo polje sadržavat će vrijednost "**Nema negativnog**"
  - Imajte na umu da recenzent u stupac negativnih recenzija može upisati pozitivnu recenziju (npr. „u ovom hotelu nema ničeg lošeg”)
- `Review_Total_Negative_Word_Counts`
  - Veći broj negativnih riječi upućuje na nižu ocjenu (ako ne provjerimo sentiment)
- `Positive_Review`
  - Ako recenzent nije ništa napisao, ovo polje sadržavat će vrijednost "**Nema pozitivnog**"
  - Imajte na umu da recenzent u stupac pozitivnih recenzija može upisati negativnu recenziju (npr. „u ovom hotelu uopće nema ničeg dobrog”)
- `Review_Total_Positive_Word_Counts`
  - Veći broj pozitivnih riječi upućuje na višu ocjenu (ako ne provjerimo sentiment)
- `Review_Date` i `days_since_review`
  - Recenziji se može dodijeliti mjera svježine ili zastarjelosti (starije recenzije možda nisu toliko točne kao novije jer se promijenila uprava hotela, provedene su renovacije ili je dodan bazen itd.)
- `Tags`
  - To su kratki opisi koje recenzent može odabrati kako bi opisao vrstu gosta kojoj pripada (npr. samostalni putnik ili obitelj), vrstu sobe u kojoj je boravio, trajanje boravka i način slanja recenzije. 
  - Nažalost, upotreba ovih oznaka problematična je; u nastavku pogledajte odjeljak u kojem se raspravlja o njihovoj korisnosti

**Stupci o recenzentu**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - To bi mogao biti čimbenik u modelu za preporuke, primjerice ako biste mogli utvrditi da je vjerojatnije da će plodniji recenzenti s više stotina recenzija napisati negativnu, a ne pozitivnu recenziju. Međutim, recenzent pojedine recenzije nije označen jedinstvenom šifrom pa se ne može povezati sa skupom recenzija. Postoji 30 recenzenata koji imaju 100 ili više recenzija, ali teško je vidjeti kako bi to moglo pomoći modelu za preporuke.
- `Reviewer_Nationality`
  - Neki bi mogli pomisliti da su određene nacionalnosti sklonije pozitivnim ili negativnim recenzijama zbog nacionalnih sklonosti. Budite oprezni kad u svoje modele uključujete takva anegdotalna gledišta. To su nacionalni (a ponekad i rasni) stereotipi; svaki je recenzent pojedinac koji je napisao recenziju na temelju vlastitog iskustva. Na to iskustvo moglo je utjecati mnogo čimbenika, primjerice prethodni boravci u hotelima, prijeđena udaljenost i osobni temperament. Teško je opravdati pretpostavku da je nacionalnost razlog za ocjenu recenzije.

##### Primjeri

| Prosječna ocjena | Ukupan broj recenzija | Ocjena recenzenta | Negativna <br />recenzija                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pozitivna recenzija                 | Oznake                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Ovo trenutačno nije hotel, već gradilište. Od ranog jutra i cijeli dan bio sam izložen neprihvatljivoj buci od građevinskih radova, dok sam se odmarao nakon dugog putovanja i radio u sobi. Ljudi su cijeli dan radili, primjerice pneumatskim čekićima u susjednim sobama. Zatražio sam promjenu sobe, ali nije bilo dostupne tihe sobe. Da stvar bude gora, previše su mi naplatili. Odjavio sam se navečer jer sam morao krenuti vrlo rano zbog leta i dobio sam odgovarajući račun. Dan kasnije hotel mi je bez pristanka naplatio dodatni iznos, veći od rezervirane cijene. Ovo je užasno mjesto. Nemojte si zagorčavati život rezervacijom ovdje | Ništa. Užasno mjesto. Klonite ga se | Poslovno putovanje                                Par Standardna dvokrevetna soba  Boravak od 2 noći |

Kao što vidite, ovaj gost nije imao ugodan boravak u ovom hotelu. Hotel ima dobru prosječnu ocjenu 7.8 i 1945 recenzija, no ovaj mu je recenzent dao 2.5 i napisao 115 riječi o tome koliko je boravak bio negativan. Da nije napisao ništa u stupac Positive_Review pozitivnih recenzija, mogli biste zaključiti da nije bilo ničeg pozitivnog, no ipak je napisao 7 riječi upozorenja. Kad bismo samo brojali riječi, a ne uzimali u obzir njihovo značenje ili sentiment, mogli bismo steći iskrivljenu sliku namjere recenzenta. Zanimljivo je da je njegova ocjena 2.5 zbunjujuća jer, ako je boravak u tom hotelu bio toliko loš, zašto mu je uopće dodijelio bodove? Pažljivijim pregledom skupa podataka vidjet ćete da je najniža moguća ocjena 2.5, a ne 0. Najviša moguća ocjena je 10.

##### Oznake

Kao što je već spomenuto, na prvi pogled ideja o upotrebi `Tags` za kategorizaciju podataka ima smisla. Nažalost, te oznake nisu standardizirane, što znači da jedan hotel može imati mogućnosti kao što su *Jednokrevetna soba*, *Dvokrevetna soba s odvojenim krevetima*, i *Dvokrevetna soba*, dok se u sljedećem hotelu pojavljuju *Deluxe jednokrevetna soba*, *Klasična soba s velikim bračnim krevetom*, i *Executive soba s king size krevetom*. Moguće je da je riječ o istim stvarima, ali postoji toliko različitih varijanti da se nameće izbor:

1. Pokušati promijeniti sve izraze u jedinstveni standard, što je vrlo teško jer nije jasno kako bi pretvorba izgledala u svakom pojedinom slučaju (npr. *Klasična jednokrevetna soba* odgovara *jednokrevetnoj sobi* ali *Superior soba s velikim bračnim krevetom i pogledom na dvorišni vrt ili grad* mnogo je teže povezati)

1. Možemo primijeniti pristup NLP-a i mjeriti učestalost određenih izraza, kao što su *Samostalni putnik*, *Poslovni putnik*, ili *Obitelj s malom djecom* u opisu svakog hotela te to uzeti u obzir pri preporučivanju  

Oznake su obično (ali ne uvijek) jedno polje koje sadrži popis od 5 do 6 vrijednosti odvojenih zarezima, a odnose se na *vrstu putovanja*, *vrstu gostiju*, *vrstu sobe*, *broj noćenja*, i *vrstu uređaja s kojeg je poslana recenzija*. Međutim, budući da neki recenzenti ne popunjavaju svako polje (mogu ostaviti neko polje praznim), vrijednosti nisu uvijek istim redoslijedom.

Uzmimo za primjer *vrstu grupe*. U ovom polju postoji 1025 jedinstvenih mogućnosti u stupcu `Tags` , a nažalost samo se neke od njih odnose na grupu (neke se odnose na vrstu sobe itd.). Ako izdvojite samo one koje spominju obitelj, rezultati sadrže mnogo stavki tipa *obiteljska soba* . Ako uključite izraz *s*, tj. pretražujete vrijednosti koje sadrže *obitelj s* , rezultati su bolji: više od 80 000 od 515 000 rezultata sadrži izraz „obitelj s malom djecom” ili „obitelj sa starijom djecom”.

To znači da nam stupac s oznakama nije posve beskoristan, no trebat će nešto rada da bi postao koristan.

##### Prosječna ocjena hotela

U skupu podataka postoji nekoliko neobičnosti ili nepodudarnosti koje ne mogu objasniti, ali ovdje su prikazane kako biste bili svjesni njih dok izrađujete svoje modele. Ako otkrijete objašnjenje, javite nam u odjeljku za raspravu!

Skup podataka sadrži sljedeće stupce povezane s prosječnom ocjenom i brojem recenzija: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotel s najviše recenzija u ovom skupu podataka je *Britannia International Hotel Canary Wharf* s 4789 od ukupno 515 000 recenzija. No ako pogledamo vrijednost `Total_Number_of_Reviews` za ovaj hotel, ona iznosi 9086. Mogli biste zaključiti da postoji mnogo više ocjena bez recenzija, pa bismo možda trebali dodati vrijednost stupca `Additional_Number_of_Scoring` . Ta je vrijednost 2682, a kad je dodamo broju 4789, dobivamo 7471, što je i dalje za 1615 manje od `Total_Number_of_Reviews`. 

Ako pogledate stupce `Average_Score` , mogli biste zaključiti da je riječ o prosjeku recenzija u skupu podataka, ali opis na Kaggleu glasi "*Prosječna ocjena hotela izračunata na temelju najnovijeg komentara u posljednjih godinu dana*". To ne djeluje osobito korisno, no možemo izračunati vlastiti prosjek na temelju ocjena recenzija u skupu podataka. Ako kao primjer uzmemo isti hotel, navedena prosječna ocjena hotela iznosi 7.1, dok je izračunata ocjena (prosječna ocjena recenzenata *u* skupu podataka) 6.8. To je blizu, ali nije ista vrijednost, pa možemo samo nagađati da su recenzije s ocjenama `Additional_Number_of_Scoring` povećale prosjek na 7.1. Nažalost, bez mogućnosti provjere ili dokazivanja te tvrdnje teško je koristiti se tim vrijednostima ili im vjerovati `Average_Score`, `Additional_Number_of_Scoring` i `Total_Number_of_Reviews` kad se temelje na podacima koje nemamo ili se na njih odnose.

Stvari dodatno komplicira to što hotel s drugim najvećim brojem recenzija ima izračunatu prosječnu ocjenu 8.12, a vrijednost u skupu podataka `Average_Score` iznosi 8.1. Je li ta podudarnost točne ocjene slučajna ili se prvi hotel razlikuje? 

Budući da je moguće da su ti hoteli iznimke i da se možda većina vrijednosti podudara (ali se neke iz nekog razloga ne podudaraju) u sljedećem ćemo koraku napisati kratak program kako bismo istražili vrijednosti u skupu podataka i utvrdili kako ih ispravno upotrebljavati (ili ne upotrebljavati) .

> 🚨 Napomena za oprez
>
> Pri radu s ovim skupom podataka pisat ćete kod koji izračunava nešto iz teksta, a da ga pritom ne morate sami čitati ni analizirati. To je bit obrade prirodnog jezika (NLP): tumačenje značenja ili sentimenta bez potrebe da to učini čovjek. Međutim, moguće je da ćete pročitati neke negativne recenzije. Preporučujem vam da to ne činite jer ne morate. Neke su besmislene ili se odnose na nevažne negativne recenzije hotela, primjerice „Vrijeme nije bilo sjajno” — na nešto na što hotel, kao ni bilo tko drugi, ne može utjecati. No, neke recenzije imaju i mračnu stranu. Ponekad su negativne recenzije rasističke, seksističke ili diskriminirajuće prema starijim osobama. To je žalosno, ali može se očekivati u skupu podataka prikupljenom s javnog mrežnog mjesta. Neki recenzenti pišu recenzije koje bi vam mogle biti neukusne, neugodne ili uznemirujuće. Bolje je prepustiti kodu da izmjeri sentiment nego ih sami čitati i uzrujati se. Ipak, takve stvari piše manjina recenzenata, ali postoje. 

## Vježba – istraživanje podataka
### Učitajte podatke

Dosta je vizualnog pregledavanja podataka; sada ćete napisati kod i dobiti neke odgovore! U ovom se odjeljku upotrebljava biblioteka pandas. Vaš je prvi zadatak pobrinuti se da možete učitati i čitati CSV podatke. Biblioteka pandas ima brz učitavač CSV datoteka, a rezultat se smješta u podatkovni okvir, kao u prethodnim lekcijama. CSV datoteka koju učitavamo ima više od pola milijuna redaka, ali samo 17 stupaca. Pandas nudi mnogo moćnih načina rada s podatkovnim okvirom, uključujući mogućnost izvođenja operacija nad svakim retkom. 

Od ovog će dijela lekcije nadalje biti prikazani isječci koda, neka objašnjenja koda i rasprava o značenju rezultata. Upotrijebite priloženu datoteku _notebook.ipynb_ za svoj kod.

Započnimo učitavanjem podatkovne datoteke koju ćete upotrebljavati:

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

Sada kada su podaci učitani, možemo nad njima izvesti neke operacije. Ostavite ovaj kod na vrhu programa za sljedeći dio.

## Istražite podatke

U ovom su slučaju podaci već *očišćeni*, što znači da su spremni za rad i da ne sadrže znakove na drugim jezicima koji bi mogli zbuniti algoritme koji očekuju samo engleske znakove. 

✅ Možda ćete morati raditi s podacima koje je potrebno početno obraditi i oblikovati prije primjene tehnika NLP-a, no ovaj put to nije potrebno. Ako biste to morali učiniti, kako biste obradili znakove koji nisu na engleskom?

Odvojite trenutak da provjerite možete li nakon učitavanja podataka istražiti ih pomoću koda. Vrlo je lako poželjeti usredotočiti se na stupce `Negative_Review` i `Positive_Review` . Oni sadrže prirodni tekst koji će obraditi vaši algoritmi za NLP. No, pričekajte!! Prije nego što prijeđete na NLP i sentiment, slijedite kod u nastavku da biste provjerili podudaraju li se vrijednosti navedene u skupu podataka s vrijednostima koje izračunate pomoću pandasa.

## Operacije nad podatkovnim okvirom

Prvi je zadatak u ovoj lekciji provjeriti jesu li sljedeće tvrdnje točne tako da napišete kod koji pregledava podatkovni okvir (bez njegove izmjene).

> Kao i kod mnogih programerskih zadataka, postoji nekoliko načina da to učinite, ali dobar je savjet odabrati najjednostavniji i najlakši način, osobito ako će vam tako biti lakše razumjeti kod kad mu se vratite u budućnosti. Za podatkovne okvire postoji sveobuhvatan API koji često nudi učinkovit način za ono što želite učiniti.

Sljedeća pitanja smatrajte programerskim zadacima i pokušajte na njih odgovoriti bez gledanja rješenja. 

1. Ispišite *shape* podatkovnog okvira koji ste upravo učitali (shape označava broj redaka i stupaca)
2. Izračunajte broj pojavljivanja nacionalnosti recenzenata:
   1. Koliko različitih vrijednosti ima stupac `Reviewer_Nationality` i koje su to vrijednosti?
   2. Koja je nacionalnost recenzenata najčešća u skupu podataka (ispišite zemlju i broj recenzija)?
   3. Kojih je sljedećih 10 najčešćih nacionalnosti i koliko se puta pojavljuju?
3. Koji je hotel imao najviše recenzija za svaku od 10 najčešćih nacionalnosti recenzenata?
4. Koliko recenzija ima svaki hotel (broj pojavljivanja hotela) u skupu podataka?
5. Iako postoji stupac `Average_Score` za svaki hotel u skupu podataka, možete izračunati i prosječnu ocjenu (tako da izračunate prosjek svih ocjena recenzenata u skupu podataka za svaki hotel). Dodajte novi stupac u podatkovni okvir sa zaglavljem stupca `Calc_Average_Score` koji sadrži izračunani prosjek. 
6. Imaju li neki hoteli istu vrijednost (zaokruženu na jedno decimalno mjesto) `Average_Score` i `Calc_Average_Score`?
   1. Pokušajte napisati funkciju u Pythonu koja kao argument prima Series (redak) te uspoređuje vrijednosti i ispisuje poruku kad se ne podudaraju. Zatim upotrijebite metodu `.apply()` za obradu svakog retka pomoću te funkcije.
7. Izračunajte i ispišite koliko redaka ima stupac `Negative_Review` s vrijednošću „No Negative” 
8. Izračunajte i ispišite koliko redaka ima stupac `Positive_Review` s vrijednošću „No Positive”
9. Izračunajte i ispišite koliko redaka ima stupac `Positive_Review` s vrijednošću „No Positive” **i** `Negative_Review` s vrijednošću „No Negative”
### Rješenja koda

1. Ispišite *shape* podatkovnog okvira koji ste upravo učitali (shape označava broj redaka i stupaca)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Izračunajte broj pojavljivanja nacionalnosti recenzenata:

   1. Koliko različitih vrijednosti ima stupac `Reviewer_Nationality` i koje su to vrijednosti?
   2. Koja je nacionalnost recenzenata najčešća u skupu podataka (ispišite zemlju i broj recenzija)?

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

   3. Kojih je sljedećih 10 najčešćih nacionalnosti i koliko se puta pojavljuju?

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

3. Koji je hotel imao najviše recenzija za svaku od 10 najčešćih nacionalnosti recenzenata?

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

4. Koliko recenzija ima svaki hotel (broj pojavljivanja hotela) u skupu podataka?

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
   
   Možda ćete primijetiti da se broj *izbrojen u skupu podataka* ne podudara s vrijednošću u `Total_Number_of_Reviews`. Nije jasno označava li ta vrijednost u skupu podataka ukupan broj recenzija hotela, od kojih nisu sve prikupljene, ili neku drugu vrstu izračuna. `Total_Number_of_Reviews` Zbog te nejasnoće ne upotrebljava se u modelu.

5. Iako postoji stupac `Average_Score` za svaki hotel u skupu podataka, možete izračunati i prosječnu ocjenu (tako da izračunate prosjek svih ocjena recenzenata u skupu podataka za svaki hotel). Dodajte novi stupac u podatkovni okvir sa zaglavljem stupca `Calc_Average_Score` koji sadrži izračunani prosjek. Ispišite stupce `Hotel_Name`, `Average_Score`i `Calc_Average_Score`.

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

   Možda se pitate i za vrijednost `Average_Score` te zašto se ponekad razlikuje od izračunane prosječne ocjene. Budući da ne možemo znati zašto se neke vrijednosti podudaraju, a druge se razlikuju, najsigurnije je u ovom slučaju upotrijebiti ocjene recenzija koje imamo i sami izračunati prosjek. Ipak, razlike su obično vrlo male. U nastavku su hoteli s najvećim odstupanjem između prosjeka iz skupa podataka i izračunanog prosjeka:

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

   Budući da samo jedan hotel ima razliku u ocjeni veću od 1, vjerojatno možemo zanemariti razliku i upotrijebiti izračunanu prosječnu ocjenu.

6. Izračunajte i ispišite koliko redaka ima stupac `Negative_Review` s vrijednošću „No Negative” 

7. Izračunajte i ispišite koliko redaka ima stupac `Positive_Review` s vrijednošću „No Positive”

8. Izračunajte i ispišite koliko redaka ima stupac `Positive_Review` s vrijednošću „No Positive” **i** `Negative_Review` s vrijednošću „No Negative”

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

## Drugi način

Drugi način jest prebrojiti stavke bez lambdi i upotrijebiti sum za prebrojavanje redaka:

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

   Možda ste primijetili da 127 redaka ima vrijednosti „No Negative” i „No Positive” u stupcima `Negative_Review` i `Positive_Review` redom. To znači da je recenzent dodijelio hotelu brojčanu ocjenu, ali nije napisao ni pozitivnu ni negativnu recenziju. Srećom, riječ je o malom broju redaka (127 od ukupno 515738, odnosno 0,02 %), pa vjerojatno neće iskriviti naš model ni rezultate ni u kojem određenom smjeru. Ipak, možda niste očekivali da će skup podataka s recenzijama sadržavati retke bez recenzija, stoga vrijedi istražiti podatke i pronaći takve retke.

Sada kada ste istražili skup podataka, u sljedećoj ćete lekciji filtrirati podatke i dodati analizu sentimenta.

---
## 🚀 Izazov

Ova lekcija pokazuje, kao i prethodne lekcije, koliko je važno kritički razumjeti svoje podatke i njihove posebnosti prije nego što nad njima provedete operacije. Podaci temeljeni na tekstu zahtijevaju osobito pažljivo ispitivanje. Istražite razne skupove podataka s mnogo teksta i pokušajte otkriti što bi moglo unijeti pristranost ili iskriviti sentiment u modelu. 

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Ponavljanje i samostalno učenje

Prođite [ovaj plan učenja o NLP-u](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) kako biste otkrili alate koje možete isprobati pri izradi modela za govor i tekst.

## Zadatak 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->