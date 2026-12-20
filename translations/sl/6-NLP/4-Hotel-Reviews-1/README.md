# Analiza sentimenta na podlagi hotelskih ocen – obdelava podatkov

V tem razdelku boste uporabili tehnike iz prejšnjih lekcij za raziskovalno analizo velikega nabora podatkov. Ko boste dobro razumeli uporabnost različnih stolpcev, se boste naučili: 

- kako odstraniti nepotrebne stolpce
- kako iz obstoječih stolpcev izračunati nove podatke
- kako shraniti nastali nabor podatkov za uporabo pri zaključnem izzivu

## [Kviz pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Uvod

Doslej ste se naučili, da se besedilni podatki precej razlikujejo od številskih podatkov. Če je besedilo napisal ali izgovoril človek, ga lahko analiziramo, da poiščemo vzorce in pogostost pojavitev ter ugotovimo sentiment in pomen. V tej lekciji boste spoznali resničen nabor podatkov z resničnim izzivom: **[515K hotelskih ocen v Evropi](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** in vključuje licenco [CC0: javna domena](https://creativecommons.org/publicdomain/zero/1.0/). Podatki so bili pridobljeni iz javnih virov na Booking.com. Ustvarjalec nabora podatkov je Jiashen Liu.

### Priprava

Potrebovali boste:

* možnost zaganjanja zvezkov .ipynb z uporabo Pythona 3
* pandas
* NLTK, [ki ga namestite lokalno](https://www.nltk.org/install.html)
* nabor podatkov, ki je na voljo na Kaggle [515K hotelskih ocen v Evropi](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Razpakiran obsega približno 230 MB. Prenesite ga v korensko `/data` mapo, povezano s temi lekcijami NLP.

## Raziskovalna analiza podatkov

Ta izziv predpostavlja, da gradite hotelskega priporočilnega robota, ki uporablja analizo sentimenta in ocene gostov. Nabor podatkov, ki ga boste uporabili, vključuje ocene 1493 različnih hotelov v 6 mestih. 

Z uporabo Pythona, nabora hotelskih ocen in analize sentimenta v NLTK lahko ugotovite:

* Katere besede in besedne zveze se v ocenah pojavljajo najpogosteje?
* Ali uradne *oznake* za opis hotela sovpadajo z ocenami gostov (npr. ali je za določen hotel več negativnih ocen s strani  *družin z majhnimi otroki* kot s strani *samostojnih popotnikov*, kar morda nakazuje, da je hotel primernejši za *samostojne popotnike*?)
* Ali se ocene sentimenta NLTK »ujemajo« s številčno oceno hotelskega gosta?

#### Nabor podatkov

Raziščimo nabor podatkov, ki ste ga prenesli in shranili lokalno. Odprite datoteko v urejevalniku, kot sta VS Code ali celo Excel.

Glave v naboru podatkov so:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Tukaj so združene na način, ki jih bo morda lažje pregledati: 
##### Stolpci hotela

* `Hotel_Name`, `Hotel_Address`, `lat` (zemljepisna širina), `lng` (zemljepisna dolžina)
  * Z uporabo *lat* in *lng* bi lahko s Pythonom izrisali zemljevid lokacij hotelov (morda z barvami, ki označujejo negativne in pozitivne ocene)
  * Hotel_Address nam očitno ne koristi, zato ga bomo verjetno nadomestili z državo, da bo razvrščanje in iskanje lažje

**Stolpci z metapodatki o hotelu**

* `Average_Score`
  * Po navedbah ustvarjalca nabora podatkov je ta stolpec *povprečna ocena hotela, izračunana na podlagi najnovejšega komentarja v zadnjem letu*. To se zdi nenavaden način izračunavanja ocene, vendar so to pridobljeni podatki, zato jih za zdaj lahko vzamemo za dobro. 
  
  ✅ Ali lahko na podlagi drugih stolpcev v teh podatkih predlagate drug način za izračun povprečne ocene?

* `Total_Number_of_Reviews`
  * Skupno število ocen, ki jih je prejel ta hotel – ni jasno, (ne da bi napisali nekaj kode,) ali se to nanaša na ocene v naboru podatkov.
* `Additional_Number_of_Scoring`
  * To pomeni, da je bila podana ocena, vendar ocenjevalec ni napisal pozitivne ali negativne ocene

**Stolpci z ocenami**

- `Reviewer_Score`
  - To je številska vrednost z največ enim decimalnim mestom med najmanjšo in največjo vrednostjo 2.5 in 10
  - Ni pojasnjeno, zakaj je najnižja možna ocena 2.5
- `Negative_Review`
  - Če ocenjevalec ni napisal ničesar, bo v tem polju zapisano "**Ni negativne ocene**"
  - Upoštevajte, da lahko ocenjevalec v stolpec za negativno oceno napiše pozitivno oceno (npr. »v tem hotelu ni nič slabega«)
- `Review_Total_Negative_Word_Counts`
  - Večje število negativnih besed pomeni nižjo oceno (če ne preverimo sentimenta)
- `Positive_Review`
  - Če ocenjevalec ni napisal ničesar, bo v tem polju zapisano "**Ni pozitivne ocene**"
  - Upoštevajte, da lahko ocenjevalec v stolpec za pozitivno oceno napiše negativno oceno (npr. »v tem hotelu sploh ni nič dobrega«)
- `Review_Total_Positive_Word_Counts`
  - Večje število pozitivnih besed pomeni višjo oceno (če ne preverimo sentimenta)
- `Review_Date` in `days_since_review`
  - Za oceno svežine oziroma zastarelosti ocene bi lahko uporabili merilo (starejše ocene morda niso tako točne kot novejše, ker se je lahko zamenjalo vodstvo hotela, izvedla prenova ali dodal bazen itd.)
- `Tags`
  - To so kratki opisi, ki jih lahko ocenjevalec izbere za navedbo vrste gosta, ki mu pripada (npr. samostojni gost ali družina), vrste sobe, dolžine bivanja in načina oddaje ocene. 
  - Žal je uporaba teh oznak problematična; spodaj si oglejte razdelek, ki obravnava njihovo uporabnost

**Stolpci ocenjevalca**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - To bi lahko bil dejavnik v priporočilnem modelu, če bi na primer lahko ugotovili, da je večja verjetnost, da bodo ocenjevalci z več sto ocenami podali negativno kot pozitivno oceno. Vendar ocenjevalec posamezne ocene ni označen z enolično kodo, zato ga ni mogoče povezati z naborom ocen. 30 ocenjevalcev je podalo 100 ali več ocen, vendar je težko videti, kako bi to lahko pomagalo priporočilnemu modelu.
- `Reviewer_Nationality`
  - Nekateri morda menijo, da določene narodnosti pogosteje podajo pozitivno ali negativno oceno zaradi narodne naravnanosti. Bodite previdni, ko takšne anekdotične predstave vgrajujete v svoje modele. To so narodnostni (in včasih rasni) stereotipi, vsak ocenjevalec pa je posameznik, ki je oceno napisal na podlagi svojih izkušenj. Na izkušnjo so lahko vplivali številni dejavniki, na primer prejšnja bivanja v hotelih, prepotovana razdalja in osebni značaj. Težko je upravičiti trditev, da je bila narodnost razlog za določeno oceno.

##### Primeri

| Povprečna ocena | Skupno število ocen | Ocena ocenjevalca | Negativna <br />ocena                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pozitivna ocena                 | Oznake                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Trenutno to ni hotel, temveč gradbišče. Od zgodnjega jutra in ves dan so me med počitkom po dolgem potovanju ter delom v sobi terorizirali z nesprejemljivim hrupom zaradi gradnje. Ljudje so ves dan delali, na primer z udarnimi kladivi v sosednjih sobah. Prosil sem za zamenjavo sobe, vendar ni bilo na voljo nobene tihe sobe. Da bi bilo še slabše, so mi zaračunali preveč. Odjavil sem se zvečer, saj sem moral na zelo zgodnji let, in prejel ustrezen račun. Dan pozneje mi je hotel brez mojega dovoljenja zaračunal še dodaten znesek, ki je presegal rezervirano ceno. Grozen kraj. Ne kaznujte se z rezervacijo tukaj. | Nič. Grozen kraj. Izogibajte se mu. | Službeno potovanje                                Par Standardna dvoposteljna soba  Bivanje 2 noči |

Kot vidite, ta gost v hotelu ni preživel prijetnega bivanja. Hotel ima dobro povprečno oceno 7.8 in 1945 ocen, toda ta ocenjevalec mu je dal 2.5 in napisal 115 besed o tem, kako slabo je bilo njegovo bivanje. Če v stolpec Positive_Review ni napisal ničesar, bi lahko sklepali, da ni bilo nič pozitivnega, a je vendarle napisal 7 opozorilnih besed. Če bi šteli samo besede in ne njihovega pomena oziroma sentimenta, bi lahko napačno razumeli namero ocenjevalca. Nenavadno je, da je njegova ocena 2.5 zavajajoča, saj se lahko vprašamo, zakaj je hotelu sploh dal kaj točk, če je bilo bivanje tako slabo. Če natančno raziščete nabor podatkov, boste videli, da je najnižja možna ocena 2.5 in ne 0. Najvišja možna ocena je 10.

##### Oznake

Kot je bilo omenjeno zgoraj, se na prvi pogled zdi zamisel o uporabi `Tags` za razvrščanje podatkov smiselna. Žal te oznake niso standardizirane, kar pomeni, da so lahko možnosti za posamezen hotel *Enoposteljna soba*, *Dvoposteljna soba z ločenima posteljama*, in *Dvoposteljna soba*, pri naslednjem hotelu pa *Enoposteljna soba Deluxe*, *Klasična soba Queen*, in *Soba Executive King*. Morda gre za iste stvari, vendar je različic toliko, da se je treba odločiti med:

1. poskusom pretvorbe vseh izrazov v enoten standard, kar je zelo težko, saj ni jasno, kako bi bilo treba v posameznem primeru izvesti pretvorbo (npr. *Klasična enoposteljna soba* se preslika v *Enoposteljna soba* toda *Nadstandardna soba Queen z vrtom na dvorišču ali pogledom na mesto* se veliko težje preslika)

1. Uporabimo lahko pristop NLP in izmerimo pogostost nekaterih izrazov, kot sta *Samostojni gost*, *Službeni potnik*, ali *Družina z majhnimi otroki* za vsak hotel in to upoštevamo pri priporočilu  

Oznake so običajno (vendar ne vedno) eno polje s seznamom od 5 do 6 z vejicami ločenih vrednosti, ki ustrezajo *vrsti potovanja*, *vrsti gostov*, *vrsti sobe*, *številu nočitev*, in *vrsti naprave, s katero je bila oddana ocena*. Ker pa nekateri ocenjevalci ne izpolnijo vseh polj, (lahko katero pustijo prazno), zato vrednosti niso vedno v enakem vrstnem redu.

Za primer vzemimo *vrsto skupine*. V tem polju je 1025 različnih možnosti v `Tags` stolpcu, žal pa se le nekatere nanašajo na skupino (nekatere pa na primer označujejo vrsto sobe.). Če filtrirate samo rezultate, ki omenjajo družino, jih je veliko *vrsta soba za družino* . Če vključite izraz *z*, tj. štejete vrednosti *Družina z* , so rezultati boljši: več kot 80.000 od 515.000 rezultatov vsebuje izraz »Družina z majhnimi otroki« ali »Družina z večjimi otroki«.

To pomeni, da nam stolpec z oznakami ni povsem neuporaben, vendar bo potrebno nekaj dela, da bo postal uporaben.

##### Povprečna ocena hotela

V naboru podatkov je več nenavadnosti ali neskladij, ki jih ne znam pojasniti, vendar jih prikazujem, da boste zanje vedeli pri izdelavi svojih modelov. Če jih boste znali pojasniti, nam to sporočite v razpravi!

Nabor podatkov vsebuje naslednje stolpce, povezane s povprečno oceno in številom ocen: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Edini hotel z največ ocenami v tem naboru podatkov je *Britannia International Hotel Canary Wharf* s 4789 ocenami od skupno 515.000. Če pa pogledamo vrednost `Total_Number_of_Reviews` za ta hotel, je ta 9086. Lahko bi sklepali, da obstaja še veliko ocen brez besedilnih mnenj, zato bi morda morali prišteti vrednost iz stolpca `Additional_Number_of_Scoring` . Ta vrednost je 2682, in če jo prištejemo k 4789, dobimo 7471, kar je še vedno 1615 manj od `Total_Number_of_Reviews`. 

Če pogledate `Average_Score` stolpce, bi lahko sklepali, da gre za povprečje ocen v naboru podatkov, vendar je v opisu na Kaggle navedeno "*Povprečna ocena hotela, izračunana na podlagi najnovejšega komentarja v zadnjem letu*". To se ne zdi posebej uporabno, lahko pa izračunamo lastno povprečje na podlagi ocen v naboru podatkov. Vzemimo isti hotel za primer: povprečna ocena hotela je navedena kot 7.1, izračunana ocena (povprečna ocena ocenjevalcev *v* naboru podatkov) pa je 6.8. To je blizu, vendar ne enako, in lahko le ugibamo, da so ocene v `Additional_Number_of_Scoring` povečale povprečje na 7.1. Ker te trditve ni mogoče preveriti ali dokazati, je žal težko uporabiti vrednosti ali jim zaupati `Average_Score`, `Additional_Number_of_Scoring` in `Total_Number_of_Reviews` kadar temeljijo na podatkih, ki jih nimamo, ali se nanje nanašajo.

Zadeve še dodatno zaplete to, da ima hotel z drugim največjim številom ocen izračunano povprečno oceno 8.12, nabor podatkov pa navaja `Average_Score` 8.1. Je ta pravilna ocena zgolj naključje ali pa gre pri prvem hotelu za neskladje? 

Če predpostavimo, da je ta hotel osamelec in da se večina vrednosti ujema, (nekatere pa se iz nekega razloga ne,) bomo v naslednjem koraku napisali kratek program, s katerim bomo raziskali vrednosti v naboru podatkov in določili, kako jih pravilno uporabiti (oziroma ne uporabiti) .

> 🚨 Opozorilo
>
> Pri delu s tem naborom podatkov boste napisali kodo, ki izračuna nekaj na podlagi besedila, ne da bi vam bilo treba besedilo prebrati ali analizirati. To je bistvo NLP-ja: razlaga pomena ali razpoloženja, ne da bi to moral početi človek. Vendar je mogoče, da boste prebrali nekaj negativnih ocen. Pozivam vas, da jih ne berete, saj vam tega ni treba. Nekatere so neumne ali pa gre za nepomembne negativne ocene hotelov, na primer »Vreme ni bilo najboljše« — na kar hotel, pa tudi kdorkoli drug, ne more vplivati. Toda nekatere ocene imajo tudi temno plat. Negativne ocene so včasih rasistične, seksistične ali starostno diskriminatorne. To je žalostno, a pričakovano pri naboru podatkov, pridobljenem s spletnim mestom, dostopnim javnosti. Nekateri ocenjevalci napišejo ocene, ki bi se vam zdele neokusne, neprijetne ali vznemirjajoče. Bolje je, da razpoloženje izmeri koda, kot da jih berete sami in se ob tem vznemirite. Kljub temu takšne stvari piše manjšina ocenjevalcev, vendar obstajajo. 

## Vaja – raziskovanje podatkov
### Naložite podatke

Dovolj je bilo vizualnega pregledovanja podatkov; zdaj boste napisali nekaj kode in poiskali odgovore! V tem razdelku uporabljamo knjižnico pandas. Vaša prva naloga je, da se prepričate, da lahko naložite in preberete podatke CSV. Knjižnica pandas ima hiter nalagalnik CSV, rezultat pa je shranjen v podatkovnem okviru, kot v prejšnjih lekcijah. Datoteka CSV, ki jo nalagamo, ima več kot pol milijona vrstic, vendar le 17 stolpcev. Pandas omogoča veliko zmogljivih načinov za delo s podatkovnim okvirom, vključno z možnostjo izvajanja operacij v vsaki vrstici. 

Od tu naprej bodo v tej lekciji na voljo delčki kode, nekaj razlag kode in razprava o pomenu rezultatov. Za svojo kodo uporabite priloženo datoteko _notebook.ipynb_ .

Začnimo z nalaganjem podatkovne datoteke, ki jo boste uporabljali:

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

Zdaj, ko so podatki naloženi, lahko z njimi izvedemo nekaj operacij. To kodo ohranite na vrhu programa za naslednji del.

## Raziščite podatke

V tem primeru so podatki že *očiščeni*, kar pomeni, da so pripravljeni za obdelavo in ne vsebujejo znakov v drugih jezikih, ki bi lahko povzročili težave algoritmom, ki pričakujejo samo angleške znake. 

✅ Morda boste morali delati s podatki, ki jih je treba najprej nekoliko obdelati in oblikovati, preden uporabite tehnike NLP, vendar tokrat ne. Če bi morali to storiti, kako bi ravnali z neangleškimi znaki?

Vzemite si trenutek in se prepričajte, da lahko po nalaganju podatke raziskujete s kodo. Zelo hitro se lahko zgodi, da se osredotočite na `Negative_Review` in `Positive_Review` stolpca. V njiju je naravno besedilo, ki ga bodo obdelali vaši algoritmi NLP. Toda počakajte! Preden se lotite NLP-ja in analize razpoloženja, uporabite spodnjo kodo, da preverite, ali se vrednosti v naboru podatkov ujemajo z vrednostmi, ki jih izračunate s pandasom.

## Operacije s podatkovnimi okviri

Prva naloga v tej lekciji je preveriti, ali so naslednje trditve pravilne, tako da napišete kodo, ki pregleda podatkovni okvir (ne da bi ga spreminjala).

> Tako kot pri mnogih programerskih nalogah obstaja več načinov, kako jih opraviti, vendar je dobro, da izberete čim preprostejši način, zlasti če boste kodo v prihodnosti lažje razumeli, ko se boste vrnili k njej. Podatkovni okviri imajo obsežen API, ki pogosto omogoča učinkovito izvedbo želenega.

Naslednja vprašanja obravnavajte kot programerske naloge in poskusite nanje odgovoriti, ne da bi pogledali rešitev. 

1. Izpišite *obliko* pravkar naloženega podatkovnega okvira (oblika pomeni število vrstic in stolpcev)
2. Izračunajte število pojavitev državljanstev ocenjevalcev:
   1. Koliko različnih vrednosti je v stolpcu `Reviewer_Nationality` in katere so?
   2. Katero državljanstvo ocenjevalcev je v naboru podatkov najpogostejše (izpišite državo in število ocen)?
   3. Katerih je naslednjih 10 najpogostejših državljanstev in kolikokrat se pojavijo?
3. Kateri hotel je imel največ ocen za vsako od 10 najpogostejših državljanstev ocenjevalcev?
4. Koliko ocen je za vsak hotel (število pojavitev hotela) v naboru podatkov?
5. Čeprav obstaja `Average_Score` stolpec za vsak hotel v naboru podatkov, lahko izračunate tudi povprečno oceno (tako, da za vsak hotel izračunate povprečje vseh ocen ocenjevalcev v naboru podatkov). Dodajte nov stolpec v podatkovni okvir z glavo stolpca `Calc_Average_Score` v katerem bo izračunano povprečje. 
6. Ali imajo kateri hoteli enako (zaokroženo na eno decimalno mesto) `Average_Score` in `Calc_Average_Score`?
   1. Poskusite napisati funkcijo Python, ki kot argument sprejme objekt Series (vrstico) in primerja vrednosti ter izpiše sporočilo, kadar se vrednosti ne ujemajo. Nato uporabite metodo `.apply()` za obdelavo vsake vrstice s funkcijo.
7. Izračunajte in izpišite, koliko vrstic ima v stolpcu `Negative_Review` vrednosti »No Negative« 
8. Izračunajte in izpišite, koliko vrstic ima v stolpcu `Positive_Review` vrednosti »No Positive«
9. Izračunajte in izpišite, koliko vrstic ima v stolpcu `Positive_Review` vrednosti »No Positive« **in** `Negative_Review` vrednosti »No Negative«
### Rešitve kode

1. Izpišite *obliko* pravkar naloženega podatkovnega okvira (oblika pomeni število vrstic in stolpcev)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Izračunajte število pojavitev državljanstev ocenjevalcev:

   1. Koliko različnih vrednosti je v stolpcu `Reviewer_Nationality` in katere so?
   2. Katero državljanstvo ocenjevalcev je v naboru podatkov najpogostejše (izpišite državo in število ocen)?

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

   3. Katerih je naslednjih 10 najpogostejših državljanstev in kolikokrat se pojavijo?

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

3. Kateri hotel je imel največ ocen za vsako od 10 najpogostejših državljanstev ocenjevalcev?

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

4. Koliko ocen je za vsak hotel (število pojavitev hotela) v naboru podatkov?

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
   
   Morda boste opazili, da se *število, prešteto v naboru podatkov* ne ujema z vrednostjo v `Total_Number_of_Reviews`. Ni jasno, ali je ta vrednost v naboru podatkov predstavljala skupno število ocen hotela, vendar niso bile pridobljene vse, ali pa je bila izračunana kako drugače. `Total_Number_of_Reviews` Zaradi te nejasnosti se v modelu ne uporablja.

5. Čeprav obstaja `Average_Score` stolpec za vsak hotel v naboru podatkov, lahko izračunate tudi povprečno oceno (tako, da za vsak hotel izračunate povprečje vseh ocen ocenjevalcev v naboru podatkov). Dodajte nov stolpec v podatkovni okvir z glavo stolpca `Calc_Average_Score` v katerem bo izračunano povprečje. Izpišite stolpce `Hotel_Name`, `Average_Score`, in `Calc_Average_Score`.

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

   Morda se sprašujete tudi o vrednosti `Average_Score` in zakaj se včasih razlikuje od izračunane povprečne ocene. Ker ne moremo vedeti, zakaj se nekatere vrednosti ujemajo, druge pa se razlikujejo, je v tem primeru najvarneje, da povprečje izračunamo sami na podlagi ocen, ki jih imamo. Razlike so običajno zelo majhne; tukaj so hoteli z največjim odstopanjem med povprečjem v naboru podatkov in izračunanim povprečjem:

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

   Ker ima samo en hotel razliko v oceni, večjo od 1, lahko to razliko verjetno prezremo in uporabimo izračunano povprečno oceno.

6. Izračunajte in izpišite, koliko vrstic ima v stolpcu `Negative_Review` vrednosti »No Negative« 

7. Izračunajte in izpišite, koliko vrstic ima v stolpcu `Positive_Review` vrednosti »No Positive«

8. Izračunajte in izpišite, koliko vrstic ima v stolpcu `Positive_Review` vrednosti »No Positive« **in** `Negative_Review` vrednosti »No Negative«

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

## Še en način

Elemente lahko preštejete tudi brez lambd, tako da uporabite sum za štetje vrstic:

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

   Morda ste opazili, da je 127 vrstic, v katerih imata stolpca vrednosti »No Negative« in »No Positive« `Negative_Review` oziroma `Positive_Review` To pomeni, da je ocenjevalec hotelu dodelil številčno oceno, vendar ni napisal ne pozitivne ne negativne ocene. Na srečo je teh vrstic malo (127 od 515738 oziroma 0,02 %), zato verjetno ne bodo vplivale na naš model ali rezultate v nobeno posebno smer. Morda pa niste pričakovali, da bo nabor ocen vseboval vrstice brez ocen, zato je vredno raziskati podatke in poiskati takšne vrstice.

Zdaj, ko ste raziskali nabor podatkov, boste v naslednji lekciji podatke filtrirali in dodali analizo razpoloženja.

---
## 🚀Izziv

Ta lekcija, tako kot prejšnje, prikazuje, kako izjemno pomembno je razumeti podatke in njihove posebnosti, preden jih obdelujete. Zlasti besedilne podatke je treba natančno pregledati. Preglejte različne nabore podatkov z veliko besedila in poskusite odkriti področja, ki bi lahko v model vnesla pristranskost ali izkrivila njegovo analizo razpoloženja. 

## [Kviz po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Pregled in samostojno učenje

Opravite [to učno pot o NLP-ju](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) in odkrijte orodja, ki jih lahko preizkusite pri izdelavi modelov za govor in besedila.

## Naloga 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->