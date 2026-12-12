# Analiza sentimentului recenziilor hoteliere – prelucrarea datelor

În această secțiune vei folosi tehnicile din lecțiile anterioare pentru a face o analiză exploratorie a unui set mare de date. După ce vei înțelege bine utilitatea diferitelor coloane, vei învăța: 

- cum să elimini coloanele inutile
- cum să calculezi date noi pe baza coloanelor existente
- cum să salvezi setul de date rezultat pentru a-l folosi în provocarea finală

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introducere

Până acum ai învățat că datele textuale sunt foarte diferite de cele numerice. Dacă textul a fost scris sau rostit de o persoană, îl poți analiza pentru a găsi tipare și frecvențe, sentiment și semnificație. În această lecție vei lucra cu un set real de date și o provocare reală: **[515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** și include o [licență CC0: domeniu public](https://creativecommons.org/publicdomain/zero/1.0/). A fost extras din surse publice de pe Booking.com. Creatorul setului de date este Jiashen Liu.

### Pregătire

Vei avea nevoie de:

* Posibilitatea de a rula notebook-uri .ipynb folosind Python 3
* pandas
* NLTK, [pe care ar trebui să-l instalezi local](https://www.nltk.org/install.html)
* Setul de date disponibil pe Kaggle [515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Are aproximativ 230 MB dezarhivat. Descarcă-l în directorul rădăcină `/data` asociat acestor lecții despre NLP.

## Analiza exploratorie a datelor

Această provocare presupune că construiești un bot de recomandare a hotelurilor folosind analiza sentimentului și scorurile recenziilor oaspeților. Setul de date pe care îl vei folosi include recenzii pentru 1493 de hoteluri diferite din 6 orașe. 

Folosind Python, un set de date cu recenzii hoteliere și analiza sentimentului din NLTK, ai putea afla:

* Care sunt cele mai frecvent utilizate cuvinte și expresii din recenzii?
* etichetele oficiale *etichete* care descriu un hotel se corelează cu scorurile recenziilor (de exemplu, recenziile mai negative pentru un anumit hotel sunt de la  *Familii cu copii mici* decât de la *Călători singuri*, poate indicând că este mai potrivit pentru *Călători singuri*?)
* Scorurile de sentiment NLTK „sunt de acord” cu scorul numeric acordat de recenzentul hotelului?

#### Setul de date

Să explorăm setul de date pe care l-ai descărcat și salvat local. Deschide fișierul într-un editor precum VS Code sau chiar Excel.

Antetele din setul de date sunt următoarele:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Iată-le grupate într-un mod care ar putea fi mai ușor de examinat: 
##### Coloanele hotelului

* `Hotel_Name`, `Hotel_Address`, `lat` (latitudine), `lng` (longitudine)
  * Folosind *lat* și *lng* ai putea crea cu Python o hartă care să arate amplasarea hotelurilor (eventual codificată prin culori pentru recenziile negative și pozitive)
  * Hotel_Address Hotel_Address nu pare să ne fie utilă și probabil o vom înlocui cu o țară, pentru a facilita sortarea și căutarea

**Coloane cu metadatele hotelului**

* `Average_Score`
  * Potrivit creatorului setului de date, această coloană reprezintă *Scorul mediu al hotelului, calculat pe baza celui mai recent comentariu din ultimul an*. Pare o modalitate neobișnuită de a calcula scorul, dar acestea sunt datele extrase, așa că, deocamdată, le putem lua ca atare. 
  
  ✅ Pe baza celorlalte coloane din aceste date, te poți gândi la o altă modalitate de a calcula scorul mediu?

* `Total_Number_of_Reviews`
  * Numărul total de recenzii primite de acest hotel — nu este clar (fără a scrie cod) dacă se referă la recenziile din setul de date.
* `Additional_Number_of_Scoring`
  * Asta înseamnă că a fost acordat un scor recenziei, dar recenzentul nu a scris o recenzie pozitivă sau negativă

**Coloanele recenziilor**

- `Reviewer_Score`
  - Este o valoare numerică, cu cel mult o zecimală, cuprinsă între valorile minimă și maximă 2.5 și 10
  - Nu se explică de ce 2.5 este cel mai mic scor posibil
- `Negative_Review`
  - Dacă recenzentul nu a scris nimic, acest câmp va conține "**No Negative**"
  - Reține că un recenzent poate scrie o recenzie pozitivă în coloana Negative review (de exemplu, „nu este nimic rău la acest hotel”)
- `Review_Total_Negative_Word_Counts`
  - Un număr mai mare de cuvinte negative indică un scor mai mic (fără a verifica sentimentul)
- `Positive_Review`
  - Dacă recenzentul nu a scris nimic, acest câmp va conține "**No Positive**"
  - Reține că un recenzent poate scrie o recenzie negativă în coloana Positive review (de exemplu, „nu este nimic bun la acest hotel”)
- `Review_Total_Positive_Word_Counts`
  - Un număr mai mare de cuvinte pozitive indică un scor mai mare (fără a verifica sentimentul)
- `Review_Date` și `days_since_review`
  - S-ar putea aplica unei recenzii o măsură a gradului de actualitate sau vechime (recenziile mai vechi ar putea fi mai puțin exacte decât cele noi, deoarece s-ar fi putut schimba conducerea hotelului, s-ar fi putut face renovări sau s-ar fi putut adăuga o piscină etc.)
- `Tags`
  - Acestea sunt descrieri scurte pe care un recenzent le poate selecta pentru a descrie tipul de oaspete care a fost (de exemplu, o persoană singură sau o familie), tipul camerei, durata șederii și modul în care a fost trimisă recenzia. 
  - Din păcate, utilizarea acestor etichete este problematică; consultă secțiunea de mai jos, care discută utilitatea lor

**Coloanele recenzentului**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Acesta ar putea fi un factor într-un model de recomandare, de exemplu, dacă ai putea stabili că recenzentii mai prolifici, care au scris sute de recenzii, sunt mai predispuși să fie negativi decât pozitivi. Totuși, recenzentul unei anumite recenzii nu este identificat printr-un cod unic și, prin urmare, nu poate fi asociat cu un set de recenzii. Există 30 de recenzenți care au scris cel puțin 100 de recenzii, dar este greu de văzut cum ar putea ajuta acest lucru modelul de recomandare.
- `Reviewer_Nationality`
  - Unii ar putea crede că anumite naționalități sunt mai predispuse să lase recenzii pozitive sau negative din cauza unei înclinații naționale. Ai grijă să nu incluzi în modelele tale astfel de opinii bazate pe anecdote. Acestea sunt stereotipuri naționale (și uneori rasiale) , iar fiecare recenzent a fost o persoană care a scris o recenzie pe baza propriei experiențe. Aceasta ar fi putut fi filtrată prin numeroase perspective, precum sejururile anterioare la hotel, distanța parcursă și temperamentul personal. Este greu de justificat ideea că naționalitatea a fost motivul scorului acordat unei recenzii.

##### Exemple

| Scor mediu | Numărul total de recenzii | Scorul recenzentului | Negativă <br />Recenzie                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Recenzie pozitivă                 | Etichete                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | În prezent nu este un hotel, ci un șantier. Am fost terorizat de dimineață devreme și toată ziua de zgomotul inacceptabil al lucrărilor, în timp ce mă odihneam după o călătorie lungă și lucram în cameră. Oamenii au lucrat toată ziua, de exemplu cu ciocane pneumatice în camerele alăturate. Am cerut să schimb camera, dar nu era disponibilă nicio cameră liniștită. Ca să fie și mai rău, mi s-a facturat prea mult. Am făcut check-out seara, deoarece trebuia să plec foarte devreme pentru zbor și am primit o factură corespunzătoare. O zi mai târziu, hotelul a făcut o altă debitare fără acordul meu, peste prețul rezervat. Este un loc îngrozitor. Nu te pedepsi rezervând aici | Nimic. Loc îngrozitor. Stai departe | Călătorie de afaceri                                Cuplu Cameră dublă standard  Sejur de 2 nopți |

După cum poți vedea, acest oaspete nu a avut un sejur plăcut la acest hotel. Hotelul are un scor mediu bun, de 7.8, și 1945 de recenzii, dar acest recenzent i-a acordat 2.5 și a scris 115 cuvinte despre cât de neplăcut a fost sejurul. Dacă nu ar fi scris nimic în coloana Positive_Review Positive_Review, ai putea presupune că nu a existat nimic pozitiv, dar a scris, totuși, 7 cuvinte de avertizare. Dacă am număra doar cuvintele, fără a ține cont de semnificația sau sentimentul pe care îl exprimă, am putea obține o imagine distorsionată a intenției recenzentului. În mod ciudat, scorul de 2.5 este derutant: dacă sejurul la acel hotel a fost atât de rău, de ce să-i acorde vreun punct? Dacă analizezi atent setul de date, vei vedea că cel mai mic scor posibil este 2.5, nu 0. Cel mai mare scor posibil este 10.

##### Etichete

Așa cum am menționat mai sus, la prima vedere, ideea de a folosi `Tags` pentru a clasifica datele are sens. Din păcate, aceste etichete nu sunt standardizate, ceea ce înseamnă că, la un anumit hotel, opțiunile ar putea fi *Single room*, *Twin room*, și *Double room*, dar la următorul hotel, acestea sunt *Deluxe Single Room*, *Classic Queen Room*, și *Executive King Room*. Acestea ar putea însemna același lucru, dar există atât de multe variații încât alegerea devine:

1. Încercarea de a transforma toți termenii într-un singur standard, ceea ce este foarte dificil, deoarece nu este clar care ar fi corespondența în fiecare caz (de exemplu, *Classic single room* corespunde cu *Single room* dar *Superior Queen Room with Courtyard Garden or City View* este mult mai greu de asociat)

1. Putem adopta o abordare NLP și măsura frecvența anumitor termeni, precum *Solo*, *Business Traveller*, sau *Family with young kids* în cazul fiecărui hotel și să includem acest lucru în recomandare  

Etichetele sunt de obicei (dar nu întotdeauna) un singur câmp care conține o listă de 5–6 valori separate prin virgule, corespunzătoare *Tipului de călătorie*, *Tipului de oaspeți*, *Tipului de cameră*, *Numărului de nopți*, și *Tipului de dispozitiv de pe care a fost trimisă recenzia*. Totuși, deoarece unii recenzenți nu completează fiecare câmp (s-ar putea să lase unul necompletat), valorile nu sunt întotdeauna în aceeași ordine.

Ca exemplu, să luăm *Tipul grupului*. Există 1025 de posibilități unice pentru acest câmp din `Tags` coloană, iar, din păcate, doar unele dintre ele se referă la un grup (altele se referă, de exemplu, la tipul camerei). Dacă filtrezi doar valorile care menționează familia, rezultatele conțin multe valori de tipul *Family room* cameră. Dacă incluzi termenul *with*, adică numeri valorile care conțin *Family with* , rezultatele sunt mai bune: peste 80.000 dintre cele 515.000 de rezultate conțin expresia „Family with young children” sau „Family with older children”.

Asta înseamnă că coloana etichetelor nu este complet inutilă, dar va fi nevoie de ceva muncă pentru a o face utilă.

##### Scorul mediu al hotelului

Există câteva aspecte neobișnuite sau neconcordanțe în setul de date pe care nu le pot explica. Le prezint aici, ca să le ai în vedere când îți construiești modelele. Dacă reușești să le lămurești, te rugăm să ne anunți în secțiunea de discuții!

Setul de date conține următoarele coloane referitoare la scorul mediu și numărul de recenzii: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotelul cu cele mai multe recenzii din acest set de date este *Britannia International Hotel Canary Wharf* cu 4789 de recenzii dintr-un total de 515,000. Dar dacă ne uităm la valoarea `Total_Number_of_Reviews` pentru acest hotel, aceasta este 9086. Ai putea presupune că există mult mai multe scoruri fără recenzii, deci poate ar trebui să adăugăm valoarea din coloana `Additional_Number_of_Scoring` . Această valoare este 2682, iar adăugarea ei la 4789 ne dă 7,471, cu 1615 mai puțin decât `Total_Number_of_Reviews`. 

Dacă iei în considerare coloanele `Average_Score` , ai putea presupune că este media recenziilor din setul de date, dar descrierea de pe Kaggle este "*Scorul mediu al hotelului, calculat pe baza celui mai recent comentariu din ultimul an*". Nu pare foarte util, dar putem calcula propria medie pe baza scorurilor recenziilor din setul de date. Luând același hotel ca exemplu, scorul mediu al hotelului este indicat ca 7.1, însă scorul calculat (scorul mediu al recenzentului *din* setul de date) este 6.8. Este aproape, dar nu aceeași valoare și nu putem decât să presupunem că scorurile acordate în `Additional_Number_of_Scoring` recenzii au crescut media la 7.1. Din păcate, fără nicio modalitate de a testa sau demonstra această presupunere, este dificil să folosim sau să avem încredere în `Average_Score`, `Additional_Number_of_Scoring` și `Total_Number_of_Reviews` atunci când se bazează pe date pe care nu le avem sau fac referire la acestea.

Pentru a complica și mai mult lucrurile, hotelul cu al doilea cel mai mare număr de recenzii are un scor mediu calculat de 8.12, iar valoarea din setul de date `Average_Score` este 8.1. Este corect acest scor din întâmplare sau există o neconcordanță la primul hotel? 

Presupunând că aceste hoteluri ar putea fi valori aberante și că, poate, majoritatea valorilor corespund (dar unele nu, dintr-un motiv oarecare) în continuare vom scrie un scurt program pentru a explora valorile din setul de date și a determina cum ar trebui folosite (sau dacă nu ar trebui folosite) valorile.

> 🚨 Un avertisment
>
> Când lucrați cu acest set de date, veți scrie cod care calculează ceva pe baza textului, fără să fie nevoie să citiți sau să analizați textul. Aceasta este esența NLP: interpretarea sensului sau a sentimentului fără ca o persoană să fie nevoită să facă acest lucru. Totuși, este posibil să citiți unele dintre recenziile negative. V-aș îndemna să nu o faceți, pentru că nu este necesar. Unele recenzii sunt absurde sau negative fără motiv, cum ar fi „Vremea nu a fost grozavă”, un lucru pe care hotelul nu îl poate controla și, de fapt, nimeni nu îl poate controla. Dar unele recenzii au și o latură întunecată. Uneori, recenziile negative sunt rasiste, sexiste sau discriminatorii pe criterii de vârstă. Este regretabil, dar de așteptat într-un set de date extras de pe un site public. Unii recenzenți lasă recenzii pe care le-ați putea considera de prost gust, inconfortabile sau tulburătoare. E mai bine să lăsați codul să măsoare sentimentul decât să le citiți și să vă supărați. Acestea fiind spuse, cei care scriu astfel de lucruri sunt o minoritate, dar există totuși. 

## Exercițiu - Explorarea datelor
### Încărcarea datelor

Am examinat destul datele vizual; acum veți scrie cod și veți obține câteva răspunsuri! În această secțiune folosim biblioteca pandas. Prima sarcină este să vă asigurați că puteți încărca și citi datele CSV. Biblioteca pandas are un încărcător rapid de fișiere CSV, iar rezultatul este plasat într-un dataframe, ca în lecțiile anterioare. Fișierul CSV pe care îl încărcăm are peste jumătate de milion de rânduri, dar numai 17 coloane. Pandas vă oferă numeroase modalități puternice de a interacționa cu un dataframe, inclusiv posibilitatea de a efectua operații asupra fiecărui rând. 

Începând de aici, în această lecție vor apărea fragmente de cod, explicații ale codului și discuții despre semnificația rezultatelor. Folosiți fișierul inclus _notebook.ipynb_ pentru codul vostru.

Să începem prin a încărca fișierul de date pe care îl veți folosi:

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

Acum că datele sunt încărcate, putem efectua operații asupra lor. Păstrați acest cod în partea de sus a programului pentru următoarea parte.

## Explorarea datelor

În acest caz, datele sunt deja *curățate*, ceea ce înseamnă că sunt gata de utilizare și nu conțin caractere din alte limbi care ar putea încurca algoritmii ce se așteaptă doar la caractere englezești. 

✅ Este posibil să trebuiască să lucrați cu date care au nevoie de o prelucrare inițială pentru a fi formatate înainte de aplicarea tehnicilor NLP, dar nu și de data aceasta. Dacă ar fi fost nevoie, cum ați trata caracterele non-englezești?

Acordați-vă un moment pentru a vă asigura că, după încărcarea datelor, le puteți explora folosind cod. Este foarte ușor să vă concentrați asupra `Negative_Review` și `Positive_Review` coloanelor. Acestea conțin text natural pe care algoritmii NLP îl pot procesa. Dar stați puțin! Înainte de a trece la NLP și analiza sentimentului, ar trebui să urmați codul de mai jos pentru a verifica dacă valorile din setul de date corespund celor calculate cu pandas.

## Operații asupra dataframe-ului

Prima sarcină din această lecție este să verificați dacă următoarele afirmații sunt corecte, scriind cod care examinează dataframe-ul (fără să îl modifice).

> Ca în cazul multor sarcini de programare, există mai multe modalități de a le rezolva, dar un sfat bun este să alegeți cea mai simplă și mai ușoară variantă, mai ales dacă astfel vă va fi mai ușor să înțelegeți codul când reveniți la el în viitor. Pentru dataframe-uri există un API cuprinzător, care oferă adesea o modalitate eficientă de a face ceea ce doriți.

Tratați următoarele întrebări ca pe niște sarcini de programare și încercați să răspundeți fără să consultați soluția. 

1. Afișați *shape* dataframe-ului pe care tocmai l-ați încărcat (shape reprezintă numărul de rânduri și coloane)
2. Calculați frecvența naționalităților recenzenților:
   1. Câte valori distincte există în coloana `Reviewer_Nationality` și care sunt acestea?
   2. Care naționalitate de recenzent este cea mai frecventă în setul de date (afișați țara și numărul de recenzii)?
   3. Care sunt următoarele 10 naționalități cele mai frecvente și frecvența fiecăreia?
3. Care a fost hotelul cel mai recenzat pentru fiecare dintre cele mai frecvente 10 naționalități ale recenzenților?
4. Câte recenzii există pentru fiecare hotel (frecvența recenziilor hotelului) în setul de date?
5. Deși există o `Average_Score` coloană pentru fiecare hotel din setul de date, puteți calcula și un punctaj mediu (calculând media tuturor punctajelor acordate de recenzenți din setul de date pentru fiecare hotel). Adăugați în dataframe o coloană nouă cu antetul `Calc_Average_Score` care să conțină media calculată. 
6. Există hoteluri cu același (rotunjit la o zecimală) `Average_Score` și `Calc_Average_Score`?
   1. Încercați să scrieți o funcție Python care primește un Series (rând) ca argument și compară valorile, afișând un mesaj atunci când acestea nu sunt egale. Apoi folosiți metoda `.apply()` pentru a procesa fiecare rând cu ajutorul funcției.
7. Calculați și afișați câte rânduri au coloana `Negative_Review` cu valoarea „No Negative” 
8. Calculați și afișați câte rânduri au coloana `Positive_Review` cu valoarea „No Positive”
9. Calculați și afișați câte rânduri au coloana `Positive_Review` cu valoarea „No Positive” **și** `Negative_Review` cu valoarea „No Negative”
### Soluții de cod

1. Afișați *shape* dataframe-ului pe care tocmai l-ați încărcat (shape reprezintă numărul de rânduri și coloane)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Calculați frecvența naționalităților recenzenților:

   1. Câte valori distincte există în coloana `Reviewer_Nationality` și care sunt acestea?
   2. Care naționalitate de recenzent este cea mai frecventă în setul de date (afișați țara și numărul de recenzii)?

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

   3. Care sunt următoarele 10 naționalități cele mai frecvente și frecvența fiecăreia?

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

3. Care a fost hotelul cel mai recenzat pentru fiecare dintre cele mai frecvente 10 naționalități ale recenzenților?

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

4. Câte recenzii există pentru fiecare hotel (frecvența recenziilor hotelului) în setul de date?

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
   
   Este posibil să observați că numărul de recenzii *numărate în setul de date* nu corespunde cu valoarea din `Total_Number_of_Reviews`. Nu este clar dacă această valoare din setul de date reprezenta numărul total de recenzii ale hotelului, dintre care nu toate au fost extrase, sau dacă era rezultatul unui alt calcul. `Total_Number_of_Reviews` nu este folosită în model din cauza acestei neclarități.

5. Deși există o `Average_Score` coloană pentru fiecare hotel din setul de date, puteți calcula și un punctaj mediu (calculând media tuturor punctajelor acordate de recenzenți din setul de date pentru fiecare hotel). Adăugați în dataframe o coloană nouă cu antetul `Calc_Average_Score` care să conțină media calculată. Afișați coloanele `Hotel_Name`, `Average_Score`, și `Calc_Average_Score`.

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

   Este posibil să vă întrebați și despre valoarea `Average_Score` și de ce diferă uneori de punctajul mediu calculat. Deoarece nu putem ști de ce unele valori corespund, iar altele sunt diferite, cel mai sigur este să folosim punctajele recenziilor pe care le avem pentru a calcula singuri media. Acestea fiind spuse, diferențele sunt de obicei foarte mici; iată hotelurile cu cele mai mari abateri între media din setul de date și media calculată:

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

   Deoarece doar un singur hotel are o diferență de punctaj mai mare de 1, probabil putem ignora diferența și putem folosi punctajul mediu calculat.

6. Calculați și afișați câte rânduri au coloana `Negative_Review` cu valoarea „No Negative” 

7. Calculați și afișați câte rânduri au coloana `Positive_Review` cu valoarea „No Positive”

8. Calculați și afișați câte rânduri au coloana `Positive_Review` cu valoarea „No Positive” **și** `Negative_Review` cu valoarea „No Negative”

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

## O altă metodă

O altă metodă de a număra elementele fără lambda este să folosiți sum pentru a număra rândurile:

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

   Este posibil să fi observat că există 127 de rânduri în care coloanele au atât valoarea „No Negative”, cât și valoarea „No Positive” `Negative_Review` și `Positive_Review` respectiv. Asta înseamnă că recenzentul a acordat hotelului un punctaj numeric, dar nu a scris nici o recenzie pozitivă, nici una negativă. Din fericire, numărul acestor rânduri este mic (127 din 515738, adică 0,02%), așa că probabil nu va influența modelul sau rezultatele într-o anumită direcție. Totuși, poate nu v-ați fi așteptat ca un set de date cu recenzii să conțină rânduri fără recenzii, așa că merită să explorați datele pentru a descoperi astfel de rânduri.

Acum că ați explorat setul de date, în lecția următoare veți filtra datele și veți adăuga o analiză a sentimentului.

---
## 🚀Provocare

Această lecție demonstrează, așa cum am văzut în lecțiile anterioare, cât de important este să vă înțelegeți datele și particularitățile lor înainte de a efectua operații asupra lor. Datele textuale, în special, trebuie analizate cu atenție. Explorați diverse seturi de date cu mult text și vedeți dacă puteți descoperi aspecte care ar putea introduce părtinire sau distorsiona sentimentul într-un model. 

## [Test de după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Recapitulare și studiu individual

Parcurgeți [acest parcurs de învățare despre NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) pentru a descoperi instrumente pe care le puteți încerca atunci când construiți modele bazate pe vorbire și text.

## Temă 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->