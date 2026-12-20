# Hotelliarvustuste sentimentanalüüs

Nüüd, kui olete andmestikku põhjalikult uurinud, on aeg veerud filtreerida ja seejärel kasutada andmestikul NLP-tehnikaid, et saada hotellide kohta uusi teadmisi.

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtreerimine ja sentimentanalüüsi toimingud

Nagu olete ilmselt märganud, on andmestikul mõned probleemid. Mõned veerud on täidetud tarbetu teabega, teised tunduvad olevat valed. Isegi kui need on õiged, pole selge, kuidas need arvutati, ja vastuseid ei saa oma arvutuste abil sõltumatult kontrollida.

## Harjutus: veel veidi andmetöötlust

Puhastage andmeid veel pisut. Lisage hiljem kasulikud veerud, muutke teiste veergude väärtusi ja eemaldage mõned veerud täielikult.

1. Veergude esmane töötlemine

   1. Eemaldage `lat` ja `lng`

   2. Asendage `Hotel_Address` väärtused järgmiste väärtustega (kui aadress sisaldab linna ja riigi nime, muutke see ainult linnaks ja riigiks).

      Need on andmestikus ainsad linnad ja riigid:

      Amsterdam, Holland

      Barcelona, Hispaania

      London, Ühendkuningriik

      Milano, Itaalia

      Pariis, Prantsusmaa

      Viin, Austria 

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

      Nüüd saate teha päringuid riigi tasemel andmete kohta:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Holland |    105     |
      | Barcelona, Hispaania       |    211     |
      | London, Ühendkuningriik |    400     |
      | Milano, Itaalia           |    162     |
      | Pariis, Prantsusmaa          |    458     |
      | Viin, Austria        |    158     |

2. Hotellide koondhinnangute veergude töötlemine

  1. Eemaldage `Additional_Number_of_Scoring`

  1. Asendage `Total_Number_of_Reviews` selle hotelli andmestikus olevate arvustuste koguarvuga 

  1. Asendage `Average_Score` meie enda arvutatud hindega

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Arvustusveergude töötlemine

   1. Eemaldage `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` ja `days_since_review`

   2. Jätke alles `Reviewer_Score`, `Negative_Review`, ja `Positive_Review` nagu need on,
     
   3. Jätke alles `Tags` esialgu

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Arvustajate veergude töötlemine

  1. Eemaldage `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Jätke alles `Reviewer_Nationality`

### Sildiveerud

Sildi `Tag` veerg on probleemne, kuna see on loend (teksti kujul) veergu salvestatuna. Kahjuks pole selle veeru alajaotiste järjekord ja arv alati sama. Inimesel on raske kindlaks teha, millised fraasid on olulised, sest ridu on 515 000 ja hotelle 1427 ning igal hotellil on veidi erinevad valikud, mida arvustaja saab valida. Siin tuleb NLP appi. Saate teksti läbi vaadata, leida kõige sagedamini esinevad fraasid ja need kokku lugeda.

Kahjuks ei huvita meid üksikud sõnad, vaid mitmest sõnast koosnevad fraasid (nt *Ärireis*). Nii suure andmehulga puhul võib mitmesõnaliste fraaside sagedusjaotuse algoritmi käivitamine (6 762 646 sõna) võtta erakordselt kaua, kuid andmeid uurimata tunduks see vajalik kulu. Siin on uuriv andmeanalüüs kasulik, sest olete näinud siltide näidiseid, näiteks `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , ning saate hakata küsima, kas töötlemismahtu on võimalik märkimisväärselt vähendada. Õnneks on see võimalik, kuid esmalt tuleb huvipakkuvate siltide kindlakstegemiseks läbida mõned sammud.

### Siltide filtreerimine

Pidage meeles, et andmestiku eesmärk on lisada sentiment ja veerud, mis aitavad teil valida parima hotelli (endale või ehk kliendile, kes palub teil koostada hotellisoovituste roboti). Peate endalt küsima, kas sildid on lõplikus andmestikus kasulikud. Üks võimalik tõlgendus on järgmine (kui vajaksite andmestikku muudel põhjustel, võiksid valikus olla teised sildid/valikust välja):

1. Reisi tüüp on asjakohane ja see tuleks alles jätta
2. Külaliste rühma tüüp on oluline ja see tuleks alles jätta
3. Külalise kasutatud toa, sviidi või stuudio tüüp pole oluline (kõigis hotellides on põhimõtteliselt samasugused toad)
4. Seade, mille kaudu arvustus saadeti, pole oluline
5. Arvustaja peatumisööde arv *võiks* olla asjakohane, kui eeldada, et pikem peatumine tähendab, et hotell meeldis talle rohkem, kuid see on üsna kaudne seos ja tõenäoliselt ebaoluline

Kokkuvõtteks, **jätke alles kahte tüüpi sildid ja eemaldage ülejäänud**.

Esmalt ei soovi te silte kokku lugeda enne, kui need on paremas vormingus, seega tuleb eemaldada nurksulud ja jutumärgid. Seda saab teha mitmel viisil, kuid peaksite valima kiireima, sest suure andmehulga töötlemine võib võtta kaua aega. Õnneks on pandasel kõigi nende sammude jaoks lihtne lahendus.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Iga silt muutub millekski selliseks: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Järgmisena ilmneb probleem. Mõnel arvustusel ehk real on 5 veergu, mõnel 3 ja mõnel 6. See tuleneb andmestiku loomise viisist ning seda on raske parandada. Soovite saada iga fraasi sageduse, kuid need esinevad eri arvustustes erinevas järjekorras, mistõttu võib loendus olla vale ning hotellile võidakse jätta määramata silt, mille see oleks pidanud saama.

Selle asemel kasutate erinevat järjekorda enda kasuks, sest iga silt koosneb mitmest sõnast ja on komaga eraldatud! Lihtsaim viis selleks on luua 6 ajutist veergu ja lisada iga silt selle järjekorrale vastavasse veergu. Seejärel saate ühendada 6 veergu üheks suureks veeruks ja käivitada `value_counts()` meetodi saadud veerul. Kui selle välja prindite, näete, et ainulaadseid silte oli 2428. Siin on väike näidis:

| Silt                            | Arv  |
| ------------------------------ | ------ |
| Puhkusereis                   | 417778 |
| Saadetud mobiilseadmest | 307640 |
| Paar                         | 252294 |
| Peatus 1 öö                 | 193645 |
| Peatus 2 ööd                | 133937 |
| Üksikreisija                  | 108545 |
| Peatus 3 ööd                | 95821  |
| Ärireis                  | 82939  |
| Rühm                          | 65392  |
| Perekond väikelastega     | 61015  |
| Peatus 4 ööd                | 47817  |
| Kahekohaline tuba                    | 35207  |
| Standardne kahekohaline tuba           | 32248  |
| Superior-kahekohaline tuba           | 31393  |
| Perekond suuremate lastega     | 26349  |
| Deluxe-kahekohaline tuba             | 24823  |
| Kahe- või kaheinimesevoodiga tuba            | 22393  |
| Peatus 5 ööd                | 20845  |
| Standardne kahe- või kaheinimesevoodiga tuba   | 17483  |
| Klassikaline kahekohaline tuba            | 16989  |
| Superior-kahe- või kaheinimesevoodiga tuba   | 13570  |
| 2 tuba                        | 12393  |

Mõned levinud sildid, näiteks `Submitted from a mobile device` ei ole meile kasulikud, seega võib olla mõistlik need enne fraaside esinemissageduse kokkulugemist eemaldada, kuid see toiming on nii kiire, et võite need alles jätta ja lihtsalt eirata.

### Peatumise kestuse siltide eemaldamine

Nende siltide eemaldamine on esimene samm; see vähendab veidi arvesse võetavate siltide koguarvu. Pange tähele, et te ei eemalda neid andmestikust, vaid jätate need lihtsalt arvutatavate väärtustena arvestamata, kuid/jätate need arvustuste andmestikku alles.

| Peatumise kestus   | Arv  |
| ---------------- | ------ |
| Peatus 1 öö   | 193645 |
| Peatus 2 ööd | 133937 |
| Peatus 3 ööd  | 95821  |
| Peatus 4 ööd | 47817  |
| Peatus 5 ööd  | 20845  |
| Peatus 6 ööd | 9776   |
| Peatus 7 ööd  | 7399   |
| Peatus 8 ööd | 2502   |
| Peatus 9 ööd  | 1293   |
| ...              | ...    |

Tubasid, sviite, stuudioid, kortereid ja muud sellist on väga palju. Need tähendavad kõik ligikaudu sama ning pole teile olulised, seega jätke need arvestusest välja.

| Toa tüüp                  | Arv |
| ----------------------------- | ----- |
| Kahekohaline tuba                   | 35207 |
| Standardne kahekohaline tuba         | 32248 |
| Superior-kahekohaline tuba          | 31393 |
| Deluxe-kahekohaline tuba           | 24823 |
| Kahe- või kaheinimesevoodiga tuba           | 22393 |
| Standardne kahe- või kaheinimesevoodiga tuba | 17483 |
| Klassikaline kahekohaline tuba           | 16989 |
| Superior-kahe- või kaheinimesevoodiga tuba | 13570 |

Lõpuks, ja see on tore (sest töötlemist oli väga vähe vaja), jäävad teile järgmised *kasulikud* sildid:

| Silt                                           | Arv  |
| --------------------------------------------- | ------ |
| Puhkusereis                                  | 417778 |
| Paar                                        | 252294 |
| Üksikreisija                                | 108545 |
| Ärireis                                 | 82939  |
| Rühm (koos sõpradega reisijatega ühendatuna) | 67535  |
| Perekond väikelastega                    | 61015  |
| Perekond suuremate lastega                   | 26349  |
| Lemmikloomaga                                   | 1405   |

Võib väita, et `Travellers with friends` on enam-vähem sama mis `Group` ja nii oleks õiglane need eespool näidatud viisil ühendada. Õigete siltide tuvastamise kood asub failis [Tags-märkmik](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Viimase sammuna looge iga sellise sildi jaoks uus veerg. Seejärel lisage iga arvustuse reale 1, kui `Tag` veerg vastab mõnele uuele veerule, ja muul juhul 0. Tulemuseks on arv, mis näitab, kui paljud arvustajad selle hotelli valisid (kokkuvõttes) näiteks äri- või puhkusereisiks või lemmikloomaga reisimiseks; see on hotelli soovitamisel kasulik teave.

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

### Salvestage fail

Lõpuks salvestage andmestik praegusel kujul uue nimega.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Sentimentanalüüsi toimingud

Selles viimases jaotises rakendate arvustusveergudele sentimentanalüüsi ja salvestate tulemused andmestikku.

## Harjutus: filtreeritud andmete laadimine ja salvestamine

Pange tähele, et nüüd laadite filtreeritud andmestikku, mis salvestati eelmises jaotises, **mitte** algset andmestikku.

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

### Tühisõnade eemaldamine

Kui käivitaksite sentimentanalüüsi negatiivsete ja positiivsete arvustuste veergudel, võib see võtta kaua aega. Kiire protsessoriga võimsas katsesülearvutis tehtud katse kestis 12–14 minutit, olenevalt kasutatud sentimentanalüüsi teegist. See on (suhteliselt) pikk aeg, seega tasub uurida, kas seda saaks kiirendada. 

Tühisõnade ehk levinud ingliskeelsete sõnade, mis ei muuda lause sentimenti, eemaldamine on esimene samm. Nende eemaldamine peaks sentimentanalüüsi kiirendama, kuid täpsus ei tohiks väheneda, (sest tühisõnad ei mõjuta sentimenti, kuid aeglustavad analüüsi). 

Pikim negatiivne arvustus oli 395 sõna pikk, kuid pärast tühisõnade eemaldamist oli selles 195 sõna.

Tühisõnade eemaldamine on samuti kiire toiming: kahe arvustusveeru tühisõnade eemaldamine 515 000 realt võttis testseadmes 3,3 sekundit. Teie puhul võib see võtta veidi vähem või rohkem aega, olenevalt protsessori kiirusest, RAM-ist, sellest, kas teil on SSD, ja muudest teguritest. Kuna toiming on suhteliselt lühike, tasub seda teha, kui see sentimentanalüüsi kiirendab.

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

### Sentimentanalüüsi tegemine

Nüüd peaksite arvutama sentimentanalüüsi nii negatiivsete kui ka positiivsete arvustusveergude jaoks ning salvestama tulemused kahte uude veergu. Sentimendi kontrollimiseks võrrelge seda arvustaja sama arvustuse hindega. Näiteks kui sentimentanalüüs annab negatiivsele arvustusele sentimendiks 1 (äärmiselt positiivse sentimendi) ja positiivse arvustuse sentimendiks samuti 1, kuid arvustaja andis hotellile madalaima võimaliku hinde, siis kas arvustuse tekst ei vasta hindele või ei suutnud sentimentanalüsaator sentimenti õigesti ära tunda. Arvestage, et mõned sentimenthinded on täiesti valed, ning sageli on sellele selgitus: näiteks võib arvustus olla äärmiselt sarkastiline („Muidugi ARMASTASIN magada kütteta toas“), kuid sentimentanalüsaator peab seda positiivseks, kuigi teksti lugev inimene mõistaks sarkasmi. 

NLTK pakub õppimiseks erinevaid sentimentanalüsaatoreid; võite need asendada ja vaadata, kas sentiment on enam-vähem täpne. Siin kasutatakse VADERi sentimentanalüüsi.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: sotsiaalmeedia teksti sentimentanalüüsi säästlik reeglipõhine mudel. Kaheksas rahvusvaheline ajaveebide ja sotsiaalmeedia konverents (ICWSM-14). Ann Arbor, MI, juuni 2014.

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

Hiljem programmis, kui oled valmis sentimenti arvutama, saad seda rakendada igale arvustusele järgmiselt:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Minu arvutis võtab see aega umbes 120 sekundit, kuid aeg võib arvutiti erineda. Kui soovid tulemused välja printida ja vaadata, kas sentiment vastab arvustusele:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Viimane asi, mida failiga enne selle väljakutses kasutamist teha, on see salvestada! Samuti tasub kõik uued veerud ümber järjestada, et nendega oleks lihtne töötada (inimese jaoks on see kosmeetiline muudatus).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Käivita kogu [analüüsimärkmiku kood](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) ((pärast seda, kui oled käivitanud [oma filtreerimismärkmiku](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) , et luua Hotel_Reviews_Filtered.csv-faili).

Kokkuvõtteks on sammud järgmised:

1. Algse andmestiku fail **Hotel_Reviews.csv** uuriti eelmises õppetunnis, kasutades [uurimismärkmikku](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv filtreeriti [filtreerimismärkmikus](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) mille tulemusel saadi **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv töödeldi [sentimentanalüüsi märkmikus](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) mille tulemusel saadi **Hotel_Reviews_NLP.csv**
4. Kasuta Hotel_Reviews_NLP.csv allpool olevas NLP-väljakutses

### Kokkuvõte

Alustades oli sul andmestik veergude ja andmetega, kuid kõike selles sisalduvat ei saanud kontrollida ega kasutada. Uurisid andmeid, filtreerisid välja selle, mida sul vaja polnud, teisendasid sildid kasulikuks infoks, arvutasid ise keskmisi ja lisasid sentimenti kirjeldavaid veerge. Loodetavasti õppisid ka midagi huvitavat loomuliku teksti töötlemise kohta.

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Väljakutse

Nüüd, kui oled oma andmestiku sentimenti järgi analüüsinud, vaata, kas suudad kasutada selles õppekavas õpitud strateegiaid ((näiteks klasterdamist?)) sentimenti puudutavate mustrite leidmiseks. 

## Ülevaade ja iseseisev õppimine

Tutvu [selle Learn-mooduliga](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) et rohkem õppida ning kasutada teksti sentimenti uurimiseks erinevaid tööriistu.
## Ülesanne 

[Proovi mõnda muud andmestikku](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->