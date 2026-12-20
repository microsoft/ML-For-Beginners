# Mielipideanalyysi hotelliarvosteluista

Nyt kun olet tutustunut aineistoon yksityiskohtaisesti, on aika suodattaa sarakkeita ja käyttää sitten aineistoon NLP-tekniikoita uusien havaintojen tekemiseksi hotelleista.

## [Ennakkotietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Suodatus- ja mielipideanalyysitoiminnot

Kuten olet luultavasti huomannut, aineistossa on joitakin ongelmia. Osa sarakkeista sisältää hyödytöntä tietoa, ja osa vaikuttaa virheelliseltä. Jos tiedot ovat oikein, niiden laskentatapa ei ole selvä, eikä vastauksia voi varmentaa riippumattomasti omilla laskelmillasi.

## Harjoitus: hieman lisää tietojenkäsittelyä

Siisti aineistoa vielä hieman. Lisää sarakkeita, joista on hyötyä myöhemmin, muuta muiden sarakkeiden arvoja ja poista joitakin sarakkeita kokonaan.

1. Sarakkeiden alustava käsittely

   1. Poista `lat` ja `lng`

   2. Korvaa `Hotel_Address` arvot seuraavilla arvoilla (jos osoite sisältää kaupungin ja maan nimen, muuta se muotoon, jossa on vain kaupunki ja maa).

      Nämä ovat aineiston ainoat kaupungit ja maat:

      Amsterdam, Alankomaat

      Barcelona, Espanja

      Lontoo, Yhdistynyt kuningaskunta

      Milano, Italia

      Pariisi, Ranska

      Wien, Itävalta 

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

      Nyt voit tehdä kyselyitä maatasolla:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Alankomaat |    105     |
      | Barcelona, Espanja       |    211     |
      | Lontoo, Yhdistynyt kuningaskunta |    400     |
      | Milano, Italia           |    162     |
      | Pariisi, Ranska          |    458     |
      | Wien, Itävalta        |    158     |

2. Käsittele hotellien metaarvostelusarakkeita

  1. Poista `Additional_Number_of_Scoring`

  1. Korvaa `Total_Number_of_Reviews` hotellin aineistossa olevien arvostelujen kokonaismäärällä 

  1. Korvaa `Average_Score` itse laskemallamme pistemäärällä

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Käsittele arvostelusarakkeita

   1. Poista `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` ja `days_since_review`

   2. Säilytä `Reviewer_Score`, `Negative_Review`, ja `Positive_Review` sellaisinaan,
     
   3. Säilytä `Tags` toistaiseksi

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Käsittele arvostelijoiden sarakkeita

  1. Poista `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Säilytä `Reviewer_Nationality`

### Tunnistesarakkeet

Tämä `Tag` -sarake on ongelmallinen, sillä se on luettelo (tekstimuodossa) tallennettuna sarakkeeseen. Valitettavasti tämän sarakkeen alaosioiden järjestys ja määrä eivät ole aina samat. Ihmisen on vaikea tunnistaa, mitkä ilmaukset ovat olennaisia, sillä rivejä on 515 000 ja hotelleja 1 427, ja kunkin hotellin kohdalla arvostelija on voinut valita hieman erilaisia vaihtoehtoja. Tässä NLP pääsee oikeuksiinsa. Voit käydä tekstin läpi, etsiä yleisimmät ilmaukset ja laskea niiden esiintymät.

Valitettavasti emme ole kiinnostuneita yksittäisistä sanoista vaan usean sanan ilmauksista (esim. *Työmatka*). Usean sanan ilmausten frekvenssijakauman laskeminen näin suuresta aineistosta (6 762 646 sanan) osalta voisi viedä poikkeuksellisen paljon aikaa, mutta aineistoa tarkastelematta vaikuttaisi siltä, että se olisi välttämätöntä. Tässä kuvaileva data-analyysi on hyödyksi, sillä olet nähnyt tunnisteista esimerkkejä, kuten `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , ja voit alkaa pohtia, voisiko käsittelyä vähentää huomattavasti. Onneksi se on mahdollista, mutta ensin sinun on tehtävä muutama asia, jotta saat selville, mitkä tunnisteet ovat olennaisia.

### Tunnisteiden suodattaminen

Muista, että aineiston tavoitteena on lisätä mielipidetietoa ja sarakkeita, joiden avulla voit valita parhaan hotellin (itsellesi tai ehkä asiakkaalle, joka on pyytänyt sinua tekemään hotellisuosituksia antavan botin). Sinun on pohdittava, ovatko tunnisteet hyödyllisiä lopullisessa aineistossa. Tässä on yksi tulkinta (jos tarvitsisit aineistoa muihin tarkoituksiin, mukana voisi olla erilaisia tunnisteita/tai niitä voisi jättää pois valinnasta):

1. Matkan tyyppi on olennainen, joten se kannattaa säilyttää
2. Vierasseurueen tyyppi on tärkeä, joten se kannattaa säilyttää
3. Vieraan huoneen, sviitin tai yksiön tyyppi ei ole olennainen (kaikissa hotelleissa on käytännössä samat huoneet)
4. Laite, jolla arvostelu lähetettiin, ei ole olennainen
5. Arvostelijan yöpymien öiden määrä *voisi* olla olennainen, jos yhdistäisit pidemmät yöpymiset siihen, että asiakas piti hotellista enemmän, mutta tämä on melko kaukaa haettua ja todennäköisesti epäolennaista

Yhteenvetona: **säilytä kahdenlaiset tunnisteet ja poista muut**.

Ensin tunnisteita ei kannata laskea, ennen kuin niiden muoto on parempi. Tämä tarkoittaa hakasulkeiden ja lainausmerkkien poistamista. Voit tehdä tämän usealla tavalla, mutta kannattaa valita nopein, sillä suuren tietomäärän käsittely voi kestää kauan. Onneksi pandas tarjoaa helpon tavan tehdä nämä kaikki vaiheet.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Kukin tunniste muuttuu esimerkiksi tällaiseksi: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Seuraavaksi törmäämme ongelmaan. Joissakin arvosteluissa eli riveissä on viisi saraketta, joissakin kolme ja joissakin kuusi. Tämä johtuu aineiston muodostamistavasta, ja sitä on vaikea korjata. Haluat laskea kunkin ilmauksen esiintymistiheyden, mutta ilmaukset ovat eri järjestyksessä eri arvosteluissa, joten laskentatulos voi olla väärä eikä hotellille välttämättä anneta sille kuuluvaa tunnistetta.

Sen sijaan hyödynnät järjestyksen vaihtelua, sillä kukin tunniste koostuu useasta sanasta ja tunnisteet on erotettu pilkulla! Yksinkertaisin tapa on luoda kuusi väliaikaista saraketta ja sijoittaa kukin tunniste sarakkeeseen sen järjestyksen mukaan tunnisteessa. Tämän jälkeen voit yhdistää kuusi saraketta yhdeksi suureksi sarakkeeksi ja suorittaa `value_counts()` -menetelmän tuloksena olevalle sarakkeelle. Kun tulostat sen, näet, että yksilöllisiä tunnisteita oli 2 428. Tässä pieni esimerkki:

| Tunniste                            | Määrä  |
| ------------------------------ | ------ |
| Lomamatka                   | 417778 |
| Lähetetty mobiililaitteesta | 307640 |
| Pariskunta                         | 252294 |
| Yöpyi 1 yön                 | 193645 |
| Yöpyi 2 yötä                | 133937 |
| Yksin matkustava                  | 108545 |
| Yöpyi 3 yötä                | 95821  |
| Työmatka                  | 82939  |
| Ryhmä                          | 65392  |
| Perhe, jossa pieniä lapsia     | 61015  |
| Yöpyi 4 yötä                | 47817  |
| Kahden hengen huone                    | 35207  |
| Standard-huone kahdelle           | 32248  |
| Superior-huone kahdelle           | 31393  |
| Perhe, jossa vanhempia lapsia     | 26349  |
| Deluxe-huone kahdelle             | 24823  |
| Kahden hengen huone tai twin-huone            | 22393  |
| Yöpyi 5 yötä                | 20845  |
| Standard-huone kahdelle tai twin-huone   | 17483  |
| Classic-huone kahdelle            | 16989  |
| Superior-huone kahdelle tai twin-huone   | 13570  |
| 2 huonetta                        | 12393  |

Jotkin yleiset tunnisteet, kuten `Submitted from a mobile device` eivät hyödytä meitä, joten ne voisi olla järkevää poistaa ennen ilmausten esiintymien laskemista. Toimenpide on kuitenkin niin nopea, että ne voi jättää mukaan ja sivuuttaa.

### Yöpymisen kestoa kuvaavien tunnisteiden poistaminen

Näiden tunnisteiden poistaminen on ensimmäinen vaihe, ja se vähentää hieman huomioon otettavien tunnisteiden kokonaismäärää. Huomaa, ettei niitä poisteta aineistosta, vaan ainoastaan jätetään pois laskettavien arvojen joukosta; ne/säilyvät arvosteluaineistossa.

| Yöpymisen kesto   | Määrä  |
| ---------------- | ------ |
| Yöpyi 1 yön   | 193645 |
| Yöpyi 2 yötä | 133937 |
| Yöpyi 3 yötä  | 95821  |
| Yöpyi 4 yötä | 47817  |
| Yöpyi 5 yötä  | 20845  |
| Yöpyi 6 yötä | 9776   |
| Yöpyi 7 yötä  | 7399   |
| Yöpyi 8 yötä | 2502   |
| Yöpyi 9 yötä  | 1293   |
| ...              | ...    |

Huoneita, sviittejä, yksiöitä, huoneistoja ja muita vastaavia on valtavasti erilaisia. Ne kaikki tarkoittavat suunnilleen samaa eivätkä ole sinulle olennaisia, joten jätä ne pois tarkastelusta.

| Huonetyyppi                  | Määrä |
| ----------------------------- | ----- |
| Kahden hengen huone                   | 35207 |
| Standard-huone kahdelle         | 32248 |
| Superior-huone kahdelle          | 31393 |
| Deluxe-huone kahdelle           | 24823 |
| Kahden hengen huone tai twin-huone           | 22393 |
| Standard-huone kahdelle tai twin-huone | 17483 |
| Classic-huone kahdelle           | 16989 |
| Superior-huone kahdelle tai twin-huone | 13570 |

Lopuksi, ja tämä on ilahduttavaa (koska käsittelyä tarvittiin hyvin vähän), jäljelle jäävät seuraavat *hyödylliset* tunnisteet:

| Tunniste                                           | Määrä  |
| --------------------------------------------- | ------ |
| Lomamatka                                  | 417778 |
| Pariskunta                                        | 252294 |
| Yksin matkustava                                | 108545 |
| Työmatka                                 | 82939  |
| Ryhmä (yhdistettynä tunnisteeseen Matkustaa ystävien kanssa) | 67535  |
| Perhe, jossa pieniä lapsia                    | 61015  |
| Perhe, jossa vanhempia lapsia                   | 26349  |
| Lemmikin kanssa                                   | 1405   |

Voidaan väittää, että `Travellers with friends` on sama kuin `Group` suunnilleen, ja nämä kaksi voisi hyvin yhdistää yllä esitetyllä tavalla. Oikeiden tunnisteiden tunnistamiseen tarvittava koodi on [Tags-notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Viimeisessä vaiheessa luodaan kullekin näistä tunnisteista uusi sarake. Jos arvostelurivin `Tag` sarake vastaa jotakin uusista sarakkeista, lisää siihen arvon 1; muussa tapauksessa lisää arvo 0. Lopputuloksena saadaan lukumäärä siitä, kuinka moni arvostelija valitsi tämän hotellin (kaikkiaan) esimerkiksi työ- tai lomamatkalle tai lemmikin kanssa. Tämä on hyödyllistä tietoa hotellia suositellessa.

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

### Tallenna tiedosto

Tallenna lopuksi aineisto tässä muodossaan uudella nimellä.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Mielipideanalyysitoiminnot

Tässä viimeisessä osiossa teet mielipideanalyysin arvostelusarakkeille ja tallennat tulokset aineistoon.

## Harjoitus: suodatettujen tietojen lataaminen ja tallentaminen

Huomaa, että nyt lataat edellisessä osiossa tallentamasi suodatetun aineiston, **et** alkuperäistä aineistoa.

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

### Yleissanaston sanojen poistaminen

Jos tekisit mielipideanalyysin negatiivisten ja positiivisten arvostelujen sarakkeille, se voisi kestää kauan. Tehokkaalla testikannettavalla, jossa oli nopea suoritin, siihen kului 12–14 minuuttia käytetystä mielipidekirjastosta riippuen. Se on (suhteellisen) pitkä aika, joten kannattaa selvittää, voiko käsittelyä nopeuttaa. 

Yleissanaston sanojen eli sellaisten yleisten englannin sanojen poistaminen, jotka eivät muuta lauseen mielialaa, on ensimmäinen vaihe. Niiden poistaminen nopeuttaa mielipideanalyysiä, mutta ei heikennä sen tarkkuutta (sillä yleissanaston sanat eivät vaikuta mielialaan, mutta hidastavat analyysiä). 

Pisin negatiivinen arvostelu oli 395 sanaa pitkä, mutta yleissanaston sanojen poistamisen jälkeen siinä on 195 sanaa.

Yleissanaston sanojen poistaminen on myös nopea toimenpide: niiden poistaminen kahdesta arvostelusarakkeesta 515 000 riviltä kesti testilaitteella 3,3 sekuntia. Sinulla siihen voi kulua hieman enemmän tai vähemmän aikaa laitteesi suorittimen nopeudesta, RAM-muistista, SSD-levystä ja muista tekijöistä riippuen. Koska toimenpide kestää suhteellisen vähän aikaa, se kannattaa tehdä, jos se nopeuttaa mielipideanalyysiä.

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

### Mielipideanalyysin tekeminen

Laske nyt mielipideanalyysin tulos sekä negatiivisten että positiivisten arvostelujen sarakkeille ja tallenna tulos kahteen uuteen sarakkeeseen. Mielipideanalyysin tulosta verrataan saman arvostelun arvostelijan antamaan pistemäärään. Jos esimerkiksi analyysin mukaan negatiivisen arvostelun mieliala on 1 (eli erittäin myönteinen) ja positiivisen arvostelun mieliala on 1, mutta arvostelija on antanut hotellille pienimmän mahdollisen pistemäärän, arvostelun teksti ei joko vastaa pistemäärää tai mielipideanalyysi ei ole tunnistanut mielialaa oikein. Osa mielialapisteistä on odotettavastikin täysin vääriä, ja usein sille on selitys: arvostelu voi olla hyvin sarkastinen, kuten ”Totta kai RAKASTIN nukkua huoneessa, jossa ei ollut lämmitystä”, jolloin mielipideanalyysi tulkitsee sen myönteiseksi, vaikka ihminen ymmärtäisi sen olevan sarkasmia. 

NLTK tarjoaa erilaisia mielipideanalyysityökaluja kokeiltavaksi. Voit vaihtaa työkalua ja katsoa, onko tulos enemmän tai vähemmän tarkka. Tässä käytetään VADER-mielipideanalyysiä.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: Niukkasanainen sääntöpohjainen malli sosiaalisen median tekstin tunneanalyysiin. Kahdeksas kansainvälinen verkkopäiväkirjojen ja sosiaalisen median konferenssi (ICWSM-14). Ann Arbor, MI, kesäkuu 2014.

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

Kun olet myöhemmin ohjelmassasi valmis laskemaan tunnepisteet, voit soveltaa niitä kuhunkin arvosteluun seuraavasti:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Tämä kestää tietokoneellani noin 120 sekuntia, mutta kesto vaihtelee tietokoneittain. Jos haluat tulostaa tulokset ja tarkistaa, vastaavatko tunnepisteet arvostelua:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Viimeinen tiedostolle tehtävä asia ennen sen käyttämistä haasteessa on tallentaa se! Kannattaa myös harkita kaikkien uusien sarakkeiden järjestämistä uudelleen, jotta niitä on helppo käsitellä (ihmiselle; kyse on kosmeettisesta muutoksesta).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Suorita koko koodi [analyysimuistikirjalle](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (sen jälkeen, kun olet suorittanut [suodatusmuistikirjasi](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) luodaksesi Hotel_Reviews_Filtered.csv-tiedoston).

Yhteenvetona vaiheet ovat seuraavat:

1. Alkuperäinen aineistotiedosto **Hotel_Reviews.csv** tutkitaan edellisellä oppitunnilla käyttäen [tutkimismuistikirjaa](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv suodatetaan käyttäen [suodatusmuistikirjaa](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) tuloksena syntyy **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv käsitellään käyttäen [tunneanalyysimuistikirjaa](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) tuloksena syntyy **Hotel_Reviews_NLP.csv**
4. Käytä Hotel_Reviews_NLP.csv-tiedostoa alla olevassa NLP-haasteessa

### Yhteenveto

Aloittaessasi sinulla oli aineisto, jossa oli sarakkeita ja tietoja, mutta kaikkea ei voinut vahvistaa tai käyttää. Olet tutkinut tietoja, suodattanut pois tarpeettomat osat, muuntanut tunnisteet hyödylliseen muotoon, laskenut omia keskiarvoja, lisännyt tunnepistesarakkeita ja toivottavasti oppinut mielenkiintoisia asioita luonnollisen kielen käsittelystä.

## [Luentojakson jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Haaste

Nyt kun olet analysoinut aineistosi tunnepisteiden osalta, kokeile, pystytkö hyödyntämään tällä opetussuunnitelmalla oppimiasi menetelmiä (ehkä klusterointia?) tunnepisteisiin liittyvien mallien tunnistamiseksi. 

## Kertaus ja itsenäinen opiskelu

Suorita [tämä Learn-moduuli](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) oppia lisää ja käyttää erilaisia työkaluja tekstin tunnepisteiden tutkimiseen.
## Tehtävä 

[Kokeile toista aineistoa](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->