# Analiza sentimenta hotelskih ocen

Zdaj, ko ste podrobno raziskali nabor podatkov, je čas, da filtrirate stolpce in nato na naboru podatkov uporabite tehnike NLP, da pridobite nova spoznanja o hotelih.

## [Kviz pred predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operacije filtriranja in analize sentimenta

Kot ste verjetno opazili, ima nabor podatkov nekaj težav. Nekateri stolpci so zapolnjeni z neuporabnimi informacijami, drugi pa se zdijo napačni. Če so pravilni, ni jasno, kako so bili izračunani, odgovorov pa ni mogoče neodvisno preveriti z lastnimi izračuni.

## Vaja: še nekaj obdelave podatkov

Podatke še nekoliko očistite. Dodajte stolpce, ki bodo pozneje uporabni, spremenite vrednosti v drugih stolpcih in nekatere stolpce povsem odstranite.

1. Začetna obdelava stolpcev

   1. Odstranite `lat` in `lng`

   2. Zamenjajte `Hotel_Address` vrednosti z naslednjimi vrednostmi (če naslov vsebuje ime mesta in države, ga spremenite tako, da vsebuje samo mesto in državo).

      V naboru podatkov so samo naslednja mesta in države:

      Amsterdam, Nizozemska

      Barcelona, Španija

      London, Združeno kraljestvo

      Milano, Italija

      Pariz, Francija

      Dunaj, Avstrija 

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

      Zdaj lahko poizvedujete po podatkih na ravni držav:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Nizozemska |    105     |
      | Barcelona, Španija       |    211     |
      | London, Združeno kraljestvo |    400     |
      | Milano, Italija           |    162     |
      | Pariz, Francija          |    458     |
      | Dunaj, Avstrija        |    158     |

2. Obdelajte stolpce z metapregledi hotelov

  1. Odstranite `Additional_Number_of_Scoring`

  1. Zamenjajte `Total_Number_of_Reviews` s skupnim številom ocen za ta hotel, ki so dejansko v naboru podatkov 

  1. Zamenjajte `Average_Score` z lastno izračunano oceno

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Obdelajte stolpce z ocenami

   1. Odstranite `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` in `days_since_review`

   2. Ohranite `Reviewer_Score`, `Negative_Review`, in `Positive_Review` takšne, kot so,
     
   3. Ohranite `Tags` za zdaj

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Obdelajte stolpce z ocenjevalci

  1. Odstranite `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Ohranite `Reviewer_Nationality`

### Stolpci z oznakami

Stolpec `Tag` je problematičen, saj gre za seznam (v besedilni obliki) shranjen v stolpcu. Žal vrstni red in število podrazdelkov v tem stolpcu nista vedno enaka. Človek težko prepozna ustrezne fraze, ki ga zanimajo, saj je v naboru 515.000 vrstic in 1427 hotelov, pri vsakem pa so ocenjevalci lahko izbirali med nekoliko drugačnimi možnostmi. Tu pride do izraza NLP. Besedilo lahko pregledate, poiščete najpogostejše fraze in jih preštejete.

Žal nas ne zanimajo posamezne besede, temveč večbesedne fraze (npr. *Službeno potovanje*). Izvajanje algoritma za porazdelitev pogostosti večbesednih fraz na tako veliki količini podatkov (6.762.646 besed) bi lahko vzelo izjemno veliko časa, vendar bi se brez vpogleda v podatke zdelo, da je to nujen strošek. Tu pride prav eksplorativna analiza podatkov, saj ste videli vzorec oznak, kot je `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , zato se lahko vprašate, ali je mogoče obseg potrebne obdelave bistveno zmanjšati. Na srečo je to mogoče, vendar morate najprej slediti nekaj korakom, da ugotovite, katere oznake vas zanimajo.

### Filtriranje oznak

Ne pozabite, da je cilj nabora podatkov dodati sentiment in stolpce, ki vam bodo pomagali izbrati najboljši hotel (zase ali morda za stranko, ki vas je prosila, da izdelate bota za priporočanje hotelov). Vprašati se morate, ali bodo oznake uporabne v končnem naboru podatkov. Ena od možnih razlag je naslednja (če bi nabor podatkov potrebovali iz drugih razlogov, bi lahko ohranili druge oznake/med izbranimi):

1. Vrsta potovanja je pomembna, zato jo ohranite
2. Vrsta skupine gostov je pomembna, zato jo ohranite
3. Vrsta sobe, apartmaja ali studia, v katerem je gost bival, ni pomembna (vsi hoteli imajo v osnovi enake sobe)
4. Naprava, s katero je bila oddana ocena, ni pomembna
5. Število nočitev ocenjevalca *bi lahko* bilo pomembno, če bi daljše bivanje povezali z večjim zadovoljstvom s hotelom, vendar je to precej na trhlih nogah in verjetno nepomembno

Če povzamemo, **ohranite dve vrsti oznak, druge pa odstranite**.

Najprej oznak ne želite šteti, dokler niso v ustreznejši obliki, kar pomeni, da morate odstraniti oglate oklepaje in narekovaje. To lahko storite na več načinov, vendar izberite najhitrejšega, saj lahko obdelava velike količine podatkov traja dolgo. Na srečo pandas omogoča preprosto izvedbo vsakega od teh korakov.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Vsaka oznaka postane nekaj takega: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Nato naletimo na težavo. Nekatere ocene oziroma vrstice imajo 5 stolpcev, nekatere 3, nekatere pa 6. To je posledica načina ustvarjanja nabora podatkov in je težko popravljivo. Želite prešteti pogostost posamezne fraze, vendar so fraze v vsaki oceni razvrščene drugače, zato je lahko štetje napačno, hotel pa morda ne bo dobil oznake, ki bi mu morala biti dodeljena.

Namesto tega boste različni vrstni red izkoristili sebi v prid, saj je vsaka oznaka večbesedna, obenem pa so oznake ločene z vejico! Najpreprosteje je ustvariti 6 začasnih stolpcev in vsako oznako vstaviti v stolpec, ki ustreza njenemu vrstnemu mestu v oznaki. Nato lahko vseh 6 stolpcev združite v en velik stolpec in nad njim zaženete `value_counts()` metodo. Ko izpišete rezultate, boste videli, da je bilo 2428 različnih oznak. Tukaj je manjši vzorec:

| Oznaka                            | Število  |
| ------------------------------ | ------ |
| Prostočasno potovanje                   | 417778 |
| Oddano z mobilne naprave | 307640 |
| Par                         | 252294 |
| Bivanje: 1 noč                 | 193645 |
| Bivanje: 2 noči                | 133937 |
| Samostojni potnik                  | 108545 |
| Bivanje: 3 noči                | 95821  |
| Službeno potovanje                  | 82939  |
| Skupina                          | 65392  |
| Družina z majhnimi otroki     | 61015  |
| Bivanje: 4 noči                | 47817  |
| Dvoposteljna soba                    | 35207  |
| Standardna dvoposteljna soba           | 32248  |
| Nadstandardna dvoposteljna soba           | 31393  |
| Družina z večjimi otroki     | 26349  |
| Deluxe dvoposteljna soba             | 24823  |
| Dvoposteljna soba z zakonsko ali ločenima posteljama            | 22393  |
| Bivanje: 5 noči                | 20845  |
| Standardna dvoposteljna soba z zakonsko ali ločenima posteljama   | 17483  |
| Klasična dvoposteljna soba            | 16989  |
| Nadstandardna dvoposteljna soba z zakonsko ali ločenima posteljama   | 13570  |
| 2 sobi                        | 12393  |

Nekatere pogoste oznake, kot je `Submitted from a mobile device` nam ne koristijo, zato bi jih bilo smiselno odstraniti pred štetjem pojavitev fraz, vendar je ta postopek tako hiter, da jih lahko pustite in jih preprosto prezrete.

### Odstranjevanje oznak o trajanju bivanja

Odstranitev teh oznak je prvi korak; nekoliko zmanjša skupno število oznak, ki jih je treba upoštevati. Upoštevajte, da jih ne odstranite iz nabora podatkov, temveč se odločite, da jih ne boste upoštevali kot vrednosti za štetje, vendar jih/ohranite v naboru podatkov z ocenami.

| Trajanje bivanja   | Število  |
| ---------------- | ------ |
| Bivanje: 1 noč   | 193645 |
| Bivanje: 2 noči | 133937 |
| Bivanje: 3 noči  | 95821  |
| Bivanje: 4 noči | 47817  |
| Bivanje: 5 noči  | 20845  |
| Bivanje: 6 noči | 9776   |
| Bivanje: 7 noči  | 7399   |
| Bivanje: 8 noči | 2502   |
| Bivanje: 9 noči  | 1293   |
| ...              | ...    |

Sobe, apartmaji, studii, stanovanja in podobno se pojavljajo v ogromno različicah. Vsi pomenijo približno isto in za vas niso pomembni, zato jih izločite iz obravnave.

| Vrsta sobe                  | Število |
| ----------------------------- | ----- |
| Dvoposteljna soba                   | 35207 |
| Standardna dvoposteljna soba         | 32248 |
| Nadstandardna dvoposteljna soba          | 31393 |
| Deluxe dvoposteljna soba           | 24823 |
| Dvoposteljna soba z zakonsko ali ločenima posteljama           | 22393 |
| Standardna dvoposteljna soba z zakonsko ali ločenima posteljama | 17483 |
| Klasična dvoposteljna soba           | 16989 |
| Nadstandardna dvoposteljna soba z zakonsko ali ločenima posteljama | 13570 |

Nazadnje, in to je čudovito (saj obdelava sploh ni bila zahtevna), vam ostanejo naslednje *uporabne* oznake:

| Oznaka                                           | Število  |
| --------------------------------------------- | ------ |
| Prostočasno potovanje                                  | 417778 |
| Par                                        | 252294 |
| Samostojni potnik                                | 108545 |
| Službeno potovanje                                 | 82939  |
| Skupina (združeno z »Potniki s prijatelji«) | 67535  |
| Družina z majhnimi otroki                    | 61015  |
| Družina z večjimi otroki                   | 26349  |
| S hišnim ljubljenčkom                                   | 1405   |

Lahko bi trdili, da je `Travellers with friends` enako kot `Group` bolj ali manj, in bilo bi smiselno, da obe oznaki združite, kot je prikazano zgoraj. Koda za prepoznavanje ustreznih oznak je v [zvezku Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Zadnji korak je ustvariti nov stolpec za vsako od teh oznak. Nato za vsako vrstico z oceno dodajte 1, če se `Tag` stolpec ujema z enim od novih stolpcev, sicer pa dodajte 0. Rezultat bo število ocenjevalcev, ki so izbrali ta hotel (v skupnem seštevku) na primer za službeno ali prostočasno potovanje oziroma za potovanje s hišnim ljubljenčkom. To so uporabne informacije pri priporočanju hotela.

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

### Shranite datoteko

Na koncu shranite trenutni nabor podatkov pod novim imenom.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operacije analize sentimenta

V tem zadnjem razdelku boste za stolpce z ocenami uporabili analizo sentimenta in rezultate shranili v nabor podatkov.

## Vaja: naložite in shranite filtrirane podatke

Upoštevajte, da zdaj nalagate filtrirani nabor podatkov, shranjen v prejšnjem razdelku, **ne pa** izvirnega nabora podatkov.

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

### Odstranjevanje nepomembnih besed

Izvajanje analize sentimenta nad stolpcema z negativnimi in pozitivnimi ocenami bi lahko trajalo dolgo. Preizkus na zmogljivem testnem prenosniku s hitrim CPE je trajal od 12 do 14 minut, odvisno od uporabljene knjižnice za analizo sentimenta. To je (razmeroma) dolgo, zato je vredno preveriti, ali je mogoče postopek pospešiti. 

Odstranjevanje nepomembnih besed oziroma pogostih angleških besed, ki ne spreminjajo sentimenta stavka, je prvi korak. Z njihovo odstranitvijo bi morala analiza sentimenta potekati hitreje, ne da bi bila manj natančna, (saj nepomembne besede ne vplivajo na sentiment, vendar upočasnijo analizo). 

Najdaljša negativna ocena je imela 395 besed, po odstranitvi nepomembnih besed pa jih ima 195.

Odstranjevanje nepomembnih besed je tudi hitro opravilo: na testni napravi je odstranitev teh besed iz dveh stolpcev z ocenami v 515.000 vrsticah trajala 3,3 sekunde. Pri vas lahko traja nekoliko več ali manj, odvisno od hitrosti CPE naprave, količine RAM-a, tega, ali imate SSD, in nekaterih drugih dejavnikov. Ker je postopek razmeroma kratek, se ga splača izvesti, če skrajša čas analize sentimenta.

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

### Izvajanje analize sentimenta

Zdaj izračunajte sentiment za stolpca s pozitivnimi in negativnimi ocenami ter rezultate shranite v 2 nova stolpca. Rezultat analize sentimenta boste primerjali z oceno ocenjevalca za isto oceno. Če na primer analiza sentimenta določi, da je sentiment negativne ocene enak 1, kar pomeni (izjemno pozitiven sentiment) in je sentiment pozitivne ocene prav tako enak 1, ocenjevalec pa je hotelu dal najnižjo možno oceno, potem se besedilo ocene ne ujema z oceno ali pa analizator sentimenta ni pravilno prepoznal sentimenta. Pričakujte, da bodo nekatere ocene sentimenta povsem napačne, kar bo pogosto mogoče pojasniti. Ocena je lahko na primer izjemno sarkastična: »Seveda mi je bilo VŠEČ spati v sobi brez ogrevanja.« Analizator sentimenta jo lahko razume kot pozitiven sentiment, čeprav bi človek ob branju vedel, da gre za sarkazem. 

NLTK ponuja različne analizatorje sentimenta, s katerimi se lahko učite; lahko jih zamenjate in preverite, ali je analiza sentimenta bolj ali manj natančna. Tukaj je uporabljena analiza sentimenta VADER.

> Hutto, C.J. in Gilbert, E.E. (2014). VADER: Varčen model za analizo sentimenta v besedilih družbenih omrežij, ki temelji na pravilih. Osma mednarodna konferenca o spletnih dnevnikih in družbenih medijih (ICWSM-14). Ann Arbor, MI, junij 2014.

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

Ko boste pozneje v programu pripravljeni izračunati sentiment, ga lahko uporabite za vsako oceno tako:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Na mojem računalniku to traja približno 120 sekund, vendar se čas razlikuje od računalnika do računalnika. Če želite izpisati rezultate in preveriti, ali se sentiment ujema z oceno:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Zadnja stvar, ki jo morate narediti z datoteko, preden jo uporabite v izzivu, je, da jo shranite! Razmislite tudi o preureditvi vseh novih stolpcev, da bo delo z njimi lažje (za človeka; gre za kozmetično spremembo).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Zagnati morate celotno kodo za [zvezek za analizo](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (ko zaženete [zvezek za filtriranje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) da ustvarite datoteko Hotel_Reviews_Filtered.csv).

Za ponovitev: koraki so:

1. Izvirna datoteka nabora podatkov **Hotel_Reviews.csv** je bila raziskana v prejšnji lekciji z uporabo [zvezka za raziskovanje podatkov](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv filtrira [zvezek za filtriranje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) in tako nastane **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv obdela [zvezek za analizo sentimenta](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) in tako nastane **Hotel_Reviews_NLP.csv**
4. Uporabite Hotel_Reviews_NLP.csv v spodnjem izzivu NLP

### Zaključek

Na začetku ste imeli nabor podatkov s stolpci in podatki, vendar vseh ni bilo mogoče preveriti ali uporabiti. Podatke ste raziskali, izločili tisto, česar ne potrebujete, oznake pretvorili v nekaj uporabnega, izračunali lastna povprečja, dodali nekaj stolpcev s sentimentom in upajmo, da se naučili kaj zanimivega o obdelavi naravnega besedila.

## [Kviz po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Izziv

Zdaj, ko ste analizirali sentiment svojega nabora podatkov, preverite, ali lahko uporabite strategije, ki ste se jih naučili v tem učnem programu (morda gručenje?) za prepoznavanje vzorcev, povezanih s sentimentom. 

## Pregled in samostojno učenje

Oglejte si [ta modul Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) če želite izvedeti več in uporabiti različna orodja za raziskovanje sentimenta v besedilu.
## Naloga 

[Preizkusite drug nabor podatkov](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->