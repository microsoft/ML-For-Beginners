# Uchambuzi wa hisia kwa kutumia maoni ya hoteli

Sasa kwa kuwa umechunguza mkusanyiko wa data kwa kina, ni wakati wa kuchuja safu wima na kisha kutumia mbinu za NLP kwenye mkusanyiko wa data ili kupata maarifa mapya kuhusu hoteli.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Uchujaji na Uendeshaji wa Uchambuzi wa Hisia

Kama ulivyoona, mkusanyiko wa data una matatizo kadhaa. Baadhi ya safu wima zimejazwa na taarifa zisizo na manufaa, na nyingine zinaonekana kuwa na makosa. Hata kama ni sahihi, haijulikani jinsi zilivyokokotolewa, na majibu hayawezi kuthibitishwa kwa kujitegemea kwa kutumia hesabu zako mwenyewe.

## Zoezi: uchakataji zaidi kidogo wa data

Safisha data zaidi kidogo. Ongeza safu wima zitakazofaa baadaye, badilisha thamani katika safu wima nyingine, na uondoe kabisa baadhi ya safu wima.

1. Uchakataji wa awali wa safu wima

   1. Ondoa `lat` na `lng`

   2. Badilisha `Hotel_Address` thamani kwa thamani zifuatazo (ikiwa anwani ina jina la jiji na nchi, ibadilishe iwe jiji na nchi pekee).

      Haya ndiyo majiji na nchi pekee katika mkusanyiko wa data:

      Amsterdam, Netherlands

      Barcelona, Spain

      London, United Kingdom

      Milan, Italy

      Paris, France

      Vienna, Austria 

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

      Sasa unaweza kutafuta data katika kiwango cha nchi:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Netherlands |    105     |
      | Barcelona, Spain       |    211     |
      | London, United Kingdom |    400     |
      | Milan, Italy           |    162     |
      | Paris, France          |    458     |
      | Vienna, Austria        |    158     |

2. Chakata safu wima za ukaguzi wa meta wa hoteli

  1. Ondoa `Additional_Number_of_Scoring`

  1. Badilisha `Total_Number_of_Reviews` kwa jumla ya idadi ya maoni ya hoteli hiyo yaliyo kwenye mkusanyiko wa data 

  1. Badilisha `Average_Score` kwa alama tuliyokokotoa wenyewe

  ```python
  # Drop `Additional_Number_of_Scoring`
  df.drop(["Additional_Number_of_Scoring"], axis = 1, inplace=True)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Chakata safu wima za maoni

   1. Ondoa `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` na `days_since_review`

   2. Hifadhi `Reviewer_Score`, `Negative_Review`, na `Positive_Review` kama zilivyo,
     
   3. Hifadhi `Tags` kwa sasa

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Chakata safu wima za wakaguzi

  1. Ondoa `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Hifadhi `Reviewer_Nationality`

### Safu wima za lebo

Safu ya `Tag` ina matatizo kwa kuwa ni orodha (iliyo katika mfumo wa maandishi) iliyohifadhiwa kwenye safu wima. Kwa bahati mbaya, mpangilio na idadi ya sehemu ndogo katika safu wima hii si sawa kila wakati. Ni vigumu kwa mtu kutambua vifungu sahihi vya kuvutiwa navyo, kwa sababu kuna safu 515,000 na hoteli 1427, na kila moja ina chaguo tofauti kidogo ambazo mkaguzi anaweza kuchagua. Hapa ndipo NLP hufanya kazi vizuri. Unaweza kuchanganua maandishi na kupata vifungu vinavyotumika mara nyingi zaidi, kisha uhesabu mara vinapotokea.

Kwa bahati mbaya, hatuvutiwi na maneno moja moja, bali vifungu vya maneno mengi (kwa mfano, *Safari ya kikazi*). Kuendesha algoriti ya usambazaji wa marudio ya vifungu vya maneno mengi kwenye data nyingi hivyo (maneno 6762646) kunaweza kuchukua muda mwingi sana, lakini bila kuangalia data, inaweza kuonekana kuwa gharama hiyo haiwezi kuepukika. Hapa ndipo uchanganuzi wa data wa kiuchunguzi huwa na manufaa, kwa sababu umeona sampuli ya lebo kama vile `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , unaweza kuanza kujiuliza kama inawezekana kupunguza kwa kiasi kikubwa uchakataji unaohitajika. Kwa bahati nzuri, inawezekana—lakini kwanza unahitaji kufuata hatua chache ili kubaini lebo unazozihitaji.

### Kuchuja lebo

Kumbuka kuwa lengo la mkusanyiko wa data ni kuongeza uchanganuzi wa hisia na safu wima zitakazokusaidia kuchagua hoteli bora (kwa ajili yako mwenyewe au, labda, kazi ya mteja aliyekupa jukumu la kutengeneza roboti ya kutoa mapendekezo ya hoteli). Unahitaji kujiuliza kama lebo zina manufaa au la katika mkusanyiko wa mwisho wa data. Hapa kuna tafsiri moja (ikiwa ulihitaji mkusanyiko wa data kwa sababu nyingine, lebo tofauti zingeweza kubaki/nje ya uteuzi):

1. Aina ya safari ni muhimu, na inapaswa kubaki
2. Aina ya kundi la wageni ni muhimu, na inapaswa kubaki
3. Aina ya chumba, chumba maalumu au studio aliyokaa mgeni haina umuhimu (hoteli zote kimsingi zina vyumba vinavyofanana)
4. Kifaa kilichotumiwa kutuma maoni hakina umuhimu
5. Idadi ya usiku aliyoikaa mkaguzi *inaweza* kuwa muhimu ikiwa unahusisha kukaa kwa muda mrefu na kupenda hoteli zaidi, lakini hilo ni dhana dhaifu na huenda halina umuhimu

Kwa muhtasari, **hifadhi aina 2 za lebo na uondoe nyingine**.

Kwanza, hutaki kuhesabu lebo kabla hazijawekwa katika muundo bora, kwa hiyo unahitaji kuondoa mabano ya mraba na alama za kunukuu. Unaweza kufanya hivyo kwa njia kadhaa, lakini unahitaji kuchagua njia ya haraka zaidi kwa sababu kuchakata data nyingi kunaweza kuchukua muda mrefu. Kwa bahati nzuri, pandas ina njia rahisi ya kutekeleza kila hatua kati ya hizi.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Kila lebo inakuwa kitu kama hiki: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Kisha tunapata tatizo. Baadhi ya maoni, au safu, zina safu wima 5, baadhi 3, na baadhi 6. Hii imetokana na jinsi mkusanyiko wa data ulivyoundwa, na ni vigumu kurekebisha. Unataka kupata hesabu ya marudio ya kila kifungu, lakini mpangilio wake hutofautiana katika kila maoni, kwa hiyo hesabu inaweza kuwa si sahihi, na hoteli inaweza kukosa kupewa lebo inayostahili.

Badala yake, utatumia mpangilio tofauti huo kwa faida yetu, kwa kuwa kila lebo ina maneno mengi lakini pia imetenganishwa kwa koma! Njia rahisi zaidi ya kufanya hivyo ni kuunda safu wima 6 za muda na kuweka kila lebo kwenye safu wima inayolingana na mpangilio wake ndani ya lebo. Kisha unaweza kuunganisha safu wima hizo 6 kuwa safu wima moja kubwa na kutumia `value_counts()` mbinu hiyo kwenye safu wima iliyopatikana. Ukichapisha matokeo hayo, utaona kuwa kulikuwa na lebo 2428 za kipekee. Hapa kuna sampuli ndogo:

| Lebo                            | Idadi  |
| ------------------------------ | ------ |
| Safari ya burudani                   | 417778 |
| Imetumwa kutoka kwenye kifaa cha mkononi | 307640 |
| Wanandoa                         | 252294 |
| Alikaa usiku 1                 | 193645 |
| Alikaa usiku 2                | 133937 |
| Msafiri peke yake                  | 108545 |
| Alikaa usiku 3                | 95821  |
| Safari ya kikazi                  | 82939  |
| Kundi                          | 65392  |
| Familia yenye watoto wadogo     | 61015  |
| Alikaa usiku 4                | 47817  |
| Chumba cha watu wawili                    | 35207  |
| Chumba cha kawaida cha watu wawili           | 32248  |
| Chumba bora cha watu wawili           | 31393  |
| Familia yenye watoto wakubwa     | 26349  |
| Chumba cha kifahari cha watu wawili             | 24823  |
| Chumba cha watu wawili au vitanda viwili            | 22393  |
| Alikaa usiku 5                | 20845  |
| Chumba cha kawaida cha watu wawili au vitanda viwili   | 17483  |
| Chumba cha kawaida cha watu wawili            | 16989  |
| Chumba bora cha watu wawili au vitanda viwili   | 13570  |
| vyumba 2                        | 12393  |

Baadhi ya lebo zinazotumika sana kama `Submitted from a mobile device` hazina manufaa kwetu, kwa hiyo inaweza kuwa bora kuziondoa kabla ya kuhesabu mara ambazo vifungu vinatokea, lakini ni operesheni ya haraka sana hivi kwamba unaweza kuziacha na kuzipuuza.

### Kuondoa lebo za muda wa kukaa

Kuondoa lebo hizi ni hatua ya 1; kunapunguza kidogo jumla ya lebo zitakazozingatiwa. Kumbuka kwamba huziondoi kwenye mkusanyiko wa data, bali unachagua tu kutozizingatia kama thamani za kuhesabu/na kuzihifadhi katika mkusanyiko wa data ya maoni.

| Muda wa kukaa   | Idadi  |
| ---------------- | ------ |
| Alikaa usiku 1   | 193645 |
| Alikaa usiku 2 | 133937 |
| Alikaa usiku 3  | 95821  |
| Alikaa usiku 4 | 47817  |
| Alikaa usiku 5  | 20845  |
| Alikaa usiku 6 | 9776   |
| Alikaa usiku 7  | 7399   |
| Alikaa usiku 8 | 2502   |
| Alikaa usiku 9  | 1293   |
| ...              | ...    |

Kuna aina nyingi sana za vyumba, vyumba maalumu, studio, fleti na kadhalika. Vyote vina maana inayokaribiana na havina umuhimu kwako, kwa hiyo viondoe kwenye orodha ya vinavyozingatiwa.

| Aina ya chumba                  | Idadi |
| ----------------------------- | ----- |
| Chumba cha watu wawili                   | 35207 |
| Chumba cha kawaida cha watu wawili         | 32248 |
| Chumba bora cha watu wawili          | 31393 |
| Chumba cha kifahari cha watu wawili           | 24823 |
| Chumba cha watu wawili au vitanda viwili           | 22393 |
| Chumba cha kawaida cha watu wawili au vitanda viwili | 17483 |
| Chumba cha kawaida cha watu wawili           | 16989 |
| Chumba bora cha watu wawili au vitanda viwili | 13570 |

Hatimaye, na hili linapendeza (kwa sababu halikuhitaji uchakataji mwingi hata kidogo), utabaki na *lebo* zifuatazo zenye manufaa:

| Lebo                                           | Idadi  |
| --------------------------------------------- | ------ |
| Safari ya burudani                                  | 417778 |
| Wanandoa                                        | 252294 |
| Msafiri peke yake                                | 108545 |
| Safari ya kikazi                                 | 82939  |
| Kundi (ikiunganishwa na Wasafiri walio na marafiki) | 67535  |
| Familia yenye watoto wadogo                    | 61015  |
| Familia yenye watoto wakubwa                   | 26349  |
| Akiwa na mnyama kipenzi                                   | 1405   |

Unaweza kusema kwamba `Travellers with friends` ni sawa na `Group` kwa kiasi kikubwa, na itakuwa sawa kuziunganisha hizi mbili kama ilivyo hapo juu. Msimbo wa kutambua lebo sahihi uko katika [daftari la Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Hatua ya mwisho ni kuunda safu wima mpya kwa kila moja ya lebo hizi. Kisha, kwa kila safu ya maoni, ikiwa safu wima ya `Tag` inafanana na mojawapo ya safu wima mpya, ongeza 1; la sivyo, ongeza 0. Matokeo ya mwisho yatakuwa hesabu ya idadi ya wakaguzi waliochagua hoteli hii (kwa jumla) kwa mfano, kwa safari za kikazi dhidi ya za burudani, au kwa kuleta mnyama kipenzi; haya ni maelezo yenye manufaa unapopendekeza hoteli.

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

### Hifadhi faili yako

Hatimaye, hifadhi mkusanyiko wa data kama ulivyo sasa kwa jina jipya.

```python
df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1, inplace=True)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Uendeshaji wa Uchambuzi wa Hisia

Katika sehemu hii ya mwisho, utatumia uchambuzi wa hisia kwenye safu wima za maoni na kuhifadhi matokeo kwenye mkusanyiko wa data.

## Zoezi: pakia na uhifadhi data iliyochujwa

Kumbuka kuwa sasa unapakia mkusanyiko wa data uliochujwa uliohifadhiwa katika sehemu iliyotangulia, **si** mkusanyiko wa data asilia.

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

### Kuondoa maneno ya kawaida yasiyo na umuhimu

Ukiendesha Uchambuzi wa Hisia kwenye safu wima za maoni hasi na chanya, inaweza kuchukua muda mrefu. Katika jaribio lililofanywa kwenye kompyuta mpakato yenye nguvu na CPU ya haraka, ilichukua dakika 12–14 kutegemea maktaba ya uchambuzi wa hisia iliyotumiwa. Huo ni (muda mrefu kiasi) , kwa hiyo inafaa kuchunguza kama inaweza kuharakishwa. 

Kuondoa maneno ya kawaida, yaani maneno ya Kiingereza yanayotumika sana ambayo hayabadili hisia ya sentensi, ni hatua ya kwanza. Kwa kuyaondoa, uchambuzi wa hisia unapaswa kuwa wa haraka zaidi, bila kupoteza usahihi (kwa kuwa maneno hayo hayaathiri hisia, lakini hupunguza kasi ya uchanganuzi). 

Maoni hasi marefu zaidi yalikuwa na maneno 395, lakini baada ya kuondoa maneno ya kawaida, yana maneno 195.

Kuondoa maneno ya kawaida pia ni operesheni ya haraka: kuyaondoa kwenye safu wima 2 za maoni katika safu 515,000 kulichukua sekunde 3.3 kwenye kifaa cha majaribio. Huenda ikachukua muda mfupi au mrefu kidogo kwako, kutegemea kasi ya CPU ya kifaa chako, RAM, kama una SSD au la, na mambo mengine. Kwa kuwa operesheni hii ni fupi kiasi, ikiwa itaboresha muda wa uchambuzi wa hisia, basi inafaa kuifanya.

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

### Kufanya uchambuzi wa hisia

Sasa unapaswa kukokotoa uchambuzi wa hisia kwa safu wima za maoni hasi na chanya, na kuhifadhi matokeo katika safu wima 2 mpya. Jaribio la hisia litakuwa kulinganisha matokeo na alama ya mkaguzi kwa maoni hayo hayo. Kwa mfano, ikiwa uchanganuzi wa hisia utaamua kuwa maoni hasi yana hisia ya (chanya kupita kiasi) na maoni chanya yana hisia ya 1, lakini mkaguzi ameipa hoteli alama ya chini kabisa, basi huenda maandishi ya maoni hayaendani na alama, au kichanganuzi cha hisia hakikuweza kutambua hisia kwa usahihi. Tarajia baadhi ya alama za hisia kuwa na makosa kabisa, na mara nyingi hilo litaelezeka; kwa mfano, huenda maoni yakawa ya kejeli sana: “Bila shaka NILIPENDA kulala katika chumba kisicho na mfumo wa kupasha joto,” na kichanganuzi cha hisia kikadhani kuwa hisia hiyo ni chanya, ingawa mtu anayesoma angejua kuwa ni kejeli. 

NLTK hutoa vichanganuzi tofauti vya hisia vya kujifunzia, na unaweza kuvibadilisha na kuona kama matokeo ya hisia yanakuwa sahihi zaidi au chini. Hapa tunatumia uchanganuzi wa hisia wa VADER.

> Hutto, C.J. na Gilbert, E.E. (2014). VADER: Mfano wa Kihisishi wa Kanuni Chache kwa Uchambuzi wa Hisia katika Maandishi ya Mitandao ya Kijamii. Mkutano wa Nane wa Kimataifa kuhusu Blogu za Wavuti na Mitandao ya Kijamii (ICWSM-14). Ann Arbor, MI, Juni 2014.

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

Baadaye katika programu yako, ukiwa tayari kukokotoa hisia, unaweza kuitumia kwa kila maoni kama ifuatavyo:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Hii huchukua takriban sekunde 120 kwenye kompyuta yangu, lakini muda utatofautiana kulingana na kompyuta. Ikiwa ungependa kuchapisha matokeo na kuona kama hisia inalingana na maoni:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Jambo la mwisho kabisa la kufanya kwenye faili kabla ya kuitumia katika changamoto ni kuihifadhi! Unapaswa pia kupanga upya safu wima zako zote mpya ili iwe rahisi kuzitumia (kwa mtu; ni mabadiliko ya mwonekano tu).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Unapaswa kuendesha msimbo wote wa [daftari la uchanganuzi](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (baada ya kuendesha [daftari lako la uchujaji](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ili kuunda faili ya Hotel_Reviews_Filtered.csv).

Kwa muhtasari, hatua ni hizi:

1. Faili ya seti asilia ya data **Hotel_Reviews.csv** inachunguzwa katika somo lililotangulia kwa kutumia [daftari la uchunguzi](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv inachujwa kwa kutumia [daftari la uchujaji](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) na kutoa **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv inachakatwa na [daftari la uchanganuzi wa hisia](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) na kutoa **Hotel_Reviews_NLP.csv**
4. Tumia Hotel_Reviews_NLP.csv katika Changamoto ya NLP iliyo hapa chini

### Hitimisho

Ulipoanza, ulikuwa na seti ya data yenye safu wima na data, lakini si yote ambayo yangeweza kuthibitishwa au kutumiwa. Umechunguza data, umeondoa usichohitaji, umebadilisha lebo kuwa kitu chenye manufaa, umehesabu wastani wako mwenyewe, umeongeza baadhi ya safu wima za hisia na, tunatumaini, umejifunza mambo ya kuvutia kuhusu kuchakata maandishi ya kawaida.

## [Jaribio baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Changamoto

Sasa kwa kuwa seti yako ya data imechanganuliwa kwa ajili ya hisia, angalia kama unaweza kutumia mikakati uliyojifunza katika mtaala huu (labda kuunda makundi?) ili kubaini mifumo inayohusiana na hisia. 

## Mapitio na Kujisomea

Chukua [moduli hii ya Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) ili kujifunza zaidi na kutumia zana tofauti kuchunguza hisia katika maandishi.
## Kazi ya kuwasilisha 

[Jaribu seti tofauti ya data](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->