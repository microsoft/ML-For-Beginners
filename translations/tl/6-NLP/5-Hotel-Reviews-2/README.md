# Pagsusuri ng sentimyento gamit ang mga review ng hotel

Ngayong nasuri mo na nang detalyado ang dataset, panahon nang salain ang mga column at gamitin ang mga teknik ng NLP sa dataset upang makakuha ng mga bagong pananaw tungkol sa mga hotel.

## [Pagsusulit bago ang leksiyon](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Mga Operasyon sa Pagsasala at Pagsusuri ng Sentimyento

Malamang na napansin mo na may ilang problema ang dataset. May mga column na puno ng walang-silbing impormasyon, samantalang tila mali naman ang iba. Kung tama ang mga ito, hindi malinaw kung paano kinuwenta ang mga ito, at hindi mabeberipika nang hiwalay ang mga sagot gamit ang sarili mong mga kalkulasyon.

## Ehersisyo: kaunti pang pagproseso ng datos

Linisin pa nang kaunti ang datos. Magdagdag ng mga column na magiging kapaki-pakinabang sa susunod, baguhin ang mga value sa iba pang column, at ganap na alisin ang ilang column.

1. Paunang pagproseso ng mga column

   1. Alisin ang `lat` at `lng`

   2. Palitan ang `Hotel_Address` mga value ng mga sumusunod na value (kung magkapareho ang pangalan ng lungsod at bansa sa address, palitan ito ng pangalan lamang ng lungsod at bansa).

      Ito lamang ang mga lungsod at bansang nasa dataset:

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

      Maaari ka na ngayong mag-query ng datos ayon sa bansa:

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

2. Iproseso ang mga column ng meta-review ng hotel

  1. Alisin ang `Additional_Number_of_Scoring`

  1. Palitan ang `Total_Number_of_Reviews` ng kabuuang bilang ng mga review para sa hotel na iyon na aktuwal na nasa dataset 

  1. Palitan ang `Average_Score` ng sarili nating kinuwentang marka

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Iproseso ang mga column ng review

   1. Alisin ang `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` at `days_since_review`

   2. Panatilihin ang `Reviewer_Score`, `Negative_Review`, at `Positive_Review` gaya ng mga ito,
     
   3. Panatilihin ang `Tags` sa ngayon

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Iproseso ang mga column ng reviewer

  1. Alisin ang `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Panatilihin ang `Reviewer_Nationality`

### Mga column ng tag

Ang `Tag` column ay may problema dahil isa itong listahan (na nasa anyong teksto) na nakaimbak sa column. Sa kasamaang-palad, hindi palaging pare-pareho ang pagkakasunod-sunod at bilang ng mga subseksiyon sa column na ito. Mahirap para sa isang tao na matukoy ang mga tamang pariralang dapat pagtuunan ng pansin, dahil may 515,000 row at 1427 hotel, at bahagyang magkakaiba ang mga opsiyong mapagpipilian ng reviewer para sa bawat isa. Dito namumukod-tangi ang NLP. Maaari mong suriin ang teksto, hanapin ang mga pinakakaraniwang parirala, at bilangin ang mga ito.

Sa kasamaang-palad, hindi mga iisang salita ang interesado tayo kundi mga pariralang binubuo ng maraming salita (hal. *Biyahe para sa negosyo*). Maaaring tumagal nang napakatagal ang pagpapatakbo ng algorithm na nagbibilang ng dalas ng mga pariralang maraming salita sa napakaraming datos na iyon (6,762,646 na salita) ngunit kung hindi susuriin ang datos, iisipin mong kailangan talaga ang gastos na ito. Dito nakatutulong ang eksploratory data analysis, dahil nakakita ka na ng mga halimbawang tag gaya ng `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , maaari mong itanong kung posibleng lubos na bawasan ang kailangang pagproseso. Mabuti na lang at posible ito—pero kailangan mo munang sundin ang ilang hakbang upang matukoy kung aling mga tag ang mahalaga.

### Pagsasala ng mga tag

Tandaan na layunin ng dataset na magdagdag ng sentimyento at mga column na tutulong sa iyong pumili ng pinakamagandang hotel (para sa iyong sarili o, marahil, para sa isang kliyenteng nag-atas sa iyo na gumawa ng bot na magrerekomenda ng hotel). Kailangan mong tanungin ang sarili mo kung kapaki-pakinabang ba o hindi ang mga tag sa pinal na dataset. Narito ang isang interpretasyon (kung kailangan mo ang dataset para sa ibang layunin, maaaring manatili roon ang ibang mga tag/o hindi isama sa pagpili):

1. Mahalaga ang uri ng biyahe, kaya dapat itong panatilihin
2. Mahalaga ang uri ng grupong panauhin, kaya dapat itong panatilihin
3. Hindi mahalaga ang uri ng kuwarto, suite, o studio na tinuluyan ng bisita (dahil halos magkakapareho ang mga kuwarto sa lahat ng hotel)
4. Hindi mahalaga kung anong device ang ginamit sa pagpapadala ng review
5. Ang bilang ng gabing tinuluyan ng reviewer *ay maaaring* mahalaga kung ipagpapalagay mong mas gusto nila ang hotel dahil mas matagal silang nanatili roon, pero pilit ang ganitong palagay at malamang na hindi ito mahalaga

Sa kabuuan, **panatilihin ang 2 uri ng tag at alisin ang iba pa**.

Una, hindi mo gustong bilangin ang mga tag hangga't wala pa ang mga ito sa mas maayos na format, kaya kailangang alisin ang mga square bracket at panipi. May ilang paraan para gawin ito, pero gusto mo ang pinakamabilis na paraan dahil maaaring matagal magproseso ng napakaraming datos. Mabuti na lang at may madaling paraan ang pandas para gawin ang bawat hakbang.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Magiging ganito ang bawat tag: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Susunod, may matutuklasan tayong problema. May ilang review o row na may 5 column, ang iba ay 3, at ang iba naman ay 6. Bunga ito ng paraan ng pagbuo sa dataset, at mahirap itong ayusin. Gusto mong bilangin ang dalas ng bawat parirala, pero magkakaiba ang pagkakasunod-sunod ng mga ito sa bawat review, kaya maaaring hindi tama ang bilang at maaaring hindi maiugnay sa isang hotel ang tag na nararapat dito.

Sa halip, gagamitin mo sa kapakinabangan natin ang magkakaibang pagkakasunod-sunod, dahil binubuo ng maraming salita ang bawat tag at pinaghihiwalay din ang mga ito ng kuwit! Ang pinakasimpleng paraan para gawin ito ay gumawa ng 6 na pansamantalang column at ilagay ang bawat tag sa column na tumutugma sa pagkakasunod-sunod nito sa tag. Pagkatapos, maaari mong pagsamahin ang 6 na column sa iisang malaking column at patakbuhin ang `value_counts()` method sa kinalabasang column. Kapag inilimbag mo iyon, makikita mong may 2428 natatanging tag. Narito ang isang maliit na halimbawa:

| Tag                            | Bilang  |
| ------------------------------ | ------ |
| Leisure trip                   | 417778 |
| Submitted from a mobile device | 307640 |
| Couple                         | 252294 |
| Stayed 1 night                 | 193645 |
| Stayed 2 nights                | 133937 |
| Solo traveler                  | 108545 |
| Stayed 3 nights                | 95821  |
| Business trip                  | 82939  |
| Group                          | 65392  |
| Family with young children     | 61015  |
| Stayed 4 nights                | 47817  |
| Double Room                    | 35207  |
| Standard Double Room           | 32248  |
| Superior Double Room           | 31393  |
| Family with older children     | 26349  |
| Deluxe Double Room             | 24823  |
| Double or Twin Room            | 22393  |
| Stayed 5 nights                | 20845  |
| Standard Double or Twin Room   | 17483  |
| Classic Double Room            | 16989  |
| Superior Double or Twin Room   | 13570  |
| 2 rooms                        | 12393  |

Walang pakinabang sa atin ang ilang karaniwang tag gaya ng `Submitted from a mobile device` kaya maaaring mainam na alisin ang mga ito bago bilangin ang paglitaw ng mga parirala, pero napakabilis lang ng operasyong ito kaya maaari mo ring panatilihin ang mga ito at huwag na lang pansinin.

### Pag-aalis ng mga tag para sa haba ng pananatili

Unang hakbang ang pag-aalis sa mga tag na ito; bahagya nitong binabawasan ang kabuuang bilang ng mga tag na kailangang isaalang-alang. Tandaan na hindi mo inaalis ang mga ito sa dataset, kundi pinipili mo lamang na huwag isaalang-alang ang mga ito bilang mga value na bibilangin at/panatilihin sa dataset ng mga review.

| Haba ng pananatili   | Bilang  |
| ---------------- | ------ |
| Stayed 1 night   | 193645 |
| Stayed  2 nights | 133937 |
| Stayed 3 nights  | 95821  |
| Stayed  4 nights | 47817  |
| Stayed 5 nights  | 20845  |
| Stayed  6 nights | 9776   |
| Stayed 7 nights  | 7399   |
| Stayed  8 nights | 2502   |
| Stayed 9 nights  | 1293   |
| ...              | ...    |

Napakaraming uri ng kuwarto, suite, studio, apartment, at iba pa. Halos magkakapareho ang ibig sabihin ng mga ito at hindi mahalaga sa iyo, kaya alisin ang mga ito sa mga isasaalang-alang.

| Uri ng kuwarto                  | Bilang |
| ----------------------------- | ----- |
| Double Room                   | 35207 |
| Standard  Double Room         | 32248 |
| Superior Double Room          | 31393 |
| Deluxe  Double Room           | 24823 |
| Double or Twin Room           | 22393 |
| Standard  Double or Twin Room | 17483 |
| Classic Double Room           | 16989 |
| Superior  Double or Twin Room | 13570 |

Sa wakas, at nakakatuwa ito, (dahil hindi gaanong pagproseso ang kinailangan), ang matitira sa iyo ay ang mga sumusunod na *kapaki-pakinabang na* tag:

| Tag                                           | Bilang  |
| --------------------------------------------- | ------ |
| Leisure trip                                  | 417778 |
| Couple                                        | 252294 |
| Solo  traveler                                | 108545 |
| Business trip                                 | 82939  |
| Group (na pinagsama sa Travellers with friends) | 67535  |
| Family with young children                    | 61015  |
| Family  with older children                   | 26349  |
| With a  pet                                   | 1405   |

Maaari mong ipangatwiran na ang `Travellers with friends` ay kapareho ng `Group` o halos kapareho nito, at makatuwirang pagsamahin ang dalawa gaya ng nasa itaas. Ang code para matukoy ang mga tamang tag ay nasa [notebook na Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Ang huling hakbang ay gumawa ng mga bagong column para sa bawat isa sa mga tag na ito. Pagkatapos, para sa bawat row ng review, kung tumutugma ang `Tag` column sa isa sa mga bagong column, maglagay ng 1; kung hindi, maglagay ng 0. Ang magiging resulta ay bilang ng mga reviewer na pumili sa hotel na ito (sa kabuuan) halimbawa, para sa negosyo kumpara sa paglilibang, o para sa pagdadala ng alagang hayop. Kapaki-pakinabang ang impormasyong ito kapag nagrerekomenda ng hotel.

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

### I-save ang iyong file

Panghuli, i-save ang dataset sa kasalukuyang anyo nito gamit ang bagong pangalan.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Mga Operasyon sa Pagsusuri ng Sentimyento

Sa huling bahaging ito, ilalapat mo ang pagsusuri ng sentimyento sa mga column ng review at ise-save ang mga resulta sa isang dataset.

## Ehersisyo: i-load at i-save ang nasalang datos

Tandaan na ngayon ay nilo-load mo ang nasalang dataset na na-save sa nakaraang bahagi, **hindi** ang orihinal na dataset.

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

### Pag-aalis ng mga salitang pantigil

Kung magsasagawa ka ng pagsusuri ng sentimyento sa mga column ng negatibo at positibong review, maaaring matagalan ito. Nang subukan ito sa isang makapangyarihang test laptop na may mabilis na CPU, umabot nang 12–14 minuto depende sa ginamit na sentiment library. Medyo (matagal) iyon, kaya sulit alamin kung mapabibilis ito. 

Ang unang hakbang ay alisin ang mga salitang pantigil, o karaniwang salitang Ingles na hindi nagbabago sa sentimyento ng pangungusap. Sa pag-aalis sa mga ito, dapat na mas mabilis tumakbo ang pagsusuri ng sentimyento nang hindi nababawasan ang katumpakan (dahil hindi nakaaapekto sa sentimyento ang mga salitang pantigil, pero nagpapabagal ang mga ito sa pagsusuri). 

May 395 salita ang pinakamahabang negatibong review, pero 195 na lang ito matapos alisin ang mga salitang pantigil.

Mabilis ding operasyon ang pag-aalis ng mga salitang pantigil: 3.3 segundo ang kinailangan upang alisin ang mga ito sa 2 column ng review sa 515,000 row gamit ang test device. Maaaring mas kaunti o mas maraming oras ang kailangan depende sa bilis ng CPU ng iyong device, RAM, kung may SSD ka o wala, at iba pang salik. Dahil maikli lang ang operasyon, sulit itong gawin kung mapabibilis nito ang pagsusuri ng sentimyento.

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

### Pagsasagawa ng pagsusuri ng sentimyento

Dapat mo na ngayong kalkulahin ang pagsusuri ng sentimyento para sa mga column ng negatibo at positibong review, at itala ang resulta sa 2 bagong column. Ihahambing ang resulta ng pagsusuri ng sentimyento sa marka ng reviewer para sa mismong review. Halimbawa, kung ayon sa pagsusuri, ang sentimyento ng negatibong review ay 1 (napakapositibong sentimyento) at 1 ang sentimyento ng positibong review, pero pinakamababang posibleng marka ang ibinigay ng reviewer sa hotel, maaaring hindi tugma ang teksto ng review sa marka, o maaaring hindi natukoy nang tama ng sentiment analyser ang sentimyento. Asahan mong may ilang marka ng sentimyento na lubos na mali, at kadalasan ay may maipapaliwanag dito. Halimbawa, maaaring lubhang mapanuyang-puri ang review: "Siyempre, gustung-gusto ko ang pagtulog sa kwartong walang pampainit" at isipin ng sentiment analyser na positibo ang sentimyento, kahit alam ng taong babasa rito na sarkastiko ito. 

Nagbibigay ang NLTK ng iba't ibang sentiment analyser na maaari mong pag-aralan; maaari mong palitan ang mga ito at tingnan kung mas tama o hindi ang resulta ng sentimyento. Dito ginagamit ang pagsusuri ng sentimyento ng VADER.

> Hutto, C.J. at Gilbert, E.E. (2014). VADER: Isang Matipid na Modelong Nakabatay sa mga Tuntunin para sa Pagsusuri ng Sentimyento sa Teksto ng Social Media. Ikawalong Pandaigdigang Kumperensya sa mga Weblog at Social Media (ICWSM-14). Ann Arbor, MI, Hunyo 2014.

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

Kapag handa ka nang magkalkula ng sentimyento sa susunod na bahagi ng iyong programa, maaari mo itong ilapat sa bawat review gaya ng sumusunod:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Tumatagal ito nang humigit-kumulang 120 segundo sa computer ko, pero mag-iiba ito sa bawat computer. Kung gusto mong i-print ang mga resulta at tingnan kung tumutugma ang sentimyento sa review:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Ang pinakahuling dapat gawin sa file bago ito gamitin sa hamon ay i-save ito! Dapat mo ring pag-isipang isaayos muli ang lahat ng bago mong column para madali itong gamitin (ng isang tao; kosmetikong pagbabago lamang ito).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Dapat mong patakbuhin ang buong code para sa [notebook ng pagsusuri](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (pagkatapos mong patakbuhin ang [notebook mo para sa pag-filter](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) upang buuin ang Hotel_Reviews_Filtered.csv file).

Bilang pagbabalik-aral, ito ang mga hakbang:

1. File ng orihinal na dataset **Hotel_Reviews.csv** ay sinuri sa nakaraang aralin gamit ang [notebook ng paggalugad](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv ay sinala gamit ang [notebook ng pag-filter](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) na nagresulta sa **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv ay pinroseso gamit ang [notebook ng pagsusuri ng sentimyento](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) na nagresulta sa **Hotel_Reviews_NLP.csv**
4. Gamitin ang Hotel_Reviews_NLP.csv sa NLP Challenge sa ibaba

### Konklusyon

Noong nagsimula ka, mayroon kang dataset na may mga column at datos, pero hindi lahat ng ito ay mabeberipika o magagamit. Sinaliksik mo ang datos, inalis ang hindi mo kailangan, ginawang kapaki-pakinabang ang mga tag, kinalkula ang sarili mong mga average, nagdagdag ng ilang column ng sentimyento at sana ay may natutuhan kang mga kawili-wiling bagay tungkol sa pagproseso ng natural na teksto.

## [Pagsusulit pagkatapos ng lektura](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Hamon

Ngayong nasuri mo na ang sentimyento ng dataset mo, tingnan kung magagamit mo ang mga estratehiyang natutuhan mo sa kurikulum na ito (marahil ay clustering?) upang matukoy ang mga padron sa sentimyento. 

## Pagrepaso at Sariling Pag-aaral

Kunin ang [modyul na ito sa Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) upang matuto pa at gumamit ng iba't ibang tool sa pagsusuri ng sentimyento sa teksto.
## Takdang-Aralin 

[Subukan ang ibang dataset](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->