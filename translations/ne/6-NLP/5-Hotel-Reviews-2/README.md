# होटल समीक्षाहरूसँगको भावना विश्लेषण

अब तपाईंले डेटासेटलाई विस्तृत रूपमा अन्वेषण गरिसक्नुभएको छ, स्तम्भहरू फिल्टर गर्ने र त्यसपछि होटलहरूबारे नयाँ जानकारी प्राप्त गर्न डेटासेटमा NLP प्रविधिहरू प्रयोग गर्ने समय आएको छ।

## [पाठअघि क्विज](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### फिल्टर गर्ने र भावना विश्लेषणका कार्यहरू

तपाईंले सायद याद गर्नुभएझैँ, डेटासेटमा केही समस्याहरू छन्। केही स्तम्भहरूमा कुनै काम नलाग्ने जानकारी भरिएको छ, अरू गलत जस्ता देखिन्छन्। ती सही भए पनि, तिनको गणना कसरी गरियो भन्ने स्पष्ट छैन र तपाईंले आफैँ गणना गरेर उत्तरहरू स्वतन्त्र रूपमा जाँच्न सक्नुहुन्न।

## अभ्यास: केही थप डेटा प्रशोधन

डेटालाई अझ केही सफा गर्नुहोस्। पछि उपयोगी हुने स्तम्भहरू थप्नुहोस्, अन्य स्तम्भहरूका मानहरू परिवर्तन गर्नुहोस् र केही स्तम्भहरू पूर्ण रूपमा हटाउनुहोस्।

1. प्रारम्भिक स्तम्भ प्रशोधन

   1. हटाउनुहोस् `lat` र `lng`

   2. प्रतिस्थापन गर्नुहोस् `Hotel_Address` मानहरूलाई निम्न मानहरूबाट (ठेगानामा सहर र देशको नाम दुवै भएमा, त्यसलाई सहर र देशको नाममा मात्र परिवर्तन गर्नुहोस्).

      डेटासेटमा यी सहर र देशहरू मात्र छन्:

      एम्स्टर्डम, नेदरल्यान्ड्स

      बार्सिलोना, स्पेन

      लन्डन, संयुक्त अधिराज्य

      मिलान, इटाली

      पेरिस, फ्रान्स

      भियना, अस्ट्रिया 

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

      अब तपाईं देश-स्तरको डेटा क्वेरी गर्न सक्नुहुन्छ:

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

2. होटलका मेटा-समीक्षा स्तम्भहरू प्रशोधन गर्नुहोस्

  1. हटाउनुहोस् `Additional_Number_of_Scoring`

  1. प्रतिस्थापन गर्नुहोस् `Total_Number_of_Reviews` त्यस होटलका डेटासेटमा वास्तवमै रहेका समीक्षाहरूको कुल सङ्ख्याले 

  1. प्रतिस्थापन गर्नुहोस् `Average_Score` हाम्रो आफ्नै गणना गरिएको स्कोरले

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. समीक्षा स्तम्भहरू प्रशोधन गर्नुहोस्

   1. हटाउनुहोस् `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` र `days_since_review`

   2. राख्नुहोस् `Reviewer_Score`, `Negative_Review`, र `Positive_Review` जस्ताको तस्तै,
     
   3. राख्नुहोस् `Tags` अहिलेका लागि

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. समीक्षकका स्तम्भहरू प्रशोधन गर्नुहोस्

  1. हटाउनुहोस् `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. राख्नुहोस् `Reviewer_Nationality`

### ट्याग स्तम्भहरू

यो `Tag` स्तम्भ समस्याजनक छ, किनकि यो पाठका रूपमा (सूची) स्तम्भमा भण्डारण गरिएको छ। दुर्भाग्यवश, यस स्तम्भका उपखण्डहरूको क्रम र सङ्ख्या सधैँ उस्तै हुँदैन। रुचिका सही वाक्यांशहरू मानिसले पहिचान गर्न कठिन हुन्छ, किनकि यहाँ ५१५,००० पङ्क्ति र १४२७ होटल छन्, र प्रत्येकमा समीक्षकले रोज्न सक्ने विकल्पहरू अलि फरक छन्। यहीँ NLP उपयोगी हुन्छ। तपाईं पाठ स्क्यान गरेर सबैभन्दा धेरै प्रयोग भएका वाक्यांशहरू फेला पार्न र तिनको गणना गर्न सक्नुहुन्छ।

दुर्भाग्यवश, हामी एकल शब्दमा होइन, धेरै शब्द भएका वाक्यांशमा रुचि राख्छौँ (जस्तै *व्यावसायिक यात्रा*)। यति धेरै डेटामा बहु-शब्द आवृत्ति वितरण एल्गोरिदम चलाउन (६७६२६४६ शब्द) असाधारण रूपमा धेरै समय लाग्न सक्छ, तर डेटा नहेरीकन यो आवश्यक खर्च हो जस्तो देखिन्छ। यहीँ अन्वेषणात्मक डेटा विश्लेषण उपयोगी हुन्छ, किनकि तपाईंले यस्ता ट्यागहरूको नमुना देख्नुभएको छ `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , त्यसैले तपाईंले गर्नुपर्ने प्रशोधन धेरै घटाउन सम्भव छ कि भनेर सोध्न थाल्न सक्नुहुन्छ। भाग्यवश, सम्भव छ—तर पहिले रुचिका ट्यागहरू पहिचान गर्न केही चरणहरू पूरा गर्नुपर्छ।

### ट्यागहरू फिल्टर गर्ने

डेटासेटको उद्देश्य तपाईंलाई सबैभन्दा राम्रो होटल छान्न मद्दत गर्ने भावना र स्तम्भहरू थप्नु हो भन्ने कुरा सम्झनुहोस् (आफ्नो लागि वा तपाईंलाई होटल सिफारिस गर्ने बोट बनाउन लगाउने ग्राहकको लागि)। अन्तिम डेटासेटमा ट्यागहरू उपयोगी छन् कि छैनन् भनेर आफैँलाई सोध्नुपर्छ। यसको एउटा व्याख्या यस्तो छ (यदि तपाईंलाई अन्य प्रयोजनका लागि डेटासेट चाहिएको भए, फरक ट्यागहरू राख्न सकिन्थ्यो/छनोटबाट):

1. यात्राको प्रकार सान्दर्भिक छ, त्यसैले यसलाई राख्नुपर्छ
2. अतिथि समूहको प्रकार महत्त्वपूर्ण छ, त्यसैले यसलाई राख्नुपर्छ
3. अतिथि बसेको कोठा, सुइट वा स्टुडियोको प्रकार सान्दर्भिक छैन (सबै होटलमा आधारभूत रूपमा उस्तै कोठाहरू हुन्छन्)
4. समीक्षा पेस गर्न प्रयोग गरिएको उपकरण सान्दर्भिक छैन
5. समीक्षक बसेका रातहरूको सङ्ख्या *हुन* सक्छ

सारांशमा, **२ प्रकारका ट्याग राख्नुहोस् र बाँकी हटाउनुहोस्**.

पहिले, ट्यागहरू राम्रो ढाँचामा नभएसम्म तिनको गणना गर्नु हुँदैन। त्यसैले वर्ग कोष्ठक र उद्धरण चिह्नहरू हटाउनुपर्छ। यो गर्नका धेरै तरिका छन्, तर धेरै डेटा प्रशोधन गर्न लामो समय लाग्न सक्ने भएकाले सबैभन्दा छिटो तरिका चाहिन्छ। भाग्यवश, pandas मा यी प्रत्येक चरण पूरा गर्ने सजिलो तरिका छ।

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

प्रत्येक ट्याग यस्तो बन्छ: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

त्यसपछि हामी एउटा समस्या भेट्छौँ। केही समीक्षा वा पङ्क्तिमा ५ स्तम्भ छन्, केहीमा ३ र केहीमा ६। यो डेटासेट बनाइएको तरिकाको परिणाम हो र यसलाई सच्याउन कठिन छ। तपाईं प्रत्येक वाक्यांशको आवृत्ति गणना गर्न चाहनुहुन्छ, तर प्रत्येक समीक्षामा तिनीहरू फरक क्रममा छन्, त्यसैले गणना गलत हुन सक्छ र कुनै होटललाई उसले पाउनुपर्ने ट्याग नदिइन सक्छ।

बरु, प्रत्येक ट्यागमा धेरै शब्द छन् र अल्पविरामले छुट्याइएका छन् भन्ने कुरालाई ध्यानमा राखेर तपाईं फरक क्रमको फाइदा उठाउनुहुनेछ! यसका लागि सबैभन्दा सजिलो तरिका भनेको ट्यागमा रहेको क्रमअनुसार प्रत्येक ट्यागलाई राख्न ६ वटा अस्थायी स्तम्भ बनाउनु हो। त्यसपछि तपाईं ती ६ स्तम्भलाई एउटै ठूलो स्तम्भमा मिलाएर त्यसमा `value_counts()` विधि चलाउन सक्नुहुन्छ। त्यसको नतिजा प्रिन्ट गर्दा २४२८ वटा अद्वितीय ट्याग भएको देखिन्छ। यहाँ एउटा सानो नमुना छ:

| ट्याग                            | गणना  |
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

जस्ता केही सामान्य ट्यागहरू `Submitted from a mobile device` हाम्रो लागि उपयोगी छैनन्, त्यसैले वाक्यांशको आवृत्ति गणना गर्नुअघि तिनलाई हटाउनु बुद्धिमानी हुन सक्छ। तर यो काम यति छिटो हुन्छ कि तिनलाई राखेर बेवास्ता गरे पनि हुन्छ।

### बसाइको अवधि जनाउने ट्यागहरू हटाउने

यी ट्यागहरू हटाउनु पहिलो चरण हो, यसले विचार गर्नुपर्ने ट्यागहरूको कुल सङ्ख्या केही घटाउँछ। ध्यान दिनुहोस्, तपाईंले तिनलाई डेटासेटबाट हटाउनुहुन्न, केवल समीक्षाको डेटासेटमा गणना गर्नुपर्ने मानका रूपमा/राख्न छाड्नुहुन्छ।

| बसाइको अवधि   | गणना  |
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

कोठा, सुइट, स्टुडियो, अपार्टमेन्ट आदि धेरै प्रकारका छन्। ती सबैको अर्थ लगभग उस्तै हुन्छ र तपाईंका लागि सान्दर्भिक छैनन्, त्यसैले तिनलाई विचारबाट हटाउनुहोस्।

| कोठाको प्रकार                  | गणना |
| ----------------------------- | ----- |
| Double Room                   | 35207 |
| Standard  Double Room         | 32248 |
| Superior Double Room          | 31393 |
| Deluxe  Double Room           | 24823 |
| Double or Twin Room           | 22393 |
| Standard  Double or Twin Room | 17483 |
| Classic Double Room           | 16989 |
| Superior  Double or Twin Room | 13570 |

अन्त्यमा, र यो निकै रमाइलो कुरा हो (किनकि यसका लागि धेरै प्रशोधन गर्नुपरेन), तपाईंसँग निम्न *उपयोगी* ट्यागहरू बाँकी रहनेछन्:

| ट्याग                                           | गणना  |
| --------------------------------------------- | ------ |
| Leisure trip                                  | 417778 |
| Couple                                        | 252294 |
| Solo  traveler                                | 108545 |
| Business trip                                 | 82939  |
| Group (Travellers with friends सँग जोडिएको) | 67535  |
| Family with young children                    | 61015  |
| Family  with older children                   | 26349  |
| With a  pet                                   | 1405   |

तपाईं तर्क गर्न सक्नुहुन्छ कि `Travellers with friends` उही हो `Group` कमबेसी, र माथि देखाइएझैँ यी दुईलाई मिलाउनु उचित हुन्छ। सही ट्यागहरू पहिचान गर्ने कोड [Tags नोटबुकमा छ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

अन्तिम चरण भनेको यी प्रत्येक ट्यागका लागि नयाँ स्तम्भहरू बनाउनु हो। त्यसपछि, प्रत्येक समीक्षा पङ्क्तिका लागि, यदि `Tag` स्तम्भ नयाँ स्तम्भहरूमध्ये कुनै एउटासँग मेल खान्छ भने १ राख्नुहोस्, नभए ० राख्नुहोस्। अन्तिम नतिजाले कति समीक्षकले यो होटल रोजे भन्ने गणना देखाउँछ (समग्रमा) जस्तै, व्यावसायिक वा फुर्सदको यात्राका लागि, वा घरपालुवा जनावर ल्याउन मिल्ने होटलका लागि; होटल सिफारिस गर्दा यो उपयोगी जानकारी हो।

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

### आफ्नो फाइल सुरक्षित गर्नुहोस्

अन्त्यमा, डेटासेटलाई नयाँ नाम दिएर अहिलेको अवस्थामै सुरक्षित गर्नुहोस्।

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## भावना विश्लेषणका कार्यहरू

यस अन्तिम खण्डमा, तपाईं समीक्षा स्तम्भहरूमा भावना विश्लेषण लागू गर्नुहुनेछ र नतिजाहरूलाई डेटासेटमा सुरक्षित गर्नुहुनेछ।

## अभ्यास: फिल्टर गरिएको डेटा लोड गर्ने र सुरक्षित गर्ने

ध्यान दिनुहोस्, अब तपाईं अघिल्लो खण्डमा सुरक्षित गरिएको फिल्टर गरिएको डेटासेट लोड गर्दै हुनुहुन्छ, **होइन** मूल डेटासेट।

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

### स्टप शब्दहरू हटाउने

यदि तपाईंले नकारात्मक र सकारात्मक समीक्षा स्तम्भहरूमा भावना विश्लेषण चलाउनुभयो भने, यसमा लामो समय लाग्न सक्छ। छिटो CPU भएको शक्तिशाली परीक्षण ल्यापटपमा जाँच गर्दा, प्रयोग गरिएको भावना लाइब्रेरीअनुसार १२–१४ मिनेट लाग्यो। यो (तुलनात्मक रूपमा) लामो समय हो, त्यसैले यसलाई छिटो बनाउन सकिन्छ कि भनेर खोजी गर्नु उपयुक्त हुन्छ। 

स्टप शब्दहरू, अर्थात् वाक्यको भावनामा परिवर्तन नल्याउने सामान्य अंग्रेजी शब्दहरू, हटाउनु पहिलो चरण हो। तिनलाई हटाउँदा भावना विश्लेषण छिटो चल्नुपर्छ, तर यसको शुद्धता घट्नु हुँदैन (किनकि स्टप शब्दहरूले भावनामा असर गर्दैनन्, तर विश्लेषणलाई ढिलो बनाउँछन्). 

सबैभन्दा लामो नकारात्मक समीक्षामा ३९५ शब्द थिए, तर स्टप शब्दहरू हटाएपछि त्यसमा १९५ शब्द मात्र रहे।

स्टप शब्दहरू हटाउने काम पनि छिटो हुन्छ। परीक्षण उपकरणमा ५१५,००० पङ्क्तिका २ समीक्षा स्तम्भबाट स्टप शब्दहरू हटाउन ३.३ सेकेन्ड लाग्यो। तपाईंको उपकरणको CPU गति, RAM, SSD छ कि छैन र अन्य केही कारणका आधारमा तपाईंलाई अलि बढी वा कम समय लाग्न सक्छ। यो काम तुलनात्मक रूपमा छोटो भएकाले, यसले भावना विश्लेषणको समय घटाउँछ भने गर्नु उचित हुन्छ।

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

### भावना विश्लेषण गर्ने

अब तपाईंले नकारात्मक र सकारात्मक दुवै समीक्षा स्तम्भका लागि भावना विश्लेषण गणना गरी नतिजा २ नयाँ स्तम्भमा राख्नुपर्छ। भावनाको परीक्षण एउटै समीक्षाका लागि समीक्षकले दिएको स्कोरसँग तुलना गरेर गरिनेछ। उदाहरणका लागि, यदि भावना विश्लेषणले नकारात्मक समीक्षाको भावना १ भएको ठान्छ (अत्यन्तै सकारात्मक भावना) र सकारात्मक समीक्षाको भावना पनि १ भएको ठान्छ, तर समीक्षकले होटललाई सम्भव भएसम्मको सबैभन्दा कम स्कोर दिएको छ भने समीक्षा पाठ र स्कोर मेल नखान सक्छन्, वा भावना विश्लेषकले भावनालाई सही रूपमा पहिचान गर्न नसकेको हुन सक्छ। केही भावना स्कोरहरू पूर्ण रूपमा गलत हुने अपेक्षा गर्नुहोस्, र प्रायः त्यसको कारण बुझ्न सकिन्छ। उदाहरणका लागि, समीक्षा अत्यन्तै व्यङ्ग्यात्मक हुन सक्छ, “निश्चय नै, तताउने व्यवस्था नभएको कोठामा सुत्न मलाई निकै मन पर्‍यो,” तर भावना विश्लेषकले त्यसलाई सकारात्मक भावना ठान्न सक्छ, जबकि पढ्ने मानिसले त्यो व्यङ्ग्य हो भनेर बुझ्छ। 

NLTK ले सिक्नका लागि विभिन्न भावना विश्लेषकहरू उपलब्ध गराउँछ। तपाईं तिनलाई बदल्दै भावना कम वा बढी सही छ कि भनेर हेर्न सक्नुहुन्छ। यहाँ VADER भावना विश्लेषण प्रयोग गरिएको छ।

> Hutto, C.J. र Gilbert, E.E. (2014). VADER: सामाजिक सञ्जालका पाठको भावविश्लेषणका लागि नियममा आधारित संक्षिप्त मोडेल। वेबलग र सामाजिक सञ्जालसम्बन्धी आठौँ अन्तर्राष्ट्रिय सम्मेलन (ICWSM-14). Ann Arbor, MI, जुन २०१४।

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

पछि, भावविश्लेषण गणना गर्न तयार हुँदा, तपाईं आफ्नो कार्यक्रममा प्रत्येक समीक्षामा यसलाई यसरी लागू गर्न सक्नुहुन्छ:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

मेरो कम्प्युटरमा यसले लगभग १२० सेकेन्ड लिन्छ, तर प्रत्येक कम्प्युटरमा समय फरक हुन सक्छ। नतिजाहरू प्रिन्ट गरेर भावविश्लेषण समीक्षासँग मेल खान्छ कि खाँदैन हेर्न चाहनुहुन्छ भने:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

चुनौतीमा प्रयोग गर्नुअघि फाइलमा गर्नुपर्ने अन्तिम काम भनेको यसलाई सुरक्षित गर्नु हो! तपाईंका सबै नयाँ स्तम्भहरू काम गर्न सजिलो हुने गरी पुनःक्रमबद्ध गर्नेबारे पनि विचार गर्नुहोस् (मानिसका लागि, यो देखावटी परिवर्तन हो).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

तपाईंले [विश्लेषण नोटबुकको सम्पूर्ण कोड चलाउनुपर्छ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (तपाईंले चलाइसकेपछि [फिल्टरिङ नोटबुक](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) बाट Hotel_Reviews_Filtered.csv फाइल सिर्जना गर्न).

पुनरावलोकन गर्दा, चरणहरू यी हुन्:

1. मूल डेटासेट फाइल **Hotel_Reviews.csv** लाई अघिल्लो पाठमा अन्वेषण गरिएको थियो [अन्वेषक नोटबुक](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv लाई [फिल्टरिङ नोटबुक](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) मार्फत फिल्टर गरिन्छ, जसबाट **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv लाई [भावविश्लेषण नोटबुक](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) मार्फत प्रशोधन गरिन्छ, जसबाट **Hotel_Reviews_NLP.csv**
4. प्रयोग गर्नुहोस् Hotel_Reviews_NLPतलको NLP चुनौतीमा .csv

### निष्कर्ष

सुरु गर्दा, तपाईंसँग स्तम्भ र डेटा भएको एउटा डेटासेट थियो, तर यसको सबै अंश प्रमाणित गर्न वा प्रयोग गर्न सकिने थिएन। तपाईंले डेटा अन्वेषण गर्नुभयो, आवश्यक नभएका अंशहरू हटाउनुभयो, ट्यागहरूलाई उपयोगी कुरामा रूपान्तरण गर्नुभयो, आफ्नै औसतहरू गणना गर्नुभयो, भावविश्लेषणसम्बन्धी केही स्तम्भहरू थप्नुभयो र आशा छ, प्राकृतिक भाषाको पाठ प्रशोधनबारे केही रोचक कुरा सिक्नुभयो।

## [व्याख्यानपछिको प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## चुनौती

अब तपाईंले आफ्नो डेटासेटको भावविश्लेषण गरिसक्नुभएको छ, यस पाठ्यक्रममा सिकेका रणनीतिहरू प्रयोग गर्न सक्नुहुन्छ कि हेर्नुहोस् (सायद क्लस्टरिङ?) भावविश्लेषणका ढाँचाहरू पत्ता लगाउन। 

## पुनरावलोकन र स्वाध्ययन

लिनुहोस् [यो Learn मोड्युल](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) पाठमा भावविश्लेषणबारे थप जान्न र अन्वेषणका लागि विभिन्न उपकरणहरू प्रयोग गर्न।
## कार्य 

[अर्को डेटासेट प्रयोग गरेर हेर्नुहोस्](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->