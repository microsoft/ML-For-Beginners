# होटल समीक्षाओं का भाव-विश्लेषण

अब जब आपने डेटासेट को विस्तार से देख लिया है, तो कॉलम फ़िल्टर करने और फिर डेटासेट पर NLP तकनीकों का इस्तेमाल करके होटलों के बारे में नई जानकारियाँ प्राप्त करने का समय है।

## [व्याख्यान-पूर्व प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### फ़िल्टर करना और भाव-विश्लेषण की कार्रवाइयाँ

जैसा कि आपने शायद देखा होगा, डेटासेट में कुछ समस्याएँ हैं। कुछ कॉलम बेकार जानकारी से भरे हैं, जबकि कुछ गलत लगते हैं। अगर वे सही हैं, तो यह स्पष्ट नहीं है कि उनकी गणना कैसे की गई, और अपने हिसाब से गणना करके उत्तरों की स्वतंत्र रूप से पुष्टि नहीं की जा सकती।

## अभ्यास: थोड़ा और डेटा प्रसंस्करण

डेटा को थोड़ा और साफ़ करें। ऐसे कॉलम जोड़ें जो बाद में काम आएँगे, अन्य कॉलम के मान बदलें और कुछ कॉलम पूरी तरह हटा दें।

1. कॉलमों का प्रारंभिक प्रसंस्करण

   1. हटाएँ `lat` और `lng`

   2. बदलें `Hotel_Address` मानों को निम्नलिखित मानों से (अगर पते में शहर और देश का नाम समान रूप से शामिल है, तो उसे केवल शहर और देश के नाम से बदलें).

      डेटासेट में केवल ये शहर और देश हैं:

      एम्स्टर्डम, नीदरलैंड

      बार्सिलोना, स्पेन

      लंदन, यूनाइटेड किंगडम

      मिलान, इटली

      पेरिस, फ़्रांस

      विएना, ऑस्ट्रिया 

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

      अब आप देश-स्तर के डेटा पर क्वेरी कर सकते हैं:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | एम्स्टर्डम, नीदरलैंड |    105     |
      | बार्सिलोना, स्पेन       |    211     |
      | लंदन, यूनाइटेड किंगडम |    400     |
      | मिलान, इटली           |    162     |
      | पेरिस, फ़्रांस          |    458     |
      | विएना, ऑस्ट्रिया        |    158     |

2. होटल के मेटा-समीक्षा कॉलमों को संसाधित करें

  1. हटाएँ `Additional_Number_of_Scoring`

  1. बदलें `Total_Number_of_Reviews` उस होटल के लिए डेटासेट में मौजूद समीक्षाओं की कुल संख्या से 

  1. बदलें `Average_Score` अपने द्वारा गणना किए गए स्कोर से

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. समीक्षा कॉलमों को संसाधित करें

   1. हटाएँ `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` और `days_since_review`

   2. रखें `Reviewer_Score`, `Negative_Review`, और `Positive_Review` जैसे हैं वैसे ही,
     
   3. रखें `Tags` अभी के लिए

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. समीक्षक कॉलमों को संसाधित करें

  1. हटाएँ `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. रखें `Reviewer_Nationality`

### टैग कॉलम

यह `Tag` कॉलम समस्याजनक है, क्योंकि यह एक सूची है (पाठ के रूप में) कॉलम में संग्रहीत। दुर्भाग्य से, इस कॉलम में उपखंडों का क्रम और उनकी संख्या हमेशा समान नहीं होती। किसी व्यक्ति के लिए यह पहचानना कठिन है कि किन सही वाक्यांशों में दिलचस्पी लेनी चाहिए, क्योंकि इसमें 515,000 पंक्तियाँ और 1427 होटल हैं, और हर होटल में समीक्षक चुनने के लिए थोड़े अलग विकल्प होते हैं। यहीं NLP अपनी उपयोगिता दिखाता है। आप पाठ को खंगालकर सबसे आम वाक्यांश ढूँढ़ सकते हैं और उनकी गिनती कर सकते हैं।

दुर्भाग्य से, हमें एकल शब्दों में नहीं, बल्कि कई शब्दों वाले वाक्यांशों में रुचि है (उदाहरण के लिए, *व्यावसायिक यात्रा*)। इतने डेटा पर कई शब्दों वाले वाक्यांशों के आवृत्ति-वितरण का एल्गोरिदम चलाने में (6762646 शब्द) का असाधारण रूप से अधिक समय लग सकता है, लेकिन डेटा देखे बिना लगता है कि यह ज़रूरी खर्च है। यहाँ खोजपरक डेटा विश्लेषण उपयोगी होता है, क्योंकि आपने टैग के कुछ नमूने देखे हैं, जैसे `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , इसलिए आप पूछना शुरू कर सकते हैं कि क्या किए जाने वाले प्रसंस्करण को बहुत कम करना संभव है। सौभाग्य से, यह संभव है—लेकिन पहले आपको रुचि के टैग निर्धारित करने के लिए कुछ चरणों का पालन करना होगा।

### टैग फ़िल्टर करना

याद रखें कि इस डेटासेट का उद्देश्य भाव-संबंधी जानकारी और ऐसे कॉलम जोड़ना है जो आपको सबसे अच्छा होटल चुनने में मदद करें (अपने लिए या शायद उस ग्राहक के लिए जो आपसे होटल की अनुशंसा करने वाला बॉट बनाने को कहे)। आपको स्वयं से पूछना होगा कि अंतिम डेटासेट में ये टैग उपयोगी हैं या नहीं। इसकी एक व्याख्या यह है (अगर आपको अन्य कारणों से डेटासेट की ज़रूरत होती, तो अलग-अलग टैग शामिल रहते/चयन में से):

1. यात्रा का प्रकार प्रासंगिक है, और उसे बनाए रखना चाहिए
2. अतिथि-समूह का प्रकार महत्वपूर्ण है, और उसे बनाए रखना चाहिए
3. अतिथि किस प्रकार के कमरे, सुइट या स्टूडियो में ठहरा, यह अप्रासंगिक है (सभी होटलों में लगभग एक जैसे कमरे होते हैं)
4. समीक्षा किस डिवाइस से भेजी गई, यह अप्रासंगिक है
5. समीक्षक कितनी रातें ठहरा *हो* सकता है कि यह प्रासंगिक हो, अगर आप लंबी अवधि तक ठहरने को होटल अधिक पसंद आने से जोड़ें, लेकिन यह थोड़ी खिंची हुई बात है और शायद अप्रासंगिक है

संक्षेप में, **टैग की 2 किस्में रखें और बाकी हटा दें**.

सबसे पहले, टैग को बेहतर प्रारूप में लाने से पहले उनकी गिनती नहीं करनी चाहिए, यानी वर्गाकार कोष्ठक और उद्धरण-चिह्न हटाने होंगे। आप इसे कई तरीकों से कर सकते हैं, लेकिन सबसे तेज़ तरीका चुनना चाहिए, क्योंकि बहुत सारे डेटा को संसाधित करने में लंबा समय लग सकता है। सौभाग्य से, pandas में इनमें से हर चरण को करने का आसान तरीका है।

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

हर टैग कुछ इस तरह बन जाता है: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

इसके बाद हमें एक समस्या दिखती है। कुछ समीक्षाओं या पंक्तियों में 5 कॉलम हैं, कुछ में 3 और कुछ में 6। यह डेटासेट बनाने के तरीके का नतीजा है और इसे ठीक करना कठिन है। आप हर वाक्यांश की आवृत्ति गिनना चाहते हैं, लेकिन हर समीक्षा में उनका क्रम अलग-अलग है, इसलिए गिनती गलत हो सकती है और किसी होटल को वह टैग नहीं मिल सकता जिसका वह हकदार था।

इसके बजाय आप अलग-अलग क्रम का लाभ उठाएँगे, क्योंकि हर टैग कई शब्दों का है और साथ ही अल्पविराम से अलग किया गया है! ऐसा करने का सबसे आसान तरीका है कि 6 अस्थायी कॉलम बनाएँ और हर टैग को उसके क्रम के अनुरूप कॉलम में डालें। फिर आप इन 6 कॉलमों को मिलाकर एक बड़ा कॉलम बना सकते हैं और उस पर `value_counts()` विधि चला सकते हैं। उसे प्रिंट करने पर आपको 2428 अलग-अलग टैग दिखेंगे। यहाँ एक छोटा-सा नमूना है:

| टैग                            | गिनती  |
| ------------------------------ | ------ |
| मनोरंजन यात्रा                   | 417778 |
| मोबाइल डिवाइस से भेजा गया | 307640 |
| जोड़ा                         | 252294 |
| 1 रात ठहरे                 | 193645 |
| 2 रातें ठहरे                | 133937 |
| अकेले यात्रा करने वाला                  | 108545 |
| 3 रातें ठहरे                | 95821  |
| व्यावसायिक यात्रा                  | 82939  |
| समूह                          | 65392  |
| छोटे बच्चों वाला परिवार     | 61015  |
| 4 रातें ठहरे                | 47817  |
| डबल कमरा                    | 35207  |
| मानक डबल कमरा           | 32248  |
| सुपीरियर डबल कमरा           | 31393  |
| बड़े बच्चों वाला परिवार     | 26349  |
| डीलक्स डबल कमरा             | 24823  |
| डबल या ट्विन कमरा            | 22393  |
| 5 रातें ठहरे                | 20845  |
| मानक डबल या ट्विन कमरा   | 17483  |
| क्लासिक डबल कमरा            | 16989  |
| सुपीरियर डबल या ट्विन कमरा   | 13570  |
| 2 कमरे                        | 12393  |

कुछ आम टैग, जैसे `Submitted from a mobile device` हमारे किसी काम के नहीं हैं, इसलिए वाक्यांशों की आवृत्ति गिनने से पहले उन्हें हटाना समझदारी हो सकती है। लेकिन यह काम इतनी जल्दी हो जाता है कि आप उन्हें रहने दे सकते हैं और अनदेखा कर सकते हैं।

### ठहरने की अवधि वाले टैग हटाना

इन टैगों को हटाना पहला चरण है; इससे विचार किए जाने वाले टैगों की कुल संख्या थोड़ी कम हो जाती है। ध्यान दें कि आप इन्हें डेटासेट से नहीं हटाते, बल्कि समीक्षाओं के डेटासेट में गिने जाने वाले मानों के रूप में/रखने के विकल्पों में से हटाते हैं।

| ठहरने की अवधि   | गिनती  |
| ---------------- | ------ |
| 1 रात ठहरे   | 193645 |
| 2 रातें ठहरे | 133937 |
| 3 रातें ठहरे  | 95821  |
| 4 रातें ठहरे | 47817  |
| 5 रातें ठहरे  | 20845  |
| 6 रातें ठहरे | 9776   |
| 7 रातें ठहरे  | 7399   |
| 8 रातें ठहरे | 2502   |
| 9 रातें ठहरे  | 1293   |
| ...              | ...    |

कमरों, सुइटों, स्टूडियो, अपार्टमेंटों आदि की बहुत सारी किस्में हैं। इन सभी का अर्थ लगभग एक जैसा है और ये आपके लिए प्रासंगिक नहीं हैं, इसलिए इन्हें विचार से हटा दें।

| कमरे का प्रकार                  | गिनती |
| ----------------------------- | ----- |
| डबल कमरा                   | 35207 |
| मानक डबल कमरा         | 32248 |
| सुपीरियर डबल कमरा          | 31393 |
| डीलक्स डबल कमरा           | 24823 |
| डबल या ट्विन कमरा           | 22393 |
| मानक डबल या ट्विन कमरा | 17483 |
| क्लासिक डबल कमरा           | 16989 |
| सुपीरियर डबल या ट्विन कमरा | 13570 |

आखिर में, और यह सुखद बात है (क्योंकि इसमें ज़्यादा प्रसंस्करण नहीं करना पड़ा), आपके पास ये *उपयोगी* टैग बचेंगे:

| टैग                                           | गिनती  |
| --------------------------------------------- | ------ |
| मनोरंजन यात्रा                                  | 417778 |
| जोड़ा                                        | 252294 |
| अकेले यात्रा करने वाला                                | 108545 |
| व्यावसायिक यात्रा                                 | 82939  |
| समूह (दोस्तों के साथ यात्रा करने वालों को मिलाकर) | 67535  |
| छोटे बच्चों वाला परिवार                    | 61015  |
| बड़े बच्चों वाला परिवार                   | 26349  |
| पालतू जानवर के साथ                                   | 1405   |

आप कह सकते हैं कि `Travellers with friends` लगभग वही है जो `Group` और इन्हें ऊपर बताए अनुसार मिलाना उचित होगा। सही टैग पहचानने का कोड यहाँ है [Tags नोटबुक](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

अंतिम चरण इन टैगों में से हर एक के लिए नए कॉलम बनाना है। फिर, हर समीक्षा-पंक्ति के लिए, अगर `Tag` कॉलम नए कॉलमों में से किसी एक से मेल खाता है, तो 1 जोड़ें; नहीं तो 0 जोड़ें। अंतिम परिणाम यह बताएगा कि कुल मिलाकर कितने समीक्षकों ने इस होटल को चुना (समग्र रूप से) उदाहरण के लिए, व्यावसायिक यात्रा बनाम मनोरंजन यात्रा के लिए, या पालतू जानवर साथ लाने के लिए। होटल की अनुशंसा करते समय यह उपयोगी जानकारी है।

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

### अपनी फ़ाइल सहेजें

अंत में, डेटासेट को उसके मौजूदा रूप में नए नाम से सहेजें।

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## भाव-विश्लेषण की कार्रवाइयाँ

इस अंतिम खंड में, आप समीक्षा कॉलमों पर भाव-विश्लेषण लागू करेंगे और परिणामों को एक डेटासेट में सहेजेंगे।

## अभ्यास: फ़िल्टर किया गया डेटा लोड और सहेजें

ध्यान दें कि अब आप फ़िल्टर किया हुआ डेटासेट लोड कर रहे हैं, जिसे पिछले खंड में सहेजा गया था, **न कि** मूल डेटासेट।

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

### स्टॉप शब्द हटाना

अगर आप नकारात्मक और सकारात्मक समीक्षा कॉलमों पर भाव-विश्लेषण चलाएँ, तो इसमें काफी समय लग सकता है। तेज़ CPU वाले शक्तिशाली परीक्षण लैपटॉप पर जाँच करने पर, इस्तेमाल की गई भाव-विश्लेषण लाइब्रेरी के आधार पर इसमें 12–14 मिनट लगे। यह (अपेक्षाकृत) लंबा समय है, इसलिए यह देखना उचित होगा कि इसे तेज़ किया जा सकता है या नहीं। 

स्टॉप शब्द, यानी ऐसे आम अंग्रेज़ी शब्द जो वाक्य के भाव को नहीं बदलते, हटाना पहला कदम है। इन्हें हटाने से भाव-विश्लेषण तेज़ चलना चाहिए, लेकिन इसकी सटीकता कम नहीं होनी चाहिए (क्योंकि स्टॉप शब्द भाव को प्रभावित नहीं करते, लेकिन विश्लेषण को धीमा ज़रूर करते हैं). 

सबसे लंबी नकारात्मक समीक्षा 395 शब्दों की थी, लेकिन स्टॉप शब्द हटाने के बाद वह 195 शब्दों की रह गई।

स्टॉप शब्द हटाना भी एक तेज़ प्रक्रिया है; 515,000 पंक्तियों वाले 2 समीक्षा कॉलमों से स्टॉप शब्द हटाने में परीक्षण डिवाइस पर 3.3 सेकंड लगे। आपके डिवाइस की CPU गति, RAM, SSD होने या न होने और कुछ अन्य कारकों के आधार पर इसमें थोड़ा कम या ज़्यादा समय लग सकता है। यह प्रक्रिया अपेक्षाकृत छोटी है, इसलिए अगर इससे भाव-विश्लेषण का समय घटता है, तो इसे करना उचित है।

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

### भाव-विश्लेषण करना

अब आपको नकारात्मक और सकारात्मक, दोनों समीक्षा कॉलमों के लिए भाव-विश्लेषण की गणना करनी चाहिए और परिणाम को 2 नए कॉलमों में संग्रहीत करना चाहिए। भाव की जाँच करने के लिए उसकी तुलना उसी समीक्षा के लिए समीक्षक के स्कोर से की जाएगी। उदाहरण के लिए, अगर भाव-विश्लेषण के अनुसार नकारात्मक समीक्षा का भाव 1 है (यानी अत्यंत सकारात्मक भाव) और सकारात्मक समीक्षा का भाव भी 1 है, लेकिन समीक्षक ने होटल को संभव न्यूनतम स्कोर दिया है, तो या तो समीक्षा का पाठ स्कोर से मेल नहीं खाता, या भाव-विश्लेषक भाव को सही ढंग से पहचान नहीं पाया। आपको कुछ भाव-स्कोर पूरी तरह गलत मिलने की अपेक्षा करनी चाहिए; अक्सर इसका कारण समझ में आ जाएगा। उदाहरण के लिए, समीक्षा बेहद व्यंग्यात्मक हो सकती है—“बेशक, बिना हीटिंग वाले कमरे में सोना मुझे बहुत पसंद आया”—और भाव-विश्लेषक इसे सकारात्मक भाव मान सकता है, जबकि इसे पढ़ने वाला इंसान समझ जाएगा कि यह व्यंग्य है। 

NLTK अभ्यास के लिए अलग-अलग भाव-विश्लेषक उपलब्ध कराता है; आप उन्हें बदलकर देख सकते हैं कि भाव की पहचान कम या ज़्यादा सटीक होती है। यहाँ VADER भाव-विश्लेषण का उपयोग किया गया है।

> Hutto, C.J. और Gilbert, E.E. (2014). VADER: सोशल मीडिया टेक्स्ट के भावना विश्लेषण के लिए एक मितव्ययी नियम-आधारित मॉडल। वेबलॉग और सोशल मीडिया पर आठवाँ अंतरराष्ट्रीय सम्मेलन (ICWSM-14). एन आर्बर, MI, जून 2014।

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

बाद में, जब आप अपने प्रोग्राम में भावना की गणना करने के लिए तैयार हों, तो इसे हर समीक्षा पर इस तरह लागू कर सकते हैं:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

मेरे कंप्यूटर पर इसमें लगभग 120 सेकंड लगते हैं, लेकिन हर कंप्यूटर पर समय अलग-अलग होगा। यदि आप परिणामों का प्रिंट निकालकर देखना चाहते हैं कि भावना समीक्षा से मेल खाती है या नहीं:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

चुनौती में इस्तेमाल करने से पहले फ़ाइल के साथ करने वाली आख़िरी चीज़ इसे सहेजना है! आपको अपने सभी नए कॉलम को फिर से क्रमबद्ध करने पर भी विचार करना चाहिए, ताकि उनके साथ काम करना आसान हो (इंसान के लिए, यह केवल एक दिखावटी बदलाव है).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

आपको इसका पूरा कोड चलाना चाहिए [विश्लेषण नोटबुक](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (चलाने के बाद [अपनी फ़िल्टरिंग नोटबुक](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ताकि Hotel_Reviews_Filtered.csv फ़ाइल बनाई जा सके).

संक्षेप में, चरण ये हैं:

1. मूल डेटासेट फ़ाइल **Hotel_Reviews.csv** की पड़ताल पिछले पाठ में की गई है [एक्सप्लोरर नोटबुक](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv को फ़िल्टर किया जाता है [फ़िल्टरिंग नोटबुक द्वारा](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) जिससे बनती है **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv को संसाधित किया जाता है [भावना विश्लेषण नोटबुक द्वारा](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) जिससे बनती है **Hotel_Reviews_NLP.csv**
4. उपयोग करें Hotel_Reviews_NLP.csv को नीचे दिए गए NLP Challenge में

### निष्कर्ष

जब आपने शुरुआत की थी, तब आपके पास कॉलम और डेटा वाला एक डेटासेट था, लेकिन उसके हर हिस्से को सत्यापित या इस्तेमाल नहीं किया जा सकता था। आपने डेटा की पड़ताल की, गैर-ज़रूरी चीज़ें हटाईं, टैग को उपयोगी रूप में बदला, अपने औसत की गणना की, भावना से जुड़े कुछ कॉलम जोड़े और उम्मीद है कि प्राकृतिक भाषा के टेक्स्ट को संसाधित करने के बारे में कुछ दिलचस्प बातें सीखीं।

## [व्याख्यान के बाद की प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## चुनौती

अब जब आपके डेटासेट का भावना विश्लेषण हो चुका है, तो देखें कि क्या आप इस पाठ्यक्रम में सीखी गई रणनीतियों का उपयोग कर सकते हैं (शायद क्लस्टरिंग?) भावना से जुड़े पैटर्न निर्धारित करने के लिए। 

## समीक्षा और स्व-अध्ययन

करें [इस Learn मॉड्यूल को](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) टेक्स्ट में भावना के बारे में और जानने तथा उसकी पड़ताल के लिए अलग-अलग टूल का इस्तेमाल करने हेतु।
## असाइनमेंट 

[किसी दूसरे डेटासेट को आज़माएँ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->