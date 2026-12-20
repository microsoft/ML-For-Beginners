# हॉटेलच्या पुनरावलोकनांचे भावना विश्लेषण

आता तुम्ही डेटासेटचा तपशीलवार अभ्यास केला आहे, त्यामुळे स्तंभ गाळून त्यानंतर डेटासेटवर NLP तंत्रे वापरून हॉटेलांविषयी नवी माहिती मिळवण्याची वेळ आली आहे.

## [व्याख्यानापूर्वीची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### गाळणी आणि भावना विश्लेषणाच्या प्रक्रिया

तुमच्या लक्षात आलेच असेल की डेटासेटमध्ये काही समस्या आहेत. काही स्तंभांमध्ये निरुपयोगी माहिती भरलेली आहे, तर काही चुकीचे वाटतात. ते बरोबर असले, तरी त्यांची गणना कशी केली हे स्पष्ट नाही आणि स्वतःच्या गणनेद्वारे उत्तरांची स्वतंत्रपणे पडताळणी करता येत नाही.

## सराव: आणखी थोडी डेटा प्रक्रिया

डेटा आणखी थोडासा स्वच्छ करा. पुढे उपयोगी पडतील असे स्तंभ जोडा, इतर स्तंभांतील मूल्ये बदला आणि काही स्तंभ पूर्णपणे वगळा.

1. स्तंभांवरील प्राथमिक प्रक्रिया

   1. वगळा `lat` आणि `lng`

   2. बदला `Hotel_Address` मूल्ये पुढील मूल्यांनी (पत्त्यात शहराचे आणि देशाचे नाव असल्यास, ते फक्त शहर आणि देश इतकेच ठेवा).

      डेटासेटमधील हीच एकमेव शहरे आणि देश आहेत:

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

      आता तुम्ही देशाच्या पातळीवरील डेटा शोधू शकता:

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

2. हॉटेलच्या मेटा-पुनरावलोकन स्तंभांवर प्रक्रिया करा

  1. वगळा `Additional_Number_of_Scoring`

  1. बदला `Total_Number_of_Reviews` त्या हॉटेलसाठी डेटासेटमध्ये प्रत्यक्ष असलेल्या पुनरावलोकनांच्या एकूण संख्येने 

  1. बदला `Average_Score` आपण स्वतः मोजलेल्या गुणांनी

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. पुनरावलोकनांच्या स्तंभांवर प्रक्रिया करा

   1. वगळा `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` आणि `days_since_review`

   2. ठेवा `Reviewer_Score`, `Negative_Review`, आणि `Positive_Review` जसे आहेत तसे,
     
   3. ठेवा `Tags` सध्या

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. पुनरावलोकनकर्ता स्तंभांवर प्रक्रिया करा

  1. वगळा `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. ठेवा `Reviewer_Nationality`

### टॅगचे स्तंभ

हा `Tag` स्तंभ समस्याप्रधान आहे, कारण तो एक यादी आहे (मजकूराच्या स्वरूपात) स्तंभात साठवलेली. दुर्दैवाने, या स्तंभातील उपविभागांचा क्रम आणि संख्या नेहमी सारखी नसते. कोणत्या वाक्यांशांमध्ये रस घ्यायचा हे माणसाला ओळखणे कठीण आहे, कारण येथे 515,000 ओळी आणि 1427 हॉटेल्स आहेत; तसेच प्रत्येक हॉटेलसाठी पुनरावलोकनकर्ता निवडू शकणारे पर्याय थोडे वेगळे आहेत. अशा वेळी NLP विशेष उपयोगी ठरते. तुम्ही मजकूर तपासून सर्वाधिक सामान्य वाक्यांश शोधू शकता आणि त्यांची मोजणी करू शकता.

दुर्दैवाने, आपल्याला स्वतंत्र शब्द नव्हे, तर अनेक शब्दांचे वाक्यांश हवे आहेत (उदा. *व्यावसायिक सहल*). इतक्या मोठ्या डेटावर अनेक शब्दांच्या वारंवारतेचे वितरण मोजणारा अल्गोरिदम चालवायला (6762646 शब्द) असल्यामुळे प्रचंड वेळ लागू शकतो; डेटा न पाहता हा खर्च अपरिहार्य वाटेल. येथे शोधात्मक डेटा विश्लेषण उपयोगी पडते, कारण तुम्ही आधीच अशा टॅगचा नमुना पाहिला आहे, जसे की `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , त्यामुळे प्रक्रिया खूप कमी करणे शक्य आहे का, असा प्रश्न तुम्ही विचारू शकता. सुदैवाने, हे शक्य आहे; पण त्याआधी कोणते टॅग महत्त्वाचे आहेत हे ठरवण्यासाठी काही पायऱ्या घ्याव्या लागतील.

### टॅग गाळणे

लक्षात ठेवा, या डेटासेटचा उद्देश सर्वोत्तम हॉटेल निवडण्यात मदत करणारी भावना आणि इतर स्तंभ जोडणे हा आहे (स्वतःसाठी किंवा हॉटेलची शिफारस करणारा बॉट तयार करण्याचे काम देणाऱ्या क्लायंटसाठी). अंतिम डेटासेटमध्ये हे टॅग उपयोगी आहेत की नाहीत, हे तुम्ही स्वतःला विचारायला हवे. याचा एक अर्थ असा होऊ शकतो (डेटासेटची गरज इतर कारणांसाठी असल्यास, वेगळे टॅग निवडीत राहू शकतात/निवडीबाहेर):

1. सहलीचा प्रकार महत्त्वाचा आहे, तो ठेवला पाहिजे
2. पाहुण्यांच्या गटाचा प्रकार महत्त्वाचा आहे, तो ठेवला पाहिजे
3. पाहुणा ज्या खोलीत, सूटमध्ये किंवा स्टुडिओमध्ये राहिला, त्याचा प्रकार महत्त्वाचा नाही (सर्व हॉटेलांमध्ये साधारणपणे सारख्याच खोल्या असतात)
4. पुनरावलोकन कोणत्या उपकरणावरून पाठवले, हे महत्त्वाचे नाही
5. पुनरावलोकनकर्ता किती रात्री राहिला याची संख्या *कदाचित* जास्त काळ राहणे म्हणजे हॉटेल अधिक आवडले, असे मानल्यास ती महत्त्वाची ठरू शकते; पण हा ताणून लावलेला निष्कर्ष आहे आणि बहुधा ती अप्रासंगिक आहे

थोडक्यात, **दोन प्रकारचे टॅग ठेवा आणि बाकीचे काढून टाका**.

प्रथम, टॅग अधिक चांगल्या स्वरूपात येईपर्यंत त्यांची मोजणी करू नका; म्हणजे चौकोनी कंस आणि अवतरणचिन्हे काढून टाका. हे तुम्ही अनेक प्रकारे करू शकता, पण शक्य तितकी जलद पद्धत निवडा, कारण मोठ्या प्रमाणातील डेटावर प्रक्रिया करण्यास बराच वेळ लागू शकतो. सुदैवाने, pandas मध्ये यातील प्रत्येक पायरी करण्याची सोपी पद्धत आहे.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

प्रत्येक टॅगचे स्वरूप असे होईल: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

पुढे एक समस्या दिसते. काही पुनरावलोकने किंवा ओळींमध्ये 5 स्तंभ आहेत, काहींमध्ये 3, तर काहींमध्ये 6. डेटासेट तयार करण्याच्या पद्धतीमुळे असे झाले असून ते दुरुस्त करणे कठीण आहे. तुम्हाला प्रत्येक वाक्यांशाची वारंवारता मोजायची आहे, पण प्रत्येक पुनरावलोकनात त्यांचा क्रम वेगळा आहे; त्यामुळे मोजणी चुकू शकते आणि एखाद्या हॉटेलला मिळायला हवा असलेला टॅग मिळणार नाही.

त्याऐवजी, प्रत्येक टॅग अनेक शब्दांचा असून स्वल्पविरामाने वेगळा केलेला असल्याने, वेगवेगळ्या क्रमाचा फायदा करून घ्या! हे करण्याचा सर्वात सोपा मार्ग म्हणजे 6 तात्पुरते स्तंभ तयार करून, प्रत्येक टॅग टॅगमधील त्याच्या क्रमांकाला अनुरूप स्तंभात ठेवणे. त्यानंतर हे 6 स्तंभ एकाच मोठ्या स्तंभात एकत्र करून त्यावर `value_counts()` पद्धत वापरा. त्याची छपाई केल्यावर 2428 अद्वितीय टॅग असल्याचे दिसेल. त्यांपैकी एक छोटा नमुना येथे आहे:

| टॅग                            | संख्या  |
| ------------------------------ | ------ |
| विश्रांतीची सहल                   | 417778 |
| मोबाइल उपकरणावरून पाठवले | 307640 |
| जोडपे                         | 252294 |
| 1 रात्र राहिले                 | 193645 |
| 2 रात्री राहिले                | 133937 |
| एकट्याने प्रवास करणारा                  | 108545 |
| 3 रात्री राहिले                | 95821  |
| व्यावसायिक सहल                  | 82939  |
| गट                          | 65392  |
| लहान मुलांसह कुटुंब     | 61015  |
| 4 रात्री राहिले                | 47817  |
| डबल रूम                    | 35207  |
| स्टँडर्ड डबल रूम           | 32248  |
| सुपीरियर डबल रूम           | 31393  |
| मोठ्या मुलांसह कुटुंब     | 26349  |
| डिलक्स डबल रूम             | 24823  |
| डबल किंवा ट्विन रूम            | 22393  |
| 5 रात्री राहिले                | 20845  |
| स्टँडर्ड डबल किंवा ट्विन रूम   | 17483  |
| क्लासिक डबल रूम            | 16989  |
| सुपीरियर डबल किंवा ट्विन रूम   | 13570  |
| 2 खोल्या                        | 12393  |

सामान्य टॅगपैकी काही, जसे की `Submitted from a mobile device` आपल्याला उपयोगी नाहीत; त्यामुळे वाक्यांशांची वारंवारता मोजण्यापूर्वी ते काढून टाकणे शहाणपणाचे ठरू शकते. पण ही प्रक्रिया इतकी जलद आहे की ते ठेवून दुर्लक्षही करू शकता.

### मुक्कामाच्या कालावधीचे टॅग काढणे

हे टॅग काढणे ही पहिली पायरी आहे; यामुळे विचारात घ्यावयाच्या टॅगची एकूण संख्या थोडी कमी होते. ते डेटासेटमधून काढू नका; फक्त मोजल्या जाणाऱ्या मूल्यांच्या विचारातून वगळा आणि/पुनरावलोकनांच्या डेटासेटमध्ये ठेवा.

| मुक्कामाचा कालावधी   | संख्या  |
| ---------------- | ------ |
| 1 रात्र राहिले   | 193645 |
| 2 रात्री राहिले | 133937 |
| 3 रात्री राहिले  | 95821  |
| 4 रात्री राहिले | 47817  |
| 5 रात्री राहिले  | 20845  |
| 6 रात्री राहिले | 9776   |
| 7 रात्री राहिले  | 7399   |
| 8 रात्री राहिले | 2502   |
| 9 रात्री राहिले  | 1293   |
| ...              | ...    |

खोल्या, सूट, स्टुडिओ, अपार्टमेंट इत्यादींचे अनेक प्रकार आहेत. या सर्वांचा अर्थ साधारणपणे सारखाच आहे आणि ते तुमच्यासाठी महत्त्वाचे नाहीत; त्यामुळे त्यांचा विचार करणे थांबवा.

| खोलीचा प्रकार                  | संख्या |
| ----------------------------- | ----- |
| डबल रूम                   | 35207 |
| स्टँडर्ड डबल रूम         | 32248 |
| सुपीरियर डबल रूम          | 31393 |
| डिलक्स डबल रूम           | 24823 |
| डबल किंवा ट्विन रूम           | 22393 |
| स्टँडर्ड डबल किंवा ट्विन रूम | 17483 |
| क्लासिक डबल रूम           | 16989 |
| सुपीरियर डबल किंवा ट्विन रूम | 13570 |

शेवटी, ही आनंदाची गोष्ट आहे (कारण यासाठी फारशी प्रक्रिया करावी लागली नाही), तुमच्याकडे पुढील *उपयोगी* टॅग उरतील:

| टॅग                                           | संख्या  |
| --------------------------------------------- | ------ |
| विश्रांतीची सहल                                  | 417778 |
| जोडपे                                        | 252294 |
| एकट्याने प्रवास करणारा                                | 108545 |
| व्यावसायिक सहल                                 | 82939  |
| गट (मित्रांसह प्रवास करणारे यांच्यासोबत एकत्र केलेले) | 67535  |
| लहान मुलांसह कुटुंब                    | 61015  |
| मोठ्या मुलांसह कुटुंब                   | 26349  |
| पाळीव प्राण्यासह                                   | 1405   |

तुम्ही असा युक्तिवाद करू शकता की `Travellers with friends` याचा अर्थ जवळजवळ `Group` सारखाच आहे आणि वर दाखवल्याप्रमाणे हे दोन्ही एकत्र करणे योग्य ठरेल. योग्य टॅग ओळखण्यासाठीचा कोड येथे आहे [Tags notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

शेवटची पायरी म्हणजे या प्रत्येक टॅगसाठी नवीन स्तंभ तयार करणे. त्यानंतर, प्रत्येक पुनरावलोकनाच्या ओळीसाठी, `Tag` स्तंभ नवीन स्तंभांपैकी एखाद्याशी जुळत असल्यास 1 जोडा; अन्यथा 0 जोडा. परिणामी, किती पुनरावलोकनकर्त्यांनी हे हॉटेल निवडले याची एकूण संख्या मिळेल (एकत्रितपणे) उदाहरणार्थ, व्यावसायिक किंवा विश्रांतीच्या सहलीसाठी अथवा पाळीव प्राणी आणण्यासाठी; हॉटेलची शिफारस करताना ही माहिती उपयोगी ठरते.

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

### तुमची फाइल जतन करा

शेवटी, डेटासेटला नवीन नाव देऊन सध्याच्या स्वरूपात जतन करा.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## भावना विश्लेषणाच्या प्रक्रिया

या अंतिम विभागात, तुम्ही पुनरावलोकनांच्या स्तंभांवर भावना विश्लेषण लागू कराल आणि त्याचे परिणाम डेटासेटमध्ये जतन कराल.

## सराव: गाळलेला डेटा लोड करा आणि जतन करा

लक्षात घ्या की आता तुम्ही मागील विभागात जतन केलेला गाळलेला डेटासेट लोड करत आहात, **मूळ** डेटासेट नाही.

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

### स्टॉप शब्द काढणे

तुम्ही नकारात्मक आणि सकारात्मक पुनरावलोकनांच्या स्तंभांवर भावना विश्लेषण चालवल्यास, त्यासाठी बराच वेळ लागू शकतो. जलद CPU असलेल्या शक्तिशाली चाचणी लॅपटॉपवर तपासले असता, वापरलेल्या भावना विश्लेषण लायब्ररीनुसार 12 ते 14 मिनिटे लागली. हा (तुलनेने) बराच वेळ आहे; त्यामुळे ते जलद करता येईल का, हे तपासणे योग्य ठरेल. 

स्टॉप शब्द म्हणजे वाक्याच्या भावनेत बदल न करणारे सामान्य इंग्रजी शब्द; ते काढणे ही पहिली पायरी आहे. ते काढल्याने भावना विश्लेषण जलद चालले पाहिजे, पण त्याची अचूकता कमी होता कामा नये (कारण स्टॉप शब्द भावनेवर परिणाम करत नाहीत, पण विश्लेषणाचा वेग कमी करतात). 

सर्वात मोठे नकारात्मक पुनरावलोकन 395 शब्दांचे होते; पण स्टॉप शब्द काढल्यानंतर ते 195 शब्दांचे राहिले.

स्टॉप शब्द काढण्याची प्रक्रिया जलदही आहे. 515,000 ओळींच्या 2 पुनरावलोकन स्तंभांमधून स्टॉप शब्द काढण्यासाठी चाचणी उपकरणावर 3.3 सेकंद लागले. तुमच्या उपकरणाचा CPU वेग, RAM, SSD आहे की नाही आणि इतर काही घटकांनुसार तुम्हाला थोडा कमी किंवा जास्त वेळ लागू शकतो. ही प्रक्रिया तुलनेने कमी वेळ घेते; त्यामुळे भावना विश्लेषणाचा वेळ कमी होत असल्यास ती करणे फायदेशीर आहे.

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

### भावना विश्लेषण करणे

आता तुम्ही नकारात्मक आणि सकारात्मक अशा दोन्ही पुनरावलोकन स्तंभांसाठी भावना विश्लेषणाची गणना करून त्याचा परिणाम 2 नवीन स्तंभांमध्ये साठवावा. भावना विश्लेषणाची चाचणी म्हणजे त्याच पुनरावलोकनासाठी पुनरावलोकनकर्त्याने दिलेल्या गुणांशी त्याची तुलना करणे. उदाहरणार्थ, नकारात्मक पुनरावलोकनाची भावना 1 असल्याचे विश्लेषकाला वाटले, तर (अत्यंत सकारात्मक भावना) आणि सकारात्मक पुनरावलोकनाची भावना 1 असल्याचे वाटले, पण पुनरावलोकनकर्त्याने हॉटेलला शक्य तितके सर्वात कमी गुण दिले, तर एकतर पुनरावलोकनाचा मजकूर गुणांशी जुळत नाही किंवा भावना विश्लेषकाला भावना योग्यरीत्या ओळखता आली नाही. काही भावना गुण पूर्णपणे चुकीचे असतील, अशी अपेक्षा ठेवा; आणि अनेकदा त्याचे स्पष्टीकरण देता येईल. उदाहरणार्थ, पुनरावलोकन अत्यंत उपरोधिक असू शकते: "अर्थातच, हीटर नसलेल्या खोलीत झोपायला मला खूपच आवडले"; भावना विश्लेषकाला ते सकारात्मक वाटेल, जरी ते वाचणाऱ्या माणसाला तो उपरोध आहे हे कळेल. 

शिकण्यासाठी NLTK वेगवेगळे भावना विश्लेषक उपलब्ध करून देते. तुम्ही ते बदलून भावना विश्लेषण कमी-अधिक अचूक होते का ते पाहू शकता. येथे VADER भावना विश्लेषण वापरले आहे.

> Hutto, C.J. आणि Gilbert, E.E. (2014). VADER: सोशल मीडिया मजकुराच्या भावना-विश्लेषणासाठीचे एक काटकसरी नियम-आधारित मॉडेल. वेबलॉग्ज आणि सोशल मीडियावरील आठवी आंतरराष्ट्रीय परिषद (ICWSM-14). अॅन आर्बर, MI, जून २०१४.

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

तुमच्या प्रोग्राममध्ये पुढे भावना मोजण्यासाठी तयार असाल, तेव्हा प्रत्येक पुनरावलोकनावर खालीलप्रमाणे ते लागू करू शकता:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

माझ्या संगणकावर यासाठी सुमारे १२० सेकंद लागतात, पण प्रत्येक संगणकावर हा वेळ वेगळा असेल. तुम्हाला परिणाम प्रिंट करून भावना पुनरावलोकनाशी जुळते का ते पाहायचे असल्यास:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

आव्हानात वापरण्यापूर्वी फाइलसह करायची अगदी शेवटची गोष्ट म्हणजे ती जतन करणे! तुमचे सर्व नवीन स्तंभ पुन्हा क्रमाने लावण्याचाही विचार करा, जेणेकरून त्यांच्यासोबत काम करणे सोपे जाईल (मानवासाठी, हा फक्त दिसण्यातील बदल आहे).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

तुम्ही यासाठीचा संपूर्ण कोड चालवावा [विश्लेषण नोटबुक](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (तुम्ही चालवून झाल्यानंतर [तुमचे फिल्टरिंग नोटबुक](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) तयार करण्यासाठी Hotel_Reviews_Filtered.csv फाइल).

पुनरावलोकनासाठी, पायऱ्या अशा आहेत:

1. मूळ डेटासेट फाइल **Hotel_Reviews.csv** मागील धड्यात तपासली जाते [एक्सप्लोरर नोटबुकद्वारे](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv फाइलचे फिल्टरिंग केले जाते [फिल्टरिंग नोटबुकद्वारे](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ज्यातून तयार होते **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv फाइलवर प्रक्रिया केली जाते [भावना-विश्लेषण नोटबुकद्वारे](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) ज्यातून तयार होते **Hotel_Reviews_NLP.csv**
4. वापरा Hotel_Reviews_NLPखालील NLP Challenge मध्ये .csv

### निष्कर्ष

तुम्ही सुरुवात केली तेव्हा तुमच्याकडे स्तंभ आणि डेटा असलेला डेटासेट होता, पण त्यातील सर्व माहितीची पडताळणी किंवा वापर करता येत नव्हता. तुम्ही डेटाचा शोध घेतला, गरज नसलेला डेटा फिल्टर केला, टॅग्जचे उपयुक्त माहितीमध्ये रूपांतर केले, स्वतःच्या सरासरी काढल्या, भावनांसाठी काही स्तंभ जोडले आणि आशा आहे की नैसर्गिक मजकुरावर प्रक्रिया करण्याबद्दल काही रंजक गोष्टी शिकला.

## [व्याख्यानानंतरची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## आव्हान

आता तुमच्या डेटासेटचे भावना-विश्लेषण झाले आहे, तेव्हा या अभ्यासक्रमात शिकलेल्या युक्त्या वापरता येतात का ते पाहा (कदाचित क्लस्टरिंग?) भावनांशी संबंधित नमुने शोधण्यासाठी. 

## पुनरावलोकन आणि स्व-अभ्यास

घ्या [हे Learn मॉड्यूल](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) मजकुरातील भावना अधिक जाणून घेण्यासाठी आणि त्यांचा शोध घेण्याकरिता वेगवेगळी साधने वापरण्यासाठी.
## असाइनमेंट 

[वेगळा डेटासेट वापरून पाहा](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->