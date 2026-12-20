# హోటల్ సమీక్షలతో భావ విశ్లేషణ

ఇప్పుడు మీరు డేటాసెట్‌ను వివరంగా పరిశీలించారు కాబట్టి, కాలమ్‌లను ఫిల్టర్ చేసి, హోటళ్ల గురించి కొత్త విషయాలు తెలుసుకోవడానికి డేటాసెట్‌పై NLP పద్ధతులను ఉపయోగించాల్సిన సమయం వచ్చింది.

## [ప్రీ-లెక్చర్ క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### ఫిల్టరింగ్ మరియు భావ విశ్లేషణ కార్యకలాపాలు

మీరు గమనించినట్లుగా, డేటాసెట్‌లో కొన్ని సమస్యలు ఉన్నాయి. కొన్ని కాలమ్‌లు పనికిరాని సమాచారంతో నిండి ఉన్నాయి, మరికొన్ని తప్పుగా ఉన్నట్లు కనిపిస్తున్నాయి. అవి సరైనవే అయినా, వాటిని ఎలా లెక్కించారో స్పష్టంగా లేదు; మీ స్వంత లెక్కలతో సమాధానాలను స్వతంత్రంగా ధృవీకరించలేరు.

## వ్యాయామం: మరికొంత డేటా ప్రాసెసింగ్

డేటాను ఇంకొంచెం శుభ్రపరచండి. తర్వాత ఉపయోగపడే కాలమ్‌లను జోడించండి, ఇతర కాలమ్‌లలోని విలువలను మార్చండి, కొన్ని కాలమ్‌లను పూర్తిగా తొలగించండి.

1. ప్రాథమిక కాలమ్ ప్రాసెసింగ్

   1. తొలగించండి `lat` మరియు `lng`

   2. విలువలను ఈ క్రింది విలువలతో భర్తీ చేయండి `Hotel_Address` విలువలు (చిరునామాలో నగరం మరియు దేశం పేరు కలిపి ఉంటే, దాన్ని నగరం మరియు దేశం పేర్లతో మాత్రమే మార్చండి).

      డేటాసెట్‌లో ఉన్న నగరాలు, దేశాలు ఇవే:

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

      ఇప్పుడు మీరు దేశ స్థాయి డేటాను ప్రశ్నించవచ్చు:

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

2. హోటల్ మెటా-రివ్యూ కాలమ్‌లను ప్రాసెస్ చేయండి

  1. తొలగించండి `Additional_Number_of_Scoring`

  1. భర్తీ చేయండి `Total_Number_of_Reviews` ఆ హోటల్‌కు సంబంధించిన, నిజంగా డేటాసెట్‌లో ఉన్న సమీక్షల మొత్తం సంఖ్యతో 

  1. భర్తీ చేయండి `Average_Score` మేము లెక్కించిన స్కోర్‌తో

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. సమీక్ష కాలమ్‌లను ప్రాసెస్ చేయండి

   1. తొలగించండి `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` మరియు `days_since_review`

   2. ఉంచండి `Reviewer_Score`, `Negative_Review`, మరియు `Positive_Review` యథాతథంగా,
     
   3. ఉంచండి `Tags` ప్రస్తుతానికి

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. సమీక్షకుల కాలమ్‌లను ప్రాసెస్ చేయండి

  1. తొలగించండి `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. ఉంచండి `Reviewer_Nationality`

### ట్యాగ్ కాలమ్‌లు

ఈ `Tag` కాలమ్ సమస్యాత్మకంగా ఉంది, ఎందుకంటే ఇది (టెక్స్ట్ రూపంలో ఉన్న) జాబితా. దురదృష్టవశాత్తూ, ఈ కాలమ్‌లోని ఉపవిభాగాల క్రమం, సంఖ్య ఎల్లప్పుడూ ఒకేలా ఉండవు. ఆసక్తి కలిగించే సరైన పదబంధాలను మనిషి గుర్తించడం కష్టం, ఎందుకంటే ఇందులో 515,000 వరుసలు, 1427 హోటళ్లు ఉన్నాయి; ప్రతి హోటల్‌కు సమీక్షకుడు ఎంచుకోగల ఎంపికలు కొద్దిగా భిన్నంగా ఉంటాయి. ఇక్కడే NLP తన శక్తిని చూపిస్తుంది. మీరు టెక్స్ట్‌ను పరిశీలించి, అత్యంత సాధారణ పదబంధాలను కనుగొని, వాటిని లెక్కించవచ్చు.

దురదృష్టవశాత్తూ, మనకు విడివిడి పదాలపై కాకుండా, బహుళ పదాలతో కూడిన పదబంధాలపై ఆసక్తి ఉంది (ఉదా. *వ్యాపార పర్యటన*). ఇంతటి డేటాపై బహుళ-పదాల పౌనఃపున్య పంపిణీ అల్గారిథమ్‌ను అమలు చేయడానికి (6762646 పదాలు) అసాధారణంగా ఎక్కువ సమయం పట్టవచ్చు. డేటాను పరిశీలించకుండా చూస్తే, అది తప్పనిసరి ఖర్చుగా అనిపించవచ్చు. ఇక్కడే అన్వేషణాత్మక డేటా విశ్లేషణ ఉపయోగపడుతుంది; ఎందుకంటే మీరు `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` వంటి ట్యాగ్‌ల నమూనాను చూశారు కాబట్టి, చేయాల్సిన ప్రాసెసింగ్‌ను గణనీయంగా తగ్గించగలమా అని ఆలోచించవచ్చు. అదృష్టవశాత్తూ, అలా చేయవచ్చు—కానీ ముందుగా ఆసక్తికరమైన ట్యాగ్‌లను గుర్తించడానికి కొన్ని దశలను అనుసరించాలి.

### ట్యాగ్‌లను ఫిల్టర్ చేయడం

డేటాసెట్ లక్ష్యం భావ విశ్లేషణను, ఉత్తమ హోటల్‌ను ఎంచుకోవడంలో మీకు సహాయపడే కాలమ్‌లను జోడించడం అని గుర్తుంచుకోండి (మీ కోసం లేదా హోటల్ సిఫార్సు బాట్‌ను రూపొందించమని మిమ్మల్ని అడిగిన క్లయింట్ కోసం). తుది డేటాసెట్‌లో ట్యాగ్‌లు ఉపయోగపడతాయో లేదో మీరే ఆలోచించాలి. దీని గురించి ఒక వివరణ ఇలా ఉంది (ఇతర కారణాల కోసం మీకు డేటాసెట్ అవసరమైతే, వేర్వేరు ట్యాగ్‌లను అలాగే ఉంచవచ్చు/ఎంపికలోంచి):

1. పర్యటన రకం సంబంధితమైనది, కాబట్టి దాన్ని ఉంచాలి
2. అతిథుల సమూహం రకం ముఖ్యం, కాబట్టి దాన్ని ఉంచాలి
3. అతిథి బస చేసిన గది, సూట్ లేదా స్టూడియో రకం సంబంధం లేనిది (దాదాపు అన్ని హోటళ్లలోనూ ఒకే తరహా గదులు ఉంటాయి)
4. సమీక్షను సమర్పించిన పరికరం సంబంధం లేనిది
5. సమీక్షకుడు బస చేసిన రాత్రుల సంఖ్య *కావచ్చు* ఎక్కువ రోజులు బస చేయడాన్ని హోటల్‌పై వారి ఇష్టంతో ముడిపెడితే సంబంధం ఉండవచ్చు, కానీ అది అతిగా ఊహించినట్లవుతుంది; బహుశా సంబంధం ఉండకపోవచ్చు

సారాంశంగా, **రెండు రకాల ట్యాగ్‌లను ఉంచి, మిగతావాటిని తొలగించండి**.

మొదట, ట్యాగ్‌లు మెరుగైన రూపంలోకి మారే వరకు వాటిని లెక్కించకూడదు. అంటే, చదరపు బ్రాకెట్లు, కొటేషన్ గుర్తులను తొలగించాలి. దీన్ని అనేక విధాలుగా చేయవచ్చు; అయితే పెద్ద మొత్తంలో డేటాను ప్రాసెస్ చేయడానికి చాలా సమయం పట్టవచ్చు కాబట్టి, వేగవంతమైన మార్గాన్ని ఎంచుకోవాలి. అదృష్టవశాత్తూ, ఈ ప్రతి దశను సులభంగా చేయడానికి pandasలో ఒక మార్గం ఉంది.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

ప్రతి ట్యాగ్ ఈ విధంగా మారుతుంది: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

తర్వాత మనకు ఒక సమస్య కనిపిస్తుంది. కొన్ని సమీక్షలు లేదా వరుసల్లో 5 కాలమ్‌లు, కొన్నింటిలో 3, మరికొన్నింటిలో 6 ఉన్నాయి. డేటాసెట్ సృష్టించిన విధానం వల్ల ఇలా జరిగింది; దీన్ని సరిచేయడం కష్టం. ప్రతి పదబంధం ఎన్ని సార్లు ఉందో లెక్కించాలి, కానీ ప్రతి సమీక్షలో వాటి క్రమం వేర్వేరుగా ఉంటుంది. అందువల్ల లెక్క తప్పవచ్చు; ఒక హోటల్‌కు దక్కాల్సిన ట్యాగ్ కేటాయించబడకపోవచ్చు.

దానికి బదులుగా, ఈ క్రమభేదాన్ని మనకు అనుకూలంగా ఉపయోగిస్తాం, ఎందుకంటే ప్రతి ట్యాగ్ బహుళ పదాలతో ఉండటమే కాకుండా, కామాతో కూడా వేరు చేయబడి ఉంటుంది! దీన్ని చేయడానికి అత్యంత సులభమైన మార్గం, ప్రతి ట్యాగ్‌ను దాని క్రమానికి సరిపోయే కాలమ్‌లో ఉంచుతూ 6 తాత్కాలిక కాలమ్‌లను సృష్టించడం. ఆ తర్వాత ఆ 6 కాలమ్‌లను ఒక పెద్ద కాలమ్‌గా కలిపి, ఫలిత కాలమ్‌పై `value_counts()` పద్ధతిని అమలు చేయవచ్చు. దాన్ని ప్రింట్ చేస్తే, 2428 ప్రత్యేకమైన ట్యాగ్‌లు ఉన్నట్లు కనిపిస్తుంది. వాటిలో కొన్ని ఇవి:

| ట్యాగ్                            | సంఖ్య  |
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

వంటి కొన్ని సాధారణ ట్యాగ్‌లు `Submitted from a mobile device` మనకు ఉపయోగపడవు. కాబట్టి పదబంధాల సంభవాల సంఖ్యను లెక్కించే ముందు వాటిని తొలగించడం తెలివైన పని కావచ్చు. అయితే ఇది చాలా వేగంగా జరిగే ప్రక్రియ కాబట్టి, వాటిని అలాగే ఉంచి పట్టించుకోకపోవచ్చు.

### బస చేసిన వ్యవధి ట్యాగ్‌లను తొలగించడం

ఈ ట్యాగ్‌లను తొలగించడం మొదటి దశ; ఇది పరిగణనలోకి తీసుకోవాల్సిన మొత్తం ట్యాగ్‌ల సంఖ్యను కొద్దిగా తగ్గిస్తుంది. వాటిని డేటాసెట్ నుంచి తొలగించడం లేదు; సమీక్షల డేటాసెట్‌లో/లెక్కించాల్సిన విలువలుగా పరిగణించకుండా వదిలేస్తున్నారని గమనించండి.

| బస చేసిన వ్యవధి   | సంఖ్య  |
| ---------------- | ------ |
| 1 రాత్రి బస   | 193645 |
| 2 రాత్రులు బస | 133937 |
| 3 రాత్రులు బస  | 95821  |
| 4 రాత్రులు బస | 47817  |
| 5 రాత్రులు బస  | 20845  |
| 6 రాత్రులు బస | 9776   |
| 7 రాత్రులు బస  | 7399   |
| 8 రాత్రులు బస | 2502   |
| 9 రాత్రులు బస  | 1293   |
| ...              | ...    |

గదులు, సూట్లు, స్టూడియోలు, అపార్ట్‌మెంట్‌లు మొదలైన వాటిలో అనేక రకాలు ఉన్నాయి. అవన్నీ దాదాపు ఒకే అర్థాన్ని ఇస్తాయి; మీకు సంబంధం లేనివి. కాబట్టి వాటిని పరిగణనలోంచి తొలగించండి.

| గది రకం                  | సంఖ్య |
| ----------------------------- | ----- |
| Double Room                   | 35207 |
| Standard Double Room         | 32248 |
| Superior Double Room          | 31393 |
| Deluxe Double Room           | 24823 |
| Double or Twin Room           | 22393 |
| Standard Double or Twin Room | 17483 |
| Classic Double Room           | 16989 |
| Superior Double or Twin Room | 13570 |

చివరగా, ఇది ఎంతో ఆనందకరమైన విషయం (ఎందుకంటే దీనికి పెద్దగా ప్రాసెసింగ్ అవసరం కాలేదు), మీకు ఈ క్రింది *ఉపయోగకరమైన* ట్యాగ్‌లు మిగులుతాయి:

| ట్యాగ్                                           | సంఖ్య  |
| --------------------------------------------- | ------ |
| Leisure trip                                  | 417778 |
| Couple                                        | 252294 |
| Solo traveler                                | 108545 |
| Business trip                                 | 82939  |
| Group (స్నేహితులతో ప్రయాణించే వారితో కలిపి) | 67535  |
| Family with young children                    | 61015  |
| Family with older children                   | 26349  |
| పెంపుడు జంతువుతో                                   | 1405   |

మీరు ఇలా వాదించవచ్చు: `Travellers with friends` అదే `Group` దాదాపు అర్థం, కాబట్టి పై విధంగా ఈ రెండింటినీ కలపడం సమంజసమే. సరైన ట్యాగ్‌లను గుర్తించే కోడ్ [Tags నోట్‌బుక్‌లో ఉంది](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

చివరి దశగా, ఈ ట్యాగ్‌లలో ప్రతిదానికి కొత్త కాలమ్‌లను సృష్టించాలి. తర్వాత ప్రతి సమీక్ష వరుసలో, `Tag` కాలమ్ కొత్త కాలమ్‌లలో ఒకదానితో సరిపోతే 1ను, సరిపోకపోతే 0ను జోడించండి. చివరికి, ఎంతమంది సమీక్షకులు ఈ హోటల్‌ను (మొత్తంగా) ఉదాహరణకు, వ్యాపార పర్యటనకు లేదా విహారయాత్రకు, లేదా పెంపుడు జంతువును తీసుకెళ్లడానికి ఎంచుకున్నారో లెక్కించగలుగుతారు. హోటల్‌ను సిఫార్సు చేసేటప్పుడు ఈ సమాచారం ఉపయోగపడుతుంది.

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

### మీ ఫైల్‌ను సేవ్ చేయండి

చివరగా, డేటాసెట్‌ను ప్రస్తుత రూపంలో కొత్త పేరుతో సేవ్ చేయండి.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## భావ విశ్లేషణ కార్యకలాపాలు

ఈ చివరి విభాగంలో, మీరు సమీక్ష కాలమ్‌లకు భావ విశ్లేషణను వర్తింపజేసి, ఫలితాలను డేటాసెట్‌లో సేవ్ చేస్తారు.

## వ్యాయామం: ఫిల్టర్ చేసిన డేటాను లోడ్ చేసి సేవ్ చేయడం

ఇప్పుడు మీరు మునుపటి విభాగంలో సేవ్ చేసిన ఫిల్టర్ చేసిన డేటాసెట్‌ను లోడ్ చేస్తున్నారని గమనించండి, **కాదు** అసలు డేటాసెట్‌ను.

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

### స్టాప్ పదాలను తొలగించడం

ప్రతికూల, సానుకూల సమీక్ష కాలమ్‌లపై భావ విశ్లేషణను అమలు చేస్తే, చాలా సమయం పట్టవచ్చు. వేగవంతమైన CPU ఉన్న శక్తివంతమైన పరీక్ష ల్యాప్‌టాప్‌లో పరీక్షించగా, ఉపయోగించిన భావ విశ్లేషణ లైబ్రరీని బట్టి 12–14 నిమిషాలు పట్టింది. ఇది (సాపేక్షంగా) ఎక్కువ సమయం, కాబట్టి దీన్ని వేగవంతం చేయగలమా అని పరిశీలించడం విలువైనది. 

వాక్య భావాన్ని మార్చని సాధారణ ఆంగ్ల పదాలైన స్టాప్ పదాలను తొలగించడం మొదటి దశ. వాటిని తొలగిస్తే భావ విశ్లేషణ వేగంగా జరగాలి, కానీ ఖచ్చితత్వం తగ్గకూడదు (ఎందుకంటే స్టాప్ పదాలు భావాన్ని ప్రభావితం చేయవు, కానీ విశ్లేషణను నెమ్మదింపజేస్తాయి). 

అత్యంత పొడవైన ప్రతికూల సమీక్షలో 395 పదాలు ఉన్నాయి; స్టాప్ పదాలను తొలగించిన తర్వాత అది 195 పదాలకు తగ్గింది.

స్టాప్ పదాలను తొలగించడం కూడా వేగంగా జరిగే పని. 515,000 వరుసల్లోని 2 సమీక్ష కాలమ్‌ల నుంచి వాటిని తొలగించడానికి పరీక్ష పరికరంలో 3.3 సెకన్లు పట్టింది. మీ పరికరంలోని CPU వేగం, RAM, SSD ఉందా లేదా, ఇతర అంశాలను బట్టి మీకు కొంచెం ఎక్కువ లేదా తక్కువ సమయం పట్టవచ్చు. ఈ ప్రక్రియ తక్కువ సమయంలో పూర్తవుతుంది కాబట్టి, భావ విశ్లేషణ సమయాన్ని తగ్గిస్తే దీన్ని చేయడం ప్రయోజనకరమే.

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

### భావ విశ్లేషణను నిర్వహించడం

ఇప్పుడు మీరు ప్రతికూల, సానుకూల సమీక్ష కాలమ్‌లు రెండింటికీ భావ విశ్లేషణను లెక్కించి, ఫలితాన్ని 2 కొత్త కాలమ్‌లలో భద్రపరచాలి. భావ విశ్లేషణను అదే సమీక్షకు సమీక్షకుడు ఇచ్చిన స్కోర్‌తో పోల్చడం ద్వారా పరీక్షించాలి. ఉదాహరణకు, ప్రతికూల సమీక్షకు భావ విశ్లేషణ 1 అని అంచనా వేస్తే (అత్యంత సానుకూల భావం) మరియు సానుకూల సమీక్ష భావ స్కోరు 1గా ఉన్నా, సమీక్షకుడు హోటల్‌కు సాధ్యమైనంత తక్కువ స్కోరు ఇచ్చినట్లయితే, సమీక్ష వచనం స్కోర్‌తో సరిపోవడం లేదు లేదా భావ విశ్లేషణ సాధనం భావాన్ని సరిగ్గా గుర్తించలేకపోయింది. కొన్ని భావ స్కోర్లు పూర్తిగా తప్పుగా ఉండవచ్చని మీరు ఆశించాలి; తరచూ దానికి వివరణ కూడా ఉంటుంది. ఉదాహరణకు, సమీక్షలో తీవ్ర వ్యంగ్యం ఉండవచ్చు: “తాపనం లేని గదిలో నిద్రపోవడం నాకు ఎంతగానో నచ్చింది!” అని ఉండగా, దాన్ని చదివిన మనిషికి అది వ్యంగ్యమని తెలిసినా, భావ విశ్లేషణ సాధనం దాన్ని సానుకూల భావంగా పరిగణించవచ్చు. 

నేర్చుకోవడానికి NLTK విభిన్న భావ విశ్లేషణ సాధనాలను అందిస్తుంది. వాటిని మార్చి ఉపయోగించి, భావ విశ్లేషణ ఎక్కువ లేదా తక్కువ ఖచ్చితంగా ఉందో చూడవచ్చు. ఇక్కడ VADER భావ విశ్లేషణను ఉపయోగిస్తున్నాం.

> Hutto, C.J. & Gilbert, E.E. (2014). సోషల్ మీడియా పాఠ్య భావ విశ్లేషణ కోసం VADER: సంక్షిప్త నియమాధారిత నమూనా. వెబ్‌లాగ్‌లు మరియు సోషల్ మీడియాపై ఎనిమిదవ అంతర్జాతీయ సదస్సు (ICWSM-14). ఆన్ ఆర్బర్, మిషిగన్, జూన్ 2014.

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

మీ ప్రోగ్రామ్‌లో తర్వాత భావాన్ని లెక్కించడానికి సిద్ధమైనప్పుడు, ప్రతి సమీక్షకు ఈ విధంగా వర్తింపజేయవచ్చు:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

నా కంప్యూటర్‌లో దీనికి సుమారు 120 సెకన్లు పడుతుంది, అయితే ప్రతి కంప్యూటర్‌లో సమయం మారవచ్చు. ఫలితాలను ముద్రించి, భావం సమీక్షకు సరిపోతుందో చూడాలనుకుంటే:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

ఛాలెంజ్‌లో ఉపయోగించే ముందు ఫైల్‌తో చేయాల్సిన చివరి పని దాన్ని సేవ్ చేయడం! మీ కొత్త కాలమ్‌లన్నింటినీ సులభంగా ఉపయోగించుకునేలా వాటి క్రమాన్ని కూడా మార్చడం గురించి ఆలోచించండి (మనిషి సులభంగా చూడగలిగేలా చేసే రూపానికి సంబంధించిన మార్పు మాత్రమే).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

మీరు మొత్తం కోడ్‌ను అమలు చేయాలి [విశ్లేషణ నోట్‌బుక్](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (అమలు చేసిన తర్వాత [మీ ఫిల్టరింగ్ నోట్‌బుక్](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) సృష్టించడానికి Hotel_Reviews_Filtered.csv ఫైల్).

సమీక్షించుకుంటే, దశలు ఇవి:

1. అసలు డేటాసెట్ ఫైల్ **Hotel_Reviews.csv** మునుపటి పాఠంలో పరిశీలించబడింది [ఎక్స్‌ప్లోరర్ నోట్‌బుక్‌తో](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csvని దీని ద్వారా ఫిల్టర్ చేస్తారు [ఫిల్టరింగ్ నోట్‌బుక్](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) దీని ఫలితంగా **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csvని దీని ద్వారా ప్రాసెస్ చేస్తారు [భావ విశ్లేషణ నోట్‌బుక్](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) దీని ఫలితంగా **Hotel_Reviews_NLP.csv**
4. ఉపయోగించండి Hotel_Reviews_NLPక్రింది NLP ఛాలెంజ్‌లో .csvని

### ముగింపు

మీరు ప్రారంభించినప్పుడు, కాలమ్‌లు మరియు డేటా ఉన్న డేటాసెట్ మీ వద్ద ఉంది, కానీ అందులోని మొత్తం డేటాను ధృవీకరించడం లేదా ఉపయోగించడం సాధ్యం కాలేదు. మీరు డేటాను పరిశీలించారు, అవసరం లేనివాటిని తొలగించారు, ట్యాగ్‌లను ఉపయోగకరమైనదిగా మార్చారు, మీ స్వంత సగటులను లెక్కించారు, కొన్ని భావ కాలమ్‌లను జోడించారు; సహజ భాషా పాఠ్యాన్ని ప్రాసెస్ చేయడం గురించి ఆసక్తికరమైన విషయాలు నేర్చుకున్నారని ఆశిస్తున్నాం.

## [ఉపన్యాసానంతర క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## ఛాలెంజ్

ఇప్పుడు మీ డేటాసెట్‌లోని భావాన్ని విశ్లేషించారు కాబట్టి, ఈ పాఠ్యాంశంలో నేర్చుకున్న వ్యూహాలను ఉపయోగించగలరో చూడండి (బహుశా క్లస్టరింగ్?) భావానికి సంబంధించిన నమూనాలను గుర్తించడానికి. 

## సమీక్ష మరియు స్వీయ అధ్యయనం

ఈ లెర్న్ మాడ్యూల్‌ను [తీసుకోండి](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) పాఠ్యంలో భావాన్ని అన్వేషించడానికి మరింత తెలుసుకొని, విభిన్న సాధనాలను ఉపయోగించండి.
## అసైన్‌మెంట్ 

[వేరొక డేటాసెట్‌ను ప్రయత్నించండి](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->