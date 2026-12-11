# హోటల్ సమీక్షలతో భావ విశ్లేషణ

ఇప్పుడు మీరు డేటాసెట్‌ను వివరంగా పరిశీలించారు కాబట్టి, కాలమ్‌లను ఫిల్టర్ చేసి, హోటళ్ల గురించి కొత్త అంతర్దృష్టులు పొందడానికి డేటాసెట్‌పై NLP పద్ధతులను ఉపయోగించాల్సిన సమయం వచ్చింది.

## [ఉపన్యాసానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### ఫిల్టరింగ్ మరియు భావ విశ్లేషణ కార్యకలాపాలు

మీరు బహుశా గమనించినట్లుగా, డేటాసెట్‌లో కొన్ని సమస్యలు ఉన్నాయి. కొన్ని కాలమ్‌లలో ఉపయోగం లేని సమాచారం ఉంది, మరికొన్ని తప్పుగా కనిపిస్తున్నాయి. అవి సరైనవే అయినా, వాటిని ఎలా లెక్కించారో స్పష్టంగా లేదు; మీ స్వంత లెక్కలతో సమాధానాలను స్వతంత్రంగా ధృవీకరించలేరు.

## వ్యాయామం: మరికొంత డేటా ప్రాసెసింగ్

డేటాను ఇంకొంచెం శుభ్రం చేయండి. తర్వాత ఉపయోగపడే కాలమ్‌లను జోడించండి, ఇతర కాలమ్‌లలోని విలువలను మార్చండి, కొన్ని కాలమ్‌లను పూర్తిగా తొలగించండి.

1. ప్రారంభ కాలమ్ ప్రాసెసింగ్

   1. తొలగించండి `lat` మరియు `lng`

   2. భర్తీ చేయండి `Hotel_Address` విలువలను కింది విలువలతో (చిరునామాలో నగరం, దేశం రెండూ ఉంటే, దాన్ని నగరం మరియు దేశం పేర్లకు మాత్రమే మార్చండి).

      డేటాసెట్‌లో ఉన్న నగరాలు, దేశాలు ఇవి మాత్రమే:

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

2. హోటల్ మెటా-సమీక్ష కాలమ్‌లను ప్రాసెస్ చేయండి

  1. తొలగించండి `Additional_Number_of_Scoring`

  1. భర్తీ చేయండి `Total_Number_of_Reviews` డేటాసెట్‌లో నిజంగా ఉన్న ఆ హోటల్ సమీక్షల మొత్తం సంఖ్యతో 

  1. భర్తీ చేయండి `Average_Score` మనమే లెక్కించిన స్కోర్‌తో

  ```python
  # Drop `Additional_Number_of_Scoring`
  df.drop(["Additional_Number_of_Scoring"], axis = 1, inplace=True)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. సమీక్ష కాలమ్‌లను ప్రాసెస్ చేయండి

   1. తొలగించండి `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` మరియు `days_since_review`

   2. ఉంచండి `Reviewer_Score`, `Negative_Review`, మరియు `Positive_Review` అలాగే,
     
   3. ఉంచండి `Tags` ప్రస్తుతానికి

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. సమీక్షకుల కాలమ్‌లను ప్రాసెస్ చేయండి

  1. తొలగించండి `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. ఉంచండి `Reviewer_Nationality`

### ట్యాగ్ కాలమ్‌లు

ఆ `Tag` కాలమ్‌లో జాబితా ఉంది; అది (టెక్స్ట్ రూపంలో) కాలమ్‌లో నిల్వ చేయబడింది. దురదృష్టవశాత్తూ, ఈ కాలమ్‌లో ఉపవిభాగాల క్రమం, సంఖ్య ఎల్లప్పుడూ ఒకేలా ఉండవు. ఆసక్తికరమైన సరైన పదబంధాలను గుర్తించడం మనిషికి కష్టం, ఎందుకంటే ఇందులో 515,000 వరుసలు, 1427 హోటళ్లు ఉన్నాయి; ప్రతి హోటల్‌కు సమీక్షకుడు ఎంచుకోగల ఎంపికలు కొద్దిగా భిన్నంగా ఉంటాయి. ఇక్కడే NLP తన సామర్థ్యాన్ని చూపిస్తుంది. మీరు టెక్స్ట్‌ను పరిశీలించి, తరచుగా కనిపించే పదబంధాలను కనుగొని, వాటిని లెక్కించవచ్చు.

దురదృష్టవశాత్తూ, మనకు విడివిడిగా ఉన్న పదాలపై ఆసక్తి లేదు; బహుళ పదాల పదబంధాలపై ఆసక్తి ఉంది (ఉదా. *వ్యాపార పర్యటన*). అంతటి డేటాపై బహుళ పదాల ఫ్రీక్వెన్సీ పంపిణీ అల్గారిథమ్‌ను అమలు చేయడానికి (6762646 పదాలు) అసాధారణంగా ఎక్కువ సమయం పట్టవచ్చు, కానీ డేటాను పరిశీలించకుండా చూస్తే అది తప్పనిసరి ఖర్చుగా అనిపిస్తుంది. ఇక్కడే అన్వేషణాత్మక డేటా విశ్లేషణ ఉపయోగపడుతుంది, ఎందుకంటే మీరు ఇప్పటికే ఇలాంటి ట్యాగ్‌ల నమూనాను చూశారు `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , కాబట్టి చేయాల్సిన ప్రాసెసింగ్‌ను గణనీయంగా తగ్గించడం సాధ్యమా అని ఆలోచించడం మొదలుపెట్టవచ్చు. అదృష్టవశాత్తూ, అది సాధ్యమే—కానీ ముందుగా ఆసక్తికరమైన ట్యాగ్‌లను నిర్ధారించుకోవడానికి కొన్ని దశలను అనుసరించాలి.

### ట్యాగ్‌లను ఫిల్టర్ చేయడం

డేటాసెట్ లక్ష్యం భావాన్ని, ఉత్తమ హోటల్‌ను ఎంచుకోవడంలో మీకు సహాయపడే కాలమ్‌లను జోడించడమేనని గుర్తుంచుకోండి (మీ కోసం లేదా హోటల్‌ను సిఫార్సు చేసే బాట్‌ను రూపొందించమని మిమ్మల్ని కోరిన క్లయింట్ పని కోసం). తుది డేటాసెట్‌లో ఈ ట్యాగ్‌లు ఉపయోగకరమా కాదా అని మీరే ప్రశ్నించుకోవాలి. ఒక విధంగా ఇలా అర్థం చేసుకోవచ్చు (ఇతర కారణాల కోసం డేటాసెట్ అవసరమైతే, వేరే ట్యాగ్‌లు అలాగే ఉండవచ్చు/ఎంపిక చేసిన వాటిలో):

1. పర్యటన రకం సంబంధితమైనది, కాబట్టి దాన్ని ఉంచాలి
2. అతిథుల గుంపు రకం ముఖ్యం, కాబట్టి దాన్ని ఉంచాలి
3. అతిథి బస చేసిన గది, సూట్ లేదా స్టూడియో రకం సంబంధం లేనిది (అన్ని హోటళ్లలో దాదాపు ఒకే రకమైన గదులు ఉంటాయి)
4. సమీక్షను సమర్పించిన పరికరం సంబంధం లేనిది
5. సమీక్షకుడు బస చేసిన రాత్రుల సంఖ్య *కావచ్చు* ఎక్కువ రోజులు బస చేసినవారు హోటల్‌ను ఎక్కువగా ఇష్టపడ్డారని పరిగణిస్తే సంబంధితమవుతుంది, కానీ అది కొంచెం అతిశయోక్తి; బహుశా సంబంధం లేనిదే

సారాంశంగా, **రెండు రకాల ట్యాగ్‌లను ఉంచి, మిగతావాటిని తొలగించండి**.

మొదట, ట్యాగ్‌లు మెరుగైన రూపంలోకి వచ్చే వరకు వాటిని లెక్కించకూడదు; అందుకే చతురస్ర బ్రాకెట్లు, కొటేషన్ గుర్తులను తొలగించాలి. దీన్ని అనేక విధాలుగా చేయవచ్చు, కానీ పెద్ద మొత్తంలో డేటాను ప్రాసెస్ చేయడానికి చాలా సమయం పట్టవచ్చు కాబట్టి, వేగవంతమైన పద్ధతిని ఎంచుకోవాలి. అదృష్టవశాత్తూ, ఈ దశల్లో ప్రతిదాన్ని సులభంగా చేయడానికి pandasలో ఒక మార్గం ఉంది.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

ప్రతి ట్యాగ్ ఇలా మారుతుంది: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

తర్వాత ఒక సమస్య కనిపిస్తుంది. కొన్ని సమీక్షల్లో లేదా వరుసల్లో 5 కాలమ్‌లు, మరికొన్నింటిలో 3, ఇంకొన్నింటిలో 6 ఉన్నాయి. డేటాసెట్ సృష్టించిన విధానం వల్ల ఇది జరిగింది; సరిచేయడం కష్టం. ప్రతి పదబంధం ఎన్ని సార్లు వచ్చిందో లెక్కించాలి, కానీ ప్రతి సమీక్షలో వాటి క్రమం వేర్వేరుగా ఉంటుంది. అందువల్ల లెక్క తప్పవచ్చు, అలాగే హోటల్‌కు తగిన ట్యాగ్ కేటాయించబడకపోవచ్చు.

దానికి బదులుగా, ఈ క్రమ భేదాన్ని మనకు అనుకూలంగా ఉపయోగించుకుంటాం; ఎందుకంటే ప్రతి ట్యాగ్‌లో అనేక పదాలు ఉన్నప్పటికీ, అవి కామాతో కూడా వేరు చేయబడ్డాయి! దీన్ని చేయడానికి సరళమైన మార్గం, ప్రతి ట్యాగ్‌ను దాని క్రమానికి సరిపోయే కాలమ్‌లో ఉంచుతూ 6 తాత్కాలిక కాలమ్‌లను సృష్టించడం. ఆ తర్వాత ఆ 6 కాలమ్‌లను ఒక పెద్ద కాలమ్‌లో విలీనం చేసి, వచ్చిన కాలమ్‌పై `value_counts()` పద్ధతిని అమలు చేయవచ్చు. దాని ఫలితాన్ని ప్రింట్ చేస్తే, 2428 ప్రత్యేకమైన ట్యాగ్‌లు ఉన్నట్లు తెలుస్తుంది. వాటిలో చిన్న నమూనా ఇక్కడ ఉంది:

| ట్యాగ్                            | సంఖ్య  |
| ------------------------------ | ------ |
| వినోద యాత్ర                   | 417778 |
| మొబైల్ పరికరం నుంచి సమర్పించారు | 307640 |
| జంట                         | 252294 |
| 1 రాత్రి బస చేశారు                 | 193645 |
| 2 రాత్రులు బస చేశారు                | 133937 |
| ఒంటరి ప్రయాణికుడు                  | 108545 |
| 3 రాత్రులు బస చేశారు                | 95821  |
| వ్యాపార పర్యటన                  | 82939  |
| సమూహం                          | 65392  |
| చిన్న పిల్లలతో ఉన్న కుటుంబం     | 61015  |
| 4 రాత్రులు బస చేశారు                | 47817  |
| డబుల్ గది                    | 35207  |
| ప్రామాణిక డబుల్ గది           | 32248  |
| సుపీరియర్ డబుల్ గది           | 31393  |
| పెద్ద పిల్లలతో ఉన్న కుటుంబం     | 26349  |
| డీలక్స్ డబుల్ గది             | 24823  |
| డబుల్ లేదా ట్విన్ గది            | 22393  |
| 5 రాత్రులు బస చేశారు                | 20845  |
| ప్రామాణిక డబుల్ లేదా ట్విన్ గది   | 17483  |
| క్లాసిక్ డబుల్ గది            | 16989  |
| సుపీరియర్ డబుల్ లేదా ట్విన్ గది   | 13570  |
| 2 గదులు                        | 12393  |

వంటి సాధారణ ట్యాగ్‌లలో కొన్ని `Submitted from a mobile device` మనకు ఉపయోగం ఉండదు. కాబట్టి పదబంధాలు ఎన్ని సార్లు వచ్చాయో లెక్కించే ముందు వాటిని తొలగించడం మంచిది కావచ్చు. అయితే ఇది చాలా వేగంగా జరిగే పని కాబట్టి, వాటిని అలాగే ఉంచి పట్టించుకోకపోవచ్చు.

### బస చేసిన వ్యవధి ట్యాగ్‌లను తొలగించడం

ఈ ట్యాగ్‌లను తొలగించడం మొదటి దశ; పరిగణనలోకి తీసుకోవాల్సిన మొత్తం ట్యాగ్‌ల సంఖ్యను ఇది కొద్దిగా తగ్గిస్తుంది. వాటిని డేటాసెట్ నుంచి తొలగించరు; లెక్కించాల్సిన విలువలుగా మాత్రమే పరిగణించకుండా ఉంటారు/సమీక్షల డేటాసెట్‌లో ఉంచుతారు.

| బస చేసిన వ్యవధి   | సంఖ్య  |
| ---------------- | ------ |
| 1 రాత్రి బస చేశారు   | 193645 |
| 2 రాత్రులు బస చేశారు | 133937 |
| 3 రాత్రులు బస చేశారు  | 95821  |
| 4 రాత్రులు బస చేశారు | 47817  |
| 5 రాత్రులు బస చేశారు  | 20845  |
| 6 రాత్రులు బస చేశారు | 9776   |
| 7 రాత్రులు బస చేశారు  | 7399   |
| 8 రాత్రులు బస చేశారు | 2502   |
| 9 రాత్రులు బస చేశారు  | 1293   |
| ...              | ...    |

గదులు, సూట్‌లు, స్టూడియోలు, అపార్ట్‌మెంట్‌లు ఇంకా అనేక రకాలు ఉన్నాయి. అవన్నీ దాదాపు ఒకే అర్థాన్ని సూచిస్తాయి; మీకు సంబంధం లేనివి కాబట్టి, వాటిని పరిగణనలోకి తీసుకోకుండా తొలగించండి.

| గది రకం                  | సంఖ్య |
| ----------------------------- | ----- |
| డబుల్ గది                   | 35207 |
| ప్రామాణిక డబుల్ గది         | 32248 |
| సుపీరియర్ డబుల్ గది          | 31393 |
| డీలక్స్ డబుల్ గది           | 24823 |
| డబుల్ లేదా ట్విన్ గది           | 22393 |
| ప్రామాణిక డబుల్ లేదా ట్విన్ గది | 17483 |
| క్లాసిక్ డబుల్ గది           | 16989 |
| సుపీరియర్ డబుల్ లేదా ట్విన్ గది | 13570 |

చివరగా, ఇది చాలా సంతోషకరమైన విషయం (ఎందుకంటే దీనికి పెద్దగా ప్రాసెసింగ్ అవసరం కాలేదు), మీకు కిందివి మిగులుతాయి *ఉపయోగకరమైన* ట్యాగ్‌లు:

| ట్యాగ్                                           | సంఖ్య  |
| --------------------------------------------- | ------ |
| వినోద యాత్ర                                  | 417778 |
| జంట                                        | 252294 |
| ఒంటరి ప్రయాణికుడు                                | 108545 |
| వ్యాపార పర్యటన                                 | 82939  |
| సమూహం (స్నేహితులతో ప్రయాణించేవారితో కలిపి) | 67535  |
| చిన్న పిల్లలతో ఉన్న కుటుంబం                    | 61015  |
| పెద్ద పిల్లలతో ఉన్న కుటుంబం                   | 26349  |
| పెంపుడు జంతువుతో                                   | 1405   |

మీరు వాదించవచ్చు, `Travellers with friends` ఇది దాదాపు అదే అని `Group` అది సమంజసమే; పై విధంగా ఈ రెండింటినీ కలపవచ్చు. సరైన ట్యాగ్‌లను గుర్తించే కోడ్ ఇక్కడ ఉంది [Tags నోట్‌బుక్](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

చివరి దశగా, ఈ ట్యాగ్‌లలో ప్రతిదానికి కొత్త కాలమ్‌లను సృష్టించాలి. ఆ తర్వాత, ప్రతి సమీక్ష వరుసలో `Tag` కాలమ్ కొత్త కాలమ్‌లలో ఒకదానికి సరిపోతే 1, లేకపోతే 0 చేర్చండి. చివరికి, ఎంతమంది సమీక్షకులు ఈ హోటల్‌ను ఎంచుకున్నారో లెక్కించవచ్చు (మొత్తంగా) ఉదాహరణకు, వ్యాపార పర్యటన లేదా వినోదం కోసం, లేక పెంపుడు జంతువును తీసుకెళ్లేందుకు; హోటల్‌ను సిఫార్సు చేసేటప్పుడు ఇది ఉపయోగకరమైన సమాచారం.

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

చివరగా, డేటాసెట్‌ను ప్రస్తుత స్థితిలో కొత్త పేరుతో సేవ్ చేయండి.

```python
df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1, inplace=True)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## భావ విశ్లేషణ కార్యకలాపాలు

ఈ చివరి విభాగంలో, మీరు సమీక్ష కాలమ్‌లకు భావ విశ్లేషణను వర్తింపజేసి, ఫలితాలను డేటాసెట్‌లో సేవ్ చేస్తారు.

## వ్యాయామం: ఫిల్టర్ చేసిన డేటాను లోడ్ చేసి సేవ్ చేయండి

ఇప్పుడు మీరు మునుపటి విభాగంలో సేవ్ చేసిన ఫిల్టర్ చేసిన డేటాసెట్‌ను లోడ్ చేస్తున్నారని గమనించండి, **అసలు** డేటాసెట్‌ను కాదు.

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

ప్రతికూల, సానుకూల సమీక్ష కాలమ్‌లపై భావ విశ్లేషణను అమలు చేస్తే, చాలా సమయం పట్టవచ్చు. వేగవంతమైన CPU ఉన్న శక్తివంతమైన పరీక్ష ల్యాప్‌టాప్‌లో పరీక్షించగా, ఉపయోగించిన భావ విశ్లేషణ లైబ్రరీని బట్టి 12–14 నిమిషాలు పట్టింది. ఇది (సాపేక్షంగా) ఎక్కువ సమయం; కాబట్టి దీన్ని వేగవంతం చేయగలమా అని పరిశీలించడం విలువైనది. 

వాక్య భావాన్ని మార్చని సాధారణ ఆంగ్ల పదాలైన స్టాప్ పదాలను తొలగించడం మొదటి దశ. వాటిని తొలగిస్తే భావ విశ్లేషణ వేగంగా జరగాలి; కానీ ఖచ్చితత్వం తగ్గకూడదు (ఎందుకంటే స్టాప్ పదాలు భావాన్ని ప్రభావితం చేయవు, కానీ విశ్లేషణను నెమ్మదింపజేస్తాయి). 

అత్యంత పొడవైన ప్రతికూల సమీక్షలో 395 పదాలు ఉన్నాయి; స్టాప్ పదాలను తొలగించిన తర్వాత అది 195 పదాలకు తగ్గింది.

స్టాప్ పదాలను తొలగించడం వేగంగా జరిగే పని కూడా. 515,000 వరుసలలోని 2 సమీక్ష కాలమ్‌ల నుంచి స్టాప్ పదాలను తొలగించడానికి పరీక్ష పరికరంలో 3.3 సెకన్లు పట్టింది. మీ పరికర CPU వేగం, RAM, SSD ఉందా లేదా, ఇంకా ఇతర అంశాలపై ఆధారపడి మీకు కొంచెం తక్కువ లేదా ఎక్కువ సమయం పట్టవచ్చు. ఈ పని తక్కువ సమయంలో పూర్తవుతుంది కాబట్టి, భావ విశ్లేషణ సమయాన్ని తగ్గిస్తే దీన్ని చేయడం విలువైనదే.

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

ఇప్పుడు మీరు ప్రతికూల, సానుకూల సమీక్ష కాలమ్‌లు రెండింటికీ భావ విశ్లేషణ లెక్కించి, ఫలితాన్ని 2 కొత్త కాలమ్‌లలో నిల్వ చేయాలి. అదే సమీక్షకు సమీక్షకుడు ఇచ్చిన స్కోర్‌తో భావ విశ్లేషణ ఫలితాన్ని పోల్చి పరీక్షించాలి. ఉదాహరణకు, ప్రతికూల సమీక్ష భావం 1 అని భావ విశ్లేషణ చెబితే (అత్యంత సానుకూల భావం) మరియు సానుకూల సమీక్ష భావ స్కోరు 1గా ఉండి, సమీక్షకుడు హోటల్‌కు సాధ్యమైనంత తక్కువ స్కోరు ఇచ్చి ఉంటే, సమీక్ష టెక్స్ట్ స్కోర్‌తో సరిపోలకపోవచ్చు లేదా భావ విశ్లేషకుడు భావాన్ని సరిగ్గా గుర్తించలేకపోయి ఉండవచ్చు. కొన్ని భావ స్కోర్లు పూర్తిగా తప్పుగా ఉంటాయని ఆశించాలి; చాలాసార్లు దానికి వివరణ ఉంటుంది. ఉదాహరణకు, సమీక్షలో తీవ్రమైన వ్యంగ్యం ఉండవచ్చు: “వేడిమి లేని గదిలో నిద్రపోవడం నాకు ఎంతగానో నచ్చింది, నిజంగా!” అని. భావ విశ్లేషకుడు దాన్ని సానుకూల భావంగా పరిగణించవచ్చు, అయితే చదివే మనిషికి అది వ్యంగ్యమని తెలుస్తుంది. 

నేర్చుకోవడానికి NLTK వివిధ భావ విశ్లేషకాలను అందిస్తుంది; వాటిని మార్చి, భావ విశ్లేషణ ఎక్కువ లేదా తక్కువ ఖచ్చితంగా ఉందో చూడవచ్చు. ఇక్కడ VADER భావ విశ్లేషణను ఉపయోగించారు.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: సోషల్ మీడియా టెక్స్ట్ భావ విశ్లేషణ కోసం సరళమైన నియమ-ఆధారిత నమూనా. వెబ్‌లాగ్స్ మరియు సోషల్ మీడియాపై ఎనిమిదవ అంతర్జాతీయ సమావేశం (ICWSM-14). ఆన్ అర్బర్, MI, జూన్ 2014.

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

తర్వాత, మీ ప్రోగ్రామ్‌లో భావ విశ్లేషణను లెక్కించడానికి సిద్ధమైనప్పుడు, ప్రతి సమీక్షకు ఈ విధంగా వర్తింపజేయవచ్చు:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

ఇది నా కంప్యూటర్‌లో సుమారు 120 సెకన్లు పడుతుంది, అయితే ప్రతి కంప్యూటర్‌లో సమయం మారవచ్చు. ఫలితాలను ముద్రించి, భావ విశ్లేషణ సమీక్షతో సరిపోతుందో లేదో చూడాలనుకుంటే:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

ఛాలెంజ్‌లో ఉపయోగించే ముందు ఫైల్‌తో చేయాల్సిన చివరి పని దాన్ని సేవ్ చేయడం! మీ కొత్త నిలువు వరుసలన్నింటినీ సులభంగా పని చేసుకునేలా తిరిగి క్రమబద్ధీకరించడాన్ని కూడా పరిగణించండి (ఒక వ్యక్తికి సులభంగా కనిపించడానికి ఇది చేసే మార్పు మాత్రమే).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

మీరు వీటి కోసం మొత్తం కోడ్‌ను అమలు చేయాలి [విశ్లేషణ నోట్‌బుక్](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (మీరు అమలు చేసిన తర్వాత [మీ ఫిల్టరింగ్ నోట్‌బుక్‌ను](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) దీన్ని రూపొందించడానికి Hotel_Reviews_Filtered.csv ఫైల్).

పునశ్చరణగా, దశలు ఇవి:

1. అసలు డేటాసెట్ ఫైల్ **Hotel_Reviews.csv** మునుపటి పాఠంలో పరిశీలించబడుతుంది [ఎక్స్‌ప్లోరర్ నోట్‌బుక్‌తో](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csvను దీని ద్వారా ఫిల్టర్ చేస్తారు [ఫిల్టరింగ్ నోట్‌బుక్](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) దీని ఫలితంగా **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csvను దీని ద్వారా ప్రాసెస్ చేస్తారు [భావ విశ్లేషణ నోట్‌బుక్](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) దీని ఫలితంగా **Hotel_Reviews_NLP.csv**
4. ఉపయోగించండి Hotel_Reviews_NLPదిగువ NLP ఛాలెంజ్‌లో .csvను

### ముగింపు

మీరు ప్రారంభించినప్పుడు, నిలువు వరుసలు మరియు డేటా ఉన్న డేటాసెట్ మీ వద్ద ఉంది, కానీ అందులోని ప్రతిదాన్నీ ధృవీకరించడం లేదా ఉపయోగించడం సాధ్యం కాలేదు. మీరు డేటాను పరిశీలించి, అవసరం లేని వాటిని తొలగించి, ట్యాగ్‌లను ఉపయోగకరమైనదిగా మార్చి, మీ స్వంత సగటులను లెక్కించి, భావ విశ్లేషణకు సంబంధించిన కొన్ని నిలువు వరుసలను జోడించారు. సహజ భాషా టెక్స్ట్‌ను ప్రాసెస్ చేయడం గురించి ఆసక్తికరమైన విషయాలు కూడా నేర్చుకున్నారని ఆశిస్తున్నాం.

## [పాఠం తర్వాతి క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## ఛాలెంజ్

ఇప్పుడు మీ డేటాసెట్‌కు భావ విశ్లేషణ చేసినందున, ఈ పాఠ్యక్రమంలో నేర్చుకున్న వ్యూహాలను ఉపయోగించగలరో చూడండి (బహుశా క్లస్టరింగ్?) భావ విశ్లేషణకు సంబంధించిన నమూనాలను గుర్తించడానికి. 

## సమీక్ష & స్వయం అధ్యయనం

ఈ [Learn మాడ్యూల్‌ను](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) చదివి, టెక్స్ట్‌లో భావ విశ్లేషణను అన్వేషించడానికి మరిన్ని విషయాలు తెలుసుకోండి మరియు విభిన్న సాధనాలను ఉపయోగించండి.
## అసైన్‌మెంట్ 

[వేరొక డేటాసెట్‌ను ప్రయత్నించండి](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->