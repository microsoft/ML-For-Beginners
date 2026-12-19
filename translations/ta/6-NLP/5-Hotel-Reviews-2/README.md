# ஹோட்டல் மதிப்புரைகளுடன் உணர்வு பகுப்பாய்வு

தரவுத்தொகுப்பை விரிவாக ஆராய்ந்துவிட்டீர்கள். இப்போது நெடுவரிசைகளை வடிகட்டி, ஹோட்டல்களைப் பற்றிய புதிய தகவல்களைப் பெற தரவுத்தொகுப்பில் NLP நுட்பங்களைப் பயன்படுத்த வேண்டிய நேரம் இது.

## [விரிவுரைக்கு முந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### வடிகட்டுதல் மற்றும் உணர்வு பகுப்பாய்வுச் செயல்பாடுகள்

நீங்கள் கவனித்திருக்கலாம், தரவுத்தொகுப்பில் சில சிக்கல்கள் உள்ளன. சில நெடுவரிசைகளில் பயனற்ற தகவல்கள் உள்ளன; மற்றவை தவறானவை போலத் தெரிகின்றன. அவை சரியாக இருந்தாலும், அவை எவ்வாறு கணக்கிடப்பட்டன என்பது தெளிவாக இல்லை; உங்கள் கணக்கீடுகளால் பதில்களைத் தனியாகச் சரிபார்க்கவும் முடியாது.

## பயிற்சி: இன்னும் கொஞ்சம் தரவுச் செயலாக்கம்

தரவை இன்னும் கொஞ்சம் சுத்தம் செய்யுங்கள். பின்னர் பயனுள்ளதாக இருக்கும் நெடுவரிசைகளைச் சேர்க்கவும், மற்ற நெடுவரிசைகளில் உள்ள மதிப்புகளை மாற்றவும், சில நெடுவரிசைகளை முழுவதுமாக நீக்கவும்.

1. ஆரம்ப நெடுவரிசைச் செயலாக்கம்

   1. நீக்கவும் `lat` மற்றும் `lng`

   2. மாற்றவும் `Hotel_Address` மதிப்புகளைப் பின்வரும் மதிப்புகளால் (முகவரியில் நகரம் மற்றும் நாட்டின் பெயர் இரண்டும் இருந்தால், அதை நகரம் மற்றும் நாட்டின் பெயராக மட்டும் மாற்றவும்).

      தரவுத்தொகுப்பில் உள்ள ஒரே நகரங்களும் நாடுகளும் இவைதான்:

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

      இப்போது நாட்டின் அளவிலான தரவைக் கேட்கலாம்:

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

2. ஹோட்டல் மெட்டா-மதிப்பாய்வு நெடுவரிசைகளைச் செயலாக்கவும்

  1. நீக்கவும் `Additional_Number_of_Scoring`

  1. மாற்றவும் `Total_Number_of_Reviews` அந்த ஹோட்டலுக்கான, தரவுத்தொகுப்பில் உண்மையில் உள்ள மொத்த மதிப்புரைகளின் எண்ணிக்கையால் 

  1. மாற்றவும் `Average_Score` நாமே கணக்கிட்ட மதிப்பெண்ணால்

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. மதிப்புரை நெடுவரிசைகளைச் செயலாக்கவும்

   1. நீக்கவும் `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` மற்றும் `days_since_review`

   2. வைத்திருக்கவும் `Reviewer_Score`, `Negative_Review`, மற்றும் `Positive_Review` அப்படியே,
     
   3. வைத்திருக்கவும் `Tags` இப்போதைக்கு

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. மதிப்புரையாளர் நெடுவரிசைகளைச் செயலாக்கவும்

  1. நீக்கவும் `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. வைத்திருக்கவும் `Reviewer_Nationality`

### குறிச்சொல் நெடுவரிசைகள்

இந்த `Tag` நெடுவரிசை சிக்கலானது; ஏனெனில் இது ஒரு பட்டியல் (உரை வடிவில்) நெடுவரிசையில் சேமிக்கப்பட்டுள்ளது. துரதிர்ஷ்டவசமாக, இந்த நெடுவரிசையில் உள்ள துணைப்பிரிவுகளின் வரிசையும் எண்ணிக்கையும் எப்போதும் ஒரே மாதிரியாக இருப்பதில்லை. ஆர்வமுள்ள சரியான சொற்றொடர்களை மனிதர் அடையாளம் காண்பது கடினம்; ஏனெனில் இதில் 515,000 வரிசைகளும் 1427 ஹோட்டல்களும் உள்ளன, மேலும் ஒவ்வொரு ஹோட்டலுக்கும் மதிப்புரையாளர் தேர்வுசெய்யக்கூடிய சற்றே மாறுபட்ட விருப்பங்கள் உள்ளன. இங்குதான் NLP சிறப்பாகச் செயல்படுகிறது. உரையை ஆராய்ந்து, அடிக்கடி வரும் சொற்றொடர்களைக் கண்டறிந்து அவற்றை எண்ணலாம்.

துரதிர்ஷ்டவசமாக, தனித்த சொற்களில் நமக்கு ஆர்வமில்லை; பல சொற்களைக் கொண்ட சொற்றொடர்களில்தான் ஆர்வம் (எ.கா. *Business trip*). இவ்வளவு தரவில் பல சொற்களைக் கொண்ட சொற்றொடர்களுக்கான அதிர்வெண் பகிர்வு வழிமுறையை இயக்கினால் (6762646 சொற்கள்) செயலாக்கத்திற்கு மிக அதிக நேரம் ஆகலாம். ஆனால் தரவைப் பார்க்காமல் இதைத் தவிர்க்க முடியாத செலவாகவே கருதலாம். இங்குதான் ஆராய்ச்சித் தரவுப் பகுப்பாய்வு பயனுள்ளதாகிறது; ஏனெனில் நீங்கள் ஏற்கெனவே சில குறிச்சொற்களின் மாதிரிகளைப் பார்த்துள்ளீர்கள், எடுத்துக்காட்டாக `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , எனவே செய்ய வேண்டிய செயலாக்கத்தைக் கணிசமாகக் குறைக்க முடியுமா என்று சிந்திக்கத் தொடங்கலாம். அதிர்ஷ்டவசமாக முடியும்; ஆனால் முதலில் எந்தக் குறிச்சொற்கள் முக்கியம் என்பதைத் தீர்மானிக்க சில படிகளைப் பின்பற்ற வேண்டும்.

### குறிச்சொற்களை வடிகட்டுதல்

தரவுத்தொகுப்பின் நோக்கம், சிறந்த ஹோட்டலைத் தேர்ந்தெடுக்க உதவும் உணர்வுத் தகவலையும் நெடுவரிசைகளையும் சேர்ப்பதே என்பதை நினைவில் கொள்ளுங்கள் (உங்களுக்காகவோ அல்லது ஹோட்டல் பரிந்துரைக்கும் போட் உருவாக்குமாறு கேட்டுக்கொண்ட வாடிக்கையாளருக்காகவோ). இறுதித் தரவுத்தொகுப்பில் இந்தக் குறிச்சொற்கள் பயனுள்ளவையா இல்லையா என்று உங்களையே கேட்டுக்கொள்ள வேண்டும். இதை இவ்வாறு விளக்கலாம் (வேறு காரணங்களுக்காக இந்தத் தரவுத்தொகுப்பு தேவைப்பட்டால், வேறு குறிச்சொற்கள் தேர்வில் இருக்கலாம்/அல்லது நீக்கப்படலாம்):

1. பயணத்தின் வகை பொருத்தமானது; அதை வைத்திருக்க வேண்டும்
2. விருந்தினர் குழுவின் வகை முக்கியமானது; அதையும் வைத்திருக்க வேண்டும்
3. விருந்தினர் தங்கியிருந்த அறை, தொகுப்பு அறை அல்லது ஸ்டுடியோவின் வகை பொருத்தமற்றது (எல்லா ஹோட்டல்களிலும் அடிப்படையில் ஒரே மாதிரியான அறைகள்தான் உள்ளன)
4. மதிப்புரை சமர்ப்பிக்கப்பட்ட சாதனத்தின் வகை பொருத்தமற்றது
5. மதிப்புரையாளர் தங்கியிருந்த இரவுகளின் எண்ணிக்கை *இருக்கலாம்* நீண்ட காலம் தங்கியவர்கள் ஹோட்டலை அதிகம் விரும்பியதாகக் கருதினால் பொருத்தமானதாக இருக்கலாம்; ஆனால் இது சற்று மிகைப்படுத்தப்பட்ட கருத்து, எனவே பெரும்பாலும் பொருத்தமற்றது

சுருக்கமாகச் சொன்னால், **இரண்டு வகைக் குறிச்சொற்களை மட்டும் வைத்துக்கொண்டு மற்றவற்றை நீக்குங்கள்**.

முதலில், குறிச்சொற்கள் சிறந்த வடிவில் இருக்கும் வரை அவற்றை எண்ண வேண்டாம். அதற்காக சதுர அடைப்புக்குறிகளையும் மேற்கோள்குறிகளையும் நீக்க வேண்டும். இதைச் செய்யப் பல வழிகள் உள்ளன; ஆனால் அதிக அளவிலான தரவைச் செயலாக்க நீண்ட நேரம் ஆகக்கூடும் என்பதால், மிக வேகமான வழியைத் தேர்ந்தெடுக்க வேண்டும். அதிர்ஷ்டவசமாக, இந்தப் படிகள் ஒவ்வொன்றையும் செய்ய pandas எளிய வழியை வழங்குகிறது.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

ஒவ்வொரு குறிச்சொல்லும் இவ்வாறு மாறும்: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

அடுத்து ஒரு சிக்கலைக் காண்போம். சில மதிப்புரைகள் அல்லது வரிசைகளில் 5 நெடுவரிசைகள் உள்ளன; சிலவற்றில் 3, சிலவற்றில் 6. இது தரவுத்தொகுப்பு உருவாக்கப்பட்ட விதத்தின் விளைவு; இதைச் சரிசெய்வது கடினம். ஒவ்வொரு சொற்றொடரின் அதிர்வெண்ணையும் கணக்கிட வேண்டும்; ஆனால் ஒவ்வொரு மதிப்புரையிலும் அவை வெவ்வேறு வரிசையில் இருப்பதால் கணக்கு தவறாகலாம், மேலும் ஒரு ஹோட்டலுக்குக் கிடைக்க வேண்டிய குறிச்சொல் அதற்கு ஒதுக்கப்படாமலும் போகலாம்.

அதற்குப் பதிலாக, வெவ்வேறு வரிசையை நமக்குச் சாதகமாகப் பயன்படுத்துவோம்; ஏனெனில் ஒவ்வொரு குறிச்சொல்லும் பல சொற்களைக் கொண்டிருப்பதுடன், காற்புள்ளியாலும் பிரிக்கப்பட்டுள்ளது! இதைச் செய்வதற்கான எளிய வழி, ஒவ்வொரு குறிச்சொல்லையும் அதன் வரிசைக்குரிய நெடுவரிசையில் சேர்த்து 6 தற்காலிக நெடுவரிசைகளை உருவாக்குவதாகும். பின்னர் அந்த 6 நெடுவரிசைகளையும் ஒன்றாக இணைத்து ஒரு பெரிய நெடுவரிசையாக மாற்றி, அதில் `value_counts()` முறையைப் பயன்படுத்தலாம். அதன் முடிவை அச்சிட்டுப் பார்த்தால், 2428 தனித்துவமான குறிச்சொற்கள் இருப்பதைக் காண்பீர்கள். அவற்றில் ஒரு சிறிய மாதிரி இதோ:

| குறிச்சொல்                            | எண்ணிக்கை  |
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

பொதுவாகக் காணப்படும் சில குறிச்சொற்கள், எடுத்துக்காட்டாக `Submitted from a mobile device` நமக்குப் பயனற்றவை. எனவே, சொற்றொடர் நிகழ்வுகளை எண்ணுவதற்கு முன்பு அவற்றை நீக்குவது நல்ல யோசனையாக இருக்கலாம். ஆனால் இந்தச் செயல்பாடு மிக வேகமாக நடப்பதால், அவற்றை அப்படியே விட்டுவிட்டு புறக்கணிக்கலாம்.

### தங்கிய காலத்தைக் குறிக்கும் குறிச்சொற்களை நீக்குதல்

இந்தக் குறிச்சொற்களை நீக்குவது முதல் படி; இது பரிசீலிக்க வேண்டிய குறிச்சொற்களின் மொத்த எண்ணிக்கையைச் சற்றுக் குறைக்கிறது. அவற்றைத் தரவுத்தொகுப்பிலிருந்து நீக்க வேண்டியதில்லை; மதிப்புகளாக எண்ணுவதற்கான பரிசீலனையிலிருந்து மட்டும் நீக்குங்கள்/மதிப்புரைகளின் தரவுத்தொகுப்பில் வைத்திருங்கள்.

| தங்கிய காலம்   | எண்ணிக்கை  |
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

பலவிதமான அறைகள், தொகுப்பு அறைகள், ஸ்டுடியோக்கள், குடியிருப்புகள் போன்றவை உள்ளன. இவை அனைத்தும் ஏறத்தாழ ஒரே பொருளைக் குறிப்பதால் உங்களுக்குப் பொருத்தமற்றவை; எனவே பரிசீலனையிலிருந்து நீக்குங்கள்.

| அறை வகை                  | எண்ணிக்கை |
| ----------------------------- | ----- |
| Double Room                   | 35207 |
| Standard  Double Room         | 32248 |
| Superior Double Room          | 31393 |
| Deluxe  Double Room           | 24823 |
| Double or Twin Room           | 22393 |
| Standard  Double or Twin Room | 17483 |
| Classic Double Room           | 16989 |
| Superior  Double or Twin Room | 13570 |

இறுதியாக, மகிழ்ச்சியளிக்கும் வகையில் (இதற்குச் செயலாக்கம் அதிகம் தேவைப்படவில்லை), உங்களிடம் பின்வருவன இருக்கும் *பயனுள்ள* குறிச்சொற்கள்:

| குறிச்சொல்                                           | எண்ணிக்கை  |
| --------------------------------------------- | ------ |
| Leisure trip                                  | 417778 |
| Couple                                        | 252294 |
| Solo  traveler                                | 108545 |
| Business trip                                 | 82939  |
| Group (Travellers with friends உடன் சேர்த்து) | 67535  |
| Family with young children                    | 61015  |
| Family  with older children                   | 26349  |
| With a  pet                                   | 1405   |

நீங்கள் வாதிடலாம் `Travellers with friends` இது இதைப் போன்றதே `Group` என்று; மேலே காட்டியபடி இவ்விரண்டையும் ஒன்றாக இணைப்பது நியாயமானதே. சரியான குறிச்சொற்களை அடையாளம் காண்பதற்கான குறியீடு [Tags நோட்டுப் புத்தகம்](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

இந்தக் குறிச்சொற்கள் ஒவ்வொன்றுக்கும் புதிய நெடுவரிசைகளை உருவாக்குவதே இறுதிப் படி. பின்னர், ஒவ்வொரு மதிப்புரை வரிசையிலும் `Tag` நெடுவரிசை புதிய நெடுவரிசைகளில் ஒன்றுடன் பொருந்தினால் 1 சேர்க்கவும்; இல்லையெனில் 0 சேர்க்கவும். இதன் மூலம், ஒட்டுமொத்தமாக எத்தனை மதிப்புரையாளர்கள் இந்த ஹோட்டலைத் தேர்ந்தெடுத்தார்கள் என்பதைக் கணக்கிடலாம் (மொத்தத்தில்) எடுத்துக்காட்டாக, வணிகப் பயணத்திற்கா ஓய்வுப் பயணத்திற்கா, அல்லது செல்லப்பிராணியுடன் வருவதற்கா என்பதை அறியலாம்; ஹோட்டலைப் பரிந்துரைக்கும்போது இது பயனுள்ள தகவலாகும்.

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

### உங்கள் கோப்பைச் சேமிக்கவும்

இறுதியாக, தரவுத்தொகுப்பை இப்போதுள்ள நிலையிலேயே புதிய பெயரில் சேமிக்கவும்.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## உணர்வு பகுப்பாய்வுச் செயல்பாடுகள்

இந்த இறுதிப் பகுதியில், மதிப்புரை நெடுவரிசைகளில் உணர்வு பகுப்பாய்வைப் பயன்படுத்தி, முடிவுகளை ஒரு தரவுத்தொகுப்பில் சேமிப்பீர்கள்.

## பயிற்சி: வடிகட்டிய தரவை ஏற்றி சேமித்தல்

இப்போது முந்தைய பகுதியில் சேமித்த வடிகட்டிய தரவுத்தொகுப்பை ஏற்றுகிறீர்கள் என்பதை நினைவில் கொள்ளுங்கள், **அசல் தரவுத்தொகுப்பை** அல்ல.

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

### நிறுத்துச் சொற்களை நீக்குதல்

எதிர்மறை மற்றும் நேர்மறை மதிப்புரை நெடுவரிசைகளில் உணர்வு பகுப்பாய்வை இயக்கினால், அதற்கு நீண்ட நேரம் ஆகலாம். வேகமான CPU கொண்ட சக்திவாய்ந்த சோதனை மடிக்கணினியில் பரிசோதித்தபோது, எந்த உணர்வு நூலகம் பயன்படுத்தப்பட்டது என்பதைப் பொறுத்து 12–14 நிமிடங்கள் எடுத்தன. இது (ஒப்பீட்டளவில்) நீண்ட நேரம்; எனவே இதை விரைவுபடுத்த முடியுமா என்று ஆராய்வது பயனுள்ளது. 

ஒரு வாக்கியத்தின் உணர்வை மாற்றாத பொதுவான ஆங்கிலச் சொற்களான நிறுத்துச் சொற்களை நீக்குவதே முதல் படி. அவற்றை நீக்கினால், உணர்வு பகுப்பாய்வு வேகமாக இயங்க வேண்டும்; ஆனால் துல்லியம் குறையக்கூடாது (ஏனெனில் நிறுத்துச் சொற்கள் உணர்வைப் பாதிப்பதில்லை; ஆனால் பகுப்பாய்வை மெதுவாக்குகின்றன). 

மிக நீளமான எதிர்மறை மதிப்புரையில் 395 சொற்கள் இருந்தன; நிறுத்துச் சொற்களை நீக்கிய பிறகு அது 195 சொற்களாகக் குறைந்தது.

நிறுத்துச் சொற்களை நீக்குவதும் விரைவான செயல்பாடுதான். 515,000 வரிசைகளைக் கொண்ட இரண்டு மதிப்புரை நெடுவரிசைகளிலிருந்து அவற்றை நீக்க, சோதனைச் சாதனத்தில் 3.3 வினாடிகள் ஆனது. உங்கள் சாதனத்தின் CPU வேகம், RAM, SSD உள்ளதா இல்லையா, மற்றும் பிற காரணிகளைப் பொறுத்து உங்களுக்கு இன்னும் சற்றுக் கூடுதலாகவோ குறைவாகவோ நேரம் ஆகலாம். இந்தச் செயல்பாடு குறுகிய நேரத்தில் முடிவதால், அது உணர்வு பகுப்பாய்வு நேரத்தைக் குறைத்தால் இதைச் செய்வது பயனுள்ளது.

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

### உணர்வு பகுப்பாய்வைச் செய்தல்

இப்போது எதிர்மறை மற்றும் நேர்மறை மதிப்புரை நெடுவரிசைகள் இரண்டிற்கும் உணர்வு பகுப்பாய்வைக் கணக்கிட்டு, முடிவை 2 புதிய நெடுவரிசைகளில் சேமிக்க வேண்டும். ஒவ்வொரு மதிப்புரைக்கும் மதிப்புரையாளரின் மதிப்பெண்ணுடன் ஒப்பிட்டுப் பார்ப்பதே உணர்வைச் சோதிக்கும் வழியாகும். எடுத்துக்காட்டாக, எதிர்மறை மதிப்புரையின் உணர்வு மதிப்பு 1 என உணர்வு பகுப்பாய்வு கருதுகிறது என்று வைத்துக்கொள்வோம் (மிகவும் நேர்மறையான உணர்வு) மேலும் நேர்மறை மதிப்புரையின் உணர்வு மதிப்பு 1 ஆக இருக்கிறது; ஆனால் மதிப்புரையாளர் ஹோட்டலுக்கு வழங்கக்கூடிய மிகக் குறைந்த மதிப்பெண்ணை அளித்துள்ளார். அப்படியானால், மதிப்புரை உரை மதிப்பெண்ணுடன் பொருந்தவில்லை அல்லது உணர்வு பகுப்பாய்வுக் கருவியால் உணர்வைச் சரியாக அடையாளம் காண முடியவில்லை. சில உணர்வு மதிப்பெண்கள் முற்றிலும் தவறாக இருக்கலாம்; அதற்குப் பெரும்பாலும் விளக்கம் இருக்கும் என எதிர்பார்க்கலாம். எடுத்துக்காட்டாக, “சூடேற்ற வசதியில்லாத அறையில் தூங்கியது எனக்கு மிகவும் பிடித்திருந்தது!” என்று மதிப்புரை மிகுந்த கிண்டலுடன் கூறியிருக்கலாம்; மனிதர் அதைக் கிண்டல் என்று புரிந்துகொண்டாலும், உணர்வு பகுப்பாய்வுக் கருவி அதை நேர்மறை உணர்வாகக் கருதலாம். 

கற்றுப் பயன்படுத்துவதற்காக NLTK பல்வேறு உணர்வு பகுப்பாய்வுக் கருவிகளை வழங்குகிறது. அவற்றை மாற்றிப் பயன்படுத்தி, உணர்வு பகுப்பாய்வு அதிகமாகவோ குறைவாகவோ துல்லியமாக உள்ளதா என்று பார்க்கலாம். இங்கு VADER உணர்வு பகுப்பாய்வு பயன்படுத்தப்படுகிறது.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: சமூக ஊடக உரையின் உணர்வுப் பகுப்பாய்வுக்கான சிக்கனமான விதி-அடிப்படையிலான மாதிரி. வலைப்பதிவுகள் மற்றும் சமூக ஊடகங்கள் குறித்த எட்டாவது சர்வதேச மாநாடு (ICWSM-14). ஆன் ஆர்பர், மிச்சிகன், ஜூன் 2014.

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

உங்கள் நிரலில் பின்னர் உணர்வைக் கணக்கிடத் தயாரானதும், ஒவ்வொரு மதிப்பாய்வுக்கும் பின்வருமாறு அதைப் பயன்படுத்தலாம்:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

என் கணினியில் இதற்கு ஏறத்தாழ 120 வினாடிகள் ஆகிறது; ஆனால் ஒவ்வொரு கணினியிலும் இது மாறுபடும். முடிவுகளை அச்சிட்டு, உணர்வு மதிப்பாய்வுடன் பொருந்துகிறதா என்று பார்க்க விரும்பினால்:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

சவாலில் பயன்படுத்துவதற்கு முன் கோப்பில் செய்ய வேண்டிய கடைசி செயல், அதைச் சேமிப்பதாகும்! உங்கள் புதிய நெடுவரிசைகள் அனைத்தையும் எளிதாகப் பயன்படுத்தக்கூடிய வகையில் மறுவரிசைப்படுத்தவும் நீங்கள் கருத வேண்டும் (ஒரு மனிதர் பார்ப்பதற்காக இது தோற்றத்தை மட்டும் மாற்றும் செயல்).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

இதற்கான முழுக் குறியீட்டையும் இயக்க வேண்டும் [பகுப்பாய்வு நோட்புக்](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (இயக்கிய பிறகு [வடிகட்டுதல் நோட்புக்](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) உருவாக்க Hotel_Reviews_Filtered.csv கோப்பை).

மீளாய்வு செய்வதற்காக, படிகள் இவை:

1. அசல் தரவுத்தொகுப்புக் கோப்பு **Hotel_Reviews.csv** முந்தைய பாடத்தில் ஆராயப்படுகிறது; அதற்கு இதைப் பயன்படுத்தவும் [ஆராய்வு நோட்புக்](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv இதன்மூலம் வடிகட்டப்படுகிறது [வடிகட்டுதல் நோட்புக்](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) இதன் விளைவாக **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv இதன்மூலம் செயலாக்கப்படுகிறது [உணர்வுப் பகுப்பாய்வு நோட்புக்](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) இதன் விளைவாக **Hotel_Reviews_NLP.csv**
4. பயன்படுத்தவும் Hotel_Reviews_NLPகீழேயுள்ள NLP சவாலில் .csv கோப்பை

### முடிவுரை

நீங்கள் தொடங்கியபோது, நெடுவரிசைகளும் தரவும் கொண்ட தரவுத்தொகுப்பு உங்களிடம் இருந்தது; ஆனால் அதிலுள்ள அனைத்தையும் சரிபார்க்கவோ பயன்படுத்தவோ முடியவில்லை. நீங்கள் தரவை ஆராய்ந்து, தேவையில்லாதவற்றை வடிகட்டி நீக்கி, குறிச்சொற்களைப் பயனுள்ள ஒன்றாக மாற்றி, உங்கள் சொந்த சராசரிகளைக் கணக்கிட்டு, சில உணர்வு நெடுவரிசைகளைச் சேர்த்துள்ளீர்கள். மேலும், இயல்பான உரையைச் செயலாக்குவது பற்றி சுவாரஸ்யமான சிலவற்றைக் கற்றுக்கொண்டிருப்பீர்கள் என்று நம்புகிறோம்.

## [விரிவுரைக்குப் பிந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## சவால்

இப்போது உங்கள் தரவுத்தொகுப்பில் உள்ள உணர்வு பகுப்பாய்வு செய்யப்பட்டுள்ளதால், இந்தப் பாடத்திட்டத்தில் நீங்கள் கற்ற உத்திகளைப் பயன்படுத்திப் பாருங்கள் (ஒருவேளை குழுவாக்கமா?) உணர்வைச் சுற்றியுள்ள வடிவங்களைக் கண்டறிய. 

## மீளாய்வு மற்றும் சுயபயிற்சி

இந்த [Learn தொகுதியைப்](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) படித்து, உரையில் உள்ள உணர்வை ஆராய்வதற்கு மேலும் அறிந்துகொண்டு வெவ்வேறு கருவிகளைப் பயன்படுத்துங்கள்.
## பணி 

[வேறொரு தரவுத்தொகுப்பை முயற்சிக்கவும்](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**மறுப்பு**:
இந்த ஆவணம் AI மொழிபெயர்ப்பு சேவை [Co-op Translator](https://github.com/Azure/co-op-translator) பயன்படுத்தி மொழிபெயர்க்கப்பட்டுள்ளது. நாங்கள் துல்லியத்திற்காக முயற்சி செய்துள்ளோம், ஆனால் தானாக செய்யப்படும் மொழிபெயர்ப்புகளில் பிழைகள் அல்லது தவறுகள் இருக்கலாம் என்பதை கவனத்தில் கொள்ளவும். அசல் ஆவணம் அதன் தாய்மொழியில் அதிகாரப்பூர்வ ஆதாரமாக கருதப்பட வேண்டும். முக்கியமான தகவல்களுக்கு, தொழில்நுட்பமான மனித மொழிபெயர்ப்பு பரிந்துரைக்கப்படுகிறது. இந்த மொழிபெயர்ப்பைப் பயன்படுத்துவதால் ஏற்படும் எந்த தவறான புரிதல்கள் அல்லது தவறான விளக்கத்திற்கும் நாங்கள் பொறுப்பில்வில்லை.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->