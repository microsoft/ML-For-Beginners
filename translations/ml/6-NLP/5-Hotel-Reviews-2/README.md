# ഹോട്ടൽ അവലോകനങ്ങളിലെ വികാരവിശകലനം

ഇപ്പോൾ ഡാറ്റാസെറ്റ് വിശദമായി പരിശോധിച്ചുകഴിഞ്ഞു. ഇനി കോളങ്ങൾ ഫിൽട്ടർ ചെയ്ത്, ഹോട്ടലുകളെക്കുറിച്ച് പുതിയ ഉൾക്കാഴ്ചകൾ നേടാൻ ഡാറ്റാസെറ്റിൽ NLP സാങ്കേതികവിദ്യകൾ ഉപയോഗിക്കാം.

## [പാഠത്തിന് മുമ്പുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### ഫിൽട്ടറിംഗും വികാരവിശകലന പ്രവർത്തനങ്ങളും

നിങ്ങൾ ശ്രദ്ധിച്ചിരിക്കാമെന്നപോലെ, ഡാറ്റാസെറ്റിൽ ചില പ്രശ്നങ്ങളുണ്ട്. ചില കോളങ്ങളിൽ ഉപയോഗശൂന്യമായ വിവരങ്ങളാണ്; മറ്റു ചിലത് തെറ്റാണെന്ന് തോന്നുന്നു. അവ ശരിയാണെങ്കിൽ പോലും, എങ്ങനെയാണ് കണക്കാക്കിയതെന്ന് വ്യക്തമല്ല; നിങ്ങളുടെ സ്വന്തം കണക്കുകൂട്ടലുകൾ ഉപയോഗിച്ച് ഉത്തരങ്ങൾ സ്വതന്ത്രമായി പരിശോധിക്കാനും കഴിയില്ല.

## വ്യായാമം: കുറച്ചുകൂടി ഡാറ്റാ പ്രോസസ്സിംഗ്

ഡാറ്റ കുറച്ചുകൂടി വൃത്തിയാക്കുക. പിന്നീട് ഉപയോഗപ്രദമാകുന്ന കോളങ്ങൾ ചേർക്കുക, മറ്റു ചില കോളങ്ങളിലെ മൂല്യങ്ങൾ മാറ്റുക, ചില കോളങ്ങൾ പൂർണ്ണമായി നീക്കം ചെയ്യുക.

1. പ്രാരംഭ കോളം പ്രോസസ്സിംഗ്

   1. നീക്കം ചെയ്യുക `lat` കൂടാതെ `lng`

   2. മാറ്റിസ്ഥാപിക്കുക `Hotel_Address` മൂല്യങ്ങളെ താഴെപ്പറയുന്ന മൂല്യങ്ങളാക്കി (വിലാസത്തിൽ നഗരത്തിന്റെയും രാജ്യത്തിന്റെയും പേര് ഉൾപ്പെട്ടിട്ടുണ്ടെങ്കിൽ, അത് നഗരവും രാജ്യവും മാത്രമായി മാറ്റുക).

      ഡാറ്റാസെറ്റിലുള്ള നഗരങ്ങളും രാജ്യങ്ങളും ഇവ മാത്രമാണ്:

      ആംസ്റ്റർഡാം, നെതർലാൻഡ്‌സ്

      ബാഴ്‌സലോണ, സ്പെയിൻ

      ലണ്ടൻ, യുണൈറ്റഡ് കിംഗ്ഡം

      മിലാൻ, ഇറ്റലി

      പാരീസ്, ഫ്രാൻസ്

      വിയന്ന, ഓസ്ട്രിയ 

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

      ഇപ്പോൾ രാജ്യതലത്തിലുള്ള ഡാറ്റ ചോദ്യം ചെയ്യാം:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | ആംസ്റ്റർഡാം, നെതർലാൻഡ്‌സ് |    105     |
      | ബാഴ്‌സലോണ, സ്പെയിൻ       |    211     |
      | ലണ്ടൻ, യുണൈറ്റഡ് കിംഗ്ഡം |    400     |
      | മിലാൻ, ഇറ്റലി           |    162     |
      | പാരീസ്, ഫ്രാൻസ്          |    458     |
      | വിയന്ന, ഓസ്ട്രിയ        |    158     |

2. ഹോട്ടൽ മെറ്റാ-അവലോകന കോളങ്ങൾ പ്രോസസ്സ് ചെയ്യുക

  1. നീക്കം ചെയ്യുക `Additional_Number_of_Scoring`

  1. മാറ്റിസ്ഥാപിക്കുക `Total_Number_of_Reviews` ഡാറ്റാസെറ്റിൽ യഥാർത്ഥത്തിൽ ഉള്ള ആ ഹോട്ടലിന്റെ അവലോകനങ്ങളുടെ ആകെ എണ്ണം ഉപയോഗിച്ച് 

  1. മാറ്റിസ്ഥാപിക്കുക `Average_Score` നമ്മൾ കണക്കാക്കിയ സ്കോർ ഉപയോഗിച്ച്

  ```python
  # Drop `Additional_Number_of_Scoring`
  df.drop(["Additional_Number_of_Scoring"], axis = 1, inplace=True)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. അവലോകന കോളങ്ങൾ പ്രോസസ്സ് ചെയ്യുക

   1. നീക്കം ചെയ്യുക `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` കൂടാതെ `days_since_review`

   2. നിലനിർത്തുക `Reviewer_Score`, `Negative_Review`കൂടാതെ `Positive_Review` അതേപടി,
     
   3. നിലനിർത്തുക `Tags` ഇപ്പോൾ

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. അവലോകനം നൽകിയവരുടെ കോളങ്ങൾ പ്രോസസ്സ് ചെയ്യുക

  1. നീക്കം ചെയ്യുക `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. നിലനിർത്തുക `Reviewer_Nationality`

### ടാഗ് കോളങ്ങൾ

ആ `Tag` കോളം പ്രശ്നകരമാണ്, കാരണം അതൊരു പട്ടികയാണ് (വാചകരൂപത്തിൽ) കോളത്തിൽ സംഭരിച്ചിരിക്കുന്നത്. നിർഭാഗ്യവശാൽ, ഈ കോളത്തിലെ ഉപവിഭാഗങ്ങളുടെ ക്രമവും എണ്ണവും എല്ലായ്പ്പോഴും ഒരുപോലെയല്ല. താൽപ്പര്യമുള്ള ശരിയായ പദപ്രയോഗങ്ങൾ ഏതെന്ന് ഒരാൾക്ക് തിരിച്ചറിയാൻ പ്രയാസമാണ്; കാരണം 515,000 വരികളും 1427 ഹോട്ടലുകളുമുണ്ട്, ഓരോന്നിലും അവലോകനം എഴുതുന്നയാൾക്ക് തിരഞ്ഞെടുക്കാൻ അല്പം വ്യത്യസ്തമായ ഓപ്ഷനുകളുണ്ട്. ഇവിടെയാണ് NLP മികവ് കാണിക്കുന്നത്. നിങ്ങൾക്ക് വാചകം പരിശോധിച്ച് ഏറ്റവും സാധാരണമായ പദപ്രയോഗങ്ങൾ കണ്ടെത്തി അവയുടെ എണ്ണം കണക്കാക്കാം.

നിർഭാഗ്യവശാൽ, ഒറ്റ വാക്കുകളിലല്ല, ഒന്നിലധികം വാക്കുകളുള്ള പദപ്രയോഗങ്ങളിലാണ് ഞങ്ങൾക്ക് താൽപ്പര്യം (ഉദാ. *Business trip*). ഇത്രയും ഡാറ്റയിൽ ഒന്നിലധികം വാക്കുകളുള്ള പദപ്രയോഗങ്ങളുടെ ആവൃത്തി വിതരണ അൽഗോരിതം പ്രവർത്തിപ്പിക്കാൻ (6,762,646 വാക്കുകൾ) വളരെയധികം സമയമെടുത്തേക്കാം. ഡാറ്റ പരിശോധിക്കാതെയിരുന്നാൽ അത് അനിവാര്യമായ ചെലവാണെന്ന് തോന്നും. എന്നാൽ ഇവിടെ പര്യവേക്ഷണാത്മക ഡാറ്റാ വിശകലനം സഹായകരമാണ്. നിങ്ങൾ കണ്ടതുപോലെ `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` പോലുള്ള ടാഗുകളുടെ ഒരു മാതൃക, ചെയ്യേണ്ട പ്രോസസ്സിംഗ് ഗണ്യമായി കുറയ്ക്കാനാകുമോ എന്ന് ചിന്തിക്കാൻ നിങ്ങളെ സഹായിക്കും. ഭാഗ്യവശാൽ, അതിന് കഴിയും; എന്നാൽ ആദ്യം താൽപ്പര്യമുള്ള ടാഗുകൾ കണ്ടെത്താൻ കുറച്ച് ഘട്ടങ്ങൾ പാലിക്കണം.

### ടാഗുകൾ ഫിൽട്ടർ ചെയ്യൽ

ഡാറ്റാസെറ്റിന്റെ ലക്ഷ്യം വികാരവും, നിങ്ങൾക്ക് ഏറ്റവും മികച്ച ഹോട്ടൽ തിരഞ്ഞെടുക്കാൻ സഹായിക്കുന്ന കോളങ്ങളും ചേർക്കുന്നതാണെന്ന് ഓർക്കുക (നിങ്ങൾക്കോ, അല്ലെങ്കിൽ ഹോട്ടൽ ശുപാർശ ചെയ്യുന്ന ബോട്ട് നിർമ്മിക്കാൻ നിങ്ങളെ ചുമതലപ്പെടുത്തിയ ഒരു ക്ലയന്റിനോ വേണ്ടി). അന്തിമ ഡാറ്റാസെറ്റിൽ ടാഗുകൾ ഉപയോഗപ്രദമാണോ എന്ന് നിങ്ങൾ സ്വയം ചോദിക്കണം. ഒരു വ്യാഖ്യാനം ഇതാ (മറ്റു ആവശ്യങ്ങൾക്കായി ഡാറ്റാസെറ്റ് ഉപയോഗിക്കേണ്ടിവന്നാൽ, വ്യത്യസ്ത ടാഗുകൾ നിലനിർത്തിയേക്കാം/തിരഞ്ഞെടുപ്പിൽ നിന്ന്):

1. യാത്രയുടെ തരം പ്രസക്തമാണ്; അത് നിലനിർത്തണം
2. അതിഥികളുടെ സംഘത്തിന്റെ തരം പ്രധാനമാണ്; അതും നിലനിർത്തണം
3. അതിഥി താമസിച്ച മുറി, സ്യൂട്ട് അല്ലെങ്കിൽ സ്റ്റുഡിയോയുടെ തരം പ്രസക്തമല്ല (എല്ലാ ഹോട്ടലുകളിലും അടിസ്ഥാനപരമായി ഒരേ തരത്തിലുള്ള മുറികളാണുള്ളത്)
4. അവലോകനം സമർപ്പിച്ച ഉപകരണം പ്രസക്തമല്ല
5. അവലോകനം നൽകിയയാൾ താമസിച്ച രാത്രികളുടെ എണ്ണം *ആയിരിക്കാം* ദീർഘകാല താമസത്തെ ഹോട്ടൽ കൂടുതൽ ഇഷ്ടപ്പെട്ടതുമായി ബന്ധിപ്പിച്ചാൽ പ്രസക്തമായേക്കാം; എന്നാൽ അത് അതിരുകടന്ന അനുമാനമാണ്, മിക്കവാറും പ്രസക്തവുമല്ല

ചുരുക്കത്തിൽ, **രണ്ടുതരം ടാഗുകൾ നിലനിർത്തി ബാക്കിയുള്ളവ നീക്കം ചെയ്യുക**.

ആദ്യം, ടാഗുകൾ മെച്ചപ്പെട്ട ഫോർമാറ്റിലാകുന്നതുവരെ അവയുടെ എണ്ണം കണക്കാക്കാൻ നിങ്ങൾ ആഗ്രഹിക്കില്ല. അതിനാൽ ചതുരക്കൊളുത്തുകളും ഉദ്ധരണിചിഹ്നങ്ങളും നീക്കം ചെയ്യണം. ഇത് പല രീതികളിൽ ചെയ്യാം; എന്നാൽ വലിയ അളവിലുള്ള ഡാറ്റ പ്രോസസ്സ് ചെയ്യാൻ ഏറെ സമയമെടുക്കുമെന്നതിനാൽ ഏറ്റവും വേഗത്തിലുള്ള രീതി തിരഞ്ഞെടുക്കുക. ഭാഗ്യവശാൽ, ഈ ഓരോ ഘട്ടവും ചെയ്യാൻ pandas-ൽ എളുപ്പവഴിയുണ്ട്.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

ഓരോ ടാഗും ഇതുപോലെയാകും: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

അടുത്തതായി ഒരു പ്രശ്നം കണ്ടെത്താം. ചില അവലോകനങ്ങളിലോ വരികളിലോ 5 കോളങ്ങളുണ്ട്, ചിലതിൽ 3, മറ്റുചിലതിൽ 6. ഡാറ്റാസെറ്റ് സൃഷ്ടിച്ച രീതിയുടെ ഫലമാണിത്; പരിഹരിക്കാനും പ്രയാസമാണ്. ഓരോ പദപ്രയോഗത്തിന്റെയും ആവൃത്തി കണക്കാക്കണം, എന്നാൽ ഓരോ അവലോകനത്തിലും അവ വ്യത്യസ്ത ക്രമത്തിലാണ്. അതിനാൽ കണക്ക് തെറ്റിയേക്കാം; ഒരു ഹോട്ടലിന് അർഹമായ ടാഗ് ലഭിക്കാതെയും വരാം.

പകരം, ഈ വ്യത്യസ്ത ക്രമം നമുക്ക് അനുകൂലമായി ഉപയോഗിക്കാം; കാരണം ഓരോ ടാഗിലും ഒന്നിലധികം വാക്കുകളുണ്ട്, കൂടാതെ അവ കോമ ഉപയോഗിച്ച് വേർതിരിച്ചിരിക്കുന്നു! ഇത് ചെയ്യാനുള്ള ഏറ്റവും ലളിതമായ മാർഗം, ഓരോ ടാഗും അതിന്റെ ക്രമത്തിനനുസരിച്ചുള്ള കോളത്തിൽ ചേർത്തുകൊണ്ട് 6 താൽക്കാലിക കോളങ്ങൾ സൃഷ്ടിക്കുകയാണ്. തുടർന്ന് ആ 6 കോളങ്ങളും ഒന്നാക്കി ചേർത്ത്, ലഭിക്കുന്ന കോളത്തിൽ `value_counts()` രീതി പ്രയോഗിക്കാം. അത് പ്രിന്റ് ചെയ്താൽ, 2428 വ്യത്യസ്ത ടാഗുകളുണ്ടെന്ന് കാണാം. അതിൽ ചെറിയൊരു മാതൃക ഇതാ:

| ടാഗ്                            | എണ്ണം  |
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

പൊതുവായി കാണുന്ന ചില ടാഗുകൾ, ഉദാഹരണത്തിന് `Submitted from a mobile device` നമുക്ക് ഉപയോഗമില്ലാത്തവയാണ്. അതിനാൽ പദപ്രയോഗങ്ങളുടെ ആവൃത്തി കണക്കാക്കുന്നതിന് മുമ്പ് അവ നീക്കം ചെയ്യുന്നത് നല്ലതായിരിക്കും. എന്നാൽ ഇത് വളരെ വേഗത്തിലുള്ള പ്രവർത്തനമായതിനാൽ അവ നിലനിർത്തി അവഗണിക്കാനും കഴിയും.

### താമസദൈർഘ്യവുമായി ബന്ധപ്പെട്ട ടാഗുകൾ നീക്കം ചെയ്യൽ

ഈ ടാഗുകൾ നീക്കം ചെയ്യുന്നത് ഒന്നാം ഘട്ടമാണ്; പരിഗണിക്കേണ്ട ആകെ ടാഗുകളുടെ എണ്ണം ഇതിലൂടെ അല്പം കുറയും. അവലോകനങ്ങളുടെ ഡാറ്റാസെറ്റിൽ നിന്ന് അവ നീക്കം ചെയ്യുന്നില്ല; എണ്ണേണ്ട മൂല്യങ്ങളായി പരിഗണിക്കാതിരിക്കാനാണ് തിരഞ്ഞെടുക്കുന്നത് എന്ന കാര്യം ശ്രദ്ധിക്കുക/നിലനിർത്തുക.

| താമസദൈർഘ്യം   | എണ്ണം  |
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

മുറികൾ, സ്യൂട്ടുകൾ, സ്റ്റുഡിയോകൾ, അപ്പാർട്ട്മെന്റുകൾ തുടങ്ങിയവയിൽ വലിയ വൈവിധ്യമുണ്ട്. അവയെല്ലാം ഏകദേശം ഒരേ അർത്ഥമാണ് നൽകുന്നത്; നിങ്ങൾക്ക് പ്രസക്തവുമല്ല. അതിനാൽ അവ പരിഗണനയിൽ നിന്ന് നീക്കം ചെയ്യുക.

| മുറിയുടെ തരം                  | എണ്ണം |
| ----------------------------- | ----- |
| Double Room                   | 35207 |
| Standard  Double Room         | 32248 |
| Superior Double Room          | 31393 |
| Deluxe  Double Room           | 24823 |
| Double or Twin Room           | 22393 |
| Standard  Double or Twin Room | 17483 |
| Classic Double Room           | 16989 |
| Superior  Double or Twin Room | 13570 |

അവസാനമായി, സന്തോഷകരമായ കാര്യം (ഇതിന് കാര്യമായ പ്രോസസ്സിംഗ് വേണ്ടിവന്നില്ല എന്നതാണ്), അപ്പോൾ താഴെപ്പറയുന്നവ ശേഷിക്കും *ഉപയോഗപ്രദമായ* ടാഗുകൾ:

| ടാഗ്                                           | എണ്ണം  |
| --------------------------------------------- | ------ |
| Leisure trip                                  | 417778 |
| Couple                                        | 252294 |
| Solo  traveler                                | 108545 |
| Business trip                                 | 82939  |
| Group (combined with Travellers with friends) | 67535  |
| Family with young children                    | 61015  |
| Family  with older children                   | 26349  |
| With a  pet                                   | 1405   |

നിങ്ങൾക്ക് വാദിക്കാം, `Travellers with friends` ഇത് ഇതിന് സമാനമാണെന്ന് `Group` ഏതാണ്ട്; മുകളിൽ പറഞ്ഞതുപോലെ ഇവ രണ്ടും ഒന്നാക്കുന്നത് ന്യായമായിരിക്കും. ശരിയായ ടാഗുകൾ തിരിച്ചറിയാനുള്ള കോഡ് ഇതാ [Tags notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

അവസാന ഘട്ടം, ഈ ഓരോ ടാഗിനും പുതിയ കോളങ്ങൾ സൃഷ്ടിക്കുകയാണ്. തുടർന്ന് ഓരോ അവലോകന വരിയിലും, `Tag` കോളം പുതിയ കോളങ്ങളിൽ ഒന്നുമായി പൊരുത്തപ്പെടുന്നുവെങ്കിൽ 1 ചേർക്കുക; അല്ലെങ്കിൽ 0 ചേർക്കുക. ഓരോ ഹോട്ടലിനെയും എത്ര അവലോകകർ തിരഞ്ഞെടുത്തു എന്നതിന്റെ കണക്കായിരിക്കും അന്തിമഫലം (മൊത്തത്തിൽ) ഉദാഹരണത്തിന്, ബിസിനസ് аялയോ വിനോദയാത്രയ്ക്കോ, അല്ലെങ്കിൽ വള宠ിയെ കൊണ്ടുപോകാനോ. ഹോട്ടൽ ശുപാർശ ചെയ്യുമ്പോൾ ഈ വിവരം പ്രയോജനകരമാണ്.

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

### നിങ്ങളുടെ ഫയൽ സംരക്ഷിക്കുക

അവസാനമായി, ഡാറ്റാസെറ്റ് ഇപ്പോഴുള്ള നിലയിൽ പുതിയ പേരിൽ സംരക്ഷിക്കുക.

```python
df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1, inplace=True)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## വികാരവിശകലന പ്രവർത്തനങ്ങൾ

ഈ അവസാന വിഭാഗത്തിൽ, അവലോകന കോളങ്ങളിൽ വികാരവിശകലനം പ്രയോഗിച്ച് ഫലങ്ങൾ ഒരു ഡാറ്റാസെറ്റിൽ സംരക്ഷിക്കും.

## വ്യായാമം: ഫിൽട്ടർ ചെയ്ത ഡാറ്റ ലോഡ് ചെയ്ത് സംരക്ഷിക്കുക

മുൻ വിഭാഗത്തിൽ സംരക്ഷിച്ച ഫിൽട്ടർ ചെയ്ത ഡാറ്റാസെറ്റാണ് ഇപ്പോൾ ലോഡ് ചെയ്യുന്നതെന്ന് ശ്രദ്ധിക്കുക, **അല്ല** യഥാർത്ഥ ഡാറ്റാസെറ്റ്.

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

### സ്റ്റോപ്പ് വേഡുകൾ നീക്കം ചെയ്യൽ

നെഗറ്റീവ്, പോസിറ്റീവ് അവലോകന കോളങ്ങളിൽ വികാരവിശകലനം നടത്തുകയാണെങ്കിൽ, അതിന് ഏറെ സമയമെടുത്തേക്കാം. വേഗതയേറിയ CPU ഉള്ള ശക്തമായ പരീക്ഷണ ലാപ്‌ടോപ്പിൽ പരീക്ഷിച്ചപ്പോൾ, ഉപയോഗിച്ച വികാര ലൈബ്രറിയെ ആശ്രയിച്ച് 12–14 മിനിറ്റ് എടുത്തു. അതൊരു (താരതമ്യേന) ദൈർഘ്യമേറിയ സമയമാണ്; അതിനാൽ ഇത് വേഗത്തിലാക്കാനാകുമോ എന്ന് പരിശോധിക്കേണ്ടതാണ്. 

സ്റ്റോപ്പ് വേഡുകൾ, അതായത് വാക്യത്തിന്റെ വികാരത്തെ മാറ്റാത്ത സാധാരണ ഇംഗ്ലീഷ് വാക്കുകൾ, നീക്കം ചെയ്യുന്നതാണ് ആദ്യപടി. അവ നീക്കം ചെയ്താൽ വികാരവിശകലനം വേഗത്തിലാകും; എന്നാൽ കൃത്യത കുറയില്ല (കാരണം സ്റ്റോപ്പ് വേഡുകൾ വികാരത്തെ ബാധിക്കില്ലെങ്കിലും വിശകലനം മന്ദഗതിയിലാക്കുന്നു). 

ഏറ്റവും ദൈർഘ്യമേറിയ നെഗറ്റീവ് അവലോകനത്തിൽ 395 വാക്കുകളുണ്ടായിരുന്നു; എന്നാൽ സ്റ്റോപ്പ് വേഡുകൾ നീക്കം ചെയ്തശേഷം അത് 195 വാക്കുകളായി.

സ്റ്റോപ്പ് വേഡുകൾ നീക്കം ചെയ്യുന്നതും വേഗത്തിലുള്ള പ്രവർത്തനമാണ്. 515,000 വരികളിലായി രണ്ട് അവലോകന കോളങ്ങളിൽ നിന്ന് അവ നീക്കം ചെയ്യാൻ പരീക്ഷണ ഉപകരണത്തിൽ 3.3 സെക്കൻഡ് എടുത്തു. നിങ്ങളുടെ ഉപകരണത്തിന്റെ CPU വേഗത, RAM, SSD ഉണ്ടോ എന്നത് തുടങ്ങിയ ഘടകങ്ങളെ ആശ്രയിച്ച് കുറച്ചുകൂടിയോ കുറച്ചുകുറച്ചോ സമയം എടുത്തേക്കാം. ഈ പ്രവർത്തനം താരതമ്യേന വേഗത്തിലായതിനാൽ, വികാരവിശകലന സമയം കുറയ്ക്കുന്നുവെങ്കിൽ ഇത് ചെയ്യുന്നത് പ്രയോജനകരമാണ്.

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

### വികാരവിശകലനം നടത്തൽ

ഇപ്പോൾ നെഗറ്റീവ്, പോസിറ്റീവ് അവലോകന കോളങ്ങൾക്കുമായി വികാരവിശകലനം കണക്കാക്കി, ഫലം 2 പുതിയ കോളങ്ങളിൽ സൂക്ഷിക്കണം. അതേ അവലോകനത്തിന് അവലോകനം നൽകിയയാൾ നൽകിയ സ്കോറുമായി വികാരഫലം താരതമ്യം ചെയ്താണ് പരിശോധിക്കുക. ഉദാഹരണത്തിന്, നെഗറ്റീവ് അവലോകനത്തിന് വികാരം 1 ആണെന്ന് വിശകലനം കണ്ടെത്തിയാൽ (അതായത് അത്യന്തം പോസിറ്റീവ് വികാരം) അതേസമയം പോസിറ്റീവ് അവലോകനത്തിന് വികാര സ്കോർ 1 ആണെങ്കിലും, അവലോകനം നൽകിയയാൾ ഹോട്ടലിന് നൽകാവുന്ന ഏറ്റവും കുറഞ്ഞ സ്കോർ നൽകിയിട്ടുണ്ടെങ്കിൽ, അവലോകനത്തിലെ വാചകം സ്കോറുമായി പൊരുത്തപ്പെടുന്നില്ലായിരിക്കാം, അല്ലെങ്കിൽ വികാരവിശകലന ഉപകരണത്തിന് വികാരം ശരിയായി തിരിച്ചറിയാൻ കഴിഞ്ഞില്ലായിരിക്കാം. ചില വികാര സ്കോറുകൾ പൂർണ്ണമായും തെറ്റായിരിക്കുമെന്ന് പ്രതീക്ഷിക്കണം; പലപ്പോഴും അതിന് വിശദീകരണമുണ്ടാകും. ഉദാഹരണത്തിന്, അവലോകനം കടുത്ത പരിഹാസമായിരിക്കാം: "ചൂടാക്കൽ സൗകര്യമില്ലാത്ത മുറിയിൽ ഉറങ്ങിയത് എനിക്ക് തീർച്ചയായും വളരെ ഇഷ്ടപ്പെട്ടു". എന്നാൽ അത് വായിക്കുന്ന ഒരാൾക്ക് പരിഹാസമാണെന്ന് മനസ്സിലാകുമെങ്കിലും, വികാരവിശകലന ഉപകരണം അതിനെ പോസിറ്റീവ് വികാരമായി കണക്കാക്കിയേക്കാം. 

പഠനത്തിനായി NLTK വിവിധ വികാരവിശകലന ഉപകരണങ്ങൾ നൽകുന്നു. അവ മാറ്റി ഉപയോഗിച്ച് വികാരവിശകലനം കൂടുതലോ കുറവോ കൃത്യമാണോ എന്ന് പരിശോധിക്കാം. ഇവിടെ VADER വികാരവിശകലനമാണ് ഉപയോഗിക്കുന്നത്.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: സോഷ്യൽ മീഡിയയിലെ ടെക്സ്റ്റിന്റെ വികാരവിശകലനത്തിനായുള്ള ലളിതമായ നിയമാധിഷ്ഠിത മാതൃക. വെബ്‌ലോഗുകളെയും സോഷ്യൽ മീഡിയയെയും കുറിച്ചുള്ള എട്ടാമത് അന്താരാഷ്ട്ര സമ്മേളനം (ICWSM-14). ആൻ ആർബർ, മിഷിഗൺ, ജൂൺ 2014.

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

വികാരവിശകലനം കണക്കാക്കാൻ തയ്യാറാകുമ്പോൾ, നിങ്ങളുടെ പ്രോഗ്രാമിന്റെ തുടർഭാഗത്ത് ഓരോ നിരൂപണത്തിനും ഇത് ഇപ്രകാരം പ്രയോഗിക്കാം:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

എന്റെ കമ്പ്യൂട്ടറിൽ ഇതിന് ഏകദേശം 120 സെക്കൻഡ് എടുക്കും, എന്നാൽ ഓരോ കമ്പ്യൂട്ടറിലും ഇത് വ്യത്യാസപ്പെടും. ഫലങ്ങൾ പ്രിന്റ് ചെയ്ത് വികാരവിശകലനം നിരൂപണവുമായി പൊരുത്തപ്പെടുന്നുണ്ടോ എന്ന് പരിശോധിക്കണമെങ്കിൽ:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

ചലഞ്ചിൽ ഉപയോഗിക്കുന്നതിന് മുമ്പ് ഫയലിൽ ചെയ്യേണ്ട അവസാന കാര്യം, അത് സേവ് ചെയ്യുക എന്നതാണ്! നിങ്ങളുടെ പുതിയ എല്ലാ കോളങ്ങളും എളുപ്പത്തിൽ ഉപയോഗിക്കാനായി അവയുടെ ക്രമം മാറ്റുന്നതും പരിഗണിക്കണം (മനുഷ്യർക്ക് വേണ്ടിയുള്ള സൗന്ദര്യപരമായ മാറ്റമാണിത്).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

ഇതിനായുള്ള മുഴുവൻ കോഡും പ്രവർത്തിപ്പിക്കണം [വിശകലന നോട്ട്ബുക്ക്](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (നിങ്ങൾ പ്രവർത്തിപ്പിച്ച ശേഷം [നിങ്ങളുടെ ഫിൽട്ടറിംഗ് നോട്ട്ബുക്ക്](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) സൃഷ്ടിക്കുന്നതിന് Hotel_Reviews_Filtered.csv ഫയൽ).

ചുരുക്കത്തിൽ, ഘട്ടങ്ങൾ ഇവയാണ്:

1. യഥാർത്ഥ ഡാറ്റാസെറ്റ് ഫയൽ **Hotel_Reviews.csv** മുൻ പാഠത്തിൽ പരിശോധിക്കുന്നത് [എക്സ്പ്ലോറർ നോട്ട്ബുക്ക് ഉപയോഗിച്ചാണ്](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv ഫിൽട്ടർ ചെയ്യുന്നത് [ഫിൽട്ടറിംഗ് നോട്ട്ബുക്ക്](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) അതിന്റെ ഫലമായി ലഭിക്കുന്നത് **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv പ്രോസസ്സ് ചെയ്യുന്നത് [വികാരവിശകലന നോട്ട്ബുക്ക്](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) അതിന്റെ ഫലമായി ലഭിക്കുന്നത് **Hotel_Reviews_NLP.csv**
4. ഉപയോഗിക്കുക Hotel_Reviews_NLPതാഴെയുള്ള NLP ചലഞ്ചിൽ .csv

### ഉപസംഹാരം

നിങ്ങൾ ആരംഭിച്ചപ്പോൾ, കോളങ്ങളും ഡാറ്റയുമുള്ള ഒരു ഡാറ്റാസെറ്റ് നിങ്ങളുടെ കൈവശമുണ്ടായിരുന്നു; എന്നാൽ അതിലെ എല്ലാം പരിശോധിക്കാനോ ഉപയോഗിക്കാനോ കഴിഞ്ഞിരുന്നില്ല. നിങ്ങൾ ഡാറ്റ പരിശോധിച്ചു, ആവശ്യമില്ലാത്തവ ഫിൽട്ടർ ചെയ്ത് നീക്കി, ടാഗുകളെ ഉപയോഗപ്രദമായ ഒന്നാക്കി മാറ്റി, നിങ്ങളുടെ സ്വന്തം ശരാശരികൾ കണക്കാക്കി, വികാരവിശകലനത്തിനായുള്ള ചില കോളങ്ങൾ ചേർത്തു. സ്വാഭാവിക ഭാഷാ ടെക്സ്റ്റ് പ്രോസസ്സ് ചെയ്യുന്നതിനെക്കുറിച്ച് രസകരമായ ചില കാര്യങ്ങൾ പഠിച്ചിട്ടുണ്ടെന്നും പ്രതീക്ഷിക്കുന്നു.

## [പാഠാനന്തര ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## ചലഞ്ച്

ഇപ്പോൾ നിങ്ങളുടെ ഡാറ്റാസെറ്റിന്റെ വികാരവിശകലനം പൂർത്തിയായതിനാൽ, ഈ പാഠ്യപദ്ധതിയിൽ പഠിച്ച തന്ത്രങ്ങൾ ഉപയോഗിക്കാനാകുമോ എന്ന് നോക്കൂ (ഒരുപക്ഷേ ക്ലസ്റ്ററിംഗ്?) വികാരവിശകലനവുമായി ബന്ധപ്പെട്ട മാതൃകകൾ കണ്ടെത്താൻ. 

## അവലോകനവും സ്വയംപഠനവും

എടുക്കുക [ഈ Learn മൊഡ്യൂൾ](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) ടെക്സ്റ്റിലെ വികാരവിശകലനത്തെക്കുറിച്ച് കൂടുതൽ പഠിക്കാനും അത് പരിശോധിക്കാൻ വ്യത്യസ്ത ഉപകരണങ്ങൾ ഉപയോഗിക്കാനും.
## അസൈൻമെന്റ് 

[മറ്റൊരു ഡാറ്റാസെറ്റ് പരീക്ഷിക്കുക](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->