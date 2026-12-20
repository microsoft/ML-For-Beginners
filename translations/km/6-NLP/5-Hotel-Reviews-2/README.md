# ការវិភាគមនោសញ្ចេតនាតាមរយៈការពិនិត្យសណ្ឋាគារ

ឥឡូវនេះ អ្នកបានស្វែងយល់អំពីសំណុំទិន្នន័យយ៉ាងលម្អិតហើយ ដល់ពេលត្រងជួរឈរ រួចប្រើបច្ចេកទេស NLP លើសំណុំទិន្នន័យ ដើម្បីទទួលបានការយល់ដឹងថ្មីៗអំពីសណ្ឋាគារ។

## [កម្រងសំណួរមុនមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### ប្រតិបត្តិការត្រង និងវិភាគមនោសញ្ចេតនា

ដូចដែលអ្នកប្រហែលជាបានកត់សម្គាល់ សំណុំទិន្នន័យនេះមានបញ្ហាមួយចំនួន។ ជួរឈរខ្លះពេញទៅដោយព័ត៌មានគ្មានប្រយោជន៍ ខណៈជួរឈរផ្សេងទៀតហាក់ដូចជាមិនត្រឹមត្រូវ។ បើវាត្រឹមត្រូវ ក៏មិនច្បាស់ថាវាត្រូវបានគណនាយ៉ាងដូចម្តេច ហើយចម្លើយក៏មិនអាចផ្ទៀងផ្ទាត់ដោយឯករាជ្យតាមរយៈការគណនាផ្ទាល់ខ្លួនរបស់អ្នកបានដែរ។

## លំហាត់៖ ដំណើរការទិន្នន័យបន្ថែមបន្តិច

សម្អាតទិន្នន័យបន្ថែមបន្តិចទៀត។ បន្ថែមជួរឈរដែលនឹងមានប្រយោជន៍នៅពេលក្រោយ ផ្លាស់ប្តូរតម្លៃក្នុងជួរឈរផ្សេងៗ ហើយលុបជួរឈរមួយចំនួនចោលទាំងស្រុង។

1. ដំណើរការជួរឈរដំបូង

   1. លុប `lat` និង `lng`

   2. ជំនួស `Hotel_Address` តម្លៃដោយតម្លៃដូចខាងក្រោម (ប្រសិនបើអាសយដ្ឋានមានឈ្មោះទីក្រុង និងប្រទេសដូចគ្នា សូមប្តូរវាទៅជាឈ្មោះទីក្រុង និងប្រទេសប៉ុណ្ណោះ).

      ទាំងនេះគឺជាទីក្រុង និងប្រទេសតែមួយគត់នៅក្នុងសំណុំទិន្នន័យ៖

      អាំស្ទែដាំ ប្រទេសហូឡង់

      បាសេឡូណា ប្រទេសអេស្ប៉ាញ

      ឡុងដ៍ ចក្រភពអង់គ្លេស

      មីឡាន ប្រទេសអ៊ីតាលី

      ប៉ារីស ប្រទេសបារាំង

      វីយែន ប្រទេសអូទ្រីស 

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

      ឥឡូវនេះ អ្នកអាចសួរទិន្នន័យតាមកម្រិតប្រទេស៖

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | អាំស្ទែដាំ ប្រទេសហូឡង់ |    105     |
      | បាសេឡូណា ប្រទេសអេស្ប៉ាញ       |    211     |
      | ឡុងដ៍ ចក្រភពអង់គ្លេស |    400     |
      | មីឡាន ប្រទេសអ៊ីតាលី           |    162     |
      | ប៉ារីស ប្រទេសបារាំង          |    458     |
      | វីយែន ប្រទេសអូទ្រីស        |    158     |

2. ដំណើរការជួរឈរ Hotel Meta-review

  1. លុប `Additional_Number_of_Scoring`

  1. ជំនួស `Total_Number_of_Reviews` ដោយចំនួនសរុបនៃការពិនិត្យសម្រាប់សណ្ឋាគារនោះ ដែលមាននៅក្នុងសំណុំទិន្នន័យពិតប្រាកដ 

  1. ជំនួស `Average_Score` ដោយពិន្ទុដែលយើងគណនាដោយខ្លួនឯង

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. ដំណើរការជួរឈរនៃការពិនិត្យ

   1. លុប `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` និង `days_since_review`

   2. រក្សាទុក `Reviewer_Score`, `Negative_Review`, និង `Positive_Review` ដូចដើម,
     
   3. រក្សាទុក `Tags` សម្រាប់ពេលនេះ

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. ដំណើរការជួរឈរអ្នកសរសេរការពិនិត្យ

  1. លុប `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. រក្សាទុក `Reviewer_Nationality`

### ជួរឈរស្លាក

ជួរឈរ `Tag` មានបញ្ហា ព្រោះវាជាបញ្ជី (ក្នុងទម្រង់អត្ថបទ) ដែលបានរក្សាទុកក្នុងជួរឈរ។ ជាអកុសល លំដាប់ និងចំនួនផ្នែករងនៅក្នុងជួរឈរនេះមិនតែងតែដូចគ្នាទេ។ មនុស្សពិបាកកំណត់ឃ្លាដែលត្រឹមត្រូវដែលគួរឱ្យចាប់អារម្មណ៍ ព្រោះមានជួរដេក 515,000 និងសណ្ឋាគារ 1427 ហើយសណ្ឋាគារនីមួយៗមានជម្រើសខុសគ្នាបន្តិចបន្តួចដែលអ្នកពិនិត្យអាចជ្រើសរើសបាន។ នេះជាកន្លែងដែល NLP បង្ហាញសមត្ថភាពរបស់វា។ អ្នកអាចស្កេនអត្ថបទ ស្វែងរកឃ្លាដែលប្រើញឹកញាប់បំផុត ហើយរាប់ចំនួនវា។

ជាអកុសល យើងមិនចាប់អារម្មណ៍លើពាក្យតែមួយទេ ប៉ុន្តែចាប់អារម្មណ៍លើឃ្លាដែលមានច្រើនពាក្យ (ឧទាហរណ៍ *ដំណើរកម្សាន្តការងារ*). ការដំណើរការក្បួនដោះស្រាយចែកចាយប្រេកង់ពហុពាក្យលើទិន្នន័យច្រើនបែបនេះ (6,762,646 ពាក្យ) អាចចំណាយពេលយូរខ្លាំង ប៉ុន្តែបើមិនពិនិត្យមើលទិន្នន័យទេ វាហាក់ដូចជាការចំណាយចាំបាច់។ ការវិភាគទិន្នន័យស្រាវជ្រាវជួយបាននៅទីនេះ ព្រោះអ្នកបានឃើញគំរូស្លាកមួយចំនួនដូចជា `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` អ្នកអាចចាប់ផ្តើមសួរថាតើអាចកាត់បន្ថយការដំណើរការដែលត្រូវធ្វើបានច្រើនឬអត់។ សំណាងល្អ អាចធ្វើបាន ប៉ុន្តែជាដំបូង អ្នកត្រូវអនុវត្តតាមជំហានមួយចំនួន ដើម្បីកំណត់ស្លាកដែលអ្នកចាប់អារម្មណ៍។

### ការត្រងស្លាក

សូមចងចាំថា គោលបំណងនៃសំណុំទិន្នន័យគឺបន្ថែមមនោសញ្ចេតនា និងជួរឈរដែលជួយអ្នកជ្រើសរើសសណ្ឋាគារល្អបំផុត (សម្រាប់ខ្លួនអ្នក ឬប្រហែលជាសម្រាប់អតិថិជនដែលបានប្រគល់ភារកិច្ចឱ្យអ្នកបង្កើតបូតណែនាំសណ្ឋាគារ). អ្នកត្រូវសួរខ្លួនឯងថា តើស្លាកទាំងនេះមានប្រយោជន៍ក្នុងសំណុំទិន្នន័យចុងក្រោយឬទេ។ នេះជាការបកស្រាយមួយ (ប្រសិនបើអ្នកត្រូវការសំណុំទិន្នន័យសម្រាប់គោលបំណងផ្សេង ស្លាកផ្សេងៗអាចនៅតែមាន/ក្នុងជម្រើស):

1. ប្រភេទដំណើរកម្សាន្តពាក់ព័ន្ធ ហើយគួររក្សាទុក
2. ប្រភេទក្រុមភ្ញៀវមានសារៈសំខាន់ ហើយគួររក្សាទុក
3. ប្រភេទបន្ទប់ ស៊ុយអ៊ីត ឬស្ទូឌីយោដែលភ្ញៀវស្នាក់នៅ មិនពាក់ព័ន្ធទេ (សណ្ឋាគារទាំងអស់មានបន្ទប់ដែលស្រដៀងគ្នាជាទូទៅ)
4. ឧបករណ៍ដែលប្រើដើម្បីផ្ញើការពិនិត្យ មិនពាក់ព័ន្ធទេ
5. ចំនួនយប់ដែលអ្នកពិនិត្យបានស្នាក់នៅ *អាច* ពាក់ព័ន្ធ ប្រសិនបើអ្នកសន្មតថាការស្នាក់នៅយូរជាងនេះមានន័យថាពួកគេចូលចិត្តសណ្ឋាគារជាងមុន ប៉ុន្តែវាជាការសន្និដ្ឋានឆ្ងាយបន្តិច ហើយប្រហែលជាមិនពាក់ព័ន្ធទេ

សរុបមក, **រក្សាទុកស្លាកពីរប្រភេទ ហើយលុបស្លាកផ្សេងទៀតចេញ**.

ដំបូង អ្នកមិនចង់រាប់ស្លាកទេ រហូតដល់វាមានទម្រង់ប្រសើរជាងនេះ ដូច្នេះត្រូវលុបសញ្ញាក្រចកការ៉េ និងសញ្ញាសម្រង់ចេញ។ អ្នកអាចធ្វើដូចនេះបានច្រើនវិធី ប៉ុន្តែគួរជ្រើសវិធីលឿនបំផុត ព្រោះការដំណើរការទិន្នន័យច្រើនអាចចំណាយពេលយូរ។ សំណាងល្អ pandas មានវិធីងាយៗសម្រាប់អនុវត្តជំហាននីមួយៗ។

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

ស្លាកនីមួយៗនឹងក្លាយជាអ្វីមួយដូចជា៖ `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

បន្ទាប់មក យើងរកឃើញបញ្ហាមួយ។ ការពិនិត្យខ្លះ ឬជួរដេកខ្លះ មាន 5 ជួរឈរ ខ្លះមាន 3 និងខ្លះទៀតមាន 6។ នេះជាលទ្ធផលនៃរបៀបបង្កើតសំណុំទិន្នន័យ ហើយពិបាកកែតម្រូវ។ អ្នកចង់រាប់ប្រេកង់នៃឃ្លានីមួយៗ ប៉ុន្តែឃ្លាទាំងនោះមានលំដាប់ខុសគ្នាក្នុងការពិនិត្យនីមួយៗ ដូច្នេះចំនួនអាចមិនត្រឹមត្រូវ ហើយសណ្ឋាគារមួយអាចមិនទទួលបានស្លាកដែលគួរតែមាន។

ផ្ទុយទៅវិញ អ្នកនឹងប្រើលំដាប់ខុសៗគ្នានេះជាអត្ថប្រយោជន៍ ព្រោះស្លាកនីមួយៗមានច្រើនពាក្យ ហើយបំបែកពីគ្នាដោយសញ្ញាក្បៀស! វិធីងាយបំផុតគឺបង្កើតជួរឈរបណ្តោះអាសន្នចំនួន 6 ដោយដាក់ស្លាកនីមួយៗក្នុងជួរឈរដែលត្រូវនឹងលំដាប់របស់វានៅក្នុងស្លាក។ បន្ទាប់មក អ្នកអាចបញ្ចូលជួរឈរទាំង 6 ទៅជាជួរឈរធំតែមួយ ហើយអនុវត្តវិធីសាស្ត្រ `value_counts()` លើជួរឈរដែលទទួលបាន។ ពេលបង្ហាញវា អ្នកនឹងឃើញថាមានស្លាកប្លែកៗចំនួន 2428។ នេះជាគំរូខ្លះៗ៖

| ស្លាក                            | ចំនួន  |
| ------------------------------ | ------ |
| ដំណើរកម្សាន្តកម្សាន្ត                   | 417778 |
| បានផ្ញើពីឧបករណ៍ចល័ត | 307640 |
| គូស្នេហ៍                         | 252294 |
| ស្នាក់នៅ 1 យប់                 | 193645 |
| ស្នាក់នៅ 2 យប់                | 133937 |
| អ្នកដំណើរតែម្នាក់ឯង                  | 108545 |
| ស្នាក់នៅ 3 យប់                | 95821  |
| ដំណើរកម្សាន្តការងារ                  | 82939  |
| ក្រុម                          | 65392  |
| គ្រួសារដែលមានកូនតូច     | 61015  |
| ស្នាក់នៅ 4 យប់                | 47817  |
| បន្ទប់គ្រែពីរ                    | 35207  |
| បន្ទប់គ្រែពីរស្តង់ដារ           | 32248  |
| បន្ទប់គ្រែពីរថ្នាក់ខ្ពស់           | 31393  |
| គ្រួសារដែលមានកូនធំ     | 26349  |
| បន្ទប់គ្រែពីរឌីលុច             | 24823  |
| បន្ទប់គ្រែពីរ ឬគ្រែភ្លោះ            | 22393  |
| ស្នាក់នៅ 5 យប់                | 20845  |
| បន្ទប់គ្រែពីរ ឬគ្រែភ្លោះស្តង់ដារ   | 17483  |
| បន្ទប់គ្រែពីរបែបបុរាណ            | 16989  |
| បន្ទប់គ្រែពីរ ឬគ្រែភ្លោះថ្នាក់ខ្ពស់   | 13570  |
| 2 បន្ទប់                        | 12393  |

ស្លាកទូទៅមួយចំនួនដូចជា `Submitted from a mobile device` មិនមានប្រយោជន៍សម្រាប់យើងទេ ដូច្នេះប្រហែលជាគួរលុបវាចេញមុនពេលរាប់ប្រេកង់នៃឃ្លា ប៉ុន្តែប្រតិបត្តិការនេះលឿនណាស់ ដូច្នេះអ្នកអាចទុកវានៅក្នុងនោះ ហើយមិនអើពើនឹងវាក៏បាន។

### ការលុបស្លាកអំពីរយៈពេលស្នាក់នៅ

ការលុបស្លាកទាំងនេះគឺជាជំហានទី 1 វាកាត់បន្ថយចំនួនស្លាកសរុបដែលត្រូវពិចារណាបន្តិច។ សូមចំណាំថា អ្នកមិនលុបវាចេញពីសំណុំទិន្នន័យទេ គ្រាន់តែជ្រើសរើសមិនយកវាមកពិចារណាជាតម្លៃសម្រាប់រាប់ប៉ុណ្ណោះ/ដែលត្រូវរក្សាទុកក្នុងសំណុំទិន្នន័យការពិនិត្យ។

| រយៈពេលស្នាក់នៅ   | ចំនួន  |
| ---------------- | ------ |
| ស្នាក់នៅ 1 យប់   | 193645 |
| ស្នាក់នៅ 2 យប់ | 133937 |
| ស្នាក់នៅ 3 យប់  | 95821  |
| ស្នាក់នៅ 4 យប់ | 47817  |
| ស្នាក់នៅ 5 យប់  | 20845  |
| ស្នាក់នៅ 6 យប់ | 9776   |
| ស្នាក់នៅ 7 យប់  | 7399   |
| ស្នាក់នៅ 8 យប់ | 2502   |
| ស្នាក់នៅ 9 យប់  | 1293   |
| ...              | ...    |

មានបន្ទប់ ស៊ុយអ៊ីត ស្ទូឌីយោ អាផាតមិន និងប្រភេទផ្សេងៗជាច្រើន។ ទាំងអស់នេះមានន័យប្រហាក់ប្រហែលគ្នា ហើយមិនពាក់ព័ន្ធនឹងអ្នកទេ ដូច្នេះសូមដកវាចេញពីការពិចារណា។

| ប្រភេទបន្ទប់                  | ចំនួន |
| ----------------------------- | ----- |
| បន្ទប់គ្រែពីរ                   | 35207 |
| បន្ទប់គ្រែពីរស្តង់ដារ         | 32248 |
| បន្ទប់គ្រែពីរថ្នាក់ខ្ពស់          | 31393 |
| បន្ទប់គ្រែពីរឌីលុច           | 24823 |
| បន្ទប់គ្រែពីរ ឬគ្រែភ្លោះ           | 22393 |
| បន្ទប់គ្រែពីរ ឬគ្រែភ្លោះស្តង់ដារ | 17483 |
| បន្ទប់គ្រែពីរបែបបុរាណ           | 16989 |
| បន្ទប់គ្រែពីរ ឬគ្រែភ្លោះថ្នាក់ខ្ពស់ | 13570 |

ចុងក្រោយ ហើយនេះជារឿងគួរឱ្យរីករាយ (ព្រោះវាមិនត្រូវការដំណើរការច្រើនទេ), អ្នកនឹងនៅសល់ *មានប្រយោជន៍* ស្លាកដូចខាងក្រោម៖

| ស្លាក                                           | ចំនួន  |
| --------------------------------------------- | ------ |
| ដំណើរកម្សាន្តកម្សាន្ត                                  | 417778 |
| គូស្នេហ៍                                        | 252294 |
| អ្នកដំណើរតែម្នាក់ឯង                                | 108545 |
| ដំណើរកម្សាន្តការងារ                                 | 82939  |
| ក្រុម (បូកបញ្ចូលជាមួយ អ្នកធ្វើដំណើរជាមួយមិត្តភក្តិ) | 67535  |
| គ្រួសារដែលមានកូនតូច                    | 61015  |
| គ្រួសារដែលមានកូនធំ                   | 26349  |
| មកជាមួយសត្វចិញ្ចឹម                                   | 1405   |

អ្នកអាចលើកហេតុផលថា `Travellers with friends` មានន័យដូចគ្នានឹង `Group` ប្រហាក់ប្រហែលគ្នា ហើយវាសមហេតុផលក្នុងការបញ្ចូលវាទាំងពីរដូចខាងលើ។ កូដសម្រាប់កំណត់ស្លាកត្រឹមត្រូវគឺនៅក្នុង [សៀវភៅកត់ត្រា Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

ជំហានចុងក្រោយគឺបង្កើតជួរឈរថ្មីសម្រាប់ស្លាកនីមួយៗទាំងនេះ។ បន្ទាប់មក សម្រាប់ជួរដេកការពិនិត្យនីមួយៗ ប្រសិនបើ `Tag` ជួរឈរត្រូវគ្នានឹងជួរឈរថ្មីណាមួយ សូមបន្ថែមតម្លៃ 1 បើមិនដូច្នោះទេ បន្ថែមតម្លៃ 0។ លទ្ធផលចុងក្រោយនឹងបង្ហាញចំនួនអ្នកពិនិត្យដែលបានជ្រើសរើសសណ្ឋាគារនេះ (សរុបរួម) សម្រាប់ដំណើរកម្សាន្តការងារ ឬកម្សាន្ត ឬការនាំសត្វចិញ្ចឹមទៅជាមួយជាដើម ហើយនេះជាព័ត៌មានមានប្រយោជន៍នៅពេលណែនាំសណ្ឋាគារ។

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

### រក្សាទុកឯកសាររបស់អ្នក

ចុងក្រោយ សូមរក្សាទុកសំណុំទិន្នន័យតាមសភាពបច្ចុប្បន្ន ដោយប្រើឈ្មោះថ្មី។

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## ប្រតិបត្តិការវិភាគមនោសញ្ចេតនា

នៅក្នុងផ្នែកចុងក្រោយនេះ អ្នកនឹងអនុវត្តការវិភាគមនោសញ្ចេតនាលើជួរឈរពិនិត្យ ហើយរក្សាទុកលទ្ធផលក្នុងសំណុំទិន្នន័យមួយ។

## លំហាត់៖ ផ្ទុក និងរក្សាទុកទិន្នន័យដែលបានត្រង

សូមចំណាំថា ឥឡូវនេះអ្នកកំពុងផ្ទុកសំណុំទិន្នន័យដែលបានត្រង និងរក្សាទុកក្នុងផ្នែកមុន, **មិនមែន** សំណុំទិន្នន័យដើមទេ។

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

### ការដកពាក្យឈប់

ប្រសិនបើអ្នកដំណើរការការវិភាគមនោសញ្ចេតនាលើជួរឈរពិនិត្យអវិជ្ជមាន និងវិជ្ជមាន វាអាចចំណាយពេលយូរ។ ការសាកល្បងលើកុំព្យូទ័រយួរដៃសាកល្បងដែលមាន CPU លឿន និងមានសមត្ថភាពខ្ពស់ ចំណាយពេល 12–14 នាទី អាស្រ័យលើបណ្ណាល័យវិភាគមនោសញ្ចេតនាដែលបានប្រើ។ នោះគឺជា (យូរ) គួរសម ដូច្នេះគួរតែស៊ើបអង្កេតថាតើអាចធ្វើឱ្យវាលឿនឡើងបានដែរឬទេ។ 

ការដកពាក្យឈប់ ឬពាក្យអង់គ្លេសទូទៅដែលមិនផ្លាស់ប្តូរមនោសញ្ចេតនានៃប្រយោគ គឺជាជំហានដំបូង។ ការដកវាចេញគួរធ្វើឱ្យការវិភាគមនោសញ្ចេតនាដំណើរការលឿនជាងមុន ប៉ុន្តែមិនធ្វើឱ្យភាពត្រឹមត្រូវថយចុះទេ (ព្រោះពាក្យឈប់មិនប៉ះពាល់ដល់មនោសញ្ចេតនាទេ ប៉ុន្តែវាធ្វើឱ្យការវិភាគយឺត). 

ការពិនិត្យអវិជ្ជមានដែលវែងបំផុតមាន 395 ពាក្យ ប៉ុន្តែបន្ទាប់ពីដកពាក្យឈប់ចេញ វានៅសល់ 195 ពាក្យ។

ការដកពាក្យឈប់ក៏ជាប្រតិបត្តិការរហ័សដែរ៖ ការដកពាក្យឈប់ចេញពីជួរឈរពិនិត្យ 2 លើជួរដេក 515,000 ចំណាយពេល 3.3 វិនាទីនៅលើឧបករណ៍សាកល្បង។ វាអាចចំណាយពេលតិច ឬច្រើនជាងនេះបន្តិច អាស្រ័យលើល្បឿន CPU របស់ឧបករណ៍អ្នក RAM ថាតើអ្នកមាន SSD ឬអត់ និងកត្តាផ្សេងទៀត។ ដោយសារប្រតិបត្តិការនេះចំណាយពេលខ្លី ប្រសិនបើវាធ្វើឱ្យការវិភាគមនោសញ្ចេតនាលឿនឡើង នោះគួរតែអនុវត្តវា។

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

### អនុវត្តការវិភាគមនោសញ្ចេតនា

ឥឡូវនេះ អ្នកគួរគណនាការវិភាគមនោសញ្ចេតនាសម្រាប់ជួរឈរពិនិត្យអវិជ្ជមាន និងវិជ្ជមានទាំងពីរ ហើយរក្សាទុកលទ្ធផលក្នុងជួរឈរថ្មី 2។ ការធ្វើតេស្តមនោសញ្ចេតនាគឺប្រៀបធៀបលទ្ធផលជាមួយពិន្ទុរបស់អ្នកពិនិត្យសម្រាប់ការពិនិត្យដូចគ្នា។ ឧទាហរណ៍ ប្រសិនបើការវិភាគមនោសញ្ចេតនាគិតថាការពិនិត្យអវិជ្ជមានមានមនោសញ្ចេតនាកម្រិត 1 (ដែលជាមនោសញ្ចេតនាវិជ្ជមានខ្លាំងបំផុត) ហើយការពិនិត្យវិជ្ជមានក៏មានមនោសញ្ចេតនាកម្រិត 1 ដែរ ប៉ុន្តែអ្នកពិនិត្យបានផ្តល់ពិន្ទុទាបបំផុតដែលអាចផ្តល់ឱ្យសណ្ឋាគារបាន នោះអត្ថបទពិនិត្យប្រហែលជាមិនស៊ីគ្នានឹងពិន្ទុទេ ឬឧបករណ៍វិភាគមនោសញ្ចេតនាមិនអាចសម្គាល់មនោសញ្ចេតនាបានត្រឹមត្រូវ។ អ្នកគួររំពឹងថាពិន្ទុមនោសញ្ចេតនាខ្លះនឹងខុសទាំងស្រុង ហើយជាញឹកញាប់អាចពន្យល់បាន ឧទាហរណ៍ ការពិនិត្យអាចប្រើពាក្យចំអកយ៉ាងខ្លាំងថា «ប្រាកដណាស់ ខ្ញុំចូលចិត្តខ្លាំងណាស់ក្នុងការគេងក្នុងបន្ទប់ដែលគ្មានកំដៅ» ហើយឧបករណ៍វិភាគគិតថានោះជាមនោសញ្ចេតនាវិជ្ជមាន ទោះបីជាមនុស្សដែលអានដឹងថាវាជាការចំអកក៏ដោយ។ 

NLTK ផ្តល់ឧបករណ៍វិភាគមនោសញ្ចេតនាផ្សេងៗសម្រាប់សិក្សា ហើយអ្នកអាចប្តូរប្រើឧបករណ៍ទាំងនោះ ដើម្បីមើលថាតើលទ្ធផលមនោសញ្ចេតនាត្រឹមត្រូវជាង ឬតិចជាងមុនដែរឬទេ។ នៅទីនេះប្រើការវិភាគមនោសញ្ចេតនា VADER។

> Hutto, C.J. & Gilbert, E.E. (2014). VADER៖ គំរូផ្អែកលើច្បាប់ដ៏សាមញ្ញសម្រាប់ការវិភាគមនោសញ្ចេតនានៃអត្ថបទពីបណ្ដាញសង្គម។ សន្និសីទអន្តរជាតិលើកទីប្រាំបីស្ដីពី Weblogs និងបណ្ដាញសង្គម (ICWSM-14). Ann Arbor, MI, ខែមិថុនា ឆ្នាំ 2014។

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

នៅពេលក្រោយក្នុងកម្មវិធីរបស់អ្នក នៅពេលអ្នកត្រៀមរួចរាល់ដើម្បីគណនាមនោសញ្ចេតនា អ្នកអាចអនុវត្តវាទៅលើមតិពិនិត្យនីមួយៗដូចខាងក្រោម៖

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

វាចំណាយពេលប្រហែល 120 វិនាទីនៅលើកុំព្យូទ័ររបស់ខ្ញុំ ប៉ុន្តែវាអាចខុសគ្នាតាមកុំព្យូទ័រនីមួយៗ។ ប្រសិនបើអ្នកចង់បោះពុម្ពលទ្ធផល ហើយពិនិត្យមើលថាតើមនោសញ្ចេតនាត្រូវគ្នានឹងមតិពិនិត្យឬអត់៖

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

រឿងចុងក្រោយបំផុតដែលត្រូវធ្វើជាមួយឯកសារ មុនពេលប្រើវាក្នុងការប្រកួតប្រជែង គឺរក្សាទុកវា! អ្នកក៏គួរពិចារណារៀបចំលំដាប់ជួរឈរថ្មីទាំងអស់របស់អ្នកឡើងវិញ ដើម្បីឱ្យងាយស្រួល (សម្រាប់មនុស្ស វាគ្រាន់តែជាការកែសម្រួលរូបរាងប៉ុណ្ណោះ).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

អ្នកគួរដំណើរការកូដទាំងមូលសម្រាប់ [សៀវភៅកត់ត្រាវិភាគ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (បន្ទាប់ពីអ្នកបានដំណើរការ [សៀវភៅកត់ត្រាត្រងទិន្នន័យរបស់អ្នក](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ដើម្បីបង្កើតឯកសារ Hotel_Reviews_Filtered.csv ឯកសារ).

សរុបមក ជំហានមានដូចខាងក្រោម៖

1. ឯកសារសំណុំទិន្នន័យដើម **Hotel_Reviews.csv** ត្រូវបានសិក្សានៅក្នុងមេរៀនមុន តាមរយៈ [សៀវភៅកត់ត្រាសិក្សាទិន្នន័យ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv ត្រូវបានត្រងដោយ [សៀវភៅកត់ត្រាត្រងទិន្នន័យ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ដែលផ្តល់លទ្ធផលជា **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv ត្រូវបានដំណើរការដោយ [សៀវភៅកត់ត្រាវិភាគមនោសញ្ចេតនា](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) ដែលផ្តល់លទ្ធផលជា **Hotel_Reviews_NLP.csv**
4. ប្រើ Hotel_Reviews_NLP.csv ក្នុង NLP Challenge ខាងក្រោម

### សេចក្ដីសន្និដ្ឋាន

នៅពេលអ្នកចាប់ផ្ដើម អ្នកមានសំណុំទិន្នន័យមួយដែលមានជួរឈរ និងទិន្នន័យ ប៉ុន្តែមិនមែនទាំងអស់សុទ្ធតែអាចផ្ទៀងផ្ទាត់ ឬប្រើប្រាស់បាននោះទេ។ អ្នកបានសិក្សាទិន្នន័យ ត្រងអ្វីដែលអ្នកមិនត្រូវការ បម្លែងស្លាកឱ្យទៅជាអ្វីដែលមានប្រយោជន៍ គណនាមធ្យមភាគដោយខ្លួនឯង បន្ថែមជួរឈរមនោសញ្ចេតនាមួយចំនួន ហើយសង្ឃឹមថា អ្នកបានរៀនអ្វីគួរឱ្យចាប់អារម្មណ៍មួយចំនួនអំពីការដំណើរការអត្ថបទធម្មជាតិ។

## [កម្រងសំណួរក្រោយមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## ការប្រកួតប្រជែង

ឥឡូវនេះ សំណុំទិន្នន័យរបស់អ្នកត្រូវបានវិភាគមនោសញ្ចេតនារួចហើយ សាកមើលថាតើអ្នកអាចប្រើយុទ្ធសាស្ត្រដែលអ្នកបានរៀនក្នុងកម្មវិធីសិក្សានេះ (ប្រហែលជាការដាក់ជាក្រុម?) ដើម្បីកំណត់លំនាំទាក់ទងនឹងមនោសញ្ចេតនា។ 

## ពិនិត្យឡើងវិញ និងសិក្សាដោយខ្លួនឯង

សិក្សា [ម៉ូឌុល Learn នេះ](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) ដើម្បីស្វែងយល់បន្ថែម និងប្រើឧបករណ៍ផ្សេងៗ ដើម្បីសិក្សាមនោសញ្ចេតនានៅក្នុងអត្ថបទ។
## កិច្ចការប្រគល់ 

[សាកល្បងសំណុំទិន្នន័យផ្សេង](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->