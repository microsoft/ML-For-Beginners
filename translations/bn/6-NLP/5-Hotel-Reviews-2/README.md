# হোটেল পর্যালোচনা নিয়ে অনুভূতি বিশ্লেষণ

এখন আপনি ডেটাসেটটি বিস্তারিতভাবে দেখে নিয়েছেন, তাই কলামগুলো ফিল্টার করার এবং হোটেলগুলো সম্পর্কে নতুন ধারণা পেতে ডেটাসেটে NLP কৌশল প্রয়োগ করার সময় হয়েছে।

## [পাঠের আগের কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### ফিল্টারিং ও অনুভূতি বিশ্লেষণের কার্যক্রম

আপনি সম্ভবত লক্ষ করেছেন, ডেটাসেটে কয়েকটি সমস্যা আছে। কিছু কলামে অর্থহীন তথ্য রয়েছে, অন্যগুলো ভুল বলে মনে হয়। সেগুলো সঠিক হলেও কীভাবে হিসাব করা হয়েছে তা স্পষ্ট নয়, আর নিজের হিসাব দিয়ে উত্তরগুলো স্বাধীনভাবে যাচাই করা যায় না।

## অনুশীলন: আরও কিছু ডেটা প্রক্রিয়াকরণ

ডেটা আরও একটু পরিষ্কার করুন। পরে কাজে লাগবে এমন কলাম যোগ করুন, অন্য কলামের মান পরিবর্তন করুন এবং কিছু কলাম পুরোপুরি বাদ দিন।

1. প্রাথমিক কলাম প্রক্রিয়াকরণ

   1. বাদ দিন `lat` এবং `lng`

   2. প্রতিস্থাপন করুন `Hotel_Address` মানগুলো দিয়ে (ঠিকানায় শহর ও দেশের নাম থাকলে সেটিকে শুধু শহর ও দেশের নামে পরিবর্তন করুন).

      ডেটাসেটে কেবল এই শহর ও দেশগুলোই রয়েছে:

      আমস্টারডাম, নেদারল্যান্ডস

      বার্সেলোনা, স্পেন

      লন্ডন, যুক্তরাজ্য

      মিলান, ইতালি

      প্যারিস, ফ্রান্স

      ভিয়েনা, অস্ট্রিয়া 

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

      এখন আপনি দেশ-স্তরের ডেটা কোয়েরি করতে পারবেন:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | আমস্টারডাম, নেদারল্যান্ডস |    105     |
      | বার্সেলোনা, স্পেন       |    211     |
      | লন্ডন, যুক্তরাজ্য |    400     |
      | মিলান, ইতালি           |    162     |
      | প্যারিস, ফ্রান্স          |    458     |
      | ভিয়েনা, অস্ট্রিয়া        |    158     |

2. হোটেলের মেটা-রিভিউ কলামগুলো প্রক্রিয়া করুন

  1. বাদ দিন `Additional_Number_of_Scoring`

  1. প্রতিস্থাপন করুন `Total_Number_of_Reviews` ডেটাসেটে থাকা ওই হোটেলের মোট পর্যালোচনার সংখ্যা দিয়ে 

  1. প্রতিস্থাপন করুন `Average_Score` আমাদের নিজেদের হিসাব করা স্কোর দিয়ে

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. পর্যালোচনার কলামগুলো প্রক্রিয়া করুন

   1. বাদ দিন `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` এবং `days_since_review`

   2. রাখুন `Reviewer_Score`, `Negative_Review`, এবং `Positive_Review` যেমন আছে,
     
   3. রাখুন `Tags` এখনকার মতো

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. পর্যালোচনাকারীর কলামগুলো প্রক্রিয়া করুন

  1. বাদ দিন `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. রাখুন `Reviewer_Nationality`

### ট্যাগ কলাম

এই `Tag` কলামটি সমস্যাজনক, কারণ এতে একটি তালিকা (পাঠ্য আকারে) কলামে সংরক্ষিত আছে। দুর্ভাগ্যবশত, এই কলামের উপবিভাগের ক্রম ও সংখ্যা সব সময় এক রকম নয়। কোন বাক্যাংশগুলো গুরুত্বপূর্ণ তা একজন মানুষের পক্ষে শনাক্ত করা কঠিন, কারণ এখানে ৫১৫,০০০টি সারি এবং ১৪২৭টি হোটেল রয়েছে, আর প্রতিটি হোটেলের জন্য পর্যালোচনাকারী বেছে নিতে পারেন এমন বিকল্পগুলো কিছুটা আলাদা। এখানেই NLP কার্যকর। আপনি পাঠ্য স্ক্যান করে সবচেয়ে প্রচলিত বাক্যাংশগুলো খুঁজে বের করে গুনতে পারেন।

দুর্ভাগ্যবশত, আমাদের একক শব্দ নয়, বরং একাধিক শব্দের বাক্যাংশ দরকার (যেমন *ব্যবসায়িক ভ্রমণ*). এত বিপুল ডেটায় একাধিক শব্দের ফ্রিকোয়েন্সি বণ্টন অ্যালগরিদম চালাতে (৬৭৬২৬৪৬টি শব্দ) অসাধারণ রকমের সময় লাগতে পারে, কিন্তু ডেটা না দেখে মনে হবে এই খরচ অনিবার্য। এখানেই অনুসন্ধানমূলক ডেটা বিশ্লেষণ কাজে আসে, কারণ আপনি এর মতো ট্যাগের নমুনা দেখেছেন `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , তাই প্রক্রিয়াকরণের কাজ অনেকটা কমানো সম্ভব কি না তা ভাবতে পারেন। সৌভাগ্যবশত, তা সম্ভব—তবে প্রথমে আগ্রহের ট্যাগগুলো শনাক্ত করতে কয়েকটি ধাপ অনুসরণ করতে হবে।

### ট্যাগ ফিল্টার করা

মনে রাখবেন, ডেটাসেটের উদ্দেশ্য হলো অনুভূতি এবং এমন কলাম যোগ করা, যা আপনাকে সেরা হোটেল বেছে নিতে সাহায্য করবে (নিজের জন্য অথবা কোনো ক্লায়েন্টের হয়ে হোটেল সুপারিশকারী বট তৈরি করতে). চূড়ান্ত ডেটাসেটে ট্যাগগুলো উপযোগী হবে কি না, তা আপনাকে নিজেকে জিজ্ঞেস করতে হবে। এর একটি ব্যাখ্যা হতে পারে (অন্য কোনো কারণে ডেটাসেটটি দরকার হলে ভিন্ন ট্যাগগুলো রাখা হতে পারে/নির্বাচিত অংশ থেকে):

1. ভ্রমণের ধরন প্রাসঙ্গিক, তাই এটি রাখা উচিত
2. অতিথিদের দলের ধরন গুরুত্বপূর্ণ, তাই এটিও রাখা উচিত
3. অতিথি যে ধরনের ঘর, স্যুইট বা স্টুডিওতে থেকেছেন, তা অপ্রাসঙ্গিক (সব হোটেলেই মূলত একই ধরনের ঘর আছে)
4. যে ডিভাইস থেকে পর্যালোচনাটি জমা দেওয়া হয়েছে, তা অপ্রাসঙ্গিক
5. পর্যালোচনাকারী কত রাত ছিলেন, সেই সংখ্যা *হতে* পারে প্রাসঙ্গিক, যদি ধরে নেওয়া হয় যে দীর্ঘ সময় থাকা মানে হোটেলটি তাঁদের বেশি পছন্দ হয়েছে; তবে এই যুক্তি জোরালো নয়, আর সম্ভবত এটি অপ্রাসঙ্গিক

সংক্ষেপে, **দুই ধরনের ট্যাগ রাখুন এবং বাকিগুলো বাদ দিন**.

প্রথমে, ট্যাগগুলোকে আরও ভালো বিন্যাসে আনার আগে সেগুলো গুনতে চাইবেন না; তাই বর্গাকার বন্ধনী ও উদ্ধৃতি চিহ্ন সরাতে হবে। এটি কয়েকভাবে করা যায়, তবে সবচেয়ে দ্রুত পদ্ধতিটি বেছে নিন, কারণ বিপুল পরিমাণ ডেটা প্রক্রিয়া করতে অনেক সময় লাগতে পারে। সৌভাগ্যবশত, pandas-এ এই প্রতিটি ধাপ সম্পন্ন করার সহজ উপায় আছে।

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

প্রতিটি ট্যাগ দেখতে হবে এমন: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

এরপর আমরা একটি সমস্যা দেখতে পাই। কিছু পর্যালোচনায়, বা সারিতে, ৫টি কলাম আছে, কিছুতে ৩টি, আবার কিছুতে ৬টি। ডেটাসেটটি যেভাবে তৈরি করা হয়েছে, এটি তার ফল এবং ঠিক করা কঠিন। আপনি প্রতিটি বাক্যাংশের ফ্রিকোয়েন্সি গণনা করতে চান, কিন্তু প্রতিটি পর্যালোচনায় সেগুলোর ক্রম আলাদা। ফলে গণনা ভুল হতে পারে এবং কোনো হোটেল তার প্রাপ্য ট্যাগটি নাও পেতে পারে।

এর বদলে, ভিন্ন ক্রমটিকেই সুবিধা হিসেবে কাজে লাগাবেন, কারণ প্রতিটি ট্যাগ একাধিক শব্দের এবং কমা দিয়ে আলাদা করা! এটি করার সবচেয়ে সহজ উপায় হলো ৬টি অস্থায়ী কলাম তৈরি করা এবং প্রতিটি ট্যাগকে তার ক্রম অনুযায়ী সংশ্লিষ্ট কলামে বসানো। এরপর ৬টি কলাম একত্র করে একটি বড় কলামে পরিণত করতে পারেন এবং ফলাফল কলামে `value_counts()` পদ্ধতিটি চালাতে পারেন। সেটি প্রিন্ট করলে দেখা যাবে, ২৪২৮টি অনন্য ট্যাগ ছিল। এখানে একটি ছোট নমুনা দেওয়া হলো:

| ট্যাগ                            | সংখ্যা  |
| ------------------------------ | ------ |
| অবকাশ যাপনের ভ্রমণ                   | 417778 |
| মোবাইল ডিভাইস থেকে জমা দেওয়া | 307640 |
| দম্পতি                         | 252294 |
| ১ রাত ছিলেন                 | 193645 |
| ২ রাত ছিলেন                | 133937 |
| একক ভ্রমণকারী                  | 108545 |
| ৩ রাত ছিলেন                | 95821  |
| ব্যবসায়িক ভ্রমণ                  | 82939  |
| দল                          | 65392  |
| ছোট শিশুদের সঙ্গে পরিবার     | 61015  |
| ৪ রাত ছিলেন                | 47817  |
| ডাবল রুম                    | 35207  |
| স্ট্যান্ডার্ড ডাবল রুম           | 32248  |
| সুপিরিয়র ডাবল রুম           | 31393  |
| বড় শিশুদের সঙ্গে পরিবার     | 26349  |
| ডিলাক্স ডাবল রুম             | 24823  |
| ডাবল বা টুইন রুম            | 22393  |
| ৫ রাত ছিলেন                | 20845  |
| স্ট্যান্ডার্ড ডাবল বা টুইন রুম   | 17483  |
| ক্লাসিক ডাবল রুম            | 16989  |
| সুপিরিয়র ডাবল বা টুইন রুম   | 13570  |
| ২টি ঘর                        | 12393  |

এর মতো কিছু প্রচলিত ট্যাগ `Submitted from a mobile device` আমাদের কোনো কাজে লাগে না। তাই বাক্যাংশের উপস্থিতি গণনার আগে এগুলো সরিয়ে দেওয়া বুদ্ধিমানের কাজ হতে পারে, তবে কাজটি এত দ্রুত হয় যে এগুলো রেখেও উপেক্ষা করতে পারেন।

### থাকার মেয়াদের ট্যাগগুলো সরানো

এই ট্যাগগুলো সরানো হলো প্রথম ধাপ; এতে বিবেচ্য ট্যাগের মোট সংখ্যা কিছুটা কমে। মনে রাখবেন, ডেটাসেট থেকে এগুলো সরানো হচ্ছে না; শুধু গণনার মান হিসেবে বিবেচনা থেকে বাদ দিচ্ছেন, আর/রিভিউ ডেটাসেটে রাখছেন।

| থাকার মেয়াদ   | সংখ্যা  |
| ---------------- | ------ |
| ১ রাত ছিলেন   | 193645 |
| ২ রাত ছিলেন | 133937 |
| ৩ রাত ছিলেন  | 95821  |
| ৪ রাত ছিলেন | 47817  |
| ৫ রাত ছিলেন  | 20845  |
| ৬ রাত ছিলেন | 9776   |
| ৭ রাত ছিলেন  | 7399   |
| ৮ রাত ছিলেন | 2502   |
| ৯ রাত ছিলেন  | 1293   |
| ...              | ...    |

ঘর, স্যুইট, স্টুডিও, অ্যাপার্টমেন্ট ইত্যাদির বিপুল বৈচিত্র্য রয়েছে। এগুলোর অর্থ মোটামুটি একই এবং আপনার জন্য প্রাসঙ্গিক নয়, তাই বিবেচনা থেকে বাদ দিন।

| ঘরের ধরন                  | সংখ্যা |
| ----------------------------- | ----- |
| ডাবল রুম                   | 35207 |
| স্ট্যান্ডার্ড ডাবল রুম         | 32248 |
| সুপিরিয়র ডাবল রুম          | 31393 |
| ডিলাক্স ডাবল রুম           | 24823 |
| ডাবল বা টুইন রুম           | 22393 |
| স্ট্যান্ডার্ড ডাবল বা টুইন রুম | 17483 |
| ক্লাসিক ডাবল রুম           | 16989 |
| সুপিরিয়র ডাবল বা টুইন রুম | 13570 |

সবশেষে, আর এটি বেশ আনন্দের (কারণ এতে খুব বেশি প্রক্রিয়াকরণ লাগেনি), আপনার কাছে থাকবে নিচের *উপযোগী* ট্যাগগুলো:

| ট্যাগ                                           | সংখ্যা  |
| --------------------------------------------- | ------ |
| অবকাশ যাপনের ভ্রমণ                                  | 417778 |
| দম্পতি                                        | 252294 |
| একক ভ্রমণকারী                                | 108545 |
| ব্যবসায়িক ভ্রমণ                                 | 82939  |
| দল (বন্ধুদের সঙ্গে ভ্রমণকারীদের সঙ্গে মিলিয়ে) | 67535  |
| ছোট শিশুদের সঙ্গে পরিবার                    | 61015  |
| বড় শিশুদের সঙ্গে পরিবার                   | 26349  |
| পোষা প্রাণীসহ                                   | 1405   |

আপনি যুক্তি দিতে পারেন যে `Travellers with friends` এর অর্থ একই `Group` কমবেশি, এবং উপরের মতো দুটিকে একত্র করা যথার্থ হবে। সঠিক ট্যাগ শনাক্ত করার কোডটি রয়েছে [Tags নোটবুকে](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

শেষ ধাপে, এই প্রতিটি ট্যাগের জন্য নতুন কলাম তৈরি করুন। এরপর প্রতিটি পর্যালোচনার সারির ক্ষেত্রে, যদি `Tag` কলামটি নতুন কলামগুলোর কোনো একটির সঙ্গে মেলে, তাহলে ১ যোগ করুন; না মিললে ০ যোগ করুন। শেষ পর্যন্ত পাওয়া যাবে, কতজন পর্যালোচনাকারী এই হোটেলটি বেছে নিয়েছেন তার গণনা (সব পর্যালোচনা মিলিয়ে) যেমন ব্যবসায়িক বা অবকাশযাপনের জন্য, অথবা পোষা প্রাণী নিয়ে যাওয়ার জন্য; হোটেল সুপারিশ করার সময় এটি দরকারি তথ্য।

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

### আপনার ফাইল সংরক্ষণ করুন

সবশেষে, ডেটাসেটটি নতুন নামে সংরক্ষণ করুন।

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## অনুভূতি বিশ্লেষণের কার্যক্রম

এই শেষ অংশে, আপনি পর্যালোচনার কলামগুলোতে অনুভূতি বিশ্লেষণ প্রয়োগ করবেন এবং ফলাফল একটি ডেটাসেটে সংরক্ষণ করবেন।

## অনুশীলন: ফিল্টার করা ডেটা লোড ও সংরক্ষণ

মনে রাখবেন, এখন আপনি আগের অংশে সংরক্ষিত ফিল্টার করা ডেটাসেটটি লোড করছেন, **মূল** ডেটাসেটটি নয়।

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

### স্টপ ওয়ার্ড সরানো

নেতিবাচক ও ইতিবাচক পর্যালোচনার কলামগুলোতে অনুভূতি বিশ্লেষণ চালালে অনেক সময় লাগতে পারে। দ্রুত CPU-যুক্ত শক্তিশালী পরীক্ষামূলক ল্যাপটপে পরীক্ষা করে, কোন অনুভূতি লাইব্রেরি ব্যবহার করা হয়েছে তার ওপর নির্ভর করে ১২–১৪ মিনিট লেগেছিল। এটি (তুলনামূলকভাবে) অনেকটা সময়, তাই এই প্রক্রিয়া দ্রুত করা যায় কি না তা খতিয়ে দেখা উচিত। 

স্টপ ওয়ার্ড, অর্থাৎ বাক্যের অনুভূতি পরিবর্তন করে না এমন প্রচলিত ইংরেজি শব্দ, সরানোই হলো প্রথম ধাপ। এগুলো সরালে অনুভূতি বিশ্লেষণ দ্রুত হওয়ার কথা, তবে নির্ভুলতা কমার কথা নয় (কারণ স্টপ ওয়ার্ড অনুভূতিতে প্রভাব ফেলে না, কিন্তু বিশ্লেষণ ধীর করে). 

দীর্ঘতম নেতিবাচক পর্যালোচনাটি ছিল ৩৯৫ শব্দের, কিন্তু স্টপ ওয়ার্ড সরানোর পর তা ১৯৫ শব্দে নেমে আসে।

স্টপ ওয়ার্ড সরানোর কাজটিও দ্রুত হয়। ৫১৫,০০০টি সারির ২টি পর্যালোচনা কলাম থেকে স্টপ ওয়ার্ড সরাতে পরীক্ষামূলক ডিভাইসে ৩.৩ সেকেন্ড লেগেছিল। আপনার ডিভাইসের CPU-র গতি, RAM, SSD আছে কি না এবং আরও কিছু বিষয়ের ওপর নির্ভর করে আপনার ক্ষেত্রে সময় কিছুটা কমবেশি লাগতে পারে। কাজটি তুলনামূলকভাবে অল্প সময়ে হয়; তাই এটি অনুভূতি বিশ্লেষণের সময় কমালে, এই পদক্ষেপ নেওয়া সার্থক।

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

### অনুভূতি বিশ্লেষণ চালানো

এখন আপনার নেতিবাচক ও ইতিবাচক—দুই ধরনের পর্যালোচনার কলামের জন্য অনুভূতি বিশ্লেষণের হিসাব করা উচিত এবং ফলাফল ২টি নতুন কলামে সংরক্ষণ করা উচিত। একই পর্যালোচনার জন্য পর্যালোচনাকারীর দেওয়া স্কোরের সঙ্গে তুলনা করে অনুভূতি যাচাই করা হবে। উদাহরণস্বরূপ, অনুভূতি বিশ্লেষণে যদি মনে হয় যে নেতিবাচক পর্যালোচনার অনুভূতি ১ (অত্যন্ত ইতিবাচক অনুভূতি) এবং ইতিবাচক পর্যালোচনার অনুভূতির স্কোর ১, কিন্তু পর্যালোচনাকারী হোটেলটিকে সর্বনিম্ন সম্ভাব্য স্কোর দিয়েছেন, তাহলে হয় পর্যালোচনার পাঠ্যটি স্কোরের সঙ্গে মেলে না, নয়তো অনুভূতি বিশ্লেষক সঠিকভাবে অনুভূতি শনাক্ত করতে পারেনি। কিছু অনুভূতির স্কোর পুরোপুরি ভুল হবে বলে ধরে নেওয়া উচিত, এবং অনেক সময় তার ব্যাখ্যা পাওয়া যাবে। যেমন, পর্যালোচনাটি অত্যন্ত ব্যঙ্গাত্মক হতে পারে—“অবশ্যই, গরমের ব্যবস্থা নেই এমন ঘরে ঘুমাতে আমার দারুণ লেগেছে”—আর অনুভূতি বিশ্লেষক সেটিকে ইতিবাচক মনে করতে পারে, যদিও কোনো মানুষ পড়লে বুঝতে পারবে যে এটি ব্যঙ্গ। 

শেখার জন্য NLTK-তে বিভিন্ন অনুভূতি বিশ্লেষক রয়েছে। আপনি সেগুলো বদলে দেখতে পারেন অনুভূতি বিশ্লেষণ কমবেশি নির্ভুল হয় কি না। এখানে VADER অনুভূতি বিশ্লেষণ ব্যবহার করা হয়েছে।

> Hutto, C.J. ও Gilbert, E.E. (2014). VADER: সামাজিক যোগাযোগমাধ্যমের লেখার অনুভূতি বিশ্লেষণের জন্য একটি সংক্ষিপ্ত নিয়মনির্ভর মডেল। ওয়েবলগ ও সামাজিক মাধ্যমবিষয়ক অষ্টম আন্তর্জাতিক সম্মেলন (ICWSM-14). অ্যান আরবার, মিশিগান, জুন ২০১৪।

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

আপনার প্রোগ্রামে পরে যখন অনুভূতি গণনা করার জন্য প্রস্তুত হবেন, তখন প্রতিটি পর্যালোচনায় এটি এভাবে প্রয়োগ করতে পারেন:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

আমার কম্পিউটারে এতে আনুমানিক ১২০ সেকেন্ড সময় লাগে, তবে প্রতিটি কম্পিউটারে সময় ভিন্ন হবে। ফলাফলগুলো প্রিন্ট করে অনুভূতি পর্যালোচনার সঙ্গে মেলে কি না দেখতে চাইলে:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

চ্যালেঞ্জে ব্যবহার করার আগে ফাইলটি নিয়ে সর্বশেষ কাজটি হলো, এটি সংরক্ষণ করা! আপনার নতুন সব কলাম এমনভাবে পুনর্বিন্যাস করার কথাও বিবেচনা করা উচিত, যাতে সেগুলো নিয়ে কাজ করা সহজ হয় (মানুষের জন্য, এটি কেবল বাহ্যিক চেহারার পরিবর্তন).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

আপনার সম্পূর্ণ কোড চালানো উচিত [বিশ্লেষণ নোটবুক](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (চালানোর পরে [আপনার ফিল্টারিং নোটবুক](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) তৈরি করতে Hotel_Reviews_Filtered.csv ফাইল).

সংক্ষেপে, ধাপগুলো হলো:

1. মূল ডেটাসেট ফাইল **Hotel_Reviews.csv** আগের পাঠে বিশ্লেষণ করা হয়েছে [এক্সপ্লোরার নোটবুক](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv ফিল্টার করা হয় [ফিল্টারিং নোটবুকের মাধ্যমে](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) যার ফলে তৈরি হয় **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv প্রক্রিয়াকরণ করা হয় [অনুভূতি বিশ্লেষণ নোটবুকের মাধ্যমে](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) যার ফলে তৈরি হয় **Hotel_Reviews_NLP.csv**
4. ব্যবহার করুন Hotel_Reviews_NLPনিচের NLP চ্যালেঞ্জে .csv

### উপসংহার

শুরুতে আপনার কাছে কলাম ও ডেটাসহ একটি ডেটাসেট ছিল, কিন্তু এর সবকিছু যাচাই করা বা ব্যবহার করা সম্ভব ছিল না। আপনি ডেটা অনুসন্ধান করেছেন, অপ্রয়োজনীয় অংশ বাদ দিয়েছেন, ট্যাগগুলোকে ব্যবহারযোগ্য কিছুতে রূপান্তর করেছেন, নিজের গড় হিসাব করেছেন, অনুভূতির কিছু কলাম যোগ করেছেন এবং আশা করি, স্বাভাবিক ভাষার পাঠ্য প্রক্রিয়াকরণ সম্পর্কে কিছু আকর্ষণীয় বিষয় শিখেছেন।

## [পাঠ-পরবর্তী কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## চ্যালেঞ্জ

এখন আপনার ডেটাসেটের অনুভূতি বিশ্লেষণ করা হয়েছে, দেখুন এই পাঠ্যক্রমে শেখা কৌশলগুলো ব্যবহার করতে পারেন কি না (হয়তো ক্লাস্টারিং?) অনুভূতির ধরন নির্ধারণ করতে। 

## পর্যালোচনা ও স্ব-অধ্যয়ন

এই [Learn মডিউলটি](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) পাঠ্য থেকে অনুভূতি বিশ্লেষণ সম্পর্কে আরও জানতে এবং বিভিন্ন সরঞ্জাম ব্যবহার করে তা অনুসন্ধান করতে।
## অ্যাসাইনমেন্ট 

[অন্য একটি ডেটাসেট নিয়ে চেষ্টা করুন](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->