# ਹੋਟਲ ਸਮੀਖਿਆਵਾਂ ਨਾਲ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ

ਹੁਣ ਜਦੋਂ ਤੁਸੀਂ ਡੇਟਾਸੈੱਟ ਦੀ ਵਿਸਥਾਰ ਨਾਲ ਜਾਂਚ ਕਰ ਲਈ ਹੈ, ਤਾਂ ਕਾਲਮਾਂ ਨੂੰ ਫਿਲਟਰ ਕਰਨ ਅਤੇ ਹੋਟਲਾਂ ਬਾਰੇ ਨਵੀਆਂ ਜਾਣਕਾਰੀਆਂ ਹਾਸਲ ਕਰਨ ਲਈ ਡੇਟਾਸੈੱਟ 'ਤੇ NLP ਤਕਨੀਕਾਂ ਵਰਤਣ ਦਾ ਸਮਾਂ ਹੈ।

## [ਲੈਕਚਰ ਤੋਂ ਪਹਿਲਾਂ ਦੀ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### ਫਿਲਟਰਿੰਗ ਅਤੇ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ ਕਾਰਵਾਈਆਂ

ਜਿਵੇਂ ਕਿ ਤੁਸੀਂ ਸ਼ਾਇਦ ਦੇਖਿਆ ਹੋਵੇਗਾ, ਡੇਟਾਸੈੱਟ ਵਿੱਚ ਕੁਝ ਸਮੱਸਿਆਵਾਂ ਹਨ। ਕੁਝ ਕਾਲਮ ਬੇਕਾਰ ਜਾਣਕਾਰੀ ਨਾਲ ਭਰੇ ਹੋਏ ਹਨ, ਜਦਕਿ ਹੋਰ ਗਲਤ ਲੱਗਦੇ ਹਨ। ਜੇ ਉਹ ਸਹੀ ਹਨ, ਤਾਂ ਇਹ ਸਪਸ਼ਟ ਨਹੀਂ ਕਿ ਉਨ੍ਹਾਂ ਦੀ ਗਣਨਾ ਕਿਵੇਂ ਕੀਤੀ ਗਈ, ਅਤੇ ਆਪਣੇ ਹਿਸਾਬਾਂ ਨਾਲ ਜਵਾਬਾਂ ਦੀ ਸੁਤੰਤਰ ਤੌਰ 'ਤੇ ਪੁਸ਼ਟੀ ਨਹੀਂ ਕੀਤੀ ਜਾ ਸਕਦੀ।

## ਅਭਿਆਸ: ਕੁਝ ਹੋਰ ਡੇਟਾ ਪ੍ਰੋਸੈਸਿੰਗ

ਡੇਟਾ ਨੂੰ ਥੋੜ੍ਹਾ ਹੋਰ ਸਾਫ਼ ਕਰੋ। ਅਜਿਹੇ ਕਾਲਮ ਜੋੜੋ ਜੋ ਬਾਅਦ ਵਿੱਚ ਕੰਮ ਆਉਣਗੇ, ਹੋਰ ਕਾਲਮਾਂ ਦੇ ਮੁੱਲ ਬਦਲੋ ਅਤੇ ਕੁਝ ਕਾਲਮ ਪੂਰੀ ਤਰ੍ਹਾਂ ਹਟਾ ਦਿਓ।

1. ਕਾਲਮਾਂ ਦੀ ਸ਼ੁਰੂਆਤੀ ਪ੍ਰੋਸੈਸਿੰਗ

   1. ਹਟਾਓ `lat` ਅਤੇ `lng`

   2. ਬਦਲੋ `Hotel_Address` ਮੁੱਲਾਂ ਨੂੰ ਹੇਠਾਂ ਦਿੱਤੇ ਮੁੱਲਾਂ ਨਾਲ (ਜੇ ਪਤੇ ਵਿੱਚ ਸ਼ਹਿਰ ਅਤੇ ਦੇਸ਼ ਦਾ ਨਾਮ ਇੱਕੋ ਜਿਹਾ ਹੋਵੇ, ਤਾਂ ਇਸਨੂੰ ਸਿਰਫ਼ ਸ਼ਹਿਰ ਅਤੇ ਦੇਸ਼ ਦੇ ਨਾਮ ਨਾਲ ਬਦਲੋ).

      ਡੇਟਾਸੈੱਟ ਵਿੱਚ ਸਿਰਫ਼ ਇਹ ਸ਼ਹਿਰ ਅਤੇ ਦੇਸ਼ ਹਨ:

      ਐਮਸਟਰਡਮ, ਨੀਦਰਲੈਂਡ

      ਬਾਰਸਿਲੋਨਾ, ਸਪੇਨ

      ਲੰਡਨ, ਯੂਨਾਈਟਿਡ ਕਿੰਗਡਮ

      ਮਿਲਾਨ, ਇਟਲੀ

      ਪੈਰਿਸ, ਫ਼ਰਾਂਸ

      ਵੀਅਨਾ, ਆਸਟਰੀਆ 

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

      ਹੁਣ ਤੁਸੀਂ ਦੇਸ਼-ਪੱਧਰੀ ਡੇਟਾ ਬਾਰੇ ਪੁੱਛਗਿੱਛ ਕਰ ਸਕਦੇ ਹੋ:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | ਐਮਸਟਰਡਮ, ਨੀਦਰਲੈਂਡ |    105     |
      | ਬਾਰਸਿਲੋਨਾ, ਸਪੇਨ       |    211     |
      | ਲੰਡਨ, ਯੂਨਾਈਟਿਡ ਕਿੰਗਡਮ |    400     |
      | ਮਿਲਾਨ, ਇਟਲੀ           |    162     |
      | ਪੈਰਿਸ, ਫ਼ਰਾਂਸ          |    458     |
      | ਵੀਅਨਾ, ਆਸਟਰੀਆ        |    158     |

2. ਹੋਟਲ ਮੈਟਾ-ਸਮੀਖਿਆ ਕਾਲਮਾਂ ਦੀ ਪ੍ਰੋਸੈਸਿੰਗ ਕਰੋ

  1. ਹਟਾਓ `Additional_Number_of_Scoring`

  1. ਬਦਲੋ `Total_Number_of_Reviews` ਉਸ ਹੋਟਲ ਲਈ ਡੇਟਾਸੈੱਟ ਵਿੱਚ ਮੌਜੂਦ ਸਮੀਖਿਆਵਾਂ ਦੀ ਕੁੱਲ ਗਿਣਤੀ ਨਾਲ 

  1. ਬਦਲੋ `Average_Score` ਸਾਡੇ ਆਪਣੇ ਹਿਸਾਬ ਨਾਲ ਕੱਢੇ ਅੰਕ ਨਾਲ

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. ਸਮੀਖਿਆ ਕਾਲਮਾਂ ਦੀ ਪ੍ਰੋਸੈਸਿੰਗ ਕਰੋ

   1. ਹਟਾਓ `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` ਅਤੇ `days_since_review`

   2. ਰੱਖੋ `Reviewer_Score`, `Negative_Review`, ਅਤੇ `Positive_Review` ਜਿਵੇਂ ਹਨ,
     
   3. ਰੱਖੋ `Tags` ਫਿਲਹਾਲ

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. ਸਮੀਖਿਆਕਾਰ ਕਾਲਮਾਂ ਦੀ ਪ੍ਰੋਸੈਸਿੰਗ ਕਰੋ

  1. ਹਟਾਓ `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. ਰੱਖੋ `Reviewer_Nationality`

### ਟੈਗ ਕਾਲਮ

ਇਹ `Tag` ਕਾਲਮ ਸਮੱਸਿਆ ਵਾਲਾ ਹੈ, ਕਿਉਂਕਿ ਇਹ ਇੱਕ ਸੂਚੀ ਹੈ (ਟੈਕਸਟ ਰੂਪ ਵਿੱਚ) ਜੋ ਕਾਲਮ ਵਿੱਚ ਸਟੋਰ ਕੀਤੀ ਗਈ ਹੈ। ਬਦਕਿਸਮਤੀ ਨਾਲ, ਇਸ ਕਾਲਮ ਵਿੱਚ ਉਪ-ਭਾਗਾਂ ਦਾ ਕ੍ਰਮ ਅਤੇ ਗਿਣਤੀ ਹਮੇਸ਼ਾ ਇੱਕੋ ਜਿਹੀ ਨਹੀਂ ਹੁੰਦੀ। ਮਨੁੱਖ ਲਈ ਦਿਲਚਸਪੀ ਵਾਲੇ ਸਹੀ ਵਾਕਾਂਸ਼ ਪਛਾਣਨਾ ਔਖਾ ਹੈ, ਕਿਉਂਕਿ ਇੱਥੇ 515,000 ਕਤਾਰਾਂ ਅਤੇ 1427 ਹੋਟਲ ਹਨ, ਅਤੇ ਹਰ ਹੋਟਲ ਲਈ ਸਮੀਖਿਆਕਾਰਾਂ ਵੱਲੋਂ ਚੁਣੇ ਜਾ ਸਕਣ ਵਾਲੇ ਵਿਕਲਪ ਥੋੜ੍ਹੇ ਵੱਖਰੇ ਹਨ। ਇੱਥੇ NLP ਬਹੁਤ ਕੰਮ ਆਉਂਦਾ ਹੈ। ਤੁਸੀਂ ਟੈਕਸਟ ਨੂੰ ਸਕੈਨ ਕਰਕੇ ਸਭ ਤੋਂ ਆਮ ਵਾਕਾਂਸ਼ ਲੱਭ ਸਕਦੇ ਹੋ ਅਤੇ ਉਨ੍ਹਾਂ ਦੀ ਗਿਣਤੀ ਕਰ ਸਕਦੇ ਹੋ।

ਬਦਕਿਸਮਤੀ ਨਾਲ, ਸਾਨੂੰ ਇਕੱਲੇ ਸ਼ਬਦਾਂ ਵਿੱਚ ਨਹੀਂ, ਸਗੋਂ ਕਈ ਸ਼ਬਦਾਂ ਵਾਲੇ ਵਾਕਾਂਸ਼ਾਂ ਵਿੱਚ ਦਿਲਚਸਪੀ ਹੈ (ਜਿਵੇਂ ਕਿ *ਕਾਰੋਬਾਰੀ ਯਾਤਰਾ*). ਇੰਨੇ ਸਾਰੇ ਡੇਟਾ 'ਤੇ ਕਈ ਸ਼ਬਦਾਂ ਦੀ ਆਵਿਰਤੀ ਵੰਡ ਐਲਗੋਰਿਦਮ ਚਲਾਉਣ ਵਿੱਚ (6762646 ਸ਼ਬਦ) ਬਹੁਤ ਜ਼ਿਆਦਾ ਸਮਾਂ ਲੱਗ ਸਕਦਾ ਹੈ, ਪਰ ਡੇਟਾ ਨੂੰ ਵੇਖੇ ਬਿਨਾਂ ਇਹ ਜ਼ਰੂਰੀ ਖਰਚ ਲੱਗੇਗਾ। ਇੱਥੇ ਖੋਜੀ ਡੇਟਾ ਵਿਸ਼ਲੇਸ਼ਣ ਲਾਭਦਾਇਕ ਹੁੰਦਾ ਹੈ, ਕਿਉਂਕਿ ਤੁਸੀਂ ਟੈਗਾਂ ਦਾ ਨਮੂਨਾ ਦੇਖਿਆ ਹੈ, ਜਿਵੇਂ ਕਿ `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , ਇਸ ਲਈ ਤੁਸੀਂ ਪੁੱਛ ਸਕਦੇ ਹੋ ਕਿ ਕੀ ਕੀਤੀ ਜਾਣ ਵਾਲੀ ਪ੍ਰੋਸੈਸਿੰਗ ਕਾਫ਼ੀ ਘਟਾਈ ਜਾ ਸਕਦੀ ਹੈ। ਖੁਸ਼ਕਿਸਮਤੀ ਨਾਲ, ਇਹ ਸੰਭਵ ਹੈ—ਪਰ ਪਹਿਲਾਂ ਤੁਹਾਨੂੰ ਦਿਲਚਸਪੀ ਵਾਲੇ ਟੈਗ ਪਤਾ ਕਰਨ ਲਈ ਕੁਝ ਕਦਮ ਚੁੱਕਣੇ ਪੈਣਗੇ।

### ਟੈਗਾਂ ਨੂੰ ਫਿਲਟਰ ਕਰਨਾ

ਯਾਦ ਰੱਖੋ ਕਿ ਡੇਟਾਸੈੱਟ ਦਾ ਮਕਸਦ ਭਾਵਨਾ ਅਤੇ ਅਜਿਹੇ ਕਾਲਮ ਜੋੜਨਾ ਹੈ ਜੋ ਤੁਹਾਨੂੰ ਸਭ ਤੋਂ ਵਧੀਆ ਹੋਟਲ ਚੁਣਨ ਵਿੱਚ ਮਦਦ ਕਰਨ (ਆਪਣੇ ਲਈ ਜਾਂ ਸ਼ਾਇਦ ਕਿਸੇ ਅਜਿਹੇ ਗਾਹਕ ਲਈ ਜੋ ਤੁਹਾਨੂੰ ਹੋਟਲ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕਰਨ ਵਾਲਾ ਬੋਟ ਬਣਾਉਣ ਲਈ ਕਹੇ). ਤੁਹਾਨੂੰ ਆਪਣੇ ਆਪ ਤੋਂ ਪੁੱਛਣਾ ਚਾਹੀਦਾ ਹੈ ਕਿ ਅੰਤਿਮ ਡੇਟਾਸੈੱਟ ਵਿੱਚ ਇਹ ਟੈਗ ਲਾਭਦਾਇਕ ਹਨ ਜਾਂ ਨਹੀਂ। ਇਸ ਦੀ ਇੱਕ ਵਿਆਖਿਆ ਇਹ ਹੈ (ਜੇ ਤੁਹਾਨੂੰ ਹੋਰ ਕਾਰਨਾਂ ਕਰਕੇ ਡੇਟਾਸੈੱਟ ਦੀ ਲੋੜ ਹੋਵੇ, ਤਾਂ ਵੱਖਰੇ ਟੈਗ ਸ਼ਾਮਲ ਰਹਿ ਸਕਦੇ ਹਨ/ਚੋਣ ਵਿੱਚੋਂ):

1. ਯਾਤਰਾ ਦੀ ਕਿਸਮ ਸੰਬੰਧਿਤ ਹੈ, ਇਸ ਲਈ ਇਸਨੂੰ ਰੱਖਣਾ ਚਾਹੀਦਾ ਹੈ
2. ਮਹਿਮਾਨਾਂ ਦੇ ਸਮੂਹ ਦੀ ਕਿਸਮ ਮਹੱਤਵਪੂਰਨ ਹੈ, ਇਸ ਲਈ ਇਸਨੂੰ ਰੱਖਣਾ ਚਾਹੀਦਾ ਹੈ
3. ਮਹਿਮਾਨ ਜਿਸ ਕਿਸਮ ਦੇ ਕਮਰੇ, ਸੂਟ ਜਾਂ ਸਟੂਡੀਓ ਵਿੱਚ ਰਿਹਾ, ਉਹ ਗੈਰ-ਸੰਬੰਧਿਤ ਹੈ (ਲਗਭਗ ਸਾਰੇ ਹੋਟਲਾਂ ਵਿੱਚ ਮੂਲ ਰੂਪ ਵਿੱਚ ਇੱਕੋ ਜਿਹੇ ਕਮਰੇ ਹੁੰਦੇ ਹਨ)
4. ਸਮੀਖਿਆ ਭੇਜਣ ਲਈ ਵਰਤਿਆ ਗਿਆ ਡਿਵਾਈਸ ਗੈਰ-ਸੰਬੰਧਿਤ ਹੈ
5. ਸਮੀਖਿਆਕਾਰ ਕਿੰਨੀਆਂ ਰਾਤਾਂ ਰਿਹਾ *ਹੋ ਸਕਦਾ ਹੈ* ਸੰਬੰਧਿਤ ਹੋਵੇ, ਜੇ ਤੁਸੀਂ ਲੰਬੇ ਠਹਿਰਾਅ ਨੂੰ ਇਸ ਗੱਲ ਨਾਲ ਜੋੜੋ ਕਿ ਉਨ੍ਹਾਂ ਨੂੰ ਹੋਟਲ ਵਧੇਰੇ ਪਸੰਦ ਆਇਆ, ਪਰ ਇਹ ਥੋੜ੍ਹੀ ਖਿੱਚੀ ਹੋਈ ਗੱਲ ਹੈ ਅਤੇ ਸ਼ਾਇਦ ਗੈਰ-ਸੰਬੰਧਿਤ ਹੈ

ਸੰਖੇਪ ਵਿੱਚ, **ਦੋ ਕਿਸਮਾਂ ਦੇ ਟੈਗ ਰੱਖੋ ਅਤੇ ਬਾਕੀ ਹਟਾ ਦਿਓ**.

ਪਹਿਲਾਂ, ਟੈਗਾਂ ਦੀ ਗਿਣਤੀ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਉਨ੍ਹਾਂ ਨੂੰ ਬਿਹਤਰ ਫਾਰਮੈਟ ਵਿੱਚ ਲਿਆਉਣਾ ਚਾਹੀਦਾ ਹੈ; ਇਸਦਾ ਮਤਲਬ ਹੈ ਵਰਗ ਬਰੈਕਟਾਂ ਅਤੇ ਹਵਾਲਾ-ਚਿੰਨ੍ਹਾਂ ਨੂੰ ਹਟਾਉਣਾ। ਇਹ ਕਈ ਤਰੀਕਿਆਂ ਨਾਲ ਕੀਤਾ ਜਾ ਸਕਦਾ ਹੈ, ਪਰ ਸਭ ਤੋਂ ਤੇਜ਼ ਤਰੀਕਾ ਚੁਣੋ, ਕਿਉਂਕਿ ਬਹੁਤ ਸਾਰਾ ਡੇਟਾ ਪ੍ਰੋਸੈਸ ਕਰਨ ਵਿੱਚ ਲੰਮਾ ਸਮਾਂ ਲੱਗ ਸਕਦਾ ਹੈ। ਖੁਸ਼ਕਿਸਮਤੀ ਨਾਲ, pandas ਵਿੱਚ ਇਹਨਾਂ ਵਿੱਚੋਂ ਹਰ ਕਦਮ ਕਰਨ ਦਾ ਆਸਾਨ ਤਰੀਕਾ ਹੈ।

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

ਹਰ ਟੈਗ ਕੁਝ ਇਸ ਤਰ੍ਹਾਂ ਬਣ ਜਾਂਦਾ ਹੈ: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

ਅੱਗੇ ਇੱਕ ਸਮੱਸਿਆ ਸਾਹਮਣੇ ਆਉਂਦੀ ਹੈ। ਕੁਝ ਸਮੀਖਿਆਵਾਂ ਜਾਂ ਕਤਾਰਾਂ ਵਿੱਚ 5 ਕਾਲਮ ਹਨ, ਕੁਝ ਵਿੱਚ 3 ਅਤੇ ਕੁਝ ਵਿੱਚ 6। ਇਹ ਡੇਟਾਸੈੱਟ ਬਣਾਉਣ ਦੇ ਤਰੀਕੇ ਦਾ ਨਤੀਜਾ ਹੈ ਅਤੇ ਇਸਨੂੰ ਠੀਕ ਕਰਨਾ ਔਖਾ ਹੈ। ਤੁਹਾਨੂੰ ਹਰ ਵਾਕਾਂਸ਼ ਦੀ ਆਵਿਰਤੀ ਗਿਣਨੀ ਹੈ, ਪਰ ਹਰ ਸਮੀਖਿਆ ਵਿੱਚ ਉਹ ਵੱਖਰੇ ਕ੍ਰਮ ਵਿੱਚ ਹਨ; ਇਸ ਕਰਕੇ ਗਿਣਤੀ ਗਲਤ ਹੋ ਸਕਦੀ ਹੈ ਅਤੇ ਕਿਸੇ ਹੋਟਲ ਨੂੰ ਉਹ ਟੈਗ ਨਹੀਂ ਮਿਲ ਸਕਦਾ ਜਿਸਦਾ ਉਹ ਹੱਕਦਾਰ ਸੀ।

ਇਸ ਦੀ ਬਜਾਏ ਤੁਸੀਂ ਵੱਖਰੇ ਕ੍ਰਮ ਨੂੰ ਆਪਣੇ ਫਾਇਦੇ ਲਈ ਵਰਤੋਗੇ, ਕਿਉਂਕਿ ਹਰ ਟੈਗ ਕਈ ਸ਼ਬਦਾਂ ਦਾ ਹੈ ਅਤੇ ਕੌਮੇ ਨਾਲ ਵੱਖ ਕੀਤਾ ਗਿਆ ਹੈ! ਇਹ ਕਰਨ ਦਾ ਸਭ ਤੋਂ ਸੌਖਾ ਤਰੀਕਾ ਹੈ 6 ਅਸਥਾਈ ਕਾਲਮ ਬਣਾਉਣਾ ਅਤੇ ਹਰ ਟੈਗ ਨੂੰ ਟੈਗ ਵਿੱਚ ਉਸਦੇ ਕ੍ਰਮ ਨਾਲ ਸੰਬੰਧਿਤ ਕਾਲਮ ਵਿੱਚ ਰੱਖਣਾ। ਫਿਰ ਤੁਸੀਂ 6 ਕਾਲਮਾਂ ਨੂੰ ਜੋੜ ਕੇ ਇੱਕ ਵੱਡਾ ਕਾਲਮ ਬਣਾ ਸਕਦੇ ਹੋ ਅਤੇ ਉਸ ਕਾਲਮ 'ਤੇ `value_counts()` ਵਿਧੀ ਚਲਾ ਸਕਦੇ ਹੋ। ਨਤੀਜਾ ਛਾਪਣ 'ਤੇ ਤੁਹਾਨੂੰ 2428 ਵਿਲੱਖਣ ਟੈਗ ਦਿਸਣਗੇ। ਇੱਥੇ ਇੱਕ ਛੋਟਾ ਜਿਹਾ ਨਮੂਨਾ ਹੈ:

| ਟੈਗ                            | ਗਿਣਤੀ  |
| ------------------------------ | ------ |
| ਮਨੋਰੰਜਨ ਯਾਤਰਾ                   | 417778 |
| ਮੋਬਾਈਲ ਡਿਵਾਈਸ ਤੋਂ ਭੇਜਿਆ | 307640 |
| ਜੋੜਾ                         | 252294 |
| 1 ਰਾਤ ਠਹਿਰੇ                 | 193645 |
| 2 ਰਾਤਾਂ ਠਹਿਰੇ                | 133937 |
| ਇਕੱਲਾ ਯਾਤਰੀ                  | 108545 |
| 3 ਰਾਤਾਂ ਠਹਿਰੇ                | 95821  |
| ਕਾਰੋਬਾਰੀ ਯਾਤਰਾ                  | 82939  |
| ਸਮੂਹ                          | 65392  |
| ਛੋਟੇ ਬੱਚਿਆਂ ਵਾਲਾ ਪਰਿਵਾਰ     | 61015  |
| 4 ਰਾਤਾਂ ਠਹਿਰੇ                | 47817  |
| ਡਬਲ ਕਮਰਾ                    | 35207  |
| ਮਿਆਰੀ ਡਬਲ ਕਮਰਾ           | 32248  |
| ਸੁਪੀਰੀਅਰ ਡਬਲ ਕਮਰਾ           | 31393  |
| ਵੱਡੇ ਬੱਚਿਆਂ ਵਾਲਾ ਪਰਿਵਾਰ     | 26349  |
| ਡਿਲਕਸ ਡਬਲ ਕਮਰਾ             | 24823  |
| ਡਬਲ ਜਾਂ ਟਵਿਨ ਕਮਰਾ            | 22393  |
| 5 ਰਾਤਾਂ ਠਹਿਰੇ                | 20845  |
| ਮਿਆਰੀ ਡਬਲ ਜਾਂ ਟਵਿਨ ਕਮਰਾ   | 17483  |
| ਕਲਾਸਿਕ ਡਬਲ ਕਮਰਾ            | 16989  |
| ਸੁਪੀਰੀਅਰ ਡਬਲ ਜਾਂ ਟਵਿਨ ਕਮਰਾ   | 13570  |
| 2 ਕਮਰੇ                        | 12393  |

ਕੁਝ ਆਮ ਟੈਗ, ਜਿਵੇਂ `Submitted from a mobile device` ਸਾਡੇ ਕਿਸੇ ਕੰਮ ਦੇ ਨਹੀਂ ਹਨ, ਇਸ ਲਈ ਵਾਕਾਂਸ਼ਾਂ ਦੀ ਗਿਣਤੀ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਉਨ੍ਹਾਂ ਨੂੰ ਹਟਾਉਣਾ ਸਮਝਦਾਰੀ ਹੋ ਸਕਦੀ ਹੈ; ਪਰ ਇਹ ਕੰਮ ਇੰਨੀ ਤੇਜ਼ੀ ਨਾਲ ਹੁੰਦਾ ਹੈ ਕਿ ਤੁਸੀਂ ਉਨ੍ਹਾਂ ਨੂੰ ਰਹਿਣ ਦੇ ਕੇ ਨਜ਼ਰਅੰਦਾਜ਼ ਵੀ ਕਰ ਸਕਦੇ ਹੋ।

### ਠਹਿਰਨ ਦੀ ਮਿਆਦ ਵਾਲੇ ਟੈਗ ਹਟਾਉਣਾ

ਇਹਨਾਂ ਟੈਗਾਂ ਨੂੰ ਹਟਾਉਣਾ ਪਹਿਲਾ ਕਦਮ ਹੈ; ਇਸ ਨਾਲ ਵਿਚਾਰੇ ਜਾਣ ਵਾਲੇ ਟੈਗਾਂ ਦੀ ਕੁੱਲ ਗਿਣਤੀ ਥੋੜ੍ਹੀ ਘਟ ਜਾਂਦੀ ਹੈ। ਧਿਆਨ ਦਿਓ ਕਿ ਤੁਸੀਂ ਉਨ੍ਹਾਂ ਨੂੰ ਡੇਟਾਸੈੱਟ ਵਿੱਚੋਂ ਨਹੀਂ ਹਟਾ ਰਹੇ, ਸਿਰਫ਼ ਗਿਣਤੀ ਲਈ ਮੁੱਲਾਂ ਵਜੋਂ ਉਨ੍ਹਾਂ ਨੂੰ ਵਿਚਾਰਨਾ ਛੱਡ ਰਹੇ ਹੋ/ਸਮੀਖਿਆਵਾਂ ਦੇ ਡੇਟਾਸੈੱਟ ਵਿੱਚ ਰੱਖੋ।

| ਠਹਿਰਨ ਦੀ ਮਿਆਦ   | ਗਿਣਤੀ  |
| ---------------- | ------ |
| 1 ਰਾਤ ਠਹਿਰੇ   | 193645 |
| 2 ਰਾਤਾਂ ਠਹਿਰੇ | 133937 |
| 3 ਰਾਤਾਂ ਠਹਿਰੇ  | 95821  |
| 4 ਰਾਤਾਂ ਠਹਿਰੇ | 47817  |
| 5 ਰਾਤਾਂ ਠਹਿਰੇ  | 20845  |
| 6 ਰਾਤਾਂ ਠਹਿਰੇ | 9776   |
| 7 ਰਾਤਾਂ ਠਹਿਰੇ  | 7399   |
| 8 ਰਾਤਾਂ ਠਹਿਰੇ | 2502   |
| 9 ਰਾਤਾਂ ਠਹਿਰੇ  | 1293   |
| ...              | ...    |

ਕਮਰਿਆਂ, ਸੂਟਾਂ, ਸਟੂਡੀਓਆਂ, ਅਪਾਰਟਮੈਂਟਾਂ ਆਦਿ ਦੀਆਂ ਬਹੁਤ ਕਿਸਮਾਂ ਹਨ। ਇਨ੍ਹਾਂ ਸਭ ਦਾ ਮਤਲਬ ਲਗਭਗ ਇੱਕੋ ਜਿਹਾ ਹੈ ਅਤੇ ਇਹ ਤੁਹਾਡੇ ਲਈ ਸੰਬੰਧਿਤ ਨਹੀਂ ਹਨ, ਇਸ ਲਈ ਇਨ੍ਹਾਂ ਨੂੰ ਵਿਚਾਰ ਵਿੱਚੋਂ ਹਟਾ ਦਿਓ।

| ਕਮਰੇ ਦੀ ਕਿਸਮ                  | ਗਿਣਤੀ |
| ----------------------------- | ----- |
| ਡਬਲ ਕਮਰਾ                   | 35207 |
| ਮਿਆਰੀ ਡਬਲ ਕਮਰਾ         | 32248 |
| ਸੁਪੀਰੀਅਰ ਡਬਲ ਕਮਰਾ          | 31393 |
| ਡਿਲਕਸ ਡਬਲ ਕਮਰਾ           | 24823 |
| ਡਬਲ ਜਾਂ ਟਵਿਨ ਕਮਰਾ           | 22393 |
| ਮਿਆਰੀ ਡਬਲ ਜਾਂ ਟਵਿਨ ਕਮਰਾ | 17483 |
| ਕਲਾਸਿਕ ਡਬਲ ਕਮਰਾ           | 16989 |
| ਸੁਪੀਰੀਅਰ ਡਬਲ ਜਾਂ ਟਵਿਨ ਕਮਰਾ | 13570 |

ਅੰਤ ਵਿੱਚ, ਅਤੇ ਇਹ ਖੁਸ਼ੀ ਦੀ ਗੱਲ ਹੈ (ਕਿਉਂਕਿ ਇਸ ਲਈ ਬਹੁਤ ਘੱਟ ਪ੍ਰੋਸੈਸਿੰਗ ਦੀ ਲੋੜ ਪਈ), ਤੁਹਾਡੇ ਕੋਲ ਹੇਠ ਲਿਖੇ *ਲਾਭਦਾਇਕ* ਟੈਗ ਬਚਣਗੇ:

| ਟੈਗ                                           | ਗਿਣਤੀ  |
| --------------------------------------------- | ------ |
| ਮਨੋਰੰਜਨ ਯਾਤਰਾ                                  | 417778 |
| ਜੋੜਾ                                        | 252294 |
| ਇਕੱਲਾ ਯਾਤਰੀ                                | 108545 |
| ਕਾਰੋਬਾਰੀ ਯਾਤਰਾ                                 | 82939  |
| ਸਮੂਹ (ਦੋਸਤਾਂ ਨਾਲ ਯਾਤਰਾ ਕਰਨ ਵਾਲਿਆਂ ਨਾਲ ਮਿਲਾਇਆ ਹੋਇਆ) | 67535  |
| ਛੋਟੇ ਬੱਚਿਆਂ ਵਾਲਾ ਪਰਿਵਾਰ                    | 61015  |
| ਵੱਡੇ ਬੱਚਿਆਂ ਵਾਲਾ ਪਰਿਵਾਰ                   | 26349  |
| ਪਾਲਤੂ ਜਾਨਵਰ ਨਾਲ                                   | 1405   |

ਤੁਸੀਂ ਦਲੀਲ ਦੇ ਸਕਦੇ ਹੋ ਕਿ `Travellers with friends` ਦਾ ਮਤਲਬ ਵੀ ਇਹੀ ਹੈ ਜੋ `Group` ਘੱਟੋ-ਘੱਟ ਲਗਭਗ, ਅਤੇ ਉੱਪਰ ਦਿੱਤੇ ਅਨੁਸਾਰ ਦੋਵਾਂ ਨੂੰ ਮਿਲਾਉਣਾ ਠੀਕ ਹੋਵੇਗਾ। ਸਹੀ ਟੈਗਾਂ ਦੀ ਪਛਾਣ ਕਰਨ ਲਈ ਕੋਡ ਇੱਥੇ ਹੈ [Tags ਨੋਟਬੁੱਕ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

ਆਖਰੀ ਕਦਮ ਇਹਨਾਂ ਵਿੱਚੋਂ ਹਰ ਟੈਗ ਲਈ ਨਵੇਂ ਕਾਲਮ ਬਣਾਉਣਾ ਹੈ। ਫਿਰ, ਹਰ ਸਮੀਖਿਆ ਕਤਾਰ ਲਈ, ਜੇ `Tag` ਕਾਲਮ ਨਵੇਂ ਕਾਲਮਾਂ ਵਿੱਚੋਂ ਕਿਸੇ ਇੱਕ ਨਾਲ ਮੇਲ ਖਾਂਦਾ ਹੈ ਤਾਂ 1 ਜੋੜੋ, ਨਹੀਂ ਤਾਂ 0 ਜੋੜੋ। ਅੰਤਿਮ ਨਤੀਜਾ ਇਹ ਹੋਵੇਗਾ ਕਿ ਕਿੰਨੇ ਸਮੀਖਿਆਕਾਰਾਂ ਨੇ ਇਹ ਹੋਟਲ ਚੁਣਿਆ (ਕੁੱਲ ਮਿਲਾ ਕੇ) ਮਿਸਾਲ ਵਜੋਂ, ਕਾਰੋਬਾਰੀ ਯਾਤਰਾ ਜਾਂ ਮਨੋਰੰਜਨ ਲਈ, ਜਾਂ ਪਾਲਤੂ ਜਾਨਵਰ ਨਾਲ ਲਿਜਾਣ ਲਈ; ਹੋਟਲ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕਰਦੇ ਸਮੇਂ ਇਹ ਲਾਭਦਾਇਕ ਜਾਣਕਾਰੀ ਹੈ।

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

### ਆਪਣੀ ਫਾਈਲ ਸੰਭਾਲੋ

ਅੰਤ ਵਿੱਚ, ਡੇਟਾਸੈੱਟ ਨੂੰ ਇਸ ਦੀ ਮੌਜੂਦਾ ਹਾਲਤ ਵਿੱਚ ਨਵੇਂ ਨਾਮ ਨਾਲ ਸੰਭਾਲੋ।

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ ਕਾਰਵਾਈਆਂ

ਇਸ ਆਖਰੀ ਭਾਗ ਵਿੱਚ, ਤੁਸੀਂ ਸਮੀਖਿਆ ਕਾਲਮਾਂ 'ਤੇ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ ਲਾਗੂ ਕਰੋਗੇ ਅਤੇ ਨਤੀਜਿਆਂ ਨੂੰ ਇੱਕ ਡੇਟਾਸੈੱਟ ਵਿੱਚ ਸੰਭਾਲੋਗੇ।

## ਅਭਿਆਸ: ਫਿਲਟਰ ਕੀਤਾ ਡੇਟਾ ਲੋਡ ਕਰਨਾ ਅਤੇ ਸੰਭਾਲਣਾ

ਧਿਆਨ ਦਿਓ ਕਿ ਹੁਣ ਤੁਸੀਂ ਪਿਛਲੇ ਭਾਗ ਵਿੱਚ ਸੰਭਾਲਿਆ ਫਿਲਟਰ ਕੀਤਾ ਡੇਟਾਸੈੱਟ ਲੋਡ ਕਰ ਰਹੇ ਹੋ, **ਨਾ ਕਿ** ਮੂਲ ਡੇਟਾਸੈੱਟ।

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

### ਸਟਾਪ ਸ਼ਬਦ ਹਟਾਉਣਾ

ਜੇ ਤੁਸੀਂ ਨਕਾਰਾਤਮਕ ਅਤੇ ਸਕਾਰਾਤਮਕ ਸਮੀਖਿਆ ਕਾਲਮਾਂ 'ਤੇ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ ਚਲਾਉਂਦੇ ਹੋ, ਤਾਂ ਇਸ ਵਿੱਚ ਲੰਮਾ ਸਮਾਂ ਲੱਗ ਸਕਦਾ ਹੈ। ਤੇਜ਼ CPU ਵਾਲੇ ਇੱਕ ਸ਼ਕਤੀਸ਼ਾਲੀ ਟੈਸਟ ਲੈਪਟਾਪ 'ਤੇ ਜਾਂਚ ਕਰਨ 'ਤੇ, ਵਰਤੀ ਗਈ ਭਾਵਨਾ ਲਾਇਬ੍ਰੇਰੀ ਅਨੁਸਾਰ 12–14 ਮਿੰਟ ਲੱਗੇ। ਇਹ (ਕਾਫ਼ੀ) ਲੰਮਾ ਸਮਾਂ ਹੈ, ਇਸ ਲਈ ਇਹ ਜਾਂਚਣਾ ਵਾਜਬ ਹੈ ਕਿ ਕੀ ਇਸਨੂੰ ਤੇਜ਼ ਕੀਤਾ ਜਾ ਸਕਦਾ ਹੈ। 

ਸਟਾਪ ਸ਼ਬਦ—ਅਰਥਾਤ ਆਮ ਅੰਗਰੇਜ਼ੀ ਸ਼ਬਦ ਜੋ ਵਾਕ ਦੀ ਭਾਵਨਾ ਨਹੀਂ ਬਦਲਦੇ—ਹਟਾਉਣਾ ਪਹਿਲਾ ਕਦਮ ਹੈ। ਇਨ੍ਹਾਂ ਨੂੰ ਹਟਾਉਣ ਨਾਲ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ ਤੇਜ਼ ਚੱਲਣਾ ਚਾਹੀਦਾ ਹੈ, ਪਰ ਇਸਦੀ ਸ਼ੁੱਧਤਾ ਘਟਣੀ ਨਹੀਂ ਚਾਹੀਦੀ (ਕਿਉਂਕਿ ਸਟਾਪ ਸ਼ਬਦ ਭਾਵਨਾ 'ਤੇ ਅਸਰ ਨਹੀਂ ਪਾਉਂਦੇ, ਪਰ ਵਿਸ਼ਲੇਸ਼ਣ ਨੂੰ ਹੌਲਾ ਕਰਦੇ ਹਨ). 

ਸਭ ਤੋਂ ਲੰਮੀ ਨਕਾਰਾਤਮਕ ਸਮੀਖਿਆ 395 ਸ਼ਬਦਾਂ ਦੀ ਸੀ, ਪਰ ਸਟਾਪ ਸ਼ਬਦ ਹਟਾਉਣ ਤੋਂ ਬਾਅਦ ਇਹ 195 ਸ਼ਬਦਾਂ ਦੀ ਰਹਿ ਗਈ।

ਸਟਾਪ ਸ਼ਬਦ ਹਟਾਉਣਾ ਤੇਜ਼ ਕਾਰਵਾਈ ਵੀ ਹੈ: 515,000 ਕਤਾਰਾਂ ਵਿੱਚੋਂ 2 ਸਮੀਖਿਆ ਕਾਲਮਾਂ ਦੇ ਸਟਾਪ ਸ਼ਬਦ ਟੈਸਟ ਡਿਵਾਈਸ 'ਤੇ 3.3 ਸਕਿੰਟਾਂ ਵਿੱਚ ਹਟਾਏ ਗਏ। ਤੁਹਾਡੇ ਡਿਵਾਈਸ ਦੀ CPU ਗਤੀ, RAM, SSD ਹੋਣ ਜਾਂ ਨਾ ਹੋਣ ਅਤੇ ਹੋਰ ਕਾਰਕਾਂ ਦੇ ਆਧਾਰ 'ਤੇ ਇਸ ਵਿੱਚ ਥੋੜ੍ਹਾ ਘੱਟ ਜਾਂ ਵੱਧ ਸਮਾਂ ਲੱਗ ਸਕਦਾ ਹੈ। ਇਹ ਕਾਰਵਾਈ ਇੰਨੀ ਛੋਟੀ ਹੈ ਕਿ ਜੇ ਇਸ ਨਾਲ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ ਦਾ ਸਮਾਂ ਘਟਦਾ ਹੈ, ਤਾਂ ਇਸਨੂੰ ਕਰਨਾ ਲਾਭਦਾਇਕ ਹੈ।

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

### ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ ਕਰਨਾ

ਹੁਣ ਤੁਹਾਨੂੰ ਨਕਾਰਾਤਮਕ ਅਤੇ ਸਕਾਰਾਤਮਕ, ਦੋਵੇਂ ਸਮੀਖਿਆ ਕਾਲਮਾਂ ਲਈ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ ਦੀ ਗਣਨਾ ਕਰਕੇ ਨਤੀਜਾ 2 ਨਵੇਂ ਕਾਲਮਾਂ ਵਿੱਚ ਰੱਖਣਾ ਚਾਹੀਦਾ ਹੈ। ਭਾਵਨਾ ਦੀ ਜਾਂਚ ਇਸਨੂੰ ਉਸੇ ਸਮੀਖਿਆ ਲਈ ਸਮੀਖਿਆਕਾਰ ਦੇ ਅੰਕ ਨਾਲ ਤੁਲਨਾ ਕਰਕੇ ਕੀਤੀ ਜਾਵੇਗੀ। ਉਦਾਹਰਨ ਲਈ, ਜੇ ਵਿਸ਼ਲੇਸ਼ਣ ਇਹ ਮੰਨੇ ਕਿ ਨਕਾਰਾਤਮਕ ਸਮੀਖਿਆ ਦੀ ਭਾਵਨਾ 1 ਹੈ (ਬਹੁਤ ਹੀ ਸਕਾਰਾਤਮਕ ਭਾਵਨਾ) ਅਤੇ ਸਕਾਰਾਤਮਕ ਸਮੀਖਿਆ ਦੀ ਭਾਵਨਾ ਵੀ 1 ਹੋਵੇ, ਪਰ ਸਮੀਖਿਆਕਾਰ ਨੇ ਹੋਟਲ ਨੂੰ ਸਭ ਤੋਂ ਘੱਟ ਸੰਭਵ ਅੰਕ ਦਿੱਤਾ ਹੋਵੇ, ਤਾਂ ਜਾਂ ਤਾਂ ਸਮੀਖਿਆ ਦਾ ਟੈਕਸਟ ਅੰਕ ਨਾਲ ਮੇਲ ਨਹੀਂ ਖਾਂਦਾ, ਜਾਂ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਕ ਭਾਵਨਾ ਨੂੰ ਸਹੀ ਤਰ੍ਹਾਂ ਪਛਾਣ ਨਹੀਂ ਸਕਿਆ। ਤੁਹਾਨੂੰ ਕੁਝ ਭਾਵਨਾ ਅੰਕ ਪੂਰੀ ਤਰ੍ਹਾਂ ਗਲਤ ਹੋਣ ਦੀ ਉਮੀਦ ਰੱਖਣੀ ਚਾਹੀਦੀ ਹੈ, ਅਤੇ ਅਕਸਰ ਇਸਦਾ ਕਾਰਨ ਸਮਝਿਆ ਜਾ ਸਕਦਾ ਹੈ। ਉਦਾਹਰਨ ਲਈ, ਸਮੀਖਿਆ ਬਹੁਤ ਵਿਅੰਗਾਤਮਕ ਹੋ ਸਕਦੀ ਹੈ: "ਬੇਸ਼ੱਕ, ਬਿਨਾਂ ਹੀਟਿੰਗ ਵਾਲੇ ਕਮਰੇ ਵਿੱਚ ਸੌਣਾ ਮੈਨੂੰ ਬਹੁਤ ਪਸੰਦ ਆਇਆ"; ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਕ ਇਸਨੂੰ ਸਕਾਰਾਤਮਕ ਸਮਝ ਸਕਦਾ ਹੈ, ਭਾਵੇਂ ਇਸਨੂੰ ਪੜ੍ਹਦਾ ਮਨੁੱਖ ਜਾਣ ਲਵੇ ਕਿ ਇਹ ਵਿਅੰਗ ਹੈ। 

NLTK ਸਿੱਖਣ ਲਈ ਵੱਖ-ਵੱਖ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਕ ਦਿੰਦਾ ਹੈ; ਤੁਸੀਂ ਉਨ੍ਹਾਂ ਦੀ ਥਾਂ ਹੋਰ ਵਿਸ਼ਲੇਸ਼ਕ ਵਰਤ ਕੇ ਦੇਖ ਸਕਦੇ ਹੋ ਕਿ ਭਾਵਨਾ ਵੱਧ ਜਾਂ ਘੱਟ ਸਹੀ ਹੈ। ਇੱਥੇ VADER ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਣ ਵਰਤਿਆ ਗਿਆ ਹੈ।

> Hutto, C.J. ਅਤੇ Gilbert, E.E. (2014). VADER: ਸੋਸ਼ਲ ਮੀਡੀਆ ਦੇ ਪਾਠ ਦੇ ਭਾਵ-ਵਿਸ਼ਲੇਸ਼ਣ ਲਈ ਇੱਕ ਸੰਖੇਪ ਨਿਯਮ-ਆਧਾਰਿਤ ਮਾਡਲ। ਵੈਬਲੌਗ ਅਤੇ ਸੋਸ਼ਲ ਮੀਡੀਆ ਬਾਰੇ ਅੱਠਵੀਂ ਅੰਤਰਰਾਸ਼ਟਰੀ ਕਾਨਫਰੰਸ (ICWSM-14). ਐਨ ਆਰਬਰ, ਮਿਸ਼ੀਗਨ, ਜੂਨ 2014।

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

ਜਦੋਂ ਤੁਸੀਂ ਆਪਣੇ ਪ੍ਰੋਗਰਾਮ ਵਿੱਚ ਅੱਗੇ ਚੱਲ ਕੇ ਭਾਵਨਾ ਦੀ ਗਣਨਾ ਕਰਨ ਲਈ ਤਿਆਰ ਹੋਵੋ, ਤਾਂ ਇਸਨੂੰ ਹਰ ਸਮੀਖਿਆ 'ਤੇ ਇਸ ਤਰ੍ਹਾਂ ਲਾਗੂ ਕਰ ਸਕਦੇ ਹੋ:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

ਮੇਰੇ ਕੰਪਿਊਟਰ 'ਤੇ ਇਸ ਵਿੱਚ ਲਗਭਗ 120 ਸਕਿੰਟ ਲੱਗਦੇ ਹਨ, ਪਰ ਹਰ ਕੰਪਿਊਟਰ 'ਤੇ ਸਮਾਂ ਵੱਖਰਾ ਹੋ ਸਕਦਾ ਹੈ। ਜੇ ਤੁਸੀਂ ਨਤੀਜੇ ਪ੍ਰਿੰਟ ਕਰਨਾ ਅਤੇ ਦੇਖਣਾ ਚਾਹੁੰਦੇ ਹੋ ਕਿ ਭਾਵਨਾ ਸਮੀਖਿਆ ਨਾਲ ਮੇਲ ਖਾਂਦੀ ਹੈ ਜਾਂ ਨਹੀਂ:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

ਚੁਣੌਤੀ ਵਿੱਚ ਇਸਦੀ ਵਰਤੋਂ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਫ਼ਾਈਲ ਨਾਲ ਕਰਨ ਵਾਲਾ ਆਖ਼ਰੀ ਕੰਮ ਇਸਨੂੰ ਸੇਵ ਕਰਨਾ ਹੈ! ਤੁਹਾਨੂੰ ਆਪਣੇ ਸਾਰੇ ਨਵੇਂ ਕਾਲਮਾਂ ਨੂੰ ਮੁੜ ਕ੍ਰਮ ਵਿੱਚ ਲਾਉਣ ਬਾਰੇ ਵੀ ਸੋਚਣਾ ਚਾਹੀਦਾ ਹੈ, ਤਾਂ ਜੋ ਉਹਨਾਂ ਨਾਲ ਕੰਮ ਕਰਨਾ ਆਸਾਨ ਹੋਵੇ (ਕਿਸੇ ਮਨੁੱਖ ਲਈ—ਇਹ ਸਿਰਫ਼ ਦਿੱਖ-ਸਬੰਧੀ ਤਬਦੀਲੀ ਹੈ).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

ਤੁਹਾਨੂੰ ਇਸ ਲਈ ਪੂਰਾ ਕੋਡ ਚਲਾਉਣਾ ਚਾਹੀਦਾ ਹੈ [ਵਿਸ਼ਲੇਸ਼ਣ ਨੋਟਬੁੱਕ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (ਚਲਾਉਣ ਤੋਂ ਬਾਅਦ [ਤੁਹਾਡੀ ਫਿਲਟਰਿੰਗ ਨੋਟਬੁੱਕ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ਤਿਆਰ ਕਰਨ ਲਈ Hotel_Reviews_Filtered.csv ਫ਼ਾਈਲ).

ਦੁਹਰਾਉਣ ਲਈ, ਕਦਮ ਇਹ ਹਨ:

1. ਮੂਲ ਡੇਟਾਸੈੱਟ ਫ਼ਾਈਲ **Hotel_Reviews.csv** ਦੀ ਪੜਚੋਲ ਪਿਛਲੇ ਪਾਠ ਵਿੱਚ ਇਸ ਨਾਲ ਕੀਤੀ ਜਾਂਦੀ ਹੈ [ਐਕਸਪਲੋਰਰ ਨੋਟਬੁੱਕ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv ਨੂੰ ਫਿਲਟਰ ਕੀਤਾ ਜਾਂਦਾ ਹੈ [ਫਿਲਟਰਿੰਗ ਨੋਟਬੁੱਕ ਦੁਆਰਾ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ਜਿਸ ਤੋਂ ਬਣਦੀ ਹੈ **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv ਨੂੰ ਪ੍ਰੋਸੈਸ ਕੀਤਾ ਜਾਂਦਾ ਹੈ [ਭਾਵਨਾ-ਵਿਸ਼ਲੇਸ਼ਣ ਨੋਟਬੁੱਕ ਦੁਆਰਾ](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) ਜਿਸ ਤੋਂ ਬਣਦੀ ਹੈ **Hotel_Reviews_NLP.csv**
4. ਵਰਤੋ Hotel_Reviews_NLPਹੇਠਾਂ ਦਿੱਤੀ NLP ਚੁਣੌਤੀ ਵਿੱਚ .csv

### ਸਿੱਟਾ

ਜਦੋਂ ਤੁਸੀਂ ਸ਼ੁਰੂਆਤ ਕੀਤੀ ਸੀ, ਤਾਂ ਤੁਹਾਡੇ ਕੋਲ ਕਾਲਮਾਂ ਅਤੇ ਡੇਟਾ ਵਾਲਾ ਇੱਕ ਡੇਟਾਸੈੱਟ ਸੀ, ਪਰ ਇਸਦੇ ਸਾਰੇ ਹਿੱਸਿਆਂ ਦੀ ਪੁਸ਼ਟੀ ਜਾਂ ਵਰਤੋਂ ਨਹੀਂ ਕੀਤੀ ਜਾ ਸਕਦੀ ਸੀ। ਤੁਸੀਂ ਡੇਟਾ ਦੀ ਪੜਚੋਲ ਕੀਤੀ, ਉਹ ਚੀਜ਼ਾਂ ਹਟਾਈਆਂ ਜਿਨ੍ਹਾਂ ਦੀ ਤੁਹਾਨੂੰ ਲੋੜ ਨਹੀਂ ਸੀ, ਟੈਗਾਂ ਨੂੰ ਲਾਭਦਾਇਕ ਰੂਪ ਵਿੱਚ ਬਦਲਿਆ, ਆਪਣੇ ਔਸਤਾਂ ਦੀ ਗਣਨਾ ਕੀਤੀ, ਭਾਵਨਾ ਨਾਲ ਸਬੰਧਤ ਕੁਝ ਕਾਲਮ ਜੋੜੇ ਅਤੇ ਉਮੀਦ ਹੈ ਕਿ ਕੁਦਰਤੀ ਭਾਸ਼ਾ ਦੇ ਪਾਠ ਨੂੰ ਪ੍ਰੋਸੈਸ ਕਰਨ ਬਾਰੇ ਕੁਝ ਦਿਲਚਸਪ ਗੱਲਾਂ ਸਿੱਖੀਆਂ।

## [ਲੈਕਚਰ ਤੋਂ ਬਾਅਦ ਦੀ ਪ੍ਰਸ਼ਨਾਵਲੀ](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## ਚੁਣੌਤੀ

ਹੁਣ ਜਦੋਂ ਤੁਹਾਡੇ ਡੇਟਾਸੈੱਟ ਦਾ ਭਾਵਨਾ ਲਈ ਵਿਸ਼ਲੇਸ਼ਣ ਹੋ ਗਿਆ ਹੈ, ਤਾਂ ਦੇਖੋ ਕਿ ਕੀ ਤੁਸੀਂ ਇਸ ਪਾਠਕ੍ਰਮ ਵਿੱਚ ਸਿੱਖੀਆਂ ਰਣਨੀਤੀਆਂ ਵਰਤ ਸਕਦੇ ਹੋ (ਸ਼ਾਇਦ ਕਲੱਸਟਰਿੰਗ?) ਭਾਵਨਾ ਨਾਲ ਜੁੜੇ ਰੁਝਾਨ ਪਛਾਣਨ ਲਈ। 

## ਸਮੀਖਿਆ ਅਤੇ ਸਵੈ-ਅਧਿਐਨ

ਕਰੋ [ਇਹ Learn ਮੌਡੀਊਲ](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) ਪਾਠ ਵਿੱਚ ਭਾਵਨਾ ਬਾਰੇ ਹੋਰ ਜਾਣਨ ਅਤੇ ਇਸਦੀ ਪੜਚੋਲ ਕਰਨ ਲਈ ਵੱਖ-ਵੱਖ ਔਜ਼ਾਰ ਵਰਤਣ ਲਈ।
## ਅਸਾਈਨਮੈਂਟ 

[ਕੋਈ ਹੋਰ ਡੇਟਾਸੈੱਟ ਅਜ਼ਮਾਓ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->