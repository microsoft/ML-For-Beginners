# ಹೋಟೆಲ್ ವಿಮರ್ಶೆಗಳ ಭಾವನೆ ವಿಶ್ಲೇಷಣೆ

ಈಗ ನೀವು ಡೇಟಾಸೆಟ್ ಅನ್ನು ವಿವರವಾಗಿ ಪರಿಶೀಲಿಸಿದ್ದೀರಿ, ಕಾಲಮ್‌ಗಳನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ ನಂತರ ಹೋಟೆಲ್‌ಗಳ ಕುರಿತು ಹೊಸ ಒಳನೋಟಗಳನ್ನು ಪಡೆಯಲು ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ NLP ತಂತ್ರಗಳನ್ನು ಬಳಸುವ ಸಮಯ ಬಂದಿದೆ.

## [ಉಪನ್ಯಾಸ ಪೂರ್ವ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### ಫಿಲ್ಟರಿಂಗ್ ಮತ್ತು ಭಾವನೆ ವಿಶ್ಲೇಷಣೆ ಕಾರ್ಯಾಚರಣೆಗಳು

ನೀವು ಗಮನಿಸಿರಬಹುದಾದಂತೆ, ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ ಕೆಲವು ಸಮಸ್ಯೆಗಳಿವೆ. ಕೆಲವು ಕಾಲಮ್‌ಗಳು ಉಪಯೋಗವಿಲ್ಲದ ಮಾಹಿತಿಯಿಂದ ತುಂಬಿವೆ, ಇನ್ನು ಕೆಲವು ತಪ್ಪಾಗಿರುವಂತೆ ಕಾಣುತ್ತವೆ. ಅವು ಸರಿಯಾಗಿದ್ದರೂ, ಅವುಗಳನ್ನು ಹೇಗೆ ಲೆಕ್ಕ ಹಾಕಲಾಗಿದೆ ಎಂಬುದು ಸ್ಪಷ್ಟವಿಲ್ಲ ಮತ್ತು ನಿಮ್ಮ ಸ್ವಂತ ಲೆಕ್ಕಾಚಾರಗಳಿಂದ ಉತ್ತರಗಳನ್ನು ಸ್ವತಂತ್ರವಾಗಿ ಪರಿಶೀಲಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ.

## ಅಭ್ಯಾಸ: ಇನ್ನಷ್ಟು ಡೇಟಾ ಸಂಸ್ಕರಣೆ

ಡೇಟಾವನ್ನು ಇನ್ನೂ ಸ್ವಲ್ಪ ಸ್ವಚ್ಛಗೊಳಿಸಿ. ನಂತರ ಉಪಯುಕ್ತವಾಗುವ ಕಾಲಮ್‌ಗಳನ್ನು ಸೇರಿಸಿ, ಇತರ ಕಾಲಮ್‌ಗಳಲ್ಲಿನ ಮೌಲ್ಯಗಳನ್ನು ಬದಲಿಸಿ ಮತ್ತು ಕೆಲವು ಕಾಲಮ್‌ಗಳನ್ನು ಸಂಪೂರ್ಣವಾಗಿ ತೆಗೆದುಹಾಕಿ.

1. ಆರಂಭಿಕ ಕಾಲಮ್ ಸಂಸ್ಕರಣೆ

   1. ತೆಗೆದುಹಾಕಿ `lat` ಮತ್ತು `lng`

   2. ಬದಲಿಸಿ `Hotel_Address` ಮೌಲ್ಯಗಳನ್ನು ಈ ಕೆಳಗಿನ ಮೌಲ್ಯಗಳಿಂದ (ವಿಳಾಸದಲ್ಲಿ ನಗರದ ಹೆಸರು ಮತ್ತು ದೇಶದ ಹೆಸರು ಒಂದೇ ರೀತಿಯಲ್ಲಿ ಇದ್ದರೆ, ಅದನ್ನು ಕೇವಲ ನಗರ ಮತ್ತು ದೇಶಕ್ಕೆ ಬದಲಿಸಿ).

      ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿರುವ ಏಕೈಕ ನಗರಗಳು ಮತ್ತು ದೇಶಗಳು ಇವು:

      ಆಮ್ಸ್ಟರ್‌ಡ್ಯಾಮ್, ನೆದರ್‌ಲ್ಯಾಂಡ್ಸ್

      ಬಾರ್ಸಿಲೋನಾ, ಸ್ಪೇನ್

      ಲಂಡನ್, ಯುನೈಟೆಡ್ ಕಿಂಗ್‌ಡಮ್

      ಮಿಲನ್, ಇಟಲಿ

      ಪ್ಯಾರಿಸ್, ಫ್ರಾನ್ಸ್

      ವಿಯೆನ್ನಾ, ಆಸ್ಟ್ರಿಯಾ 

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

      ಈಗ ನೀವು ದೇಶದ ಮಟ್ಟದ ಡೇಟಾವನ್ನು ಪ್ರಶ್ನಿಸಬಹುದು:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | ಆಮ್ಸ್ಟರ್‌ಡ್ಯಾಮ್, ನೆದರ್‌ಲ್ಯಾಂಡ್ಸ್ |    105     |
      | ಬಾರ್ಸಿಲೋನಾ, ಸ್ಪೇನ್       |    211     |
      | ಲಂಡನ್, ಯುನೈಟೆಡ್ ಕಿಂಗ್‌ಡಮ್ |    400     |
      | ಮಿಲನ್, ಇಟಲಿ           |    162     |
      | ಪ್ಯಾರಿಸ್, ಫ್ರಾನ್ಸ್          |    458     |
      | ವಿಯೆನ್ನಾ, ಆಸ್ಟ್ರಿಯಾ        |    158     |

2. ಹೋಟೆಲ್‌ನ ಮೆಟಾ-ವಿಮರ್ಶೆ ಕಾಲಮ್‌ಗಳನ್ನು ಸಂಸ್ಕರಿಸಿ

  1. ತೆಗೆದುಹಾಕಿ `Additional_Number_of_Scoring`

  1. ಬದಲಿಸಿ `Total_Number_of_Reviews` ಆ ಹೋಟೆಲ್‌ಗಾಗಿ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿರುವ ವಿಮರ್ಶೆಗಳ ಒಟ್ಟು ಸಂಖ್ಯೆಯಿಂದ 

  1. ಬದಲಿಸಿ `Average_Score` ನಾವೇ ಲೆಕ್ಕ ಹಾಕಿದ ಅಂಕದಿಂದ

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. ವಿಮರ್ಶೆ ಕಾಲಮ್‌ಗಳನ್ನು ಸಂಸ್ಕರಿಸಿ

   1. ತೆಗೆದುಹಾಕಿ `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` ಮತ್ತು `days_since_review`

   2. ಉಳಿಸಿಕೊಳ್ಳಿ `Reviewer_Score`, `Negative_Review`, ಮತ್ತು `Positive_Review` ಅವುಗಳನ್ನು ಹಾಗೆಯೇ,
     
   3. ಉಳಿಸಿಕೊಳ್ಳಿ `Tags` ಸದ್ಯಕ್ಕೆ

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. ವಿಮರ್ಶಕರ ಕಾಲಮ್‌ಗಳನ್ನು ಸಂಸ್ಕರಿಸಿ

  1. ತೆಗೆದುಹಾಕಿ `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. ಉಳಿಸಿಕೊಳ್ಳಿ `Reviewer_Nationality`

### ಟ್ಯಾಗ್ ಕಾಲಮ್‌ಗಳು

ಈ `Tag` ಕಾಲಮ್ ಸಮಸ್ಯಾತ್ಮಕವಾಗಿದೆ, ಏಕೆಂದರೆ ಅದು (ಪಠ್ಯ ರೂಪದಲ್ಲಿರುವ) ಪಟ್ಟಿಯಾಗಿದೆ. ದುರದೃಷ್ಟವಶಾತ್, ಈ ಕಾಲಮ್‌ನಲ್ಲಿನ ಉಪವಿಭಾಗಗಳ ಕ್ರಮ ಮತ್ತು ಸಂಖ್ಯೆ ಯಾವಾಗಲೂ ಒಂದೇ ಆಗಿರುವುದಿಲ್ಲ. ಆಸಕ್ತಿದಾಯಕವಾದ ಸರಿಯಾದ ಪದಗುಚ್ಛಗಳನ್ನು ಗುರುತಿಸುವುದು ಮಾನವನಿಗೆ ಕಷ್ಟ, ಏಕೆಂದರೆ 515,000 ಸಾಲುಗಳು ಮತ್ತು 1427 ಹೋಟೆಲ್‌ಗಳಿವೆ; ಪ್ರತಿಯೊಂದರಲ್ಲೂ ವಿಮರ್ಶಕರು ಆಯ್ಕೆಮಾಡಬಹುದಾದ ಆಯ್ಕೆಗಳು ಸ್ವಲ್ಪ ವಿಭಿನ್ನವಾಗಿವೆ. ಇಲ್ಲಿಯೇ NLP ತನ್ನ ಸಾಮರ್ಥ್ಯವನ್ನು ತೋರಿಸುತ್ತದೆ. ನೀವು ಪಠ್ಯವನ್ನು ಪರಿಶೀಲಿಸಿ ಅತ್ಯಂತ ಸಾಮಾನ್ಯ ಪದಗುಚ್ಛಗಳನ್ನು ಕಂಡುಹಿಡಿದು ಅವುಗಳನ್ನು ಎಣಿಸಬಹುದು.

ದುರದೃಷ್ಟವಶಾತ್, ನಮಗೆ ಒಂದೊಂದು ಪದಗಳಲ್ಲಿ ಆಸಕ್ತಿಯಿಲ್ಲ; ಬಹುಪದಗಳ ಪದಗುಚ್ಛಗಳಲ್ಲಿ ಆಸಕ್ತಿಯಿದೆ (ಉದಾ. *ವ್ಯವಹಾರ ಪ್ರಯಾಣ*). ಇಷ್ಟು ಡೇಟಾದಲ್ಲಿ ಬಹುಪದ ಆವರ್ತನ ವಿತರಣೆಯ ಅಲ್ಗಾರಿದಮ್ ಅನ್ನು ಚಲಾಯಿಸಲು (6,762,646 ಪದಗಳು) ಅಸಾಧಾರಣವಾಗಿ ಹೆಚ್ಚು ಸಮಯ ತೆಗೆದುಕೊಳ್ಳಬಹುದು. ಆದರೆ ಡೇಟಾವನ್ನು ನೋಡದಿದ್ದರೆ, ಅದು ಅಗತ್ಯ ವೆಚ್ಚವೆಂದು ತೋರುತ್ತದೆ. ಇಲ್ಲಿ ಪರಿಶೋಧನಾತ್ಮಕ ಡೇಟಾ ವಿಶ್ಲೇಷಣೆ ಉಪಯುಕ್ತವಾಗುತ್ತದೆ, ಏಕೆಂದರೆ ನೀವು ಈಗಾಗಲೇ ಈ ರೀತಿಯ ಟ್ಯಾಗ್‌ಗಳ ಮಾದರಿಯನ್ನು ನೋಡಿದ್ದೀರಿ `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , ಹೀಗಾಗಿ ಮಾಡಬೇಕಾದ ಸಂಸ್ಕರಣೆಯನ್ನು ಬಹಳಷ್ಟು ಕಡಿಮೆ ಮಾಡಲು ಸಾಧ್ಯವೇ ಎಂದು ಪರಿಶೀಲಿಸಬಹುದು. ಅದೃಷ್ಟವಶಾತ್, ಸಾಧ್ಯವಿದೆ; ಆದರೆ ಮೊದಲು ಆಸಕ್ತಿದಾಯಕ ಟ್ಯಾಗ್‌ಗಳನ್ನು ಗುರುತಿಸಲು ಕೆಲವು ಹಂತಗಳನ್ನು ಅನುಸರಿಸಬೇಕು.

### ಟ್ಯಾಗ್‌ಗಳನ್ನು ಫಿಲ್ಟರ್ ಮಾಡುವುದು

ಡೇಟಾಸೆಟ್‌ನ ಉದ್ದೇಶ ಭಾವನೆ ಮತ್ತು ಅತ್ಯುತ್ತಮ ಹೋಟೆಲ್ ಆಯ್ಕೆಮಾಡಲು ನೆರವಾಗುವ ಕಾಲಮ್‌ಗಳನ್ನು ಸೇರಿಸುವುದು ಎಂಬುದನ್ನು ನೆನಪಿಡಿ (ನಿಮಗಾಗಿ ಅಥವಾ ಹೋಟೆಲ್ ಶಿಫಾರಸು ಬಾಟ್ ಮಾಡಲು ನಿಮ್ಮನ್ನು ಕೇಳಿರುವ ಗ್ರಾಹಕರಿಗಾಗಿ). ಅಂತಿಮ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ ಟ್ಯಾಗ್‌ಗಳು ಉಪಯುಕ್ತವೇ ಅಲ್ಲವೇ ಎಂದು ನೀವೇ ಕೇಳಿಕೊಳ್ಳಬೇಕು. ಇದಕ್ಕೆ ಒಂದು ವ್ಯಾಖ್ಯಾನ ಇಲ್ಲಿದೆ (ಇತರ ಉದ್ದೇಶಗಳಿಗಾಗಿ ಡೇಟಾಸೆಟ್ ಅಗತ್ಯವಿದ್ದರೆ, ಬೇರೆ ಟ್ಯಾಗ್‌ಗಳನ್ನು ಉಳಿಸಿಕೊಳ್ಳಬಹುದು/ಆಯ್ಕೆಯಿಂದ ಹೊರಗಿಡಬಹುದು):

1. ಪ್ರಯಾಣದ ಪ್ರಕಾರ ಪ್ರಸ್ತುತವಾಗಿದೆ, ಅದನ್ನು ಉಳಿಸಿಕೊಳ್ಳಬೇಕು
2. ಅತಿಥಿ ಗುಂಪಿನ ಪ್ರಕಾರ ಮುಖ್ಯವಾಗಿದೆ, ಅದನ್ನು ಉಳಿಸಿಕೊಳ್ಳಬೇಕು
3. ಅತಿಥಿ ತಂಗಿದ್ದ ಕೋಣೆ, ಸೂಟ್ ಅಥವಾ ಸ್ಟುಡಿಯೊದ ಪ್ರಕಾರ ಅಪ್ರಸ್ತುತವಾಗಿದೆ (ಎಲ್ಲ ಹೋಟೆಲ್‌ಗಳಲ್ಲೂ ಮೂಲತಃ ಒಂದೇ ರೀತಿಯ ಕೋಣೆಗಳಿವೆ)
4. ವಿಮರ್ಶೆಯನ್ನು ಸಲ್ಲಿಸಿದ ಸಾಧನ ಅಪ್ರಸ್ತುತವಾಗಿದೆ
5. ವಿಮರ್ಶಕರು ತಂಗಿದ್ದ ರಾತ್ರಿಗಳ ಸಂಖ್ಯೆ *ಆಗಬಹುದು* ದೀರ್ಘಕಾಲ ತಂಗಿರುವುದನ್ನು ಅವರು ಹೋಟೆಲ್ ಅನ್ನು ಹೆಚ್ಚು ಇಷ್ಟಪಟ್ಟಿದ್ದಾರೆ ಎಂಬುದಕ್ಕೆ ಸಂಬಂಧಿಸಬಹುದು, ಆದರೆ ಅದು ಸ್ವಲ್ಪ ಅತಿರೇಕದ ಊಹೆ; ಬಹುಶಃ ಅಪ್ರಸ್ತುತವೂ ಹೌದು

ಸಂಕ್ಷಿಪ್ತವಾಗಿ, **ಎರಡು ಬಗೆಯ ಟ್ಯಾಗ್‌ಗಳನ್ನು ಉಳಿಸಿಕೊಂಡು ಉಳಿದವುಗಳನ್ನು ತೆಗೆದುಹಾಕಿ**.

ಮೊದಲು, ಟ್ಯಾಗ್‌ಗಳು ಉತ್ತಮ ಸ್ವರೂಪದಲ್ಲಿರುವವರೆಗೆ ಅವುಗಳನ್ನು ಎಣಿಸಲು ಬಯಸುವುದಿಲ್ಲ; ಆದ್ದರಿಂದ ಚೌಕ ಆವರಣ ಚಿಹ್ನೆಗಳು ಮತ್ತು ಉದ್ಧರಣ ಚಿಹ್ನೆಗಳನ್ನು ತೆಗೆದುಹಾಕಬೇಕು. ಇದನ್ನು ಹಲವು ರೀತಿಯಲ್ಲಿ ಮಾಡಬಹುದು, ಆದರೆ ಹೆಚ್ಚು ಡೇಟಾವನ್ನು ಸಂಸ್ಕರಿಸಲು ಬಹಳ ಸಮಯ ಬೇಕಾಗಬಹುದಾದ್ದರಿಂದ ವೇಗವಾದ ವಿಧಾನವನ್ನು ಆಯ್ಕೆಮಾಡಬೇಕು. ಅದೃಷ್ಟವಶಾತ್, ಈ ಪ್ರತಿಯೊಂದು ಹಂತವನ್ನು ಸುಲಭವಾಗಿ ಮಾಡಲು pandas ನಲ್ಲಿ ಸರಳ ವಿಧಾನವಿದೆ.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

ಪ್ರತಿಯೊಂದು ಟ್ಯಾಗ್ ಹೀಗಾಗುತ್ತದೆ: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

ಮುಂದೆ ಒಂದು ಸಮಸ್ಯೆ ಕಾಣಿಸುತ್ತದೆ. ಕೆಲವು ವಿಮರ್ಶೆಗಳು ಅಥವಾ ಸಾಲುಗಳಲ್ಲಿ 5 ಕಾಲಮ್‌ಗಳಿವೆ, ಕೆಲವುಗಳಲ್ಲಿ 3, ಮತ್ತೆ ಕೆಲವುಗಳಲ್ಲಿ 6. ಇದು ಡೇಟಾಸೆಟ್ ರಚಿಸಿದ ರೀತಿಯ ಪರಿಣಾಮವಾಗಿದ್ದು ಸರಿಪಡಿಸುವುದು ಕಷ್ಟ. ಪ್ರತಿಯೊಂದು ಪದಗುಚ್ಛದ ಆವರ್ತನವನ್ನು ಎಣಿಸಬೇಕು, ಆದರೆ ಪ್ರತಿಯೊಂದು ವಿಮರ್ಶೆಯಲ್ಲೂ ಅವು ಬೇರೆ ಬೇರೆ ಕ್ರಮದಲ್ಲಿವೆ; ಹೀಗಾಗಿ ಎಣಿಕೆ ತಪ್ಪಾಗಬಹುದು ಮತ್ತು ಹೋಟೆಲ್‌ಗೆ ಸಲ್ಲಬೇಕಾದ ಟ್ಯಾಗ್ ಅದಕ್ಕೆ ಸೇರದೇ ಹೋಗಬಹುದು.

ಬದಲಾಗಿ, ವಿಭಿನ್ನ ಕ್ರಮವನ್ನು ನಮ್ಮ ಅನುಕೂಲಕ್ಕೆ ಬಳಸಿಕೊಳ್ಳುತ್ತೀರಿ, ಏಕೆಂದರೆ ಪ್ರತಿಯೊಂದು ಟ್ಯಾಗ್ ಬಹುಪದವಾಗಿದ್ದು ಅಲ್ಪವಿರಾಮದಿಂದಲೂ ಪ್ರತ್ಯೇಕಿಸಲ್ಪಟ್ಟಿದೆ! ಇದನ್ನು ಮಾಡಲು ಅತ್ಯಂತ ಸರಳ ವಿಧಾನವೆಂದರೆ, ಟ್ಯಾಗ್‌ಗಳ ಕ್ರಮಕ್ಕೆ ಅನುಗುಣವಾಗಿ ಪ್ರತಿಯೊಂದು ಟ್ಯಾಗ್ ಅನ್ನು ಸೇರಿಸಲು 6 ತಾತ್ಕಾಲಿಕ ಕಾಲಮ್‌ಗಳನ್ನು ರಚಿಸುವುದು. ನಂತರ ಆ 6 ಕಾಲಮ್‌ಗಳನ್ನು ಒಂದೇ ದೊಡ್ಡ ಕಾಲಮ್‌ಗೆ ವಿಲೀನಗೊಳಿಸಿ, ಫಲಿತಾಂಶದ ಕಾಲಮ್‌ನಲ್ಲಿ `value_counts()` ವಿಧಾನವನ್ನು ಚಲಾಯಿಸಬಹುದು. ಅದನ್ನು ಮುದ್ರಿಸಿದಾಗ, 2428 ವಿಶಿಷ್ಟ ಟ್ಯಾಗ್‌ಗಳಿರುವುದು ಕಾಣುತ್ತದೆ. ಅವುಗಳಲ್ಲಿ ಒಂದು ಸಣ್ಣ ಮಾದರಿ ಇಲ್ಲಿದೆ:

| ಟ್ಯಾಗ್                            | ಎಣಿಕೆ  |
| ------------------------------ | ------ |
| ವಿಹಾರ ಪ್ರಯಾಣ                   | 417778 |
| ಮೊಬೈಲ್ ಸಾಧನದಿಂದ ಸಲ್ಲಿಸಲಾಗಿದೆ | 307640 |
| ದಂಪತಿ                         | 252294 |
| 1 ರಾತ್ರಿ ತಂಗಿದ್ದರು                 | 193645 |
| 2 ರಾತ್ರಿ ತಂಗಿದ್ದರು                | 133937 |
| ಏಕಾಂಗಿ ಪ್ರಯಾಣಿಕ                  | 108545 |
| 3 ರಾತ್ರಿ ತಂಗಿದ್ದರು                | 95821  |
| ವ್ಯವಹಾರ ಪ್ರಯಾಣ                  | 82939  |
| ಗುಂಪು                          | 65392  |
| ಚಿಕ್ಕ ಮಕ್ಕಳಿರುವ ಕುಟುಂಬ     | 61015  |
| 4 ರಾತ್ರಿ ತಂಗಿದ್ದರು                | 47817  |
| ಡಬಲ್ ಕೋಣೆ                    | 35207  |
| ಸ್ಟ್ಯಾಂಡರ್ಡ್ ಡಬಲ್ ಕೋಣೆ           | 32248  |
| ಸುಪೀರಿಯರ್ ಡಬಲ್ ಕೋಣೆ           | 31393  |
| ದೊಡ್ಡ ಮಕ್ಕಳಿರುವ ಕುಟುಂಬ     | 26349  |
| ಡೆಲಕ್ಸ್ ಡಬಲ್ ಕೋಣೆ             | 24823  |
| ಡಬಲ್ ಅಥವಾ ಟ್ವಿನ್ ಕೋಣೆ            | 22393  |
| 5 ರಾತ್ರಿ ತಂಗಿದ್ದರು                | 20845  |
| ಸ್ಟ್ಯಾಂಡರ್ಡ್ ಡಬಲ್ ಅಥವಾ ಟ್ವಿನ್ ಕೋಣೆ   | 17483  |
| ಕ್ಲಾಸಿಕ್ ಡಬಲ್ ಕೋಣೆ            | 16989  |
| ಸುಪೀರಿಯರ್ ಡಬಲ್ ಅಥವಾ ಟ್ವಿನ್ ಕೋಣೆ   | 13570  |
| 2 ಕೋಣೆಗಳು                        | 12393  |

ಕೆಲವು ಸಾಮಾನ್ಯ ಟ್ಯಾಗ್‌ಗಳಾದ `Submitted from a mobile device` ನಮಗೆ ಯಾವುದೇ ಪ್ರಯೋಜನವಿಲ್ಲ; ಆದ್ದರಿಂದ ಪದಗುಚ್ಛಗಳ ಸಂಭವವನ್ನು ಎಣಿಸುವ ಮೊದಲು ಅವುಗಳನ್ನು ತೆಗೆದುಹಾಕುವುದು ಒಳ್ಳೆಯದು. ಆದರೆ ಈ ಕಾರ್ಯಾಚರಣೆ ಬಹಳ ವೇಗವಾದುದರಿಂದ, ಅವುಗಳನ್ನು ಹಾಗೆಯೇ ಬಿಟ್ಟು ನಿರ್ಲಕ್ಷಿಸಬಹುದು.

### ತಂಗುವ ಅವಧಿಯ ಟ್ಯಾಗ್‌ಗಳನ್ನು ತೆಗೆದುಹಾಕುವುದು

ಈ ಟ್ಯಾಗ್‌ಗಳನ್ನು ತೆಗೆದುಹಾಕುವುದು ಮೊದಲ ಹಂತ; ಇದು ಪರಿಗಣಿಸಬೇಕಾದ ಒಟ್ಟು ಟ್ಯಾಗ್‌ಗಳ ಸಂಖ್ಯೆಯನ್ನು ಸ್ವಲ್ಪ ಕಡಿಮೆ ಮಾಡುತ್ತದೆ. ಅವುಗಳನ್ನು ಡೇಟಾಸೆಟ್‌ನಿಂದ ತೆಗೆದುಹಾಕುವುದಿಲ್ಲ; ಎಣಿಸಬೇಕಾದ ಮೌಲ್ಯಗಳೆಂದು ಪರಿಗಣಿಸುವುದರಿಂದ ಮಾತ್ರ ಹೊರಗಿಡುತ್ತೀರಿ ಎಂಬುದನ್ನು ಗಮನಿಸಿ/ವಿಮರ್ಶೆಗಳ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ ಉಳಿಸಿಕೊಳ್ಳಿ.

| ತಂಗುವ ಅವಧಿ   | ಎಣಿಕೆ  |
| ---------------- | ------ |
| 1 ರಾತ್ರಿ ತಂಗಿದ್ದರು   | 193645 |
| 2 ರಾತ್ರಿ ತಂಗಿದ್ದರು | 133937 |
| 3 ರಾತ್ರಿ ತಂಗಿದ್ದರು  | 95821  |
| 4 ರಾತ್ರಿ ತಂಗಿದ್ದರು | 47817  |
| 5 ರಾತ್ರಿ ತಂಗಿದ್ದರು  | 20845  |
| 6 ರಾತ್ರಿ ತಂಗಿದ್ದರು | 9776   |
| 7 ರಾತ್ರಿ ತಂಗಿದ್ದರು  | 7399   |
| 8 ರಾತ್ರಿ ತಂಗಿದ್ದರು | 2502   |
| 9 ರಾತ್ರಿ ತಂಗಿದ್ದರು  | 1293   |
| ...              | ...    |

ಕೋಣೆಗಳು, ಸೂಟ್‌ಗಳು, ಸ್ಟುಡಿಯೊಗಳು, ಅಪಾರ್ಟ್‌ಮೆಂಟ್‌ಗಳು ಇತ್ಯಾದಿಗಳಲ್ಲಿ ಅಪಾರ ವೈವಿಧ್ಯವಿದೆ. ಇವೆಲ್ಲವೂ ಹೆಚ್ಚುಕಡಿಮೆ ಒಂದೇ ಅರ್ಥವನ್ನು ನೀಡುತ್ತವೆ ಮತ್ತು ನಿಮಗೆ ಸಂಬಂಧವಿಲ್ಲ; ಆದ್ದರಿಂದ ಪರಿಗಣನೆಯಿಂದ ಅವುಗಳನ್ನು ತೆಗೆದುಹಾಕಿ.

| ಕೋಣೆಯ ಪ್ರಕಾರ                  | ಎಣಿಕೆ |
| ----------------------------- | ----- |
| ಡಬಲ್ ಕೋಣೆ                   | 35207 |
| ಸ್ಟ್ಯಾಂಡರ್ಡ್ ಡಬಲ್ ಕೋಣೆ         | 32248 |
| ಸುಪೀರಿಯರ್ ಡಬಲ್ ಕೋಣೆ          | 31393 |
| ಡೆಲಕ್ಸ್ ಡಬಲ್ ಕೋಣೆ           | 24823 |
| ಡಬಲ್ ಅಥವಾ ಟ್ವಿನ್ ಕೋಣೆ           | 22393 |
| ಸ್ಟ್ಯಾಂಡರ್ಡ್ ಡಬಲ್ ಅಥವಾ ಟ್ವಿನ್ ಕೋಣೆ | 17483 |
| ಕ್ಲಾಸಿಕ್ ಡಬಲ್ ಕೋಣೆ           | 16989 |
| ಸುಪೀರಿಯರ್ ಡಬಲ್ ಅಥವಾ ಟ್ವಿನ್ ಕೋಣೆ | 13570 |

ಕೊನೆಗೆ, ಇದು ಸಂತೋಷದ ಸಂಗತಿ (ಏಕೆಂದರೆ ಇದಕ್ಕೆ ಹೆಚ್ಚು ಸಂಸ್ಕರಣೆ ಬೇಕಾಗಲಿಲ್ಲ), ನಿಮಗೆ ಕೆಳಗಿನವುಗಳು ಉಳಿಯುತ್ತವೆ *ಉಪಯುಕ್ತ* ಟ್ಯಾಗ್‌ಗಳು:

| ಟ್ಯಾಗ್                                           | ಎಣಿಕೆ  |
| --------------------------------------------- | ------ |
| ವಿಹಾರ ಪ್ರಯಾಣ                                  | 417778 |
| ದಂಪತಿ                                        | 252294 |
| ಏಕಾಂಗಿ ಪ್ರಯಾಣಿಕ                                | 108545 |
| ವ್ಯವಹಾರ ಪ್ರಯಾಣ                                 | 82939  |
| ಗುಂಪು (ಸ್ನೇಹಿತರೊಂದಿಗೆ ಪ್ರಯಾಣಿಸುವವರು ಎಂಬುದರೊಂದಿಗೆ ಸೇರಿಸಿದಾಗ) | 67535  |
| ಚಿಕ್ಕ ಮಕ್ಕಳಿರುವ ಕುಟುಂಬ                    | 61015  |
| ದೊಡ್ಡ ಮಕ್ಕಳಿರುವ ಕುಟುಂಬ                   | 26349  |
| ಸಾಕುಪ್ರಾಣಿಯೊಂದಿಗೆ                                   | 1405   |

ನೀವು ವಾದಿಸಬಹುದು, `Travellers with friends` ಇದು ಅದೇ ಎಂದು `Group` ಹೆಚ್ಚುಕಡಿಮೆ, ಮತ್ತು ಮೇಲಿನಂತೆ ಇವೆರಡನ್ನು ಸೇರಿಸುವುದು ಸಮಂಜಸ. ಸರಿಯಾದ ಟ್ಯಾಗ್‌ಗಳನ್ನು ಗುರುತಿಸುವ ಕೋಡ್ ಇಲ್ಲಿದೆ [Tags notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

ಕೊನೆಯ ಹಂತವೆಂದರೆ ಈ ಪ್ರತಿಯೊಂದು ಟ್ಯಾಗ್‌ಗಾಗಿ ಹೊಸ ಕಾಲಮ್‌ಗಳನ್ನು ರಚಿಸುವುದು. ನಂತರ, ಪ್ರತಿಯೊಂದು ವಿಮರ್ಶೆಯ ಸಾಲಿಗೂ, `Tag` ಕಾಲಮ್ ಹೊಸ ಕಾಲಮ್‌ಗಳಲ್ಲಿ ಒಂದಕ್ಕೆ ಹೊಂದಿಕೆಯಾದರೆ 1 ಸೇರಿಸಿ; ಇಲ್ಲದಿದ್ದರೆ 0 ಸೇರಿಸಿ. ಇದರ ಫಲಿತಾಂಶವಾಗಿ, ಎಷ್ಟು ವಿಮರ್ಶಕರು ಈ ಹೋಟೆಲ್ ಅನ್ನು ಆಯ್ಕೆಮಾಡಿದ್ದಾರೆ ಎಂಬ ಎಣಿಕೆ ಸಿಗುತ್ತದೆ (ಒಟ್ಟಾರೆಯಾಗಿ) ಉದಾಹರಣೆಗೆ, ವ್ಯವಹಾರ ಪ್ರಯಾಣಕ್ಕೆ ಹೋಲಿಸಿದರೆ ವಿರಾಮ ಪ್ರಯಾಣಕ್ಕಾಗಿ ಅಥವಾ ಸಾಕುಪ್ರಾಣಿಯನ್ನು ಕರೆದುಕೊಂಡು ಹೋಗಲು; ಹೋಟೆಲ್ ಶಿಫಾರಸು ಮಾಡುವಾಗ ಇದು ಉಪಯುಕ್ತ ಮಾಹಿತಿ.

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

### ನಿಮ್ಮ ಫೈಲ್ ಉಳಿಸಿ

ಕೊನೆಗೆ, ಈಗಿನ ಡೇಟಾಸೆಟ್ ಅನ್ನು ಹೊಸ ಹೆಸರಿನಲ್ಲಿ ಉಳಿಸಿ.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## ಭಾವನೆ ವಿಶ್ಲೇಷಣೆ ಕಾರ್ಯಾಚರಣೆಗಳು

ಈ ಅಂತಿಮ ವಿಭಾಗದಲ್ಲಿ, ನೀವು ವಿಮರ್ಶೆ ಕಾಲಮ್‌ಗಳಿಗೆ ಭಾವನೆ ವಿಶ್ಲೇಷಣೆಯನ್ನು ಅನ್ವಯಿಸಿ ಫಲಿತಾಂಶಗಳನ್ನು ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ ಉಳಿಸುತ್ತೀರಿ.

## ಅಭ್ಯಾಸ: ಫಿಲ್ಟರ್ ಮಾಡಿದ ಡೇಟಾವನ್ನು ಲೋಡ್ ಮಾಡಿ ಉಳಿಸಿ

ಹಿಂದಿನ ವಿಭಾಗದಲ್ಲಿ ಉಳಿಸಿದ ಫಿಲ್ಟರ್ ಮಾಡಿದ ಡೇಟಾಸೆಟ್ ಅನ್ನು ಈಗ ಲೋಡ್ ಮಾಡುತ್ತಿದ್ದೀರಿ ಎಂಬುದನ್ನು ಗಮನಿಸಿ, **ಅಲ್ಲ** ಮೂಲ ಡೇಟಾಸೆಟ್ ಅನ್ನು.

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

### ಸ್ಟಾಪ್ ಪದಗಳನ್ನು ತೆಗೆದುಹಾಕುವುದು

ನಕಾರಾತ್ಮಕ ಮತ್ತು ಸಕಾರಾತ್ಮಕ ವಿಮರ್ಶೆ ಕಾಲಮ್‌ಗಳಲ್ಲಿ ಭಾವನೆ ವಿಶ್ಲೇಷಣೆಯನ್ನು ನಡೆಸಿದರೆ, ಬಹಳ ಸಮಯ ತೆಗೆದುಕೊಳ್ಳಬಹುದು. ವೇಗವಾದ CPU ಹೊಂದಿರುವ ಶಕ್ತಿಶಾಲಿ ಪರೀಕ್ಷಾ ಲ್ಯಾಪ್‌ಟಾಪ್‌ನಲ್ಲಿ ಪರೀಕ್ಷಿಸಿದಾಗ, ಬಳಸಿದ ಭಾವನೆ ವಿಶ್ಲೇಷಣಾ ಲೈಬ್ರರಿಯನ್ನು ಅವಲಂಬಿಸಿ 12–14 ನಿಮಿಷಗಳು ಬೇಕಾದವು. ಅದು (ತುಲನಾತ್ಮಕವಾಗಿ) ಹೆಚ್ಚು ಸಮಯವಾದ್ದರಿಂದ, ಅದನ್ನು ವೇಗಗೊಳಿಸಬಹುದೇ ಎಂದು ಪರಿಶೀಲಿಸುವುದು ಸೂಕ್ತ. 

ಸ್ಟಾಪ್ ಪದಗಳನ್ನು, ಅಂದರೆ ವಾಕ್ಯದ ಭಾವನೆಯನ್ನು ಬದಲಿಸದ ಸಾಮಾನ್ಯ ಇಂಗ್ಲಿಷ್ ಪದಗಳನ್ನು ತೆಗೆದುಹಾಕುವುದು ಮೊದಲ ಹಂತ. ಅವುಗಳನ್ನು ತೆಗೆದುಹಾಕುವುದರಿಂದ ಭಾವನೆ ವಿಶ್ಲೇಷಣೆ ವೇಗವಾಗಿ ನಡೆಯಬೇಕು, ಆದರೆ ಅದರ ನಿಖರತೆ ಕಡಿಮೆಯಾಗಬಾರದು (ಏಕೆಂದರೆ ಸ್ಟಾಪ್ ಪದಗಳು ಭಾವನೆಯ ಮೇಲೆ ಪರಿಣಾಮ ಬೀರುವುದಿಲ್ಲ, ಆದರೆ ವಿಶ್ಲೇಷಣೆಯನ್ನು ನಿಧಾನಗೊಳಿಸುತ್ತವೆ). 

ಅತ್ಯಂತ ಉದ್ದವಾದ ನಕಾರಾತ್ಮಕ ವಿಮರ್ಶೆಯಲ್ಲಿ 395 ಪದಗಳಿದ್ದವು; ಆದರೆ ಸ್ಟಾಪ್ ಪದಗಳನ್ನು ತೆಗೆದುಹಾಕಿದ ನಂತರ ಅದು 195 ಪದಗಳಾಯಿತು.

ಸ್ಟಾಪ್ ಪದಗಳನ್ನು ತೆಗೆದುಹಾಕುವ ಕಾರ್ಯಾಚರಣೆಯೂ ವೇಗವಾಗಿದೆ. 515,000 ಸಾಲುಗಳಲ್ಲಿನ 2 ವಿಮರ್ಶೆ ಕಾಲಮ್‌ಗಳಿಂದ ಸ್ಟಾಪ್ ಪದಗಳನ್ನು ತೆಗೆದುಹಾಕಲು ಪರೀಕ್ಷಾ ಸಾಧನದಲ್ಲಿ 3.3 ಸೆಕೆಂಡುಗಳು ಬೇಕಾದವು. ನಿಮ್ಮ ಸಾಧನದ CPU ವೇಗ, RAM, SSD ಇದೆಯೇ ಇಲ್ಲವೇ ಮತ್ತು ಇತರ ಕೆಲವು ಅಂಶಗಳನ್ನು ಅವಲಂಬಿಸಿ ನಿಮಗೆ ಸ್ವಲ್ಪ ಹೆಚ್ಚು ಅಥವಾ ಕಡಿಮೆ ಸಮಯ ಬೇಕಾಗಬಹುದು. ಈ ಕಾರ್ಯಾಚರಣೆಗೆ ತುಲನಾತ್ಮಕವಾಗಿ ಕಡಿಮೆ ಸಮಯ ಬೇಕಾಗುವುದರಿಂದ, ಇದು ಭಾವನೆ ವಿಶ್ಲೇಷಣೆಯ ಸಮಯವನ್ನು ಸುಧಾರಿಸಿದರೆ ಅದನ್ನು ಮಾಡುವುದು ಯೋಗ್ಯ.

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

### ಭಾವನೆ ವಿಶ್ಲೇಷಣೆ ನಡೆಸುವುದು

ಈಗ ನೀವು ನಕಾರಾತ್ಮಕ ಮತ್ತು ಸಕಾರಾತ್ಮಕ ವಿಮರ್ಶೆ ಕಾಲಮ್‌ಗಳೆರಡಕ್ಕೂ ಭಾವನೆ ವಿಶ್ಲೇಷಣೆಯನ್ನು ಲೆಕ್ಕ ಹಾಕಿ, ಫಲಿತಾಂಶವನ್ನು 2 ಹೊಸ ಕಾಲಮ್‌ಗಳಲ್ಲಿ ಸಂಗ್ರಹಿಸಬೇಕು. ಅದೇ ವಿಮರ್ಶೆಗೆ ವಿಮರ್ಶಕರು ನೀಡಿದ ಅಂಕದೊಂದಿಗೆ ಹೋಲಿಸುವುದೇ ಭಾವನೆಯ ಪರೀಕ್ಷೆಯಾಗಿರುತ್ತದೆ. ಉದಾಹರಣೆಗೆ, ನಕಾರಾತ್ಮಕ ವಿಮರ್ಶೆಯ ಭಾವನೆ 1 ಎಂದು ಭಾವನೆ ವಿಶ್ಲೇಷಕ ಗುರುತಿಸಿದರೆ (ಅತ್ಯಂತ ಸಕಾರಾತ್ಮಕ ಭಾವನೆ) ಮತ್ತು ಸಕಾರಾತ್ಮಕ ವಿಮರ್ಶೆಯ ಭಾವನೆ 1 ಆಗಿದ್ದರೂ, ವಿಮರ್ಶಕರು ಹೋಟೆಲ್‌ಗೆ ಸಾಧ್ಯವಾದಷ್ಟು ಕಡಿಮೆ ಅಂಕ ನೀಡಿದ್ದರೆ, ವಿಮರ್ಶೆಯ ಪಠ್ಯವು ಅಂಕಕ್ಕೆ ಹೊಂದುವುದಿಲ್ಲ ಅಥವಾ ಭಾವನೆ ವಿಶ್ಲೇಷಕವು ಭಾವನೆಯನ್ನು ಸರಿಯಾಗಿ ಗುರುತಿಸಿಲ್ಲ ಎಂದರ್ಥ. ಕೆಲವು ಭಾವನೆ ಅಂಕಗಳು ಸಂಪೂರ್ಣ ತಪ್ಪಾಗಿರಬಹುದು ಎಂದು ನಿರೀಕ್ಷಿಸಿ; ಅನೇಕ ಸಂದರ್ಭಗಳಲ್ಲಿ ಅದಕ್ಕೆ ವಿವರಣೆ ಇರುತ್ತದೆ. ಉದಾಹರಣೆಗೆ, ವಿಮರ್ಶೆಯು ತೀವ್ರ ವ್ಯಂಗ್ಯದಿಂದ ಕೂಡಿರಬಹುದು: "ಬಿಸಿ ಇಲ್ಲದ ಕೋಣೆಯಲ್ಲಿ ಮಲಗಿದ್ದು ನನಗೆ ಎಷ್ಟು ಇಷ್ಟವಾಯಿತೆಂದರೆ!" ಭಾವನೆ ವಿಶ್ಲೇಷಕ ಅದನ್ನು ಸಕಾರಾತ್ಮಕ ಭಾವನೆ ಎಂದು ಭಾವಿಸಬಹುದು, ಆದರೆ ಅದನ್ನು ಓದುವ ಮನುಷ್ಯನಿಗೆ ಅದು ವ್ಯಂಗ್ಯವೆಂದು ತಿಳಿಯುತ್ತದೆ. 

ಕಲಿಯಲು NLTK ವಿವಿಧ ಭಾವನೆ ವಿಶ್ಲೇಷಕಗಳನ್ನು ಒದಗಿಸುತ್ತದೆ; ನೀವು ಅವುಗಳನ್ನು ಬದಲಿಸಿ, ಭಾವನೆ ಹೆಚ್ಚುಕಡಿಮೆ ನಿಖರವಾಗಿದೆಯೇ ಎಂದು ನೋಡಬಹುದು. ಇಲ್ಲಿ VADER ಭಾವನೆ ವಿಶ್ಲೇಷಣೆಯನ್ನು ಬಳಸಲಾಗಿದೆ.

> Hutto, C.J. ಮತ್ತು Gilbert, E.E. (2014). ಸಾಮಾಜಿಕ ಮಾಧ್ಯಮದ ಪಠ್ಯದ ಭಾವನೆ ವಿಶ್ಲೇಷಣೆಗಾಗಿ VADER: ಸರಳ ನಿಯಮಾಧಾರಿತ ಮಾದರಿ. ವೆಬ್‌ಲಾಗ್‌ಗಳು ಮತ್ತು ಸಾಮಾಜಿಕ ಮಾಧ್ಯಮದ ಎಂಟನೇ ಅಂತರರಾಷ್ಟ್ರೀಯ ಸಮ್ಮೇಳನ (ICWSM-14). ಆನ್ ಆರ್ಬರ್, MI, ಜೂನ್ 2014.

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

ನಿಮ್ಮ ಪ್ರೋಗ್ರಾಂನಲ್ಲಿ ಮುಂದೆ ಭಾವನೆಯನ್ನು ಲೆಕ್ಕ ಹಾಕಲು ಸಿದ್ಧರಾದಾಗ, ಪ್ರತಿ ವಿಮರ್ಶೆಯ ಮೇಲೂ ಅದನ್ನು ಈ ಕೆಳಗಿನಂತೆ ಅನ್ವಯಿಸಬಹುದು:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

ನನ್ನ ಕಂಪ್ಯೂಟರ್‌ನಲ್ಲಿ ಇದಕ್ಕೆ ಸರಿಸುಮಾರು 120 ಸೆಕೆಂಡುಗಳು ಬೇಕಾಗುತ್ತವೆ, ಆದರೆ ಪ್ರತಿ ಕಂಪ್ಯೂಟರ್‌ನಲ್ಲೂ ಸಮಯ ಬದಲಾಗಬಹುದು. ಫಲಿತಾಂಶಗಳನ್ನು ಮುದ್ರಿಸಿ, ಭಾವನೆಯು ವಿಮರ್ಶೆಗೆ ಹೊಂದಿಕೆಯಾಗುತ್ತದೆಯೇ ಎಂದು ನೋಡಲು ಬಯಸಿದರೆ:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

ಸವಾಲಿನಲ್ಲಿ ಬಳಸುವ ಮೊದಲು, ಫೈಲ್‌ನೊಂದಿಗೆ ಮಾಡಬೇಕಾದ ಕೊನೆಯ ಕೆಲಸವೆಂದರೆ ಅದನ್ನು ಉಳಿಸುವುದು! ನಿಮ್ಮ ಎಲ್ಲಾ ಹೊಸ ಕಾಲಮ್‌ಗಳನ್ನು ಸುಲಭವಾಗಿ ಬಳಸಲು ಅನುಕೂಲವಾಗುವಂತೆ ಮರುಕ್ರಮಗೊಳಿಸುವುದನ್ನೂ ಪರಿಗಣಿಸಿ (ಮಾನವರಿಗೆ, ಇದು ಕೇವಲ ರೂಪಸೌಂದರ್ಯಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಬದಲಾವಣೆ).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

ನೀವು ಇದರ ಸಂಪೂರ್ಣ ಕೋಡ್ ಅನ್ನು ಚಲಾಯಿಸಬೇಕು [ವಿಶ್ಲೇಷಣೆಯ ನೋಟ್‌ಬುಕ್](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (ನೀವು ಚಲಾಯಿಸಿದ ನಂತರ [ನಿಮ್ಮ ಫಿಲ್ಟರಿಂಗ್ ನೋಟ್‌ಬುಕ್](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ರಚಿಸಲು Hotel_Reviews_Filtered.csv ಫೈಲ್).

ಮರುಪರಿಶೀಲಿಸಲು, ಹಂತಗಳು ಹೀಗಿವೆ:

1. ಮೂಲ ಡೇಟಾಸೆಟ್ ಫೈಲ್ **Hotel_Reviews.csv** ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ ಪರಿಶೋಧಕ ನೋಟ್‌ಬುಕ್ ಮೂಲಕ ಪರಿಶೀಲಿಸಲಾಗಿದೆ [ಪರಿಶೋಧಕ ನೋಟ್‌ಬುಕ್](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv ಅನ್ನು ಇದರಿಂದ ಫಿಲ್ಟರ್ ಮಾಡಲಾಗಿದೆ [ಫಿಲ್ಟರಿಂಗ್ ನೋಟ್‌ಬುಕ್](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ಇದರಿಂದ ಸೃಷ್ಟಿಯಾದ **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv ಅನ್ನು ಇದರಿಂದ ಸಂಸ್ಕರಿಸಲಾಗಿದೆ [ಭಾವನೆ ವಿಶ್ಲೇಷಣೆಯ ನೋಟ್‌ಬುಕ್](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) ಇದರಿಂದ ಸೃಷ್ಟಿಯಾದ **Hotel_Reviews_NLP.csv**
4. ಬಳಸಿ Hotel_Reviews_NLPಕೆಳಗಿನ NLP ಸವಾಲಿನಲ್ಲಿ .csv ಬಳಸಿ

### ತೀರ್ಮಾನ

ನೀವು ಆರಂಭಿಸಿದಾಗ, ಕಾಲಮ್‌ಗಳು ಮತ್ತು ಡೇಟಾ ಇದ್ದ ಡೇಟಾಸೆಟ್ ನಿಮ್ಮ ಬಳಿ ಇತ್ತು; ಆದರೆ ಅದರ ಎಲ್ಲವನ್ನೂ ಪರಿಶೀಲಿಸಲು ಅಥವಾ ಬಳಸಲು ಸಾಧ್ಯವಿರಲಿಲ್ಲ. ನೀವು ಡೇಟಾವನ್ನು ಪರಿಶೀಲಿಸಿ, ಅಗತ್ಯವಿಲ್ಲದವುಗಳನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ, ಟ್ಯಾಗ್‌ಗಳನ್ನು ಉಪಯುಕ್ತವಾದದ್ದಾಗಿ ಪರಿವರ್ತಿಸಿ, ನಿಮ್ಮದೇ ಸರಾಸರಿಗಳನ್ನು ಲೆಕ್ಕ ಹಾಕಿ, ಕೆಲವು ಭಾವನೆ ಕಾಲಮ್‌ಗಳನ್ನು ಸೇರಿಸಿದ್ದೀರಿ; ಸಹಜ ಪಠ್ಯವನ್ನು ಸಂಸ್ಕರಿಸುವ ಕುರಿತು ಕೆಲವು ಆಸಕ್ತಿದಾಯಕ ವಿಷಯಗಳನ್ನು ಕಲಿತಿದ್ದೀರಿ ಎಂದು ಆಶಿಸುತ್ತೇವೆ.

## [ಉಪನ್ಯಾಸದ ನಂತರದ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## ಸವಾಲು

ಈಗ ನಿಮ್ಮ ಡೇಟಾಸೆಟ್‌ನ ಭಾವನೆ ವಿಶ್ಲೇಷಣೆ ಪೂರ್ಣಗೊಂಡಿದೆ; ಈ ಪಠ್ಯಕ್ರಮದಲ್ಲಿ ಕಲಿತ ತಂತ್ರಗಳನ್ನು ಬಳಸಬಹುದೇ ಎಂದು ನೋಡಿ (ಬಹುಶಃ ಕ್ಲಸ್ಟರಿಂಗ್?) ಭಾವನೆಯಲ್ಲಿನ ಮಾದರಿಗಳನ್ನು ಗುರುತಿಸಲು. 

## ಪುನರವಲೋಕನ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

ಇದನ್ನು ತೆಗೆದುಕೊಳ್ಳಿ [ಈ Learn ಮಾಡ್ಯೂಲ್](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) ಪಠ್ಯದಲ್ಲಿನ ಭಾವನೆಯನ್ನು ಇನ್ನಷ್ಟು ತಿಳಿದುಕೊಳ್ಳಲು ಮತ್ತು ಅದನ್ನು ಅನ್ವೇಷಿಸಲು ಬೇರೆಬೇರೆ ಉಪಕರಣಗಳನ್ನು ಬಳಸಲು.
## ಕಾರ್ಯಭಾರ 

[ಬೇರೆ ಡೇಟಾಸೆಟ್ ಪ್ರಯತ್ನಿಸಿ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->