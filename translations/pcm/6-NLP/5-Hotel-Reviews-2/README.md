# Analysis of sentiment with hotel reviews

Now wey you don check the dataset well, na time to filter the columns, then use NLP techniques for the dataset to get new insight about the hotels.

## [Quiz before lecture](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtering and Sentiment Analysis Operations

As you don probably notice, the dataset get small problems. Some columns full of useless information, while some others look incorrect. If dem correct, e no clear how dem calculate am, and you no fit check the answers independently with your own calculations.

## Exercise: small extra data processing

Clean the data small more. Add columns wey go useful later, change the values for some other columns, and remove some columns completely.

1. First column processing

   1. Remove `lat` and `lng`

   2. Replace `Hotel_Address` values with these values (if the address get the city name and country name, change am to only the city and country).

      Na only these cities and countries dey for the dataset:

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

      Now you fit query data for country level:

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

2. Process Hotel Meta-review columns

  1. Remove `Additional_Number_of_Scoring`

  1. Replace `Total_Number_of_Reviews` am with the total number of reviews for that hotel wey dey inside the dataset 

  1. Replace `Average_Score` am with the score we calculate ourselves

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Process review columns

   1. Remove `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` and `days_since_review`

   2. Keep `Reviewer_Score`, `Negative_Review`, and `Positive_Review` as dem be,
     
   3. Keep `Tags` for now

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Process reviewer columns

  1. Remove `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Keep `Reviewer_Nationality`

### Tag columns

The `Tag` column get problem because e na list (wey dey in text form) stored for the column. Unfortunately, the order and number of subsections for this column no dey always the same. E hard for person to identify the correct phrases wey dem wan focus on, because 515,000 rows and 1427 hotels dey, and each one get small different options wey reviewer fit choose. Na here NLP dey shine. You fit scan the text, find the phrases wey appear most, and count dem.

Unfortunately, no be single words we dey interested in, na phrases wey get plenty words (for example, *Business trip*). To run an algorithm wey count how often phrases with plenty words appear for that much data (6,762,646 words) fit take plenty time, but if you never check the data, e go look like say na necessary expense. Na here exploratory data analysis dey useful, because you don see sample of tags like `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , you fit begin ask whether e possible to reduce the processing wey you need do well well. Luckily, e possible—but first you need follow some steps to find out which tags matter.

### Filtering tags

Remember say the aim of the dataset na to add sentiment and columns wey go help you choose the best hotel (for yourself, or maybe for a client wey ask you make hotel recommendation bot). You need ask yourself whether the tags go useful for the final dataset or not. Na one way to look am be this (if you need the dataset for other reasons, different tags fit remain/out of the selection):

1. The kind of trip matter, so e suppose remain
2. The kind of guest group important, so e suppose remain
3. The kind of room, suite, or studio wey the guest stay in no matter (all hotels get almost the same rooms)
4. The device wey person use submit the review no matter
5. The number of nights wey the reviewer stay *fit* matter if you connect longer stays with the person liking the hotel more, but that na far-fetched idea, and e probably no matter

To summarize, **keep two kinds of tags and remove the rest**.

First, you no wan count the tags until dem dey in a better format, so you need remove the square brackets and quotation marks. You fit do am in different ways, but choose the fastest one because processing plenty data fit take long time. Luckily, pandas get easy way to do each of these steps.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Each tag go turn to something like this: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Next, we find one problem. Some reviews, or rows, get 5 columns, some get 3, and some get 6. Na the way dem create the dataset cause this, and e hard to fix. You wan count how often each phrase appear, but dem dey in different order for each review, so the count fit no correct, and one hotel fit no get tag wey e suppose get.

Instead, you go use the different order to your advantage, because each tag get plenty words but comma dey separate dem too! The easiest way na to create 6 temporary columns, put each tag inside the column wey match the tag order. Then you fit join the 6 columns into one big column and run the `value_counts()` method on the column wey come out. If you print am, you go see say 2428 different tags dey. Na small sample be this:

| Tag                            | Count  |
| ------------------------------ | ------ |
| Holiday trip                   | 417778 |
| Person submit am from mobile device | 307640 |
| Couple                         | 252294 |
| Stay 1 night                 | 193645 |
| Stay 2 nights                | 133937 |
| Person wey travel alone                  | 108545 |
| Stay 3 nights                | 95821  |
| Business trip                  | 82939  |
| Group                          | 65392  |
| Family with small children     | 61015  |
| Stay 4 nights                | 47817  |
| Double Room                    | 35207  |
| Standard Double Room           | 32248  |
| Superior Double Room           | 31393  |
| Family with older children     | 26349  |
| Deluxe Double Room             | 24823  |
| Double or Twin Room            | 22393  |
| Stay 5 nights                | 20845  |
| Standard Double or Twin Room   | 17483  |
| Classic Double Room            | 16989  |
| Superior Double or Twin Room   | 13570  |
| 2 rooms                        | 12393  |

Some common tags like `Submitted from a mobile device` no useful to us, so e fit make sense to remove dem before counting how often phrases appear, but the operation fast well well, so you fit leave dem inside and ignore dem.

### Removing tags about how long person stay

Removing these tags na step 1, and e reduce the total number of tags we need consider small. Note say you no remove dem from the dataset; you only choose not to count dem as values to/keep for the reviews dataset.

| How long person stay   | Count  |
| ---------------- | ------ |
| Stay 1 night   | 193645 |
| Stay 2 nights | 133937 |
| Stay 3 nights  | 95821  |
| Stay 4 nights | 47817  |
| Stay 5 nights  | 20845  |
| Stay 6 nights | 9776   |
| Stay 7 nights  | 7399   |
| Stay 8 nights | 2502   |
| Stay 9 nights  | 1293   |
| ...              | ...    |

Plenty different rooms, suites, studios, apartments, and so on dey. Dem all mean almost the same thing and no matter to you, so remove dem from the things you dey consider.

| Kind of room                  | Count |
| ----------------------------- | ----- |
| Double Room                   | 35207 |
| Standard Double Room         | 32248 |
| Superior Double Room          | 31393 |
| Deluxe Double Room           | 24823 |
| Double or Twin Room           | 22393 |
| Standard Double or Twin Room | 17483 |
| Classic Double Room           | 16989 |
| Superior Double or Twin Room | 13570 |

At last, and this one sweet (because e no need much processing at all), na these ones go remain *useful* tags:

| Tag                                           | Count  |
| --------------------------------------------- | ------ |
| Holiday trip                                  | 417778 |
| Couple                                        | 252294 |
| Person wey travel alone                                | 108545 |
| Business trip                                 | 82939  |
| Group (join am with Travellers with friends) | 67535  |
| Family with small children                    | 61015  |
| Family with older children                   | 26349  |
| With pet                                   | 1405   |

You fit argue say `Travellers with friends` na the same thing as `Group` almost, and e go make sense to join the two like we do above. The code wey identify the correct tags dey inside [the Tags notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

The last step na to create new column for each of these tags. Then, for every review row, if the `Tag` column match one of the new columns, add 1; if e no match, add 0. The final result go show how many reviewers choose this hotel (altogether) for example, for business or holiday, or to bring pet, and this na useful information when you dey recommend hotel.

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

### Save your file

At last, save the dataset as e be now, with new name.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Sentiment Analysis Operations

For this last section, you go apply sentiment analysis to the review columns and save the results inside a dataset.

## Exercise: load and save the filtered data

Note say now you dey load the filtered dataset wey dem save for the previous section, **no be** the original dataset.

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

### Removing stop words

If you run Sentiment Analysis on the Negative and Positive review columns, e fit take long time. We test am on powerful test laptop with fast CPU, and e take 12–14 minutes, depending on which sentiment library dem use. Na (fairly) long time, so e worth checking whether you fit make am faster. 

Removing stop words, or common English words wey no change the sentiment of sentence, na the first step. If you remove dem, sentiment analysis suppose run faster, but e no suppose lose accuracy (because stop words no affect sentiment, but dem dey slow down the analysis). 

The longest negative review get 395 words, but after removing the stop words, e get 195 words.

Removing stop words na fast operation too. To remove stop words from 2 review columns across 515,000 rows take 3.3 seconds on the test device. For your own device, e fit take small more or less time, depending on CPU speed, RAM, whether e get SSD, and some other things. Because the operation short, if e make sentiment analysis faster, e worth doing.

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

### Doing sentiment analysis

Now you suppose calculate sentiment analysis for both negative and positive review columns, then put the result inside 2 new columns. To test the sentiment, compare am with the reviewer's score for that same review. For example, if the sentiment analysis say the negative review get sentiment score of 1 (extremely positive sentiment) and the positive review get sentiment score of 1, but the reviewer give the hotel the lowest score wey possible, then either the review text no match the score, or the sentiment analyzer no fit recognize the sentiment correctly. You suppose expect say some sentiment scores go completely wrong, and plenty times you fit explain why—for example, the review fit dey very sarcastic: "Of course I LOVED sleeping in a room with no heating" and the sentiment analyzer go think say na positive sentiment, even though person wey read am go know say na sarcasm. 

NLTK get different sentiment analyzers wey you fit learn with. You fit change dem and check whether the sentiment dey more or less accurate. Dem use VADER sentiment analysis for here.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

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

Later for your program, when you ready to calculate sentiment, you fit apply am to each review like dis:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

E go take around 120 seconds for my computer, but e go different for each computer. If you wan print the results and check whether the sentiment match the review:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

The very last thing to do with the file before you use am for the challenge na to save am! You suppose also consider rearranging all your new columns so e go easy to work with dem (for human being, na just cosmetic change).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

You suppose run the complete code for [the analysis notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (after you don run [your filtering notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) to generate the Hotel_Reviews_Filtered.csv file).

To review am, na these be the steps:

1. Original dataset file **Hotel_Reviews.csv** dem explore for the previous lesson with [the explorer notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv, the filtering notebook filter am [the filtering notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) and e produce **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv, the sentiment analysis notebook process am [the sentiment analysis notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) and e produce **Hotel_Reviews_NLP.csv**
4. Use Hotel_Reviews_NLP.csv for the NLP Challenge wey dey below

### Conclusion

When you start, you get dataset wey get columns and data, but you no fit verify or use all of am. You don explore the data, remove the things wey you no need, change tags to something useful, calculate your own averages, add some sentiment columns, and hopefully, learn some interesting things about processing natural text.

## [Post-lecture quiz](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Challenge

Now wey you don analyze your dataset for sentiment, see whether you fit use the strategies wey you don learn for this curriculum (maybe clustering?) to find patterns around sentiment. 

## Review & Self Study

Take [this Learn module](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) to learn more and use different tools to explore sentiment for text.
## Assignment 

[Try another dataset](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->