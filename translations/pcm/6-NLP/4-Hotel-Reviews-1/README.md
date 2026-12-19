# Sentiment analysis with hotel reviews - how to process the data

For dis section, you go use di techniques from di lessons wey don pass to do some exploratory data analysis on one big dataset. Once you sabi wetin di different columns fit do, you go learn: 

- how to remove di columns wey no necessary
- how to calculate some new data from di columns wey dey already
- how to save di dataset wey come out, make you fit use am for di final challenge

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introduction

By now, you don learn say text data no be like numerical data at all. If na text wey person write or talk, you fit analyse am to find patterns and how often things show, sentiment and meaning. Dis lesson go take you enter one real dataset with one real challenge: **[515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** and e get [CC0: Public Domain license](https://creativecommons.org/publicdomain/zero/1.0/). Dem scrape am from public sources for Booking.com. Jiashen Liu na di person wey create di dataset.

### Preparation

You go need:

* Ability to run .ipynb notebooks with Python 3
* pandas
* NLTK, [wey you suppose install for your own computer](https://www.nltk.org/install.html)
* Di dataset wey dey available for Kaggle [515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). E dey around 230 MB after dem unzip am. Download am go di root `/data` folder wey connect to dese NLP lessons.

## Exploratory data analysis

Dis challenge assume say you dey build hotel recommendation bot wey dey use sentiment analysis and guest review scores. Di dataset wey you go use get reviews for 1493 different hotels for 6 cities. 

If you use Python, one dataset of hotel reviews, and NLTK sentiment analysis, you fit find out:

* Wetin be di words and phrases wey people dey use pass for reviews?
* Di official *tags* wey describe hotel dey relate to review scores (for example, na di more negative reviews for one particular hotel come from  *Family with young children* pass *Solo traveller*, maybe e dey show say e better for *Solo travellers*?)
* Di NLTK sentiment scores dey 'agree' with di hotel reviewer's number score?

#### Dataset

Make we explore di dataset wey you don download and save for your own computer. Open di file with editor like VS Code or even Excel.

Di headers for di dataset na these:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Na so dem group am here, wey fit make am easier to check: 
##### Hotel columns

* `Hotel_Name`, `Hotel_Address`, `lat` (latitude), `lng` (longitude)
  * If you use *lat* and *lng* you fit use Python draw map wey show where di hotels dey (maybe use different colours for negative and positive reviews)
  * Hotel_Address e no really look useful to us, and we probably go replace am with country name so e go easier to sort and search

**Hotel Meta-review columns**

* `Average_Score`
  * As di person wey create di dataset talk, dis column na di *Average Score of di hotel, wey dem calculate from di latest comment for di last year*. Dis one look like unusual way to calculate di score, but na so dem scrape di data, so for now we fit accept am as e be. 
  
  ✅ Based on di other columns for dis data, you fit think of another way to calculate di average score?

* `Total_Number_of_Reviews`
  * Di total number of reviews wey dis hotel don receive - e no clear (unless we write some code) whether dis one mean di reviews wey dey inside di dataset.
* `Additional_Number_of_Scoring`
  * Dis mean say person give review score but no write any positive or negative review

**Review columns**

- `Reviewer_Score`
  - Dis na number wey get no more than 1 decimal place, between di lowest and highest values 2.5 and 10
  - Dem no explain why 2.5 na di lowest score wey person fit give
- `Negative_Review`
  - If reviewer no write anything, dis field go get "**No Negative**"
  - Note say reviewer fit write positive review inside di Negative review column (for example, "nothing bad dey about dis hotel")
- `Review_Total_Negative_Word_Counts`
  - More negative words mean lower score (if you no check di sentiment)
- `Positive_Review`
  - If reviewer no write anything, dis field go get "**No Positive**"
  - Note say reviewer fit write negative review inside di Positive review column (for example, "nothing good dey about dis hotel at all")
- `Review_Total_Positive_Word_Counts`
  - More positive words mean higher score (if you no check di sentiment)
- `Review_Date` and `days_since_review`
  - Person fit use one measure to show how new or old one review be (old reviews fit no accurate like new ones because hotel management fit don change, dem fit don renovate, or dem fit don add swimming pool and so on.)
- `Tags`
  - Na short descriptions wey reviewer fit choose to talk about di kind of guest wey dem be (for example, alone or family), di kind of room wey dem get, how long dem stay, and how dem send di review. 
  - Unfortunately, using dese tags get problem; check di section below wey talk about whether dem useful

**Reviewer columns**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Dis fit be one factor for recommendation model. For example, if you fit find out say reviewers wey don write plenty reviews, like hundreds, more likely to give negative review than positive one. But dem no identify di reviewer of any particular review with unique code, so you no fit connect dem to one set of reviews. 30 reviewers don write 100 or more reviews, but e hard to see how dis fit help di recommendation model.
- `Reviewer_Nationality`
  - Some people fit think say some nationalities more likely to give positive or negative review because of national tendency. Make you careful when you dey put dis kind hearsay ideas inside your models. Dese na national (and sometimes racial) stereotypes, and each reviewer na one person wey write review based on wetin dem experience. Plenty things fit affect am, like di hotels wey dem don stay before, how far dem travel, and their personal character. E hard to justify say their nationality na di reason for di review score.

##### Examples

| Average Score | Total Number of Reviews | Reviewer Score | Negative <br />Review                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Positive Review                 | Tags                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Dis one no be hotel now, na building site. Dem terrorize me from early morning and all day with unacceptable construction noise while I dey rest after long trip and dey work for di room. People dey work all day, for example, dem dey use jackhammers for di rooms next door. I ask make dem change my room but no quiet room dey available. To make matter worse, dem charge me more money than dem suppose. I check out for evening because I get very early flight, and I receive correct bill. One day later, di hotel charge me again without my permission, more than di price wey I book. Na terrible place. No punish yourself by booking here | Nothing. Terrible place. Stay away | Business trip Couple Standard Double Room Stayed 2 nights |

As you fit see, dis guest no enjoy di stay for dis hotel. Di hotel get good average score of 7.8 and 1945 reviews, but dis reviewer give am 2.5 and write 115 words about how bad their stay be. If dem no write anything at all for di Positive_Review column, you fit think say nothing positive happen, but dem still write 7 words to warn people. If na just words we count instead of their meaning or sentiment, we fit get wrong idea about wetin di reviewer mean. E strange say their score of 2.5 dey confusing, because if di hotel stay bad reach like dat, why dem still give am any points? If you check di dataset well, you go see say di lowest score wey person fit give na 2.5, no be 0. Di highest score wey person fit give na 10.

##### Tags

As we don talk before, for first look, di idea to use `Tags` to put di data into categories make sense. Unfortunately, dem no standardize dese tags, so for one hotel, di options fit be *Single room*, *Twin room*, and *Double room*, but for di next hotel, dem fit be *Deluxe Single Room*, *Classic Queen Room*, and *Executive King Room*. Dem fit mean di same thing, but plenty differences dey, so you get dis choice:

1. Try change all di terms to one standard, but dis hard well well because e no clear how you go convert each one (for example, *Classic single room* mean *Single room* but *Superior Queen Room with Courtyard Garden or City View* hard well well to match)

1. We fit use NLP approach and measure how often some terms dey appear, like *Solo*, *Business Traveller*, or *Family with young kids* as dem relate to each hotel, then use am as one factor for recommendation  

Most times, tags dey (but no be every time) one field wey get list of 5 to 6 values wey comma separate, and wey match to *Type of trip*, *Type of guests*, *Type of room*, *Number of nights*, and *Type of device review was submitted on*. But because some reviewers no fill every field (dem fit leave one blank), di values no always dey in di same order.

As example, make we check *Type of group*. Dis field get 1025 different possibilities for di `Tags` column, and unfortunately na only some of dem talk about group (some na room type and so on.). If you filter only di ones wey mention family, di results get plenty *Family room* type results. If you add di term *with*, dat is, count di *Family with* values, di results better, with more than 80,000 of di 515,000 results containing di phrase "Family with young children" or "Family with older children".

Dis mean say di tags column no useless finish for us, but we go need do some work to make am useful.

##### Average hotel score

Some strange things or differences dey for di dataset wey I no fit understand, but dem show am here so you go know about dem when you dey build your models. If you find out wetin happen, abeg tell us for di discussion section!

Di dataset get dese columns wey relate to average score and number of reviews: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Di one hotel wey get di most reviews for dis dataset na *Britannia International Hotel Canary Wharf* with 4789 reviews out of 515,000. But if we check di `Total_Number_of_Reviews` value for dis hotel, na 9086. You fit think say plenty other scores dey without reviews, so maybe we suppose add di `Additional_Number_of_Scoring` column value. Dat value na 2682, and if we add am to 4789, we get 7,471, wey still dey 1615 less than di `Total_Number_of_Reviews`. 

If you take di `Average_Score` columns, you fit think say na di average of di reviews for di dataset, but di description from Kaggle na "*Average Score of di hotel, calculated based on the latest comment in the last year*". Dat no look useful, but we fit calculate our own average from di review scores for di dataset. If we use di same hotel as example, dem give di hotel average score as 7.1, but di score wey we calculate (average reviewer score *inside* di dataset) na 6.8. E near, but e no be di same value, and we fit only guess say di scores for di `Additional_Number_of_Scoring` reviews raise di average reach 7.1. Unfortunately, since we no get way to test or prove dat claim, e hard to use or trust `Average_Score`, `Additional_Number_of_Scoring` and `Total_Number_of_Reviews` when dem base on, or refer to, data we no get.

To make matter more complicated, di hotel wey get di second highest number of reviews get calculated average score of 8.12 and di dataset `Average_Score` na 8.1. Na coincidence say di score correct, or na di first hotel get difference? 

Maybe these hotels na unusual cases, and maybe most of di values dey match (but some no match for some reason) next, we go write one short program to explore di values for di dataset and find out how we suppose use dem (or no use dem) for di values.

> 🚨 Small warning
>
> When you dey work with dis dataset, you go write code wey go calculate something from di text without you needing to read or analyse di text yourself. Na dis be di main idea of NLP: to understand meaning or sentiment without needing person to do am. But e fit happen say you go read some negative reviews. I go advise you make you no read dem, because you no need to. Some of dem na silly or irrelevant negative hotel reviews, like “Di weather no too good”—something wey di hotel, or anybody sef, no fit control. But some reviews get dark side too. Sometimes di negative reviews dey racist, sexist, or ageist. E no good, but na wetin we fit expect from dataset wey dem scrape from public website. Some people wey write reviews dey leave comments wey you fit find disgusting, uncomfortable, or upsetting. Better make you allow di code measure di sentiment instead of reading dem yourself and getting upset. Even so, na small number of people dey write things like dis, but dem still dey. 

## Exercise -  Data exploration
### Load di data

E don do to examine di data with your eyes; now you go write some code and get some answers! Dis section dey use di pandas library. Di first thing wey you go do na make sure say you fit load and read di CSV data. Di pandas library get fast CSV loader, and di result dey put inside dataframe, like for di lessons before. Di CSV wey we dey load get over half a million rows, but only 17 columns. Pandas give you plenty powerful ways to work with dataframe, including ability to do operations on every row. 

From here reach di end of dis lesson, you go see code snippets, some explanations of di code, and some discussion about wetin di results mean. Use di _notebook.ipynb_ for your code.

Make we start by loading di data file wey you go use:

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

Now wey di data don load, we fit do some operations on top am. Keep dis code for di top of your program for di next part.

## Explore di data

For dis case, di data don already *clean*, wey mean say e don ready for work, and e no get characters from other languages wey fit confuse algorithms wey expect only English characters. 

✅ E fit happen say you go work with data wey need some first processing to format am before you apply NLP techniques, but no be dis time. If you need to, how you go handle characters wey no be English?

Take small time make sure say once di data don load, you fit explore am with code. E easy to want focus on di `Negative_Review` and `Positive_Review` columns. Dem get natural text wey your NLP algorithms go process. But wait! Before you jump enter NLP and sentiment, you suppose follow di code wey dey below to check whether di values wey dataset give match di values wey you calculate with pandas.

## Dataframe operations

Di first task for dis lesson na to check whether di assertions wey follow correct by writing code wey go examine di data frame (without changing am).

> Like plenty programming tasks, different ways dey to do dis, but better advice na to choose di simplest and easiest way, especially if e go make di code easier to understand when you come back to am later. For dataframes, comprehensive API dey wey often get way to do wetin you want efficiently.

Treat di questions wey follow as coding tasks and try answer dem without looking at di solution. 

1. Print out di *shape* of di data frame wey you just load (shape na di number of rows and columns)
2. Calculate di frequency count for reviewer nationalities:
   1. How many different values dey for di column `Reviewer_Nationality` and wetin dem be?
   2. Which reviewer nationality dey show pass for di dataset (print di country and number of reviews)?
   3. Wetin be di next 10 nationalities wey show pass, and how many times each one show?
3. For each of di top 10 reviewer nationalities, which hotel get di most reviews?
4. How many reviews dey for each hotel (frequency count of hotel) for di dataset?
5. Although e get `Average_Score` column for each hotel for di dataset, you fit calculate average score too (by getting di average of all reviewer scores for each hotel inside di dataset). Add new column to your dataframe, with column header `Calc_Average_Score` wey go contain di average wey you calculate. 
6. Any hotels get di same (when you round am to 1 decimal place) `Average_Score` and `Calc_Average_Score`?
   1. Try write Python function wey go take Series (row) as argument and compare di values, then print message when di values no equal. After dat use di `.apply()` method to process every row with di function.
7. Calculate and print how many rows get column `Negative_Review` values of "No Negative" 
8. Calculate and print how many rows get column `Positive_Review` values of "No Positive"
9. Calculate and print how many rows get column `Positive_Review` values of "No Positive" **and** `Negative_Review` values of "No Negative"
### Code answers

1. Print out di *shape* of di data frame wey you just load (shape na di number of rows and columns)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Calculate di frequency count for reviewer nationalities:

   1. How many different values dey for di column `Reviewer_Nationality` and wetin dem be?
   2. Which reviewer nationality dey show pass for di dataset (print di country and number of reviews)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. Wetin be di next 10 nationalities wey show pass, and how many times each one show?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. For each of di top 10 reviewer nationalities, which hotel get di most reviews?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. How many reviews dey for each hotel (frequency count of hotel) for di dataset?

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   You fit notice say di *number wey dem count for di dataset* results no match di value for `Total_Number_of_Reviews`. E no clear whether dis value for di dataset represent di total number of reviews wey di hotel get, but dem no scrape all of dem, or whether na some other calculation. `Total_Number_of_Reviews` no dey used for di model because of dis uncertainty.

5. Although e get `Average_Score` column for each hotel for di dataset, you fit calculate average score too (by getting di average of all reviewer scores for each hotel inside di dataset). Add new column to your dataframe, with column header `Calc_Average_Score` wey go contain di average wey you calculate. Print out di columns `Hotel_Name`, `Average_Score`, and `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   You fit still wonder about di `Average_Score` value and why sometimes e different from di average score wey dem calculate. Since we no fit know why some values match but others get difference, e safest for dis case to use di review scores wey we get and calculate di average ourselves. Even so, di differences dey usually very small. Na di hotels wey get di biggest difference between di dataset average and di calculated average be dis:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   Since na only 1 hotel get score difference wey pass 1, e mean say we fit likely ignore di difference and use di average score we calculate.

6. Calculate and print how many rows get column `Negative_Review` values of "No Negative" 

7. Calculate and print how many rows get column `Positive_Review` values of "No Positive"

8. Calculate and print how many rows get column `Positive_Review` values of "No Positive" **and** `Negative_Review` values of "No Negative"

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## Another way

Another way na to count items without Lambdas, and use sum to count di rows:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   You fit don notice say 127 rows get both "No Negative" and "No Positive" values for di columns `Negative_Review` and `Positive_Review` respectively. E mean say di reviewer give di hotel numerical score, but e no write positive or negative review. Lucky for us, na small number of rows be dis (127 out of 515738, or 0.02%), so e probably no go twist our model or results for any particular direction. But you fit no expect make review dataset get rows wey no get reviews, so e worth exploring di data to find rows like dis.

Now wey you don explore di dataset, for di next lesson you go filter di data and add some sentiment analysis.

---
## 🚀Challenge

Dis lesson show, like we don see for lessons before, how important e be to understand your data and di wahala wey e get before you do operations on top am. Text-based data especially need careful checking. Search through different datasets wey get plenty text and see if you fit find things wey fit cause bias or twist sentiment for a model. 

## [Post-lecture quiz](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Review & Self Study

Take [dis Learning Path on NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) to discover tools wey you fit try when you dey build speech and text-heavy models.

## Assignment 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->