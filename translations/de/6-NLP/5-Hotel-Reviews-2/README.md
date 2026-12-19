# Sentimentanalyse von Hotelbewertungen

Nachdem du den Datensatz nun ausführlich untersucht hast, ist es an der Zeit, die Spalten zu filtern und anschließend NLP-Techniken auf den Datensatz anzuwenden, um neue Erkenntnisse über die Hotels zu gewinnen.

## [Quiz zur Vorbereitung](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filter- und Sentimentanalyse-Vorgänge

Wie dir wahrscheinlich aufgefallen ist, weist der Datensatz einige Probleme auf. Einige Spalten enthalten nutzlose Informationen, andere scheinen fehlerhaft zu sein. Selbst wenn sie korrekt sind, ist unklar, wie sie berechnet wurden, und die Ergebnisse lassen sich nicht unabhängig durch eigene Berechnungen überprüfen.

## Übung: etwas mehr Datenverarbeitung

Bereinige die Daten noch ein wenig mehr. Füge Spalten hinzu, die später nützlich sein werden, ändere die Werte in anderen Spalten und entferne bestimmte Spalten vollständig.

1. Erste Verarbeitung der Spalten

   1. Entferne `lat` und `lng`

   2. Ersetze `Hotel_Address` Werte durch die folgenden Werte (wenn die Adresse denselben Städtenamen und Ländernamen enthält, ändere sie in nur die Stadt und das Land).

      Dies sind die einzigen Städte und Länder im Datensatz:

      Amsterdam, Niederlande

      Barcelona, Spanien

      London, Vereinigtes Königreich

      Mailand, Italien

      Paris, Frankreich

      Wien, Österreich 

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

      Nun kannst du Daten auf Länderebene abfragen:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Niederlande |    105     |
      | Barcelona, Spanien       |    211     |
      | London, Vereinigtes Königreich |    400     |
      | Mailand, Italien           |    162     |
      | Paris, Frankreich          |    458     |
      | Wien, Österreich        |    158     |

2. Spalten mit Hotel-Metabewertungen verarbeiten

  1. Entferne `Additional_Number_of_Scoring`

  1. Ersetze `Total_Number_of_Reviews` durch die Gesamtzahl der Bewertungen für dieses Hotel, die tatsächlich im Datensatz enthalten sind 

  1. Ersetze `Average_Score` durch unseren selbst berechneten Wert

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Bewertungsspalten verarbeiten

   1. Entferne `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` und `days_since_review`

   2. Behalte `Reviewer_Score`, `Negative_Review`, und `Positive_Review` unverändert,
     
   3. Behalte `Tags` vorerst

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Spalten zu den Bewertenden verarbeiten

  1. Entferne `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Behalte `Reviewer_Nationality`

### Tag-Spalten

Die `Tag` Spalte ist problematisch, da sie eine Liste (in Textform) enthält. Leider sind die Reihenfolge und Anzahl der Unterabschnitte in dieser Spalte nicht immer gleich. Für einen Menschen ist es schwierig, die relevanten Ausdrücke zu identifizieren, da es 515.000 Zeilen und 1427 Hotels gibt und jedes Hotel etwas andere Optionen bietet, aus denen Bewertende wählen können. Hier zeigt sich die Stärke von NLP. Du kannst den Text durchsuchen, die häufigsten Ausdrücke finden und sie zählen.

Leider interessieren uns keine einzelnen Wörter, sondern mehrteilige Ausdrücke (z. B. *Business trip*). Einen Algorithmus zur Häufigkeitsverteilung für mehrteilige Ausdrücke auf so viele Daten anzuwenden, (6762646 Wörter) könnte außerordentlich lange dauern. Ohne die Daten anzusehen, würde man meinen, dass dieser Aufwand nötig ist. Hier ist die explorative Datenanalyse hilfreich: Da du bereits eine Stichprobe der Tags gesehen hast, etwa `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , kannst du dich fragen, ob sich der erforderliche Verarbeitungsaufwand erheblich reduzieren lässt. Zum Glück ist das möglich – aber zuerst musst du einige Schritte ausführen, um die relevanten Tags zu ermitteln.

### Tags filtern

Denk daran, dass das Ziel des Datensatzes darin besteht, Sentiment- und weitere Spalten hinzuzufügen, die dir bei der Wahl des besten Hotels helfen (– für dich selbst oder vielleicht für einen Kunden, der dich mit der Erstellung eines Hotel-Empfehlungs-Bots beauftragt hat). Du musst dich fragen, ob die Tags im endgültigen Datensatz nützlich sind. Eine mögliche Auslegung ist folgende (wenn du den Datensatz für andere Zwecke benötigst, könnten andere Tags/aus der Auswahl):

1. Die Art der Reise ist relevant und sollte beibehalten werden
2. Die Art der Gästegruppe ist wichtig und sollte beibehalten werden
3. Die Art des Zimmers, der Suite oder des Studios, in dem der Gast übernachtet hat, ist irrelevant (alle Hotels haben im Grunde dieselben Zimmer)
4. Das Gerät, über das die Bewertung abgegeben wurde, ist irrelevant
5. Die Anzahl der Nächte, die die bewertende Person übernachtet hat, *könnte* relevant sein, wenn du längere Aufenthalte damit gleichsetzt, dass den Gästen das Hotel besser gefallen hat. Das ist jedoch eine gewagte Annahme und wahrscheinlich irrelevant

Zusammenfassend lässt sich sagen: **Behalte zwei Arten von Tags und entferne die übrigen**.

Zunächst solltest du die Tags nicht zählen, bevor sie ein geeigneteres Format haben. Das bedeutet, die eckigen Klammern und Anführungszeichen zu entfernen. Dafür gibt es verschiedene Möglichkeiten, aber du solltest die schnellste wählen, da die Verarbeitung großer Datenmengen lange dauern kann. Zum Glück bietet pandas eine einfache Möglichkeit, jeden dieser Schritte auszuführen.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Jeder Tag wird zu etwas wie: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Als Nächstes stoßen wir auf ein Problem. Einige Bewertungen oder Zeilen haben 5 Spalten, andere 3 und wieder andere 6. Das liegt daran, wie der Datensatz erstellt wurde, und lässt sich nur schwer beheben. Du möchtest die Häufigkeit jedes Ausdrucks zählen, aber die Tags stehen in jeder Bewertung in einer anderen Reihenfolge. Dadurch kann die Zählung ungenau sein, und einem Hotel wird möglicherweise ein Tag nicht zugeordnet, den es verdient hätte.

Stattdessen nutzt du die unterschiedliche Reihenfolge zu deinem Vorteil, denn jeder Tag besteht aus mehreren Wörtern und ist außerdem durch ein Komma getrennt! Am einfachsten erstellst du 6 temporäre Spalten und fügst jeden Tag in die Spalte ein, die seiner Position im Tag entspricht. Anschließend kannst du die 6 Spalten zu einer großen Spalte zusammenführen und die `value_counts()` Methode auf die resultierende Spalte anwenden. Wenn du sie ausgibst, siehst du, dass es 2428 eindeutige Tags gab. Hier eine kleine Stichprobe:

| Tag                            | Anzahl  |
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

Einige der häufig vorkommenden Tags wie `Submitted from a mobile device` sind für uns nutzlos. Daher könnte es sinnvoll sein, sie vor dem Zählen der Ausdrücke zu entfernen. Da dieser Vorgang jedoch sehr schnell geht, kannst du sie auch beibehalten und ignorieren.

### Tags zur Aufenthaltsdauer entfernen

Das Entfernen dieser Tags ist Schritt 1 und verringert die Gesamtzahl der zu berücksichtigenden Tags geringfügig. Beachte, dass du sie nicht aus dem Datensatz entfernst, sondern nur nicht als zu zählende Werte berücksichtigst/und sie im Bewertungsdatensatz beibehältst.

| Aufenthaltsdauer   | Anzahl  |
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

Es gibt eine große Vielfalt an Zimmern, Suiten, Studios, Apartments und mehr. Sie bedeuten alle ungefähr dasselbe und sind für dich nicht relevant. Daher solltest du sie bei der Auswertung nicht berücksichtigen.

| Zimmertyp                  | Anzahl |
| ----------------------------- | ----- |
| Double Room                   | 35207 |
| Standard  Double Room         | 32248 |
| Superior Double Room          | 31393 |
| Deluxe  Double Room           | 24823 |
| Double or Twin Room           | 22393 |
| Standard  Double or Twin Room | 17483 |
| Classic Double Room           | 16989 |
| Superior  Double or Twin Room | 13570 |

Schließlich – und das ist erfreulich – (da dafür kaum Verarbeitung nötig war)bleiben dir die folgenden *nützlichen* Tags:

| Tag                                           | Anzahl  |
| --------------------------------------------- | ------ |
| Leisure trip                                  | 417778 |
| Couple                                        | 252294 |
| Solo  traveler                                | 108545 |
| Business trip                                 | 82939  |
| Group (in Kombination mit Travellers with friends) | 67535  |
| Family with young children                    | 61015  |
| Family  with older children                   | 26349  |
| With a  pet                                   | 1405   |

Man könnte argumentieren, dass `Travellers with friends` dasselbe ist wie `Group` mehr oder weniger, und es wäre durchaus sinnvoll, die beiden wie oben gezeigt zusammenzufassen. Der Code zum Ermitteln der richtigen Tags befindet sich im [Tags-Notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Im letzten Schritt erstellst du für jedes dieser Tags eine neue Spalte. Wenn dann in jeder Bewertungszeile der `Tag` Spaltenwert einem der neuen Spaltennamen entspricht, fügst du eine 1 ein, andernfalls eine 0. Das Ergebnis zeigt, wie viele Bewertende dieses Hotel insgesamt gewählt haben (zusammengenommen) zum Beispiel für Geschäfts- oder Urlaubsreisen oder dafür, ein Haustier mitzubringen. Das sind nützliche Informationen, wenn du ein Hotel empfiehlst.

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

### Datei speichern

Speichere den Datensatz zum Schluss unter einem neuen Namen.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Sentimentanalyse-Vorgänge

In diesem letzten Abschnitt wendest du eine Sentimentanalyse auf die Bewertungsspalten an und speicherst die Ergebnisse in einem Datensatz.

## Übung: gefilterte Daten laden und speichern

Beachte, dass du jetzt den gefilterten Datensatz lädst, der im vorherigen Abschnitt gespeichert wurde, **nicht** den ursprünglichen Datensatz.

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

### Stoppwörter entfernen

Wenn du eine Sentimentanalyse für die negativen und positiven Bewertungsspalten durchführst, kann das lange dauern. Ein Test auf einem leistungsstarken Test-Laptop mit einer schnellen CPU dauerte je nach verwendeter Sentimentbibliothek 12 bis 14 Minuten. Das ist eine (vergleichsweise) lange Zeit. Es lohnt sich also zu untersuchen, ob sich der Vorgang beschleunigen lässt. 

Das Entfernen von Stoppwörtern, also häufigen englischen Wörtern, die die Aussage eines Satzes nicht verändern, ist der erste Schritt. Wenn du sie entfernst, sollte die Sentimentanalyse schneller laufen, ohne an Genauigkeit einzubüßen (da die Stoppwörter das Sentiment nicht beeinflussen, die Analyse aber verlangsamen). 

Die längste negative Bewertung umfasste 395 Wörter; nach dem Entfernen der Stoppwörter sind es 195 Wörter.

Das Entfernen der Stoppwörter geht ebenfalls schnell: Auf dem Testgerät dauerte es 3,3 Sekunden, sie aus 2 Bewertungsspalten mit über 515.000 Zeilen zu entfernen. Je nach CPU-Geschwindigkeit, RAM, SSD und anderen Faktoren kann es bei dir etwas länger oder kürzer dauern. Da der Vorgang relativ kurz ist, lohnt er sich, wenn er die Sentimentanalyse beschleunigt.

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

### Sentimentanalyse durchführen

Nun solltest du die Sentimentanalyse für die Spalten mit positiven und negativen Bewertungen berechnen und das Ergebnis in 2 neuen Spalten speichern. Dabei vergleichst du das Sentiment mit der Bewertung der bewertenden Person für dieselbe Rezension. Wenn die Sentimentanalyse zum Beispiel für die negative Bewertung ein Sentiment von 1 ergibt, also (ein äußerst positives Sentiment,) und die Sentimentanalyse für eine positive Bewertung ebenfalls ein Sentiment von 1 ergibt, die bewertende Person dem Hotel aber die niedrigstmögliche Punktzahl gegeben hat, dann stimmt entweder der Bewertungstext nicht mit der Punktzahl überein oder der Sentimentanalysator hat das Sentiment nicht richtig erkannt. Du solltest damit rechnen, dass einige Sentimentwerte völlig falsch sind; oft lässt sich das erklären. Die Bewertung könnte zum Beispiel äußerst sarkastisch sein: „Natürlich habe ich es GELIEBT, in einem Zimmer ohne Heizung zu schlafen“, während der Sentimentanalysator dies als positives Sentiment einstuft, obwohl jeder Mensch beim Lesen die Ironie erkennen würde. 

NLTK bietet verschiedene Sentimentanalysatoren zum Ausprobieren an. Du kannst sie austauschen und sehen, ob das Sentiment dadurch mehr oder weniger genau ist. Hier wird die VADER-Sentimentanalyse verwendet.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, Juni 2014.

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

Später in deinem Programm, wenn du bereit bist, das Sentiment zu berechnen, kannst du es wie folgt auf jede Bewertung anwenden:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Das dauert auf meinem Computer ungefähr 120 Sekunden, variiert aber von Computer zu Computer. Wenn du die Ergebnisse ausgeben und prüfen möchtest, ob das Sentiment zur Bewertung passt:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Als Allerletztes musst du die Datei speichern, bevor du sie für die Challenge verwendest! Du solltest auch erwägen, alle deine neuen Spalten neu anzuordnen, damit sie leichter zu bearbeiten sind (für einen Menschen; das ist eine kosmetische Änderung).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Du solltest den gesamten Code für [das Analyse-Notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (ausführen, nachdem du [dein Filter-Notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ausgeführt hast, um die Hotel_Reviews_Filtered.csv-Datei zu erstellen).

Zur Wiederholung: Die Schritte sind:

1. Originaldatensatzdatei **Hotel_Reviews.csv** wird in der vorherigen Lektion mit [dem Explorer-Notebook erkundet](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv wird gefiltert mit [dem Filter-Notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) was zu **Hotel_Reviews_Filtered.csv führt**
3. Hotel_Reviews_Filtered.csv wird verarbeitet von [dem Sentimentanalyse-Notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) was zu **Hotel_Reviews_NLP.csv führt**
4. Verwende Hotel_Reviews_NLP.csv in der untenstehenden NLP-Challenge

### Fazit

Zu Beginn hattest du einen Datensatz mit Spalten und Daten, aber nicht alles davon ließ sich überprüfen oder verwenden. Du hast die Daten erkundet, Unnötiges herausgefiltert, Tags in etwas Nützliches umgewandelt, eigene Durchschnittswerte berechnet, einige Sentiment-Spalten hinzugefügt und hoffentlich interessante Erkenntnisse über die Verarbeitung natürlicher Texte gewonnen.

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Challenge

Nachdem du nun das Sentiment deines Datensatzes analysiert hast, prüfe, ob du Strategien anwenden kannst, die du in diesem Lehrplan kennengelernt hast (vielleicht Clustering?) um Muster im Zusammenhang mit dem Sentiment zu erkennen. 

## Wiederholung & Selbststudium

Bearbeite [dieses Learn-Modul](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) um mehr zu erfahren und verschiedene Tools zur Untersuchung des Sentiments in Texten zu verwenden.
## Aufgabe 

[Probiere einen anderen Datensatz aus](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->