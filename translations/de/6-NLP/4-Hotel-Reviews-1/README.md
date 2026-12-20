# Sentimentanalyse anhand von Hotelbewertungen – Datenverarbeitung

In diesem Abschnitt verwenden Sie die Techniken aus den vorherigen Lektionen, um eine explorative Datenanalyse eines umfangreichen Datensatzes durchzuführen. Sobald Sie die Nützlichkeit der verschiedenen Spalten gut verstanden haben, lernen Sie: 

- wie Sie unnötige Spalten entfernen
- wie Sie anhand der vorhandenen Spalten neue Daten berechnen
- wie Sie den resultierenden Datensatz für die abschließende Herausforderung speichern

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Einführung

Bisher haben Sie gelernt, dass Textdaten ganz anders sind als numerische Datentypen. Texte, die von Menschen geschrieben oder gesprochen wurden, lassen sich auf Muster und Häufigkeiten, Stimmung und Bedeutung untersuchen. In dieser Lektion lernen Sie einen echten Datensatz mit einer echten Herausforderung kennen: **[515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** und steht unter einer [CC0: Public Domain-Lizenz](https://creativecommons.org/publicdomain/zero/1.0/). Die Daten wurden aus öffentlich zugänglichen Quellen von Booking.com ausgelesen. Der Ersteller des Datensatzes war Jiashen Liu.

### Vorbereitung

Sie benötigen:

* die Möglichkeit, .ipynb-Notebooks mit Python 3 auszuführen
* pandas
* NLTK, [das Sie lokal installieren sollten](https://www.nltk.org/install.html)
* den auf Kaggle verfügbaren Datensatz [515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Entpackt ist er etwa 230 MB groß. Laden Sie ihn in den Stammordner `/data` dieser NLP-Lektionen herunter.

## Explorative Datenanalyse

Bei dieser Herausforderung wird angenommen, dass Sie mithilfe von Sentimentanalyse und Bewertungen von Gästen einen Hotel-Empfehlungs-Bot erstellen. Der verwendete Datensatz enthält Bewertungen für 1493 verschiedene Hotels in 6 Städten. 

Mit Python, einem Datensatz mit Hotelbewertungen und der Sentimentanalyse von NLTK könnten Sie herausfinden:

* Welche Wörter und Wortgruppen werden in Bewertungen am häufigsten verwendet?
* Korrelieren die offiziellen *Tags* zur Beschreibung eines Hotels mit den Bewertungspunkten (z. B. sind die negativeren Bewertungen eines bestimmten Hotels eher von  *Familien mit kleinen Kindern* als von *Alleinreisenden*, was vielleicht darauf hindeutet, dass es besser geeignet ist für *Alleinreisende*?)
* Stimmen die NLTK-Stimmungswerte mit den numerischen Bewertungen der Hotelgäste überein?

#### Datensatz

Sehen wir uns den Datensatz an, den Sie heruntergeladen und lokal gespeichert haben. Öffnen Sie die Datei in einem Editor wie VS Code oder sogar in Excel.

Die Spaltenüberschriften des Datensatzes lauten:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Hier sind sie so gruppiert, dass sie sich möglicherweise leichter untersuchen lassen: 
##### Hotelspalten

* `Hotel_Name`, `Hotel_Address`, `lat` (Breitengrad), `lng` (Längengrad)
  * Mit *lat* und *lng* könnten Sie mit Python eine Karte mit den Hotelstandorten erstellen (und diese vielleicht entsprechend negativer und positiver Bewertungen einfärben)
  * Hotel_Address ist für uns nicht offensichtlich nützlich, und wir werden sie wahrscheinlich durch ein Land ersetzen, damit sich die Daten leichter sortieren und durchsuchen lassen

**Spalten mit Hotel-Metadaten**

* `Average_Score`
  * Laut dem Ersteller des Datensatzes ist diese Spalte der *durchschnittliche Wert des Hotels, berechnet anhand des neuesten Kommentars aus dem letzten Jahr*. Das scheint eine ungewöhnliche Berechnungsmethode für den Wert zu sein. Da es sich jedoch um die ausgelesenen Daten handelt, können wir sie vorerst einfach so hinnehmen. 
  
  ✅ Können Sie anhand der anderen Spalten in diesen Daten eine andere Möglichkeit zur Berechnung des Durchschnittswerts finden?

* `Total_Number_of_Reviews`
  * Die Gesamtzahl der Bewertungen, die dieses Hotel erhalten hat – es ist nicht klar, (ohne etwas Code zu schreiben,) ob damit die Bewertungen im Datensatz gemeint sind.
* `Additional_Number_of_Scoring`
  * Das bedeutet, dass eine Bewertung abgegeben wurde, aber die bewertende Person keine positive oder negative Rezension geschrieben hat

**Bewertungsspalten**

- `Reviewer_Score`
  - Dies ist ein numerischer Wert mit höchstens einer Dezimalstelle zwischen den Minimal- und Maximalwerten 2.5 und 10
  - Es wird nicht erklärt, warum 2.5 die niedrigste mögliche Bewertung ist
- `Negative_Review`
  - Wenn eine bewertende Person nichts geschrieben hat, enthält dieses Feld "**Keine negative Bewertung**"
  - Beachten Sie, dass eine bewertende Person in der Spalte für negative Bewertungen eine positive Bewertung schreiben kann (z. B. „An diesem Hotel gibt es nichts auszusetzen“)
- `Review_Total_Negative_Word_Counts`
  - Eine höhere Anzahl negativer Wörter deutet auf eine niedrigere Bewertung hin (ohne die Stimmung zu berücksichtigen)
- `Positive_Review`
  - Wenn eine bewertende Person nichts geschrieben hat, enthält dieses Feld "**Keine positive Bewertung**"
  - Beachten Sie, dass eine bewertende Person in der Spalte für positive Bewertungen eine negative Bewertung schreiben kann (z. B. „An diesem Hotel ist überhaupt nichts gut“)
- `Review_Total_Positive_Word_Counts`
  - Eine höhere Anzahl positiver Wörter deutet auf eine höhere Bewertung hin (ohne die Stimmung zu berücksichtigen)
- `Review_Date` und `days_since_review`
  - Auf eine Bewertung könnte ein Maß für Aktualität oder Veraltung angewendet werden (Ältere Bewertungen sind möglicherweise weniger zutreffend als neuere, weil sich die Hotelleitung geändert hat, renoviert wurde, ein Pool hinzugekommen ist usw.)
- `Tags`
  - Dies sind kurze Beschreibungen, mit denen eine bewertende Person die Art des Aufenthalts angeben kann (z. B. allein oder mit der Familie), die Art des Zimmers, die Aufenthaltsdauer und die Art der Übermittlung der Bewertung. 
  - Leider ist die Verwendung dieser Tags problematisch. Im folgenden Abschnitt wird ihre Nützlichkeit erläutert

**Spalten zu den Bewertenden**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Dies könnte ein Faktor in einem Empfehlungsmodell sein. Wenn Sie beispielsweise feststellen könnten, dass Personen mit Hunderten von Bewertungen eher negative als positive Bewertungen abgeben, wäre das möglicherweise relevant. Die Person, die eine bestimmte Bewertung abgegeben hat, ist jedoch nicht durch einen eindeutigen Code gekennzeichnet und lässt sich daher nicht mit einer Reihe von Bewertungen verknüpfen. Es gibt 30 Personen mit mindestens 100 Bewertungen, aber es ist schwer zu erkennen, wie dies dem Empfehlungsmodell helfen könnte.
- `Reviewer_Nationality`
  - Manche denken vielleicht, dass Menschen bestimmter Nationalitäten aufgrund einer nationalen Neigung eher positive oder negative Bewertungen abgeben. Achten Sie darauf, solche anekdotischen Annahmen nicht in Ihre Modelle einfließen zu lassen. Dabei handelt es sich um nationale (und manchmal auch rassistische) Stereotype. Jede bewertende Person war ein Individuum, das aufgrund eigener Erfahrungen eine Bewertung schrieb. Diese Erfahrungen können durch viele Aspekte geprägt worden sein, etwa frühere Hotelaufenthalte, die zurückgelegte Entfernung und das persönliche Temperament. Es lässt sich kaum begründen, dass die Nationalität der Grund für eine Bewertung war.

##### Beispiele

| Durchschnittlicher Wert | Gesamtzahl der Bewertungen | Bewertung der Gäste | Negative <br />Bewertung                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Positive Bewertung                 | Tags                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Dies ist derzeit kein Hotel, sondern eine Baustelle. Ich wurde früh am Morgen und den ganzen Tag durch unzumutbaren Baulärm terrorisiert, während ich mich nach einer langen Reise ausruhen und im Zimmer arbeiten wollte. Die Leute arbeiteten den ganzen Tag, z. B. mit Presslufthämmern in den angrenzenden Zimmern. Ich bat um einen Zimmerwechsel, aber es war kein ruhiges Zimmer verfügbar. Zu allem Überfluss wurde mir zu viel berechnet. Ich checkte am Abend aus, da ich sehr früh zum Flughafen musste, und erhielt eine entsprechende Rechnung. Einen Tag später belastete das Hotel meine Karte ohne meine Zustimmung erneut mit einem Betrag, der über dem gebuchten Preis lag. Es ist ein schrecklicher Ort. Bestrafen Sie sich nicht selbst, indem Sie hier buchen | Nichts. Schrecklicher Ort. Bleiben Sie fern | Geschäftsreise                                Paar Standard-Doppelzimmer  Aufenthalt: 2 Nächte |

Wie Sie sehen, hatte dieser Gast keinen angenehmen Aufenthalt in diesem Hotel. Das Hotel hat mit 7.8 und 1945 Bewertungen einen guten Durchschnittswert, aber diese Person gab ihm 2.5 und schrieb 115 Wörter darüber, wie schlecht der Aufenthalt war. Wenn sie in der Positive_Review Spalte nichts geschrieben hätte, könnte man vermuten, dass es nichts Positives gab. Doch leider schrieb sie 7 warnende Wörter. Würden wir einfach die Wörter zählen, statt ihre Bedeutung oder Stimmung zu berücksichtigen, könnten wir die Absicht der bewertenden Person falsch einschätzen. Seltsamerweise ist die Bewertung von 2.5 verwirrend: Wenn der Hotelaufenthalt so schlecht war, warum überhaupt Punkte vergeben? Bei genauerer Untersuchung des Datensatzes sehen Sie, dass die niedrigste mögliche Bewertung 2.5 und nicht 0 ist. Die höchste mögliche Bewertung ist 10.

##### Tags

Wie oben erwähnt, erscheint die Idee, `Tags` zur Kategorisierung der Daten zu verwenden, auf den ersten Blick sinnvoll. Leider sind diese Tags nicht standardisiert. Das bedeutet, dass in einem bestimmten Hotel beispielsweise folgende Optionen vorkommen können: *Einzelzimmer*, *Zweibettzimmer*, und *Doppelzimmer*, während sie im nächsten Hotel lauten: *Deluxe-Einzelzimmer*, *Klassisches Queensize-Zimmer*, und *Executive-Kingsize-Zimmer*. Das könnte dasselbe bedeuten, aber es gibt so viele Varianten, dass man sich entscheiden muss:

1. Versuchen, alle Begriffe auf einen Standard zu vereinheitlichen. Das ist sehr schwierig, da nicht klar ist, wie die Umwandlung in den einzelnen Fällen aussehen müsste (z. B. *klassisches Einzelzimmer* wird zugeordnet zu *Einzelzimmer* aber *Superior-Queensize-Zimmer mit Innenhofgarten- oder Stadtblick* lässt sich viel schwieriger zuordnen)

1. Wir können einen NLP-Ansatz verfolgen und die Häufigkeit bestimmter Begriffe messen, etwa *Alleinreisende*, *Geschäftsreisende*, oder *Familien mit kleinen Kindern* wenn sie für die jeweiligen Hotels angegeben werden, und dies bei den Empfehlungen berücksichtigen  

Tags stehen normalerweise (aber nicht immer) in einem einzelnen Feld und enthalten eine Liste von 5 bis 6 durch Kommas getrennten Werten, die Folgendes angeben: *Art der Reise*, *Art der Gäste*, *Zimmerart*, *Anzahl der Nächte*, und *Art des Geräts, mit dem die Bewertung übermittelt wurde*. Da manche Bewertenden nicht alle Felder ausfüllen, (sondern eines leer lassen könnten), stehen die Werte nicht immer in derselben Reihenfolge.

Nehmen wir als Beispiel *Gruppenart*. In diesem Feld gibt es im `Tags` Feld 1025 eindeutige Möglichkeiten, und leider beziehen sich nur einige davon auf eine Gruppe (bei manchen handelt es sich beispielsweise um die Zimmerart). Wenn Sie nur die Einträge herausfiltern, in denen „Familie“ vorkommt, enthalten die Ergebnisse viele *Familienzimmer* Einträge. Wenn Sie den Begriff *mit*, einbeziehen, also die *Familie mit* Werte zählen, sind die Ergebnisse besser: Bei über 80.000 der 515.000 Ergebnisse kommt die Formulierung „Familie mit kleinen Kindern“ oder „Familie mit älteren Kindern“ vor.

Das bedeutet, dass die Spalte „Tags“ für uns nicht völlig nutzlos ist, aber es wird Arbeit erfordern, sie sinnvoll zu nutzen.

##### Durchschnittlicher Hotelwert

Es gibt einige Merkwürdigkeiten oder Unstimmigkeiten im Datensatz, die ich nicht erklären kann. Ich führe sie hier auf, damit Sie bei der Erstellung Ihrer Modelle davon wissen. Wenn Sie eine Erklärung finden, lassen Sie es uns bitte im Diskussionsbereich wissen!

Der Datensatz enthält folgende Spalten zum Durchschnittswert und zur Anzahl der Bewertungen: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Das einzelne Hotel mit den meisten Bewertungen in diesem Datensatz ist das *Britannia International Hotel Canary Wharf* mit 4789 Bewertungen von insgesamt 515.000. Wenn wir uns jedoch den `Total_Number_of_Reviews` Wert für dieses Hotel ansehen, beträgt er 9086. Man könnte vermuten, dass es viele Bewertungen ohne Rezensionstext gibt; vielleicht sollten wir also den Wert der Spalte `Additional_Number_of_Scoring` hinzurechnen. Dieser beträgt 2682. Addiert man ihn zu 4789, ergibt das 7471, was immer noch 1615 weniger als die `Total_Number_of_Reviews`. 

Wenn man die `Average_Score` Spalten betrachtet, könnte man vermuten, dass es sich um den Durchschnitt der Bewertungen im Datensatz handelt. Die Beschreibung auf Kaggle lautet jedoch: "*Durchschnittlicher Wert des Hotels, berechnet anhand des neuesten Kommentars aus dem letzten Jahr*". Das scheint nicht besonders nützlich zu sein, aber wir können anhand der Bewertungen im Datensatz unseren eigenen Durchschnitt berechnen. Beim selben Hotel wird als durchschnittlicher Hotelwert 7.1 angegeben, während der berechnete Wert (durchschnittliche Gästebewertung *im* Datensatz) 6.8 beträgt. Das liegt nahe am angegebenen Wert, ist aber nicht derselbe. Wir können nur vermuten, dass die Bewertungen in den `Additional_Number_of_Scoring` den Durchschnitt auf 7.1 erhöht haben. Da sich diese Annahme leider weder überprüfen noch belegen lässt, ist es schwierig, `Average_Score`, `Additional_Number_of_Scoring` und `Total_Number_of_Reviews` zu verwenden oder ihnen zu vertrauen, wenn sie auf Daten beruhen, die uns nicht vorliegen, oder sich auf solche beziehen.

Erschwerend kommt hinzu, dass der berechnete Durchschnittswert des Hotels mit den zweitmeisten Bewertungen 8.12 beträgt und der Datensatz `Average_Score` 8.1 angibt. Ist dieser korrekte Wert Zufall, oder liegt beim ersten Hotel eine Unstimmigkeit vor? 

Für den Fall, dass diese Hotels Ausreißer sind und vielleicht die meisten Werte übereinstimmen, (einige jedoch aus irgendeinem Grund nicht,) schreiben wir als Nächstes ein kurzes Programm, um die Werte im Datensatz zu untersuchen und ihre korrekte Verwendung zu bestimmen (oder Nichtverwendung) der Werte.

> 🚨 Ein Warnhinweis
>
> Bei der Arbeit mit diesem Datensatz schreiben Sie Code, der etwas aus dem Text berechnet, ohne dass Sie den Text selbst lesen oder analysieren müssen. Das ist das Wesen der NLP: Bedeutung oder Stimmung zu interpretieren, ohne dass ein Mensch dies tun muss. Es kann jedoch sein, dass Sie einige der negativen Bewertungen lesen. Ich rate Ihnen davon ab, denn das müssen Sie nicht. Einige davon sind alberne oder irrelevante negative Hotelbewertungen, etwa „Das Wetter war nicht besonders gut“ – etwas, worauf weder das Hotel noch irgendjemand sonst Einfluss hat. Manche Bewertungen haben aber auch eine dunkle Seite. Negative Bewertungen sind manchmal rassistisch, sexistisch oder altersdiskriminierend. Das ist bedauerlich, aber bei einem Datensatz, der von einer öffentlichen Website erhoben wurde, zu erwarten. Einige Bewertende hinterlassen Bewertungen, die Sie geschmacklos, unangenehm oder verstörend finden würden. Lassen Sie den Code lieber die Stimmung messen, statt die Bewertungen selbst zu lesen und sich dadurch aufzuregen. Allerdings schreibt nur eine Minderheit solche Dinge, aber es gibt sie dennoch. 

## Übung – Daten erkunden
### Daten laden

Das reicht mit der visuellen Untersuchung der Daten. Jetzt schreiben Sie Code und erhalten einige Antworten! In diesem Abschnitt wird die pandas-Bibliothek verwendet. Ihre allererste Aufgabe besteht darin, sicherzustellen, dass Sie die CSV-Daten laden und lesen können. Die pandas-Bibliothek verfügt über einen schnellen CSV-Lader, und das Ergebnis wird wie in den vorherigen Lektionen in einem DataFrame abgelegt. Die CSV-Datei, die wir laden, enthält über eine halbe Million Zeilen, aber nur 17 Spalten. Pandas bietet viele leistungsstarke Möglichkeiten, mit einem DataFrame zu arbeiten, darunter die Möglichkeit, Operationen auf jeder Zeile auszuführen. 

Von nun an finden Sie in dieser Lektion Codeausschnitte, einige Erläuterungen zum Code und eine Diskussion darüber, was die Ergebnisse bedeuten. Verwenden Sie das mitgelieferte _notebook.ipynb_ für Ihren Code.

Beginnen wir mit dem Laden der Datendatei, die Sie verwenden werden:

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

Nachdem die Daten nun geladen sind, können wir einige Operationen damit ausführen. Lassen Sie diesen Code für den nächsten Abschnitt am Anfang Ihres Programms stehen.

## Daten erkunden

In diesem Fall sind die Daten bereits *bereinigt*, Das bedeutet, dass sie einsatzbereit sind und keine Zeichen in anderen Sprachen enthalten, die Algorithmen stören könnten, die ausschließlich englische Zeichen erwarten. 

✅ Möglicherweise müssen Sie mit Daten arbeiten, die zunächst verarbeitet und formatiert werden müssen, bevor NLP-Techniken darauf angewendet werden. Diesmal ist das jedoch nicht nötig. Wie würden Sie mit nicht englischen Zeichen umgehen, wenn es erforderlich wäre?

Nehmen Sie sich einen Moment Zeit, um sicherzustellen, dass Sie die geladenen Daten mit Code erkunden können. Es ist sehr verlockend, sich auf die `Negative_Review` und `Positive_Review` Spalten zu konzentrieren. Sie sind mit natürlichem Text gefüllt, den Ihre NLP-Algorithmen verarbeiten können. Aber warten Sie! Bevor Sie sich mit NLP und Stimmungsanalyse befassen, sollten Sie den folgenden Code ausführen, um festzustellen, ob die im Datensatz angegebenen Werte mit den Werten übereinstimmen, die Sie mit pandas berechnen.

## DataFrame-Operationen

Die erste Aufgabe in dieser Lektion besteht darin, durch Code, der den DataFrame untersucht, zu überprüfen, ob die folgenden Aussagen stimmen (ohne ihn zu verändern).

> Wie bei vielen Programmieraufgaben gibt es mehrere Möglichkeiten, diese Aufgabe zu lösen. Ein guter Rat ist jedoch, die einfachste und unkomplizierteste Methode zu wählen, insbesondere wenn der Code dadurch leichter verständlich ist, wenn Sie später darauf zurückkommen. Für DataFrames gibt es eine umfassende API, die oft eine effiziente Möglichkeit bietet, das Gewünschte zu tun.

Betrachten Sie die folgenden Fragen als Programmieraufgaben und versuchen Sie, sie zu beantworten, ohne sich die Lösung anzusehen. 

1. Geben Sie die *Form* des gerade geladenen DataFrames aus (Die Form gibt die Anzahl der Zeilen und Spalten an)
2. Berechnen Sie die Häufigkeiten der Nationalitäten der Bewertenden:
   1. Wie viele unterschiedliche Werte gibt es für die Spalte `Reviewer_Nationality` und welche sind es?
   2. Welche Nationalität kommt bei den Bewertenden im Datensatz am häufigsten vor (Geben Sie das Land und die Anzahl der Bewertungen aus)?
   3. Welche zehn Nationalitäten kommen als Nächstes am häufigsten vor, und wie oft?
3. Welches Hotel wurde von den Bewertenden der zehn häufigsten Nationalitäten jeweils am häufigsten bewertet?
4. Wie viele Bewertungen gibt es pro Hotel (Häufigkeit des Hotels) im Datensatz?
5. Obwohl es eine `Average_Score` Spalte für jedes Hotel im Datensatz gibt, können Sie auch eine durchschnittliche Bewertung berechnen (indem Sie für jedes Hotel den Durchschnitt aller Bewertungen im Datensatz ermitteln). Fügen Sie Ihrem DataFrame eine neue Spalte mit der Spaltenüberschrift `Calc_Average_Score` hinzu, die diesen berechneten Durchschnitt enthält. 
6. Haben irgendwelche Hotels denselben (auf eine Dezimalstelle gerundeten Wert) `Average_Score` und `Calc_Average_Score`?
   1. Schreiben Sie eine Python-Funktion, die eine Series (Zeile) als Argument entgegennimmt und die Werte vergleicht. Sie soll eine Meldung ausgeben, wenn die Werte nicht gleich sind. Verwenden Sie anschließend die `.apply()` Methode, um die Funktion auf jede Zeile anzuwenden.
7. Berechnen Sie, wie viele Zeilen den Spaltenwert `Negative_Review` „No Negative“ haben, und geben Sie die Anzahl aus 
8. Berechnen Sie, wie viele Zeilen den Spaltenwert `Positive_Review` „No Positive“ haben, und geben Sie die Anzahl aus
9. Berechnen Sie, wie viele Zeilen den Spaltenwert `Positive_Review` „No Positive“ haben, und geben Sie die Anzahl aus **und** `Negative_Review` den Wert „No Negative“ haben
### Code-Lösungen

1. Geben Sie die *Form* des gerade geladenen DataFrames aus (Die Form gibt die Anzahl der Zeilen und Spalten an)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Berechnen Sie die Häufigkeiten der Nationalitäten der Bewertenden:

   1. Wie viele unterschiedliche Werte gibt es für die Spalte `Reviewer_Nationality` und welche sind es?
   2. Welche Nationalität kommt bei den Bewertenden im Datensatz am häufigsten vor (Geben Sie das Land und die Anzahl der Bewertungen aus)?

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

   3. Welche zehn Nationalitäten kommen als Nächstes am häufigsten vor, und wie oft?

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

3. Welches Hotel wurde von den Bewertenden der zehn häufigsten Nationalitäten jeweils am häufigsten bewertet?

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

4. Wie viele Bewertungen gibt es pro Hotel (Häufigkeit des Hotels) im Datensatz?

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
   
   Vielleicht fällt Ihnen auf, dass die *im Datensatz gezählten* Ergebnisse nicht mit dem Wert in `Total_Number_of_Reviews`übereinstimmen. Es ist unklar, ob dieser Wert im Datensatz die Gesamtzahl der Bewertungen des Hotels angibt, von denen jedoch nicht alle erfasst wurden, oder ob er auf einer anderen Berechnung beruht. `Total_Number_of_Reviews` wird aufgrund dieser Unklarheit nicht im Modell verwendet.

5. Obwohl es eine `Average_Score` Spalte für jedes Hotel im Datensatz gibt, können Sie auch eine durchschnittliche Bewertung berechnen (indem Sie für jedes Hotel den Durchschnitt aller Bewertungen im Datensatz ermitteln). Fügen Sie Ihrem DataFrame eine neue Spalte mit der Spaltenüberschrift `Calc_Average_Score` hinzu, die diesen berechneten Durchschnitt enthält. Geben Sie die Spalten `Hotel_Name`, `Average_Score`und `Calc_Average_Score`.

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

   Vielleicht fragen Sie sich auch nach dem Wert `Average_Score` und warum er manchmal vom berechneten Durchschnitt abweicht. Da wir nicht wissen können, warum einige Werte übereinstimmen, andere aber voneinander abweichen, ist es in diesem Fall am sichersten, den Durchschnitt selbst anhand der vorliegenden Bewertungen zu berechnen. Die Abweichungen sind allerdings gewöhnlich sehr gering. Hier sind die Hotels mit den größten Abweichungen zwischen dem Datendurchschnitt und dem berechneten Durchschnitt:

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

   Da nur ein Hotel eine Bewertungsabweichung von mehr als 1 aufweist, können wir die Abweichung wahrscheinlich ignorieren und den berechneten Durchschnitt verwenden.

6. Berechnen Sie, wie viele Zeilen den Spaltenwert `Negative_Review` „No Negative“ haben, und geben Sie die Anzahl aus 

7. Berechnen Sie, wie viele Zeilen den Spaltenwert `Positive_Review` „No Positive“ haben, und geben Sie die Anzahl aus

8. Berechnen Sie, wie viele Zeilen den Spaltenwert `Positive_Review` „No Positive“ haben, und geben Sie die Anzahl aus **und** `Negative_Review` den Wert „No Negative“ haben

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

## Eine andere Möglichkeit

Eine andere Möglichkeit: Elemente ohne Lambdas zählen und sum zum Zählen der Zeilen verwenden:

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

   Vielleicht ist Ihnen aufgefallen, dass es 127 Zeilen gibt, in denen für die Spalten sowohl „No Negative“ als auch „No Positive“ eingetragen ist `Negative_Review` beziehungsweise `Positive_Review` . Das bedeutet, dass die bewertende Person dem Hotel eine numerische Bewertung gegeben, aber keine positive oder negative Rezension verfasst hat. Zum Glück ist dies nur eine kleine Anzahl von Zeilen (127 von 515738 oder 0,02 %)und wird unser Modell oder unsere Ergebnisse wahrscheinlich nicht in irgendeine Richtung verzerren. Vielleicht hätten Sie jedoch nicht erwartet, dass ein Datensatz mit Bewertungen Zeilen ohne Rezensionen enthält. Deshalb lohnt es sich, die Daten zu untersuchen, um solche Zeilen zu finden.

Nachdem Sie den Datensatz nun erkundet haben, werden Sie in der nächsten Lektion die Daten filtern und eine Stimmungsanalyse hinzufügen.

---
## 🚀 Herausforderung

Wie wir in den vorherigen Lektionen gesehen haben, zeigt diese Lektion, wie wichtig es ist, die eigenen Daten und ihre Eigenheiten zu verstehen, bevor man Operationen darauf ausführt. Insbesondere textbasierte Daten müssen sorgfältig geprüft werden. Durchsuchen Sie verschiedene textlastige Datensätze und versuchen Sie herauszufinden, welche Aspekte zu Verzerrungen oder einer verzerrten Stimmung in einem Modell führen könnten. 

## [Quiz nach der Vorlesung](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Wiederholung und Selbststudium

Absolvieren Sie [diesen Lernpfad zu NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) um Tools kennenzulernen, die Sie beim Erstellen von Modellen mit viel Sprach- und Textverarbeitung ausprobieren können.

## Aufgabe 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->