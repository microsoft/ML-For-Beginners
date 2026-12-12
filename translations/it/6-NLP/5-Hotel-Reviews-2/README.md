# Analisi del sentiment delle recensioni degli hotel

Ora che hai esplorato il set di dati in dettaglio, è il momento di filtrare le colonne e poi usare tecniche NLP sul set di dati per ottenere nuove informazioni sugli hotel.

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operazioni di filtraggio e analisi del sentiment

Come avrai probabilmente notato, il set di dati presenta alcuni problemi. Alcune colonne sono riempite con informazioni inutili, altre sembrano errate. Se sono corrette, non è chiaro come siano state calcolate e non è possibile verificarle in modo indipendente con i propri calcoli.

## Esercizio: un po’ più di elaborazione dei dati

Pulisci ancora un po’ i dati. Aggiungi colonne che saranno utili in seguito, modifica i valori di altre colonne ed elimina completamente alcune colonne.

1. Elaborazione iniziale delle colonne

   1. Elimina `lat` e `lng`

   2. Sostituisci `Hotel_Address` i valori con i seguenti valori (se l’indirizzo contiene il nome della città e del paese, sostituiscilo con la sola città e il paese).

      Queste sono le uniche città e gli unici paesi presenti nel set di dati:

      Amsterdam, Paesi Bassi

      Barcellona, Spagna

      Londra, Regno Unito

      Milano, Italia

      Parigi, Francia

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

      Ora puoi interrogare i dati a livello di paese:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Paesi Bassi |    105     |
      | Barcellona, Spagna       |    211     |
      | Londra, Regno Unito |    400     |
      | Milano, Italia           |    162     |
      | Parigi, Francia          |    458     |
      | Vienna, Austria        |    158     |

2. Elabora le colonne delle metarecensioni degli hotel

  1. Elimina `Additional_Number_of_Scoring`

  1. Sostituisci `Total_Number_of_Reviews` con il numero totale di recensioni per quell’hotel effettivamente presenti nel set di dati 

  1. Sostituisci `Average_Score` con un punteggio calcolato da noi

  ```python
  # Drop `Additional_Number_of_Scoring`
  df.drop(["Additional_Number_of_Scoring"], axis = 1, inplace=True)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Elabora le colonne delle recensioni

   1. Elimina `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` e `days_since_review`

   2. Mantieni `Reviewer_Score`, `Negative_Review`, e `Positive_Review` così come sono,
     
   3. Mantieni `Tags` per ora

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Elabora le colonne dei recensori

  1. Elimina `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Mantieni `Reviewer_Nationality`

### Colonne dei tag

La `Tag` colonna è problematica perché contiene un elenco (in formato testo) memorizzato nella colonna. Purtroppo, l’ordine e il numero delle sottosezioni in questa colonna non sono sempre gli stessi. Per una persona è difficile individuare le frasi corrette che interessano, perché ci sono 515.000 righe e 1.427 hotel, ciascuno con opzioni leggermente diverse che un recensore può selezionare. È qui che l’NLP dà il meglio di sé. Puoi analizzare il testo, trovare le frasi più comuni e contarle.

Purtroppo, non ci interessano le singole parole, ma le frasi composte da più parole (ad es. *Viaggio di lavoro*). Eseguire un algoritmo di distribuzione delle frequenze per frasi composte da più parole su una quantità di dati simile (6.762.646 parole) potrebbe richiedere moltissimo tempo, ma, senza esaminare i dati, sembrerebbe una spesa inevitabile. È qui che l’analisi esplorativa dei dati si rivela utile: avendo visto un campione di tag come `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , puoi iniziare a chiederti se sia possibile ridurre notevolmente l’elaborazione da eseguire. Per fortuna è possibile, ma prima devi seguire alcuni passaggi per determinare quali tag ti interessano.

### Filtraggio dei tag

Ricorda che l’obiettivo del set di dati è aggiungere il sentiment e colonne che ti aiutino a scegliere l’hotel migliore (per te o, magari, per un cliente che ti ha chiesto di creare un bot per consigliare hotel). Devi chiederti se i tag siano utili o meno nel set di dati finale. Ecco una possibile interpretazione (se ti servisse il set di dati per altri scopi, potresti mantenere tag diversi/e scartare quelli selezionati):

1. Il tipo di viaggio è rilevante e va mantenuto
2. Il tipo di gruppo di ospiti è importante e va mantenuto
3. Il tipo di camera, suite o monolocale in cui ha soggiornato l’ospite è irrilevante (tutti gli hotel hanno sostanzialmente le stesse camere)
4. Il dispositivo da cui è stata inviata la recensione è irrilevante
5. Il numero di notti di soggiorno del recensore *potrebbe* essere rilevante se associassi i soggiorni più lunghi a un maggiore gradimento dell’hotel, ma sarebbe un’ipotesi azzardata ed è probabilmente irrilevante

In sintesi, **mantieni 2 tipi di tag ed elimina gli altri**.

Per prima cosa, non vuoi contare i tag finché non sono in un formato migliore: ciò significa rimuovere le parentesi quadre e le virgolette. Puoi farlo in diversi modi, ma è meglio scegliere quello più veloce, perché elaborare molti dati potrebbe richiedere parecchio tempo. Per fortuna, pandas offre un modo semplice per eseguire ciascuno di questi passaggi.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Ogni tag diventa qualcosa del genere: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Poi individuiamo un problema. Alcune recensioni, o righe, hanno 5 colonne, altre 3, altre 6. Questo dipende da come è stato creato il set di dati ed è difficile da correggere. Vuoi ottenere il conteggio delle frequenze di ogni frase, ma l’ordine varia da una recensione all’altra, quindi il conteggio potrebbe essere impreciso e un hotel potrebbe non ricevere un tag che meriterebbe.

Invece, userai a tuo vantaggio il diverso ordine, perché ogni tag è composto da più parole ma è anche separato da una virgola! Il modo più semplice per farlo è creare 6 colonne temporanee e inserire ciascun tag nella colonna corrispondente alla sua posizione nell’elenco. Puoi quindi unire le 6 colonne in un’unica grande colonna ed eseguire il `value_counts()` metodo sulla colonna risultante. Stampando il risultato, vedrai che ci sono 2.428 tag univoci. Ecco un piccolo campione:

| Tag                            | Conteggio  |
| ------------------------------ | ------ |
| Viaggio di piacere                   | 417778 |
| Inviata da un dispositivo mobile | 307640 |
| Coppia                         | 252294 |
| Soggiorno di 1 notte                 | 193645 |
| Soggiorno di 2 notti                | 133937 |
| Viaggiatore singolo                  | 108545 |
| Soggiorno di 3 notti                | 95821  |
| Viaggio di lavoro                  | 82939  |
| Gruppo                          | 65392  |
| Famiglia con bambini piccoli     | 61015  |
| Soggiorno di 4 notti                | 47817  |
| Camera matrimoniale                    | 35207  |
| Camera matrimoniale standard           | 32248  |
| Camera matrimoniale superior           | 31393  |
| Famiglia con figli più grandi     | 26349  |
| Camera matrimoniale deluxe             | 24823  |
| Camera matrimoniale o doppia con letti singoli            | 22393  |
| Soggiorno di 5 notti                | 20845  |
| Camera matrimoniale o doppia con letti singoli standard   | 17483  |
| Camera matrimoniale classica            | 16989  |
| Camera matrimoniale o doppia con letti singoli superior   | 13570  |
| 2 camere                        | 12393  |

Alcuni tag comuni, come `Submitted from a mobile device` non ci sono utili, quindi potrebbe essere una buona idea rimuoverli prima di contare la frequenza delle frasi; tuttavia, l’operazione è così veloce che puoi anche lasciarli e ignorarli.

### Rimozione dei tag relativi alla durata del soggiorno

La rimozione di questi tag è il primo passaggio e riduce leggermente il numero totale di tag da considerare. Nota che non li elimini dal set di dati: scegli solo di escluderli dal conteggio dei valori/da mantenere nel set di dati delle recensioni.

| Durata del soggiorno   | Conteggio  |
| ---------------- | ------ |
| Soggiorno di 1 notte   | 193645 |
| Soggiorno di 2 notti | 133937 |
| Soggiorno di 3 notti  | 95821  |
| Soggiorno di 4 notti | 47817  |
| Soggiorno di 5 notti  | 20845  |
| Soggiorno di 6 notti | 9776   |
| Soggiorno di 7 notti  | 7399   |
| Soggiorno di 8 notti | 2502   |
| Soggiorno di 9 notti  | 1293   |
| ...              | ...    |

Esiste una grande varietà di camere, suite, monolocali, appartamenti e così via. In sostanza significano tutti più o meno la stessa cosa e non sono rilevanti per te, quindi escludili dall’analisi.

| Tipo di camera                  | Conteggio |
| ----------------------------- | ----- |
| Camera matrimoniale                   | 35207 |
| Camera matrimoniale standard         | 32248 |
| Camera matrimoniale superior          | 31393 |
| Camera matrimoniale deluxe           | 24823 |
| Camera matrimoniale o doppia con letti singoli           | 22393 |
| Camera matrimoniale o doppia con letti singoli standard | 17483 |
| Camera matrimoniale classica           | 16989 |
| Camera matrimoniale o doppia con letti singoli superior | 13570 |

Infine, e questa è una bella notizia (perché non ha richiesto molta elaborazione), otterrai i seguenti *utili* tag:

| Tag                                           | Conteggio  |
| --------------------------------------------- | ------ |
| Viaggio di piacere                                  | 417778 |
| Coppia                                        | 252294 |
| Viaggiatore singolo                                | 108545 |
| Viaggio di lavoro                                 | 82939  |
| Gruppo (insieme a Viaggiatori con amici) | 67535  |
| Famiglia con bambini piccoli                    | 61015  |
| Famiglia con figli più grandi                   | 26349  |
| Con un animale domestico                                   | 1405   |

Si potrebbe sostenere che `Travellers with friends` equivale a `Group` più o meno, e sarebbe ragionevole unire i due tag come sopra. Il codice per individuare i tag corretti si trova in [il notebook Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

L’ultimo passaggio consiste nel creare nuove colonne per ciascuno di questi tag. Poi, per ogni riga di recensione, se la `Tag` colonna corrisponde a una delle nuove colonne, aggiungi 1; in caso contrario, aggiungi 0. Il risultato finale sarà un conteggio del numero di recensori che hanno scelto questo hotel (nel complesso) per esempio per un viaggio di lavoro anziché di piacere, o per portare con sé un animale domestico. Si tratta di informazioni utili quando si consiglia un hotel.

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

### Salva il file

Infine, salva il set di dati nello stato attuale con un nuovo nome.

```python
df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1, inplace=True)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operazioni di analisi del sentiment

In questa sezione finale applicherai l’analisi del sentiment alle colonne delle recensioni e salverai i risultati in un set di dati.

## Esercizio: caricare e salvare i dati filtrati

Nota che ora stai caricando il set di dati filtrato salvato nella sezione precedente, **non** il set di dati originale.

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

### Rimozione delle stopword

Eseguire l’analisi del sentiment sulle colonne delle recensioni negative e positive potrebbe richiedere molto tempo. Nei test effettuati su un potente portatile di prova con una CPU veloce, l’operazione ha richiesto dai 12 ai 14 minuti, a seconda della libreria di analisi del sentiment utilizzata. È un tempo (relativamente) lungo, quindi vale la pena verificare se sia possibile ridurlo. 

La rimozione delle stopword, ovvero delle parole inglesi comuni che non modificano il sentiment di una frase, è il primo passaggio. Rimuovendole, l’analisi del sentiment dovrebbe essere più veloce, senza diventare meno accurata (poiché le stopword non influiscono sul sentiment, ma rallentano l’analisi). 

La recensione negativa più lunga conteneva 395 parole, ma dopo aver rimosso le stopword ne contiene 195.

La rimozione delle stopword è anche un’operazione veloce: eliminarle da 2 colonne di recensioni su 515.000 righe ha richiesto 3,3 secondi sul dispositivo di prova. Per te potrebbe volerci un po’ più o un po’ meno, a seconda della velocità della CPU del dispositivo, della RAM, della presenza o meno di un SSD e di altri fattori. La relativa brevità dell’operazione significa che vale la pena eseguirla se consente di ridurre i tempi dell’analisi del sentiment.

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

### Esecuzione dell’analisi del sentiment

Ora dovresti calcolare l’analisi del sentiment per entrambe le colonne delle recensioni, negative e positive, e memorizzare il risultato in 2 nuove colonne. Per verificare il sentiment, lo confronterai con il punteggio assegnato dal recensore alla stessa recensione. Per esempio, se l’analisi del sentiment considera la recensione negativa positiva al livello 1 (sentiment estremamente positivo) e assegna un sentiment di 1 a una recensione positiva, ma il recensore ha attribuito all’hotel il punteggio più basso possibile, allora il testo della recensione non corrisponde al punteggio oppure l’analizzatore del sentiment non è riuscito a riconoscere correttamente il sentiment. È prevedibile che alcuni punteggi del sentiment siano del tutto errati; spesso sarà possibile spiegarne il motivo. Per esempio, la recensione potrebbe essere estremamente sarcastica: «Certo che mi è PIACIUTO moltissimo dormire in una camera senza riscaldamento», e l’analizzatore potrebbe interpretarla come positiva, anche se una persona capirebbe che si tratta di sarcasmo. 

NLTK mette a disposizione diversi analizzatori del sentiment con cui fare pratica; puoi provarli e verificare se il risultato è più o meno accurato. Qui viene utilizzata l’analisi del sentiment VADER.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: un modello parsimonioso basato su regole per l'analisi del sentiment dei testi dei social media. Ottava conferenza internazionale su weblog e social media (ICWSM-14). Ann Arbor, MI, giugno 2014.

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

Più avanti nel programma, quando sarai pronto a calcolare il sentiment, puoi applicarlo a ogni recensione come segue:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Sul mio computer ci vogliono circa 120 secondi, ma il tempo varia da un computer all'altro. Se vuoi stampare i risultati e verificare se il sentiment corrisponde alla recensione:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

L'ultima cosa da fare con il file prima di usarlo nella sfida è salvarlo! Dovresti anche valutare di riordinare tutte le nuove colonne in modo che sia facile lavorarci (per una persona, è una modifica estetica).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Dovresti eseguire tutto il codice per [il notebook di analisi](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (dopo aver eseguito [il tuo notebook di filtraggio](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) per generare il Hotel_Reviews_Filteredfile .csv).

Per riepilogare, i passaggi sono:

1. File del dataset originale **Hotel_Reviews.csv** è stato esplorato nella lezione precedente con [il notebook esploratore](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv è filtrato dal [notebook di filtraggio](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) con il risultato di **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv è elaborato dal [notebook di analisi del sentiment](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) con il risultato di **Hotel_Reviews_NLP.csv**
4. Usa Hotel_Reviews_NLP.csv nella sfida NLP qui sotto

### Conclusione

All'inizio avevi un dataset con colonne e dati, ma non era possibile verificare o usare tutti i dati. Hai esplorato i dati, eliminato ciò che non ti serviva, convertito le etichette in qualcosa di utile, calcolato le tue medie, aggiunto alcune colonne relative al sentiment e, si spera, imparato cose interessanti sull'elaborazione del testo in linguaggio naturale.

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Sfida

Ora che hai analizzato il sentiment del tuo dataset, verifica se riesci a usare le strategie che hai appreso in questo programma di studi (forse il clustering?) per individuare modelli relativi al sentiment. 

## Ripasso e studio autonomo

Segui [questo modulo Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) per saperne di più e usare strumenti diversi per esplorare il sentiment nel testo.
## Compito 

[Prova un dataset diverso](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->