# Analisi del sentiment delle recensioni degli hotel

Ora che hai esplorato il set di dati in dettaglio, è il momento di filtrare le colonne e poi usare tecniche di NLP sul set di dati per ottenere nuove informazioni sugli hotel.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operazioni di filtraggio e analisi del sentiment

Come probabilmente avrai notato, il set di dati presenta alcuni problemi. Alcune colonne contengono informazioni inutili, altre sembrano errate. Se sono corrette, non è chiaro come siano state calcolate e non è possibile verificare autonomamente i risultati con i propri calcoli.

## Esercizio: un po' più di elaborazione dei dati

Pulisci ancora un po' i dati. Aggiungi colonne che saranno utili in seguito, modifica i valori di altre colonne ed elimina completamente alcune colonne.

1. Elaborazione iniziale delle colonne

   1. Elimina `lat` e `lng`

   2. Sostituisci `Hotel_Address` i valori con i seguenti valori (se l'indirizzo contiene il nome della città e del paese, sostituiscilo con la sola città e il paese).

      Queste sono le uniche città e paesi presenti nel set di dati:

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

      Ora puoi eseguire query sui dati a livello di paese:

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

  1. Sostituisci `Total_Number_of_Reviews` con il numero totale di recensioni di quell'hotel effettivamente presenti nel set di dati 

  1. Sostituisci `Average_Score` con il punteggio calcolato da noi

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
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

La `Tag` colonna è problematica perché consiste in un elenco (in formato testuale) memorizzato nella colonna. Purtroppo, l'ordine e il numero di sottosezioni in questa colonna non sono sempre gli stessi. È difficile per una persona individuare le frasi a cui prestare attenzione, perché ci sono 515.000 righe e 1427 hotel, e ciascuno presenta opzioni leggermente diverse tra cui un recensore può scegliere. È qui che l'NLP dà il meglio di sé. Puoi esaminare il testo, trovare le frasi più comuni e contarle.

Purtroppo, non ci interessano le singole parole, ma le frasi composte da più parole (ad esempio *Viaggio di lavoro*). Eseguire un algoritmo di distribuzione delle frequenze per frasi composte da più parole su una quantità di dati simile (6.762.646 parole) potrebbe richiedere moltissimo tempo, ma senza esaminare i dati sembrerebbe una spesa necessaria. È qui che torna utile l'analisi esplorativa dei dati, perché hai visto un campione di tag come `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , puoi iniziare a chiederti se sia possibile ridurre notevolmente l'elaborazione da eseguire. Per fortuna è possibile, ma prima devi seguire alcuni passaggi per individuare i tag di interesse.

### Filtraggio dei tag

Ricorda che l'obiettivo del set di dati è aggiungere il sentiment e colonne che ti aiutino a scegliere l'hotel migliore (per te o, magari, per un cliente che ti ha incaricato di creare un bot che consigli gli hotel). Devi chiederti se i tag siano utili o meno nel set di dati finale. Ecco una possibile interpretazione (se ti servisse il set di dati per altri scopi, tag diversi potrebbero rimanere/nella selezione):

1. Il tipo di viaggio è pertinente e dovrebbe essere mantenuto
2. Il tipo di gruppo di ospiti è importante e dovrebbe essere mantenuto
3. Il tipo di camera, suite o monolocale in cui ha soggiornato l'ospite non è pertinente (tutti gli hotel hanno camere sostanzialmente uguali)
4. Il dispositivo da cui è stata inviata la recensione non è pertinente
5. Il numero di notti trascorse dal recensore *potrebbe* essere pertinente se associassi i soggiorni più lunghi a un maggiore gradimento dell'hotel, ma è un'ipotesi forzata e probabilmente non è rilevante

In sintesi, **mantieni 2 tipi di tag e rimuovi gli altri**.

Per prima cosa, non vuoi contare i tag finché non sono in un formato migliore, quindi devi rimuovere le parentesi quadre e le virgolette. Puoi farlo in diversi modi, ma vuoi usare il più veloce, perché l'elaborazione di molti dati potrebbe richiedere molto tempo. Per fortuna, pandas offre un metodo semplice per eseguire ciascuno di questi passaggi.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Ogni tag diventa qualcosa del tipo: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Poi si presenta un problema. Alcune recensioni, o righe, hanno 5 colonne, altre 3, altre 6. Questo dipende da come è stato creato il set di dati ed è difficile da correggere. Vuoi calcolare la frequenza di ogni frase, ma in ogni recensione le frasi sono in ordine diverso, quindi il conteggio potrebbe risultare errato e a un hotel potrebbe non essere assegnato un tag che meriterebbe.

Invece, sfrutterai a tuo vantaggio il diverso ordine, perché ogni tag è composto da più parole ma è anche separato da una virgola! Il modo più semplice per farlo è creare 6 colonne temporanee, inserendo ciascun tag nella colonna corrispondente alla sua posizione. Puoi poi unire le 6 colonne in un'unica grande colonna ed eseguire il `value_counts()` metodo sulla colonna risultante. Stampando i risultati, vedrai che ci sono 2428 tag univoci. Ecco un piccolo campione:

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
| Camera doppia                    | 35207  |
| Camera doppia standard           | 32248  |
| Camera doppia superior           | 31393  |
| Famiglia con figli più grandi     | 26349  |
| Camera doppia deluxe             | 24823  |
| Camera doppia o matrimoniale con letti singoli            | 22393  |
| Soggiorno di 5 notti                | 20845  |
| Camera doppia o matrimoniale con letti singoli standard   | 17483  |
| Camera doppia classica            | 16989  |
| Camera doppia o matrimoniale con letti singoli superior   | 13570  |
| 2 camere                        | 12393  |

Alcuni tag comuni come `Submitted from a mobile device` non ci sono utili, quindi potrebbe essere una buona idea rimuoverli prima di contare la frequenza delle frasi, ma l'operazione è così rapida che puoi anche lasciarli e ignorarli.

### Rimozione dei tag relativi alla durata del soggiorno

La rimozione di questi tag è il primo passaggio e riduce leggermente il numero totale di tag da prendere in considerazione. Nota che non li elimini dal set di dati: scegli solo di escluderli dai valori da contare/e mantenere nel set di dati delle recensioni.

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

Esiste una grande varietà di camere, suite, monolocali, appartamenti e così via. Indicano più o meno tutti la stessa cosa e non ti sono pertinenti, quindi escludili dal conteggio.

| Tipo di camera                  | Conteggio |
| ----------------------------- | ----- |
| Camera doppia                   | 35207 |
| Camera doppia standard         | 32248 |
| Camera doppia superior          | 31393 |
| Camera doppia deluxe           | 24823 |
| Camera doppia o matrimoniale con letti singoli           | 22393 |
| Camera doppia o matrimoniale con letti singoli standard | 17483 |
| Camera doppia classica           | 16989 |
| Camera doppia o matrimoniale con letti singoli superior | 13570 |

Infine, e questo è fantastico (perché non ha richiesto molta elaborazione), ti rimarranno i seguenti *utili* tag:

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

Si potrebbe sostenere che `Travellers with friends` sia uguale a `Group` più o meno, e sarebbe ragionevole unire i due tag come sopra. Il codice per individuare i tag corretti si trova in [il notebook Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

L'ultimo passaggio consiste nel creare nuove colonne per ciascuno di questi tag. Poi, per ogni riga di recensione, se la colonna `Tag` corrisponde a una delle nuove colonne, aggiungi 1; altrimenti, aggiungi 0. Il risultato finale sarà un conteggio di quanti recensori hanno scelto questo hotel (nel complesso) per esempio per un viaggio di lavoro o di piacere, oppure per portare con sé un animale domestico; si tratta di informazioni utili quando si consiglia un hotel.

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

Infine, salva il set di dati così com'è ora, assegnandogli un nuovo nome.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operazioni di analisi del sentiment

In questa sezione finale applicherai l'analisi del sentiment alle colonne delle recensioni e salverai i risultati in un set di dati.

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

### Rimozione delle parole vuote

Se eseguissi l'analisi del sentiment sulle colonne delle recensioni negative e positive, potrebbe richiedere molto tempo. Nei test effettuati su un laptop di prova potente con una CPU veloce, ci sono voluti dai 12 ai 14 minuti, a seconda della libreria di analisi del sentiment utilizzata. È un tempo (relativamente) lungo, quindi vale la pena verificare se sia possibile ridurlo. 

La rimozione delle parole vuote, cioè le parole inglesi comuni che non modificano il sentiment di una frase, è il primo passaggio. Rimuovendole, l'analisi del sentiment dovrebbe essere più veloce senza perdere precisione (poiché le parole vuote non influiscono sul sentiment, ma rallentano l'analisi). 

La recensione negativa più lunga era di 395 parole, ma dopo aver rimosso le parole vuote ne conta 195.

La rimozione delle parole vuote è anche un'operazione rapida: rimuoverle da 2 colonne di recensioni su 515.000 righe ha richiesto 3,3 secondi sul dispositivo di prova. A seconda della velocità della CPU del tuo dispositivo, della RAM, della presenza o meno di un SSD e di altri fattori, potrebbe richiedere un po' più o un po' meno tempo. Dato che l'operazione è relativamente breve, se migliora i tempi dell'analisi del sentiment vale la pena eseguirla.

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

### Esecuzione dell'analisi del sentiment

Ora dovresti calcolare l'analisi del sentiment per entrambe le colonne delle recensioni negative e positive e memorizzare i risultati in 2 nuove colonne. Per valutare il sentiment, lo confronterai con il punteggio assegnato dal recensore alla stessa recensione. Per esempio, se l'analisi del sentiment attribuisce alla recensione negativa un sentiment pari a 1 (sentiment estremamente positivo) e alla recensione positiva un sentiment pari a 1, ma il recensore ha assegnato all'hotel il punteggio più basso possibile, allora il testo della recensione non corrisponde al punteggio oppure l'analizzatore del sentiment non è riuscito a riconoscere correttamente il sentiment. È prevedibile che alcuni punteggi del sentiment siano completamente errati, e spesso sarà possibile spiegarne il motivo: per esempio, la recensione potrebbe essere estremamente sarcastica, come «Certo, ho ADORATO dormire in una stanza senza riscaldamento», e l'analizzatore del sentiment potrebbe interpretarla come positiva, anche se chiunque la leggesse capirebbe il sarcasmo. 

NLTK mette a disposizione diversi analizzatori del sentiment con cui fare pratica; puoi sostituirli e vedere se il sentiment risulta più o meno accurato. Qui viene utilizzata l'analisi del sentiment VADER.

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

Più avanti nel programma, quando sarai pronto a calcolare il sentiment, potrai applicarlo a ogni recensione nel modo seguente:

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

L'ultima cosa da fare con il file prima di usarlo nella sfida è salvarlo! Dovresti anche valutare di riordinare tutte le nuove colonne, così sarà più facile lavorarci (per una persona è solo una modifica estetica).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Dovresti eseguire tutto il codice per [il notebook di analisi](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (dopo aver eseguito [il notebook di filtraggio](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) per generare il file Hotel_Reviews_Filtered.csv).

Ricapitolando, i passaggi sono:

1. File del dataset originale **Hotel_Reviews.csv** è stato esplorato nella lezione precedente con [il notebook di esplorazione](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv viene filtrato con [il notebook di filtraggio](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) dando origine a **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv viene elaborato con [il notebook di analisi del sentiment](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) dando origine a **Hotel_Reviews_NLP.csv**
4. Usa Hotel_Reviews_NLP.csv nella sfida NLP qui sotto

### Conclusione

All'inizio avevi un dataset con colonne e dati, ma non tutto poteva essere verificato o utilizzato. Hai esplorato i dati, eliminato ciò che non ti serviva, convertito i tag in qualcosa di utile, calcolato le tue medie, aggiunto alcune colonne relative al sentiment e, si spera, imparato qualcosa di interessante sull'elaborazione del testo naturale.

## [Quiz di fine lezione](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Sfida

Ora che hai analizzato il sentiment del tuo dataset, prova a usare le strategie che hai imparato in questo percorso didattico (magari il clustering?) per individuare schemi nel sentiment. 

## Ripasso e studio autonomo

Segui [questo modulo Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) per saperne di più e usare strumenti diversi per esplorare il sentiment nei testi.
## Compito 

[Prova un dataset diverso](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->