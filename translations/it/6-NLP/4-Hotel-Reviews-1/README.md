# Analisi del sentiment delle recensioni degli hotel: elaborazione dei dati

In questa sezione userai le tecniche apprese nelle lezioni precedenti per svolgere un’analisi esplorativa dei dati su un ampio set di dati. Dopo aver compreso bene l’utilità delle varie colonne, imparerai: 

- come rimuovere le colonne non necessarie
- come calcolare nuovi dati a partire dalle colonne esistenti
- come salvare il set di dati risultante per usarlo nella sfida finale

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introduzione

Finora hai imparato che i dati testuali sono molto diversi da quelli numerici. Se un testo è stato scritto o pronunciato da una persona, può essere analizzato per individuare schemi e frequenze, sentiment e significato. In questa lezione lavorerai con un set di dati reale e una sfida concreta: **[515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** e include una [licenza CC0: Pubblico dominio](https://creativecommons.org/publicdomain/zero/1.0/). È stato estratto da Booking.com da fonti pubbliche. Il creatore del set di dati è Jiashen Liu.

### Preparazione

Ti serviranno:

* La possibilità di eseguire notebook .ipynb con Python 3
* pandas
* NLTK, [che dovresti installare localmente](https://www.nltk.org/install.html)
* Il set di dati disponibile su Kaggle [515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Una volta estratto, occupa circa 230 MB. Scaricalo nella cartella principale `/data` associata a queste lezioni di NLP.

## Analisi esplorativa dei dati

Questa sfida presuppone che tu stia creando un bot per consigliare hotel usando l’analisi del sentiment e i punteggi delle recensioni degli ospiti. Il set di dati che userai contiene recensioni di 1493 hotel diversi in 6 città. 

Usando Python, un set di dati di recensioni di hotel e l’analisi del sentiment di NLTK, potresti scoprire:

* Quali sono le parole e le frasi più usate nelle recensioni?
* I *tag* ufficiali che descrivono un hotel sono correlati ai punteggi delle recensioni (ad esempio, le recensioni più negative per un determinato hotel sono scritte da  *Famiglie con bambini piccoli* piuttosto che da *Viaggiatori singoli*, il che potrebbe indicare che è più adatto ai *Viaggiatori singoli*?)
* I punteggi del sentiment di NLTK «concordano» con il punteggio numerico assegnato dal recensore dell’hotel?

#### Set di dati

Esploriamo il set di dati che hai scaricato e salvato in locale. Apri il file con un editor come VS Code o anche Excel.

Le intestazioni del set di dati sono le seguenti:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Ecco le colonne raggruppate in un modo che potrebbe renderle più facili da esaminare: 
##### Colonne dell’hotel

* `Hotel_Name`, `Hotel_Address`, `lat` (latitudine), `lng` (longitudine)
  * Usando *lat* e *lng* potresti creare con Python una mappa che mostri la posizione degli hotel (magari usando colori diversi per le recensioni negative e positive)
  * Hotel_Address non ci è chiaramente utile e probabilmente la sostituiremo con il paese per facilitare l’ordinamento e la ricerca

**Colonne delle meta-recensioni degli hotel**

* `Average_Score`
  * Secondo il creatore del set di dati, questa colonna indica il *punteggio medio dell’hotel, calcolato sulla base del commento più recente dell’ultimo anno*. È un modo insolito di calcolare il punteggio, ma questi sono i dati estratti; per ora possiamo prenderli per buoni. 
  
  ✅ Sulla base delle altre colonne di questi dati, riesci a pensare a un altro modo per calcolare il punteggio medio?

* `Total_Number_of_Reviews`
  * Il numero totale di recensioni ricevute da questo hotel: non è chiaro (senza scrivere del codice) se si riferisca alle recensioni presenti nel set di dati.
* `Additional_Number_of_Scoring`
  * Significa che è stato assegnato un punteggio alla recensione, ma il recensore non ha scritto una recensione positiva o negativa

**Colonne delle recensioni**

- `Reviewer_Score`
  - È un valore numerico con al massimo una cifra decimale, compreso tra il valore minimo di 2.5 e quello massimo di 10
  - Non viene spiegato perché 2.5 sia il punteggio minimo possibile
- `Negative_Review`
  - Se un recensore non ha scritto nulla, questo campo conterrà "**Nessun commento negativo**"
  - Nota che un recensore potrebbe scrivere un commento positivo nella colonna delle recensioni negative (ad es. «non c’è niente di negativo in questo hotel»)
- `Review_Total_Negative_Word_Counts`
  - Un numero più alto di parole negative indica un punteggio più basso (senza verificare il sentiment)
- `Positive_Review`
  - Se un recensore non ha scritto nulla, questo campo conterrà "**Nessun commento positivo**"
  - Nota che un recensore potrebbe scrivere un commento negativo nella colonna delle recensioni positive (ad es. «non c’è proprio niente di bello in questo hotel»)
- `Review_Total_Positive_Word_Counts`
  - Un numero più alto di parole positive indica un punteggio più alto (senza verificare il sentiment)
- `Review_Date` e `days_since_review`
  - Si potrebbe applicare una misura di attualità o obsolescenza della recensione (le recensioni più vecchie potrebbero essere meno accurate di quelle recenti, perché la direzione dell’hotel potrebbe essere cambiata, potrebbero essere stati fatti lavori di ristrutturazione o aggiunta una piscina, ecc.)
- `Tags`
  - Sono brevi descrittori che un recensore può selezionare per indicare il tipo di ospite che era (ad es. viaggiatore singolo o famiglia), il tipo di camera, la durata del soggiorno e il modo in cui è stata inviata la recensione. 
  - Purtroppo, usare questi tag è problematico: consulta la sezione qui sotto che ne discute l’utilità

**Colonne dei recensori**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Questo potrebbe essere un fattore in un modello di raccomandazione: per esempio, se si potesse stabilire che i recensori più prolifici, con centinaia di recensioni, tendono a essere più negativi che positivi. Tuttavia, il recensore di una determinata recensione non è identificato con un codice univoco e quindi non può essere collegato a un insieme di recensioni. Ci sono 30 recensori con 100 o più recensioni, ma è difficile capire come questo possa aiutare il modello di raccomandazione.
- `Reviewer_Nationality`
  - Qualcuno potrebbe pensare che certe nazionalità siano più propense a lasciare recensioni positive o negative per una predisposizione nazionale. Fai attenzione a non incorporare nei tuoi modelli simili convinzioni aneddotiche. Si tratta di stereotipi nazionali (e talvolta razziali) , e ogni recensore era una persona che scriveva una recensione basata sulla propria esperienza. Questa potrebbe essere stata influenzata da molti fattori, come i precedenti soggiorni in hotel, la distanza percorsa e il temperamento personale. È difficile sostenere che la nazionalità fosse la causa del punteggio assegnato alla recensione.

##### Esempi

| Punteggio medio | Numero totale di recensioni | Punteggio del recensore | Negativa <br />Recensione                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Recensione positiva                 | Tag                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Al momento non è un hotel, ma un cantiere. Sono stato terrorizzato fin dal mattino presto e per tutto il giorno dal rumore inaccettabile dei lavori, mentre cercavo di riposare dopo un lungo viaggio e lavoravo in camera. Si è lavorato tutto il giorno, ad esempio con martelli pneumatici nelle camere adiacenti. Ho chiesto di cambiare camera, ma non ce n’erano di silenziose. Per peggiorare le cose, mi è stato addebitato un importo eccessivo. Ho fatto il check-out la sera perché dovevo prendere un volo molto presto e ho ricevuto una fattura corretta. Il giorno dopo l’hotel ha effettuato un altro addebito senza il mio consenso, superiore al prezzo prenotato. È un posto terribile. Non punirti prenotando qui | Niente. Posto terribile. State alla larga | Viaggio di lavoro                                Coppia Camera doppia standard  Soggiorno di 2 notti |

Come puoi vedere, questo ospite non ha trascorso un soggiorno piacevole in questo hotel. L’hotel ha un buon punteggio medio di 7.8 e 1945 recensioni, ma questo recensore gli ha assegnato 2.5 e ha scritto 115 parole per descrivere quanto sia stato negativo il soggiorno. Se non avesse scritto nulla nella colonna Positive_Review delle recensioni positive, potresti dedurre che non ci fosse niente di positivo, ma invece ha scritto 7 parole di avvertimento. Se contassimo solo le parole invece del loro significato o sentiment, potremmo farci un’idea distorta delle intenzioni del recensore. Stranamente, il punteggio di 2.5 è sconcertante: se il soggiorno in quell’hotel è stato così brutto, perché assegnare dei punti? Esaminando attentamente il set di dati, vedrai che il punteggio minimo possibile è 2.5, non 0. Il punteggio massimo possibile è 10.

##### Tag

Come accennato sopra, a prima vista l’idea di usare `Tags` per classificare i dati ha senso. Purtroppo questi tag non sono standardizzati, il che significa che, in un dato hotel, le opzioni potrebbero essere *Camera singola*, *Camera doppia con letti singoli*, e *Camera matrimoniale*, mentre nell’hotel successivo potrebbero essere *Camera singola deluxe*, *Camera queen classica*, e *Camera king executive*. Potrebbero indicare le stesse cose, ma esistono così tante varianti che ci si trova a dover scegliere tra:

1. Provare a uniformare tutti i termini, un compito molto difficile, perché non è chiaro quale percorso di conversione seguire in ogni caso (ad es. *Camera singola classica* corrisponde a *Camera singola* ma *Camera queen superior con vista sul giardino interno o sulla città* è molto più difficile da mappare)

1. Possiamo adottare un approccio NLP e misurare la frequenza di determinati termini, come *Viaggiatore singolo*, *Viaggiatore d’affari*, o *Famiglia con bambini piccoli* riferiti a ciascun hotel, e tenerne conto nella raccomandazione  

Di solito i tag sono (ma non sempre) un singolo campo che contiene un elenco di 5 o 6 valori separati da virgole, corrispondenti a *Tipo di viaggio*, *Tipo di ospiti*, *Tipo di camera*, *Numero di notti*, e *Tipo di dispositivo usato per inviare la recensione*. Tuttavia, poiché alcuni recensori non compilano tutti i campi (potrebbero lasciarne uno vuoto), i valori non sono sempre nello stesso ordine.

Prendiamo come esempio *Tipo di gruppo*. In questo campo della `Tags` colonna ci sono 1025 possibilità uniche e, purtroppo, solo alcune si riferiscono a un gruppo (altre indicano, per esempio, il tipo di camera). Se filtri solo quelle che menzionano la famiglia, i risultati includono molte *risultati relativi al tipo di camera familiare. Se includi il termine* con *cioè conti i*, valori «Famiglia con» *valori* i risultati sono migliori: oltre 80.000 dei 515.000 risultati contengono la frase «Famiglia con bambini piccoli» o «Famiglia con figli più grandi».

Questo significa che la colonna dei tag non è del tutto inutile, ma servirà del lavoro per renderla utile.

##### Punteggio medio dell’hotel

Nel set di dati ci sono diverse stranezze o incongruenze che non riesco a spiegare, ma le illustro qui affinché tu ne sia al corrente mentre crei i tuoi modelli. Se riesci a capirne il motivo, faccelo sapere nella sezione di discussione!

Il set di dati contiene le seguenti colonne relative al punteggio medio e al numero di recensioni: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

L’unico hotel con il maggior numero di recensioni in questo set di dati è *Britannia International Hotel Canary Wharf* con 4789 recensioni su 515.000. Ma se guardiamo il valore `Total_Number_of_Reviews` di questo hotel, è 9086. Potresti dedurre che ci siano molti più punteggi che recensioni, quindi forse dovremmo aggiungere il valore della colonna `Additional_Number_of_Scoring` . Quel valore è 2682 e, sommato a 4789, dà 7471, ancora 1615 in meno del `Total_Number_of_Reviews`. 

Se consideri le colonne `Average_Score` , potresti dedurre che sia la media delle recensioni presenti nel set di dati, ma la descrizione su Kaggle è "*Punteggio medio dell’hotel, calcolato sulla base del commento più recente dell’ultimo anno*". Non sembra molto utile, ma possiamo calcolare una nostra media usando i punteggi delle recensioni nel set di dati. Prendendo come esempio lo stesso hotel, il punteggio medio dell’hotel è indicato come 7.1, mentre il punteggio calcolato (medio assegnato dai recensori *nel* set di dati) è 6.8. È un valore vicino, ma non uguale; possiamo solo supporre che i punteggi assegnati nelle recensioni `Additional_Number_of_Scoring` abbiano portato la media a 7.1. Purtroppo, non potendo verificare o dimostrare questa ipotesi, è difficile usare o considerare affidabili `Average_Score`, `Additional_Number_of_Scoring` e `Total_Number_of_Reviews` quando si basano su dati che non abbiamo, o vi fanno riferimento.

A complicare ulteriormente le cose, l’hotel con il secondo numero più alto di recensioni ha un punteggio medio calcolato di 8.12 e il valore del set di dati `Average_Score` è 8.1. Questa corrispondenza è casuale oppure il primo hotel presenta un’incongruenza? 

Per verificare se questi hotel possano essere valori anomali e se magari la maggior parte dei valori coincida (ma alcuni, per qualche motivo, no) nel prossimo passaggio scriveremo un breve programma per esaminare i valori nel set di dati e determinare come usarli correttamente (o se non usarli) .

> 🚨 Una nota di cautela
>
> Quando lavori con questo set di dati, scriverai codice che calcola qualcosa a partire dal testo senza dover leggere o analizzare il testo stesso. Questa è l'essenza dell'NLP: interpretare il significato o il sentimento senza che debba farlo una persona. Tuttavia, è possibile che tu legga alcune recensioni negative. Ti consiglierei di non farlo, perché non è necessario. Alcune sono sciocche o irrilevanti recensioni negative sugli hotel, come «Il tempo non era dei migliori», qualcosa che esula dal controllo dell'hotel e, anzi, di chiunque. Ma alcune recensioni hanno anche un lato oscuro. A volte sono razziste, sessiste o discriminatorie nei confronti degli anziani. È spiacevole, ma prevedibile in un set di dati raccolto da un sito web pubblico. Alcuni recensori scrivono recensioni che potresti trovare di cattivo gusto, sgradevoli o sconvolgenti. È meglio lasciare che sia il codice a misurare il sentimento, invece di leggerle e rimanerne turbato. Detto questo, solo una minoranza scrive cose del genere, ma esistono comunque. 

## Esercizio - Esplorazione dei dati
### Carica i dati

Basta esaminare visivamente i dati; ora scriverai del codice e troverai alcune risposte! Questa sezione usa la libreria pandas. Il tuo primo compito è assicurarti di poter caricare e leggere i dati CSV. La libreria pandas dispone di un caricatore CSV veloce e il risultato viene inserito in un dataframe, come nelle lezioni precedenti. Il file CSV che stiamo caricando contiene oltre mezzo milione di righe, ma solo 17 colonne. Pandas offre molti strumenti efficaci per interagire con un dataframe, inclusa la possibilità di eseguire operazioni su ogni riga. 

Da qui in avanti, in questa lezione troverai frammenti di codice, alcune spiegazioni del codice e una discussione sul significato dei risultati. Usa il file _notebook.ipynb_ per il tuo codice.

Iniziamo caricando il file di dati che utilizzerai:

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

Ora che i dati sono stati caricati, possiamo eseguire alcune operazioni. Mantieni questo codice all'inizio del programma per la prossima parte.

## Esplora i dati

In questo caso, i dati sono già *puliti*, il che significa che sono pronti per essere utilizzati e non contengono caratteri di altre lingue che potrebbero confondere gli algoritmi che si aspettano solo caratteri inglesi. 

✅ Potresti dover lavorare con dati che richiedono una fase iniziale di elaborazione per formattarli prima di applicare le tecniche NLP, ma non questa volta. Se fosse necessario, come gestiresti i caratteri non inglesi?

Dedica un momento a verificare che, una volta caricati i dati, tu possa esplorarli con il codice. È molto facile voler concentrare l'attenzione sulle `Negative_Review` e `Positive_Review` colonne. Contengono testo naturale che gli algoritmi NLP possono elaborare. Ma aspetta! Prima di passare all'NLP e all'analisi del sentimento, dovresti seguire il codice qui sotto per verificare se i valori forniti nel set di dati corrispondono a quelli che calcoli con pandas.

## Operazioni sui dataframe

Il primo compito di questa lezione consiste nel verificare se le seguenti affermazioni sono corrette, scrivendo del codice che esamina il dataframe (senza modificarlo).

> Come per molti compiti di programmazione, ci sono diversi modi per completarli, ma un buon consiglio è scegliere il modo più semplice e diretto possibile, soprattutto se sarà più facile da capire quando riprenderai in mano il codice in futuro. I dataframe dispongono di un'API completa che spesso offre un modo efficiente per fare ciò che vuoi.

Considera le seguenti domande come esercizi di programmazione e prova a rispondere senza guardare la soluzione. 

1. Stampa la *forma* del dataframe appena caricato (la forma corrisponde al numero di righe e colonne)
2. Calcola la frequenza delle nazionalità dei recensori:
   1. Quanti valori distinti ci sono nella colonna `Reviewer_Nationality` e quali sono?
   2. Qual è la nazionalità dei recensori più comune nel set di dati (stampa il paese e il numero di recensioni)?
   3. Quali sono le successive 10 nazionalità più frequenti e la rispettiva frequenza?
3. Qual è l'hotel con più recensioni per ciascuna delle 10 nazionalità dei recensori più comuni?
4. Quante recensioni ci sono per hotel (frequenza delle recensioni per hotel) nel set di dati?
5. Anche se esiste una `Average_Score` colonna per ogni hotel nel set di dati, puoi anche calcolare un punteggio medio (calcolando la media di tutti i punteggi assegnati dai recensori nel set di dati per ogni hotel). Aggiungi al dataframe una nuova colonna con l'intestazione `Calc_Average_Score` che contenga la media calcolata. 
6. Ci sono hotel che hanno lo stesso (arrotondato a una cifra decimale) `Average_Score` e `Calc_Average_Score`?
   1. Prova a scrivere una funzione Python che accetti una Series (riga) come argomento e confronti i valori, stampando un messaggio quando non sono uguali. Poi usa il metodo `.apply()` per elaborare ogni riga con la funzione.
7. Calcola e stampa quante righe hanno nella colonna `Negative_Review` il valore «No Negative» 
8. Calcola e stampa quante righe hanno nella colonna `Positive_Review` il valore «No Positive»
9. Calcola e stampa quante righe hanno nella colonna `Positive_Review` il valore «No Positive» **e** `Negative_Review` il valore «No Negative»
### Soluzioni in codice

1. Stampa la *forma* del dataframe appena caricato (la forma corrisponde al numero di righe e colonne)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Calcola la frequenza delle nazionalità dei recensori:

   1. Quanti valori distinti ci sono nella colonna `Reviewer_Nationality` e quali sono?
   2. Qual è la nazionalità dei recensori più comune nel set di dati (stampa il paese e il numero di recensioni)?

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

   3. Quali sono le successive 10 nazionalità più frequenti e la rispettiva frequenza?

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

3. Qual è l'hotel con più recensioni per ciascuna delle 10 nazionalità dei recensori più comuni?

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

4. Quante recensioni ci sono per hotel (frequenza delle recensioni per hotel) nel set di dati?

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
   
   Potresti notare che il numero di recensioni *conteggiate nel set di dati* non corrisponde al valore in `Total_Number_of_Reviews`. Non è chiaro se questo valore nel set di dati rappresenti il numero totale di recensioni ricevute dall'hotel, di cui però non tutte sono state raccolte, o se derivi da un altro calcolo. `Total_Number_of_Reviews` non viene utilizzato nel modello a causa di questa incertezza.

5. Anche se esiste una `Average_Score` colonna per ogni hotel nel set di dati, puoi anche calcolare un punteggio medio (calcolando la media di tutti i punteggi assegnati dai recensori nel set di dati per ogni hotel). Aggiungi al dataframe una nuova colonna con l'intestazione `Calc_Average_Score` che contenga la media calcolata. Stampa le colonne `Hotel_Name`, `Average_Score`, e `Calc_Average_Score`.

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

   Potresti anche chiederti quale sia il `Average_Score` valore e perché a volte sia diverso dal punteggio medio calcolato. Poiché non possiamo sapere perché alcuni valori coincidano mentre altri presentino una differenza, in questo caso è più prudente usare i punteggi delle recensioni a nostra disposizione per calcolare da soli la media. Detto questo, le differenze sono di solito molto piccole. Ecco gli hotel con gli scostamenti maggiori tra la media del set di dati e quella calcolata:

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

   Dato che solo un hotel presenta una differenza di punteggio superiore a 1, probabilmente possiamo ignorare la differenza e usare il punteggio medio calcolato.

6. Calcola e stampa quante righe hanno nella colonna `Negative_Review` il valore «No Negative» 

7. Calcola e stampa quante righe hanno nella colonna `Positive_Review` il valore «No Positive»

8. Calcola e stampa quante righe hanno nella colonna `Positive_Review` il valore «No Positive» **e** `Negative_Review` il valore «No Negative»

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

## Un altro metodo

Un altro modo per contare gli elementi senza usare le funzioni lambda è usare sum per contare le righe:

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

   Potresti aver notato che ci sono 127 righe con i valori «No Negative» e «No Positive» per le colonne `Negative_Review` e `Positive_Review` rispettivamente. Ciò significa che il recensore ha assegnato all'hotel un punteggio numerico, ma ha scelto di non scrivere una recensione né positiva né negativa. Per fortuna si tratta di poche righe (127 su 515738, ovvero lo 0,02%), quindi probabilmente non influenzeranno il nostro modello o i nostri risultati in una direzione particolare. Tuttavia, forse non ti aspettavi che un set di dati di recensioni contenesse righe senza recensioni, quindi vale la pena esplorare i dati per individuare righe di questo tipo.

Ora che hai esplorato il set di dati, nella prossima lezione filtrerai i dati e aggiungerai un'analisi del sentimento.

---
## 🚀Sfida

Come abbiamo visto nelle lezioni precedenti, questa lezione mostra quanto sia importante comprendere a fondo i dati e le loro particolarità prima di eseguire operazioni su di essi. In particolare, i dati testuali richiedono un esame attento. Esplora diversi set di dati ricchi di testo e verifica se riesci a individuare aspetti che potrebbero introdurre distorsioni o alterare il sentimento previsto da un modello. 

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Ripasso e studio individuale

Segui [questo percorso di apprendimento sull'NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) per scoprire gli strumenti da provare quando crei modelli che elaborano testo e parlato.

## Compito 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->