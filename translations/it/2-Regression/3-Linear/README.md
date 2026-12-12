# Crea un modello di regressione con Scikit-learn: quattro approcci alla regressione

## Nota per principianti

La regressione lineare si usa quando vogliamo prevedere un **valore numerico** (per esempio, il prezzo di una casa, la temperatura o le vendite).
Funziona individuando una retta che rappresenta al meglio la relazione tra le caratteristiche di input e l'output.

In questa lezione ci concentreremo sulla comprensione del concetto prima di esplorare tecniche di regressione più avanzate.
![Infografica sulla regressione lineare e polinomiale](../../../../translated_images/it/linear-polynomial.5523c7cb6576ccab.webp)
> Infografica di [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Questa lezione è disponibile in R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Introduzione 

Finora hai esplorato il significato della regressione usando dati di esempio raccolti dal dataset dei prezzi delle zucche, che useremo per tutta la lezione. Hai anche visualizzato i dati con Matplotlib.

Ora sei pronto ad approfondire la regressione per il ML. La visualizzazione ti permette di interpretare i dati, ma il vero potenziale del Machine Learning deriva dall' _addestramento dei modelli_. I modelli vengono addestrati su dati storici per acquisire automaticamente le dipendenze tra i dati e permettono di prevedere risultati per nuovi dati che il modello non ha mai visto prima.

In questa lezione imparerai di più su due tipi di regressione: _la regressione lineare di base_ e _la regressione polinomiale_, oltre che su alcuni concetti matematici alla base di queste tecniche. Questi modelli ci permetteranno di prevedere i prezzi delle zucche in base a diversi dati di input. 

[![ML per principianti - Capire la regressione lineare](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Fai clic sull'immagine qui sopra per una breve panoramica video della regressione lineare.

> In tutto questo percorso formativo presupponiamo una conoscenza minima della matematica e cerchiamo di rendere i contenuti accessibili a studenti provenienti da altri ambiti. Cerca quindi note, riquadri 🧮, diagrammi e altri strumenti didattici che ti aiutino a comprendere.

### Prerequisiti

A questo punto dovresti conoscere la struttura dei dati sulle zucche che stiamo esaminando. Li trovi già caricati e ripuliti nel file _notebook.ipynb_ di questa lezione. Nel file, il prezzo delle zucche è espresso per bushel in un nuovo dataframe. Assicurati di poter eseguire questi notebook nei kernel di Visual Studio Code.

### Preparazione

Come promemoria, carichiamo questi dati per porci delle domande. 

- Qual è il momento migliore per comprare le zucche? 
- Che prezzo posso aspettarmi per una cassa di zucche mignon?
- È meglio comprarle in cesti da mezzo bushel o in una cassa da 1 1/9 bushel?
Continuiamo a esaminare questi dati.

Nella lezione precedente hai creato un dataframe Pandas e lo hai popolato con una parte del dataset originale, standardizzando i prezzi per bushel. Così facendo, però, hai potuto raccogliere solo circa 400 punti dati e soltanto per i mesi autunnali. 

Dai un'occhiata ai dati che abbiamo precaricato nel notebook allegato a questa lezione. I dati sono già caricati e un grafico a dispersione iniziale mostra i dati mensili. Forse possiamo ottenere qualche dettaglio in più sulla natura dei dati ripulendoli ulteriormente.

## Una retta di regressione lineare

Come hai imparato nella lezione 1, l'obiettivo di un esercizio di regressione lineare è tracciare una retta per:

- **Mostrare le relazioni tra le variabili**. Mostrare la relazione tra le variabili
- **Fare previsioni**. Fare previsioni accurate su dove si collocherebbe un nuovo punto dati rispetto a quella retta. 
 
È tipico della **regressione dei minimi quadrati** tracciare questo tipo di retta. Il termine «minimi quadrati» si riferisce al processo di minimizzazione dell'errore totale nel nostro modello. Per ogni punto dati misuriamo la distanza verticale (chiamata residuo) tra il punto effettivo e la retta di regressione.  

Eleviamo al quadrato queste distanze per due ragioni principali:  

1. **Entità anziché direzione:** Vogliamo trattare un errore di -5 allo stesso modo di un errore di +5. Elevare al quadrato rende positivi tutti i valori.  

2. **Penalizzare i valori anomali:** Elevare al quadrato attribuisce più peso agli errori maggiori, costringendo la retta a rimanere più vicina ai punti distanti.  

Poi sommiamo tutti questi valori al quadrato. Il nostro obiettivo è trovare la retta specifica per cui questa somma finale è minima (il valore più piccolo possibile)da qui il nome «minimi quadrati».  

> **🧮 Mostrami la matematica** 
> 
> Questa retta, chiamata _retta di miglior adattamento_ può essere espressa con [un'equazione](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` è la «variabile esplicativa». `Y` è la «variabile dipendente». La pendenza della retta è `b` e `a` è l'intercetta sull'asse y, che indica il valore di `Y` quando `X = 0`. 
>
>![calcolare la pendenza](../../../../translated_images/it/slope.f3c9d5910ddbfcf9.webp)
>
> Per prima cosa, calcola la pendenza `b`. Infografica di [Jen Looper](https://twitter.com/jenlooper)
>
> In altre parole, riferendoci alla domanda originale sui nostri dati delle zucche, «prevedere il prezzo di una zucca per bushel in base al mese», `X` indicherebbe il prezzo e `Y` indicherebbe il mese di vendita. 
>
>![completare l'equazione](../../../../translated_images/it/calculation.a209813050a1ddb1.webp)
>
> Calcola il valore di Y. Se paghi circa $4, dev'essere aprile! Infografica di [Jen Looper](https://twitter.com/jenlooper)
>
> Il calcolo della retta deve esprimerne la pendenza, che dipende anche dall'intercetta, ovvero dal punto in cui `Y` si trova quando `X = 0`.
>
> Puoi osservare il metodo di calcolo di questi valori sul [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) sito web. Visita anche [questa calcolatrice dei minimi quadrati](https://www.mathsisfun.com/data/least-squares-calculator.html) per vedere come i valori dei numeri influiscono sulla retta.

## Correlazione

Un altro termine da comprendere è il **coefficiente di correlazione** tra le variabili X e Y indicate. Con un grafico a dispersione puoi visualizzare rapidamente questo coefficiente. Un grafico con punti dati disposti ordinatamente lungo una retta presenta un'elevata correlazione, mentre un grafico con punti sparsi ovunque tra X e Y presenta una correlazione bassa.

Un buon modello di regressione lineare avrà un (più vicino a 1 che a 0) coefficiente di correlazione usando il metodo dei minimi quadrati con una retta di regressione.

✅ Esegui il notebook allegato a questa lezione e osserva il grafico a dispersione di Mese e Prezzo. In base alla tua interpretazione visiva del grafico, i dati che associano il mese al prezzo delle zucche vendute sembrano avere una correlazione alta o bassa? La risposta cambia se usi una misura più dettagliata invece di `Month`, ad esempio *il giorno dell'anno* (cioè il numero di giorni dall'inizio dell'anno)?

Nel codice qui sotto, supporremo di aver ripulito i dati e ottenuto un dataframe chiamato `new_pumpkins`, simile al seguente:

ID | Mese | Giorno dell'anno | Varietà | Città | Confezione | Prezzo minimo | Prezzo massimo | Prezzo
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | TIPO PIE | BALTIMORA | 1 1/cartoni da 9 bushel | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | TIPO PIE | BALTIMORA | 1 1/cartoni da 9 bushel | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | TIPO PIE | BALTIMORA | 1 1/cartoni da 9 bushel | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | TIPO PIE | BALTIMORA | 1 1/cartoni da 9 bushel | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | TIPO PIE | BALTIMORA | 1 1/cartoni da 9 bushel | 15.0 | 15.0 | 13.636364

> Il codice per ripulire i dati è disponibile in [`notebook.ipynb`](notebook.ipynb). Abbiamo seguito gli stessi passaggi di pulizia della lezione precedente e calcolato la `DayOfYear` colonna usando la seguente espressione: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Ora che hai compreso la matematica alla base della regressione lineare, creiamo un modello di regressione per vedere se possiamo prevedere quale confezione di zucche avrà i prezzi migliori. Chi compra zucche per un campo di zucche allestito per una festività potrebbe voler disporre di queste informazioni per ottimizzare l'acquisto delle confezioni di zucche per il campo.

## Alla ricerca della correlazione

[![ML per principianti - Alla ricerca della correlazione: la chiave della regressione lineare](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Fai clic sull'immagine qui sopra per una breve panoramica video della correlazione.

Probabilmente nella lezione precedente hai visto che il prezzo medio nei diversi mesi si presenta così:

<img alt="Average price by month" src="../../../../translated_images/it/barchart.a833ea9194346d76.webp" width="50%"/>

Questo suggerisce che potrebbe esserci una correlazione e possiamo provare ad addestrare un modello di regressione lineare per prevedere la relazione tra `Month` e `Price`, oppure tra `DayOfYear` e `Price`. Ecco il grafico a dispersione che mostra quest'ultima relazione:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/it/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Vediamo se esiste una correlazione usando la funzione `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

La correlazione sembra piuttosto bassa: -0,15 secondo `Month` e -0,17 secondo il `DayOfYear`, ma potrebbe esserci un'altra relazione importante. Sembra che esistano gruppi distinti di prezzi corrispondenti a diverse varietà di zucche. Per verificare questa ipotesi, tracciamo ogni categoria di zucche con un colore diverso. Passando un parametro `ax` alla funzione `scatter` di tracciamento, possiamo rappresentare tutti i punti sullo stesso grafico:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/it/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

La nostra analisi suggerisce che la varietà influisce sul prezzo complessivo più della data effettiva di vendita. Possiamo vederlo con un grafico a barre:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/it/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Per il momento concentriamoci solo su una varietà di zucca, quella «da torta», e vediamo che effetto ha la data sul prezzo:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/it/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Se ora calcoliamo la correlazione tra `Price` e `DayOfYear` usando la funzione `corr` , otterremo un risultato simile a `-0.27` - il che significa che ha senso addestrare un modello predittivo.

> Prima di addestrare un modello di regressione lineare, è importante assicurarsi che i dati siano puliti. La regressione lineare non funziona bene con i valori mancanti, quindi è opportuno eliminare tutte le celle vuote:

```python
pie_pumpkins.dropna(inplace=True)
pie_pumpkins.info()
```

Un altro approccio consiste nel sostituire i valori vuoti con i valori medi della colonna corrispondente.

## Regressione lineare semplice

[![ML per principianti - Regressione lineare e polinomiale con Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Fai clic sull'immagine qui sopra per una breve panoramica video della regressione lineare e polinomiale.

Per addestrare il nostro modello di regressione lineare, useremo la libreria **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Iniziamo separando i valori di input (caratteristiche) e l'output previsto (etichetta) in array numpy distinti:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Nota che abbiamo dovuto applicare `reshape` ai dati di input affinché il pacchetto di regressione lineare potesse interpretarli correttamente. La regressione lineare si aspetta un array 2D come input, in cui ogni riga dell'array corrisponde a un vettore di caratteristiche di input. Nel nostro caso, poiché abbiamo un solo input, ci serve un array con forma N&times;1, dove N è la dimensione del dataset.

Poi dobbiamo suddividere i dati in dataset di addestramento e di test, così da poter convalidare il modello dopo l'addestramento:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Infine, per addestrare il modello di regressione lineare vero e proprio bastano due righe di codice. Definiamo l'oggetto `LinearRegression` e lo adattiamo ai nostri dati usando il metodo `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

L’oggetto `LinearRegression` dopo `fit`contiene tutti i coefficienti della regressione, a cui è possibile accedere usando la `.coef_` proprietà. Nel nostro caso c’è un solo coefficiente, che dovrebbe essere circa `-0.017`. Ciò significa che i prezzi sembrano diminuire leggermente nel tempo, ma non di molto: circa 2 centesimi al giorno. Possiamo anche accedere al punto di intersezione della retta di regressione con l’asse Y usando `lin_reg.intercept_` : sarà circa `21` nel nostro caso, a indicare il prezzo all’inizio dell’anno.

Per vedere quanto è accurato il nostro modello, possiamo prevedere i prezzi su un set di dati di test e poi misurare quanto le nostre previsioni si avvicinano ai valori attesi. Possiamo farlo usando la radice dell’errore quadratico medio (RMSE) , che è la radice della media delle differenze al quadrato tra i valori attesi e quelli previsti.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Il nostro errore sembra essere di circa 2 punti, ovvero ~17%. Non molto bene. Un altro indicatore della qualità del modello è il **coefficiente di determinazione**, , che si può ottenere così:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Se il valore è 0, significa che il modello non tiene conto dei dati di input e si comporta come il *peggiore predittore lineare*, , che consiste semplicemente nel valore medio del risultato. Il valore 1 significa che possiamo prevedere perfettamente tutti i risultati attesi. Nel nostro caso, il coefficiente è circa 0,06, un valore piuttosto basso.

Possiamo anche rappresentare i dati di test insieme alla retta di regressione per vedere meglio come funziona la regressione nel nostro caso:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/it/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Regressione polinomiale

Un altro tipo di regressione lineare è la regressione polinomiale. A volte esiste una relazione lineare tra le variabili: più grande è la zucca in termini di volume, più alto è il prezzo. Ma a volte queste relazioni non possono essere rappresentate con un piano o una retta. 

✅ Ecco [altri esempi](https://online.stat.psu.edu/stat501/lesson/9/9.8) di dati per cui si potrebbe usare la regressione polinomiale

Osserva di nuovo la relazione tra data e prezzo. Questo grafico a dispersione deve necessariamente essere analizzato con una retta? I prezzi non possono oscillare? In questo caso, puoi provare la regressione polinomiale.

✅ I polinomi sono espressioni matematiche che possono essere composte da una o più variabili e coefficienti

La regressione polinomiale crea una curva per adattarsi meglio ai dati non lineari. Nel nostro caso, se includiamo una variabile al quadrato `DayOfYear` nei dati di input, dovremmo riuscire ad adattare i dati con una curva parabolica, che avrà un minimo in un determinato punto dell’anno.

Scikit-learn include una comoda [API per le pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) per combinare insieme diverse fasi di elaborazione dei dati. Una **pipeline** è una sequenza di **stimatori**. Nel nostro caso, creeremo una pipeline che prima aggiunge caratteristiche polinomiali al modello e poi addestra la regressione:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Usare `PolynomialFeatures(2)` significa che includeremo tutti i polinomi di secondo grado dei dati di input. Nel nostro caso significa semplicemente `DayOfYear`<sup>2</sup>, ma con due variabili di input X e Y verranno aggiunti X<sup>2</sup>, XY e Y<sup>2</sup>. Se vogliamo, possiamo anche usare polinomi di grado superiore.

Le pipeline si possono usare allo stesso modo dell’oggetto `LinearRegression` originale, cioè possiamo `fit` la pipeline e poi usare `predict` per ottenere i risultati delle previsioni:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Per tracciare la curva di approssimazione uniforme, usiamo `np.linspace` per creare un intervallo uniforme di valori di input, invece di tracciarla direttamente sui dati di test non ordinati (che produrrebbero una linea a zigzag):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Ecco il grafico con i dati di test e la curva di approssimazione:

<img alt="Polynomial regression" src="../../../../translated_images/it/poly-results.ee587348f0f1f60b.webp" width="50%" />

Con la regressione polinomiale possiamo ottenere un RMSE leggermente più basso e un coefficiente di determinazione più alto, ma la differenza non è significativa. Dobbiamo tenere conto di altre caratteristiche!

> Puoi vedere che i prezzi minimi delle zucche si registrano più o meno nel periodo di Halloween. Come lo spieghi? 

🎃 Congratulazioni, hai appena creato un modello che può aiutare a prevedere il prezzo delle zucche da torta. Probabilmente potresti ripetere la stessa procedura per tutti i tipi di zucca, ma sarebbe noioso. Vediamo ora come tenere conto della varietà di zucca nel nostro modello!

## Caratteristiche categoriche

Nel mondo ideale, vorremmo poter prevedere i prezzi di diverse varietà di zucca usando lo stesso modello. Tuttavia, la colonna `Variety` è un po’ diversa da colonne come `Month`, perché contiene valori non numerici. Queste colonne si chiamano **categoriche**.

[![ML per principianti: previsioni con caratteristiche categoriche tramite la regressione lineare](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Fai clic sull’immagine qui sopra per guardare una breve panoramica sull’uso delle caratteristiche categoriche.

Qui puoi vedere come il prezzo medio dipende dalla varietà:

<img alt="Average price by variety" src="../../../../translated_images/it/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Per tenere conto della varietà, dobbiamo prima convertirla in forma numerica, ovvero **codificarla** . Ci sono diversi modi per farlo:

* La semplice **codifica numerica** crea una tabella delle diverse varietà e sostituisce il nome della varietà con un indice di quella tabella. Non è l’idea migliore per la regressione lineare, perché questa usa il valore numerico effettivo dell’indice e lo somma al risultato, moltiplicandolo per un coefficiente. Nel nostro caso, la relazione tra il numero dell’indice e il prezzo è chiaramente non lineare, anche se ci assicuriamo che gli indici siano ordinati in un modo specifico.
* **La codifica one-hot** sostituisce la colonna `Variety` con 4 colonne diverse, una per ogni varietà. Ogni colonna conterrà `1` se la riga corrispondente appartiene a una determinata varietà e `0` altrimenti. Ciò significa che nella regressione lineare ci saranno quattro coefficienti, uno per ogni varietà di zucca, che rappresentano il «prezzo iniziale» (o, più precisamente, il «prezzo aggiuntivo») per quella particolare varietà.

Il codice qui sotto mostra come codificare una varietà con la codifica one-hot:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FIABESCA | MINIATURA | VARIETÀ ANTICHE MISTE | DA TORTA
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Per addestrare la regressione lineare usando come input la varietà codificata con la codifica one-hot, dobbiamo solo inizializzare `X` e `y` i dati nel modo corretto:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Il resto del codice è uguale a quello usato sopra per addestrare la regressione lineare. Se provi, vedrai che l’errore quadratico medio è più o meno lo stesso, ma il coefficiente di determinazione è molto più alto (~77%). Per ottenere previsioni ancora più accurate, possiamo considerare più caratteristiche categoriche, oltre a caratteristiche numeriche, come `Month` o `DayOfYear`. Per ottenere un unico grande array di caratteristiche, possiamo usare `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Qui teniamo conto anche di `City` e `Package` tipo, ottenendo un RMSE di 2,84 (10.5%)e un coefficiente di determinazione di 0,94!

## Mettiamo insieme tutti gli elementi

Per creare il modello migliore, possiamo usare i dati combinati (categorici codificati con la codifica one-hot e numerici) dell’esempio precedente insieme alla regressione polinomiale. Ecco il codice completo, per comodità:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Questo dovrebbe darci il miglior coefficiente di determinazione, pari a quasi il 97%, e un RMSE di 2,23 (~errore di previsione dell’8%).

| Modello | RMSE | Coefficiente di determinazione |
|-------|-----|---------------|
| `DayOfYear` Lineare | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomiale | 2.73 (17.0%) | 0.08 |
| `Variety` Lineare | 5.24 (19.7%) | 0.77 |
| Lineare con tutte le caratteristiche | 2.84 (10.5%) | 0.94 |
| Polinomiale con tutte le caratteristiche | 2.23 (8.25%) | 0.97 |

🏆 Ben fatto! Hai creato quattro modelli di regressione in una sola lezione e hai migliorato la qualità del modello fino al 97%. Nell’ultima sezione sulla regressione imparerai la regressione logistica per determinare le categorie. 

---
## 🚀 Sfida

Prova diverse variabili in questo notebook per vedere come la correlazione è legata all’accuratezza del modello.

## [Quiz di fine lezione](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Ripasso e studio autonomo

In questa lezione abbiamo imparato la regressione lineare. Esistono altri importanti tipi di regressione. Leggi le tecniche Stepwise, Ridge, Lasso ed Elasticnet. Un buon corso per approfondire è il [corso di Statistical Learning di Stanford](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Compito 

[Crea un modello](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->