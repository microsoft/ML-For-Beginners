# Introduzione all'apprendimento per rinforzo e al Q-Learning

![Riepilogo dell'apprendimento per rinforzo nell'apprendimento automatico in uno sketchnote](../../../../translated_images/it/ml-reinforcement.94024374d63348db.webp)
> Sketchnote di [Tomomi Imura](https://www.twitter.com/girlie_mac)

L'apprendimento per rinforzo si basa su tre concetti importanti: l'agente, alcuni stati e un insieme di azioni per ogni stato. Eseguendo un'azione in uno stato specifico, l'agente riceve una ricompensa. Immaginiamo di nuovo il videogioco Super Mario. Tu sei Mario, ti trovi a un livello del gioco, accanto al bordo di un precipizio. Sopra di te c'è una moneta. Tu, Mario, a un livello di gioco e in una posizione specifica... questo è il tuo stato. Muoversi di un passo a destra (un'azione) ti farà precipitare, assegnandoti un punteggio numerico basso. Tuttavia, premendo il pulsante per saltare potrai guadagnare un punto e restare in vita. È un esito positivo e dovrebbe quindi assegnarti un punteggio numerico positivo.

Usando l'apprendimento per rinforzo e un simulatore (il gioco), puoi imparare a giocare per massimizzare la ricompensa, cioè restare in vita e ottenere più punti possibile.

[![Introduzione all'apprendimento per rinforzo](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Fai clic sull'immagine qui sopra per ascoltare Dmitry parlare dell'apprendimento per rinforzo

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Prerequisiti e configurazione

In questa lezione sperimenteremo con del codice Python. Dovresti essere in grado di eseguire il codice del notebook Jupyter di questa lezione, sul tuo computer oppure nel cloud.

Puoi aprire [il notebook della lezione](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) e seguire questa lezione per realizzare il progetto.

> **Nota:** Se apri questo codice dal cloud, devi anche recuperare il [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) file, usato nel codice del notebook. Aggiungilo alla stessa directory del notebook. Assicurati che `numpy`, `matplotlib`, e `opencv-python` siano installati (`pip install numpy matplotlib opencv-python`), poiché `rlboard.py` usa OpenCV (`cv2`) per visualizzare la scacchiera.

## Introduzione

In questa lezione esploreremo il mondo di **[Pierino e il lupo](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, ispirato a una fiaba musicale del compositore russo [Sergej Prokof'ev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Useremo **l'apprendimento per rinforzo** per permettere a Peter di esplorare il suo ambiente, raccogliere deliziose mele ed evitare di incontrare il lupo.

**L'apprendimento per rinforzo** (RL) è una tecnica di apprendimento che ci permette di imparare il comportamento ottimale di un **agente** in un **ambiente** attraverso numerosi esperimenti. Un agente in questo ambiente dovrebbe avere un **obiettivo**, definito da una **funzione di ricompensa**.

## L'ambiente

Per semplicità, consideriamo il mondo di Peter come una scacchiera quadrata di dimensioni `width` x `height`, come questa:

![L'ambiente di Peter](../../../../translated_images/it/environment.40ba3cb66256c93f.webp)

Ogni casella di questa scacchiera può essere:

* **terra**, su cui Peter e le altre creature possono camminare.
* **acqua**, su cui ovviamente non si può camminare.
* un **albero** oppure **erba**, un posto in cui riposare.
* una **mela**, che rappresenta qualcosa che Peter sarebbe felice di trovare per nutrirsi.
* un **lupo**, che è pericoloso e va evitato.

Esiste un modulo Python separato, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), che contiene il codice per lavorare con questo ambiente. Poiché questo codice non è importante per comprendere i nostri concetti, importeremo il modulo e lo useremo per creare la scacchiera di esempio (blocco di codice 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Questo codice dovrebbe stampare un'immagine dell'ambiente simile a quella qui sopra.

## Azioni e politica

Nel nostro esempio, l'obiettivo di Peter è trovare una mela, evitando il lupo e gli altri ostacoli. Per riuscirci, può semplicemente camminare finché non trova una mela.

Di conseguenza, in ogni posizione può scegliere una delle seguenti azioni: su, giù, sinistra e destra.

Definiremo queste azioni in un dizionario e le assoceremo alle coppie dei corrispondenti cambiamenti di coordinate. Per esempio, spostarsi a destra (`R`) corrisponderebbe a una coppia `(1,0)`. (blocco di codice 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

In sintesi, la strategia e l'obiettivo di questo scenario sono i seguenti:

- **La strategia**, del nostro agente (Peter) è definita da quella che viene chiamata **politica**. Una politica è una funzione che restituisce l'azione per un dato stato. Nel nostro caso, lo stato del problema è rappresentato dalla scacchiera, inclusa la posizione attuale del giocatore.

- **L'obiettivo**, dell'apprendimento per rinforzo è imparare infine una buona politica che ci permetta di risolvere il problema in modo efficiente. Come riferimento, consideriamo però la politica più semplice, chiamata **passeggiata casuale**.

## Passeggiata casuale

Per prima cosa risolviamo il problema implementando una strategia di passeggiata casuale. Con questo approccio, sceglieremo casualmente l'azione successiva tra quelle consentite, finché non raggiungeremo la mela (blocco di codice 3).

1. Implementa la passeggiata casuale con il codice seguente:

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    La chiamata a `walk` dovrebbe restituire la lunghezza del percorso corrispondente, che può variare da un'esecuzione all'altra. 

1. Esegui l'esperimento della passeggiata più volte (per esempio, 100), e stampa le statistiche ottenute (blocco di codice 4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    Nota che la lunghezza media di un percorso è di circa 30-40 passi, un valore piuttosto alto, considerando che la distanza media dalla mela più vicina è di circa 5-6 passi.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Funzione di ricompensa

Per rendere più intelligente la nostra politica, dobbiamo capire quali mosse sono "migliori" delle altre. Per farlo, dobbiamo definire il nostro obiettivo.

L'obiettivo può essere definito tramite una **funzione di ricompensa**, che restituisce un punteggio per ogni stato. Più alto è il numero, migliore è la ricompensa. (blocco di codice 5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

Un aspetto interessante delle funzioni di ricompensa è che nella maggior parte dei casi *riceviamo una ricompensa significativa solo alla fine del gioco*. Questo significa che il nostro algoritmo dovrebbe in qualche modo ricordare i passaggi "buoni" che portano a una ricompensa positiva alla fine e aumentarne l'importanza. Analogamente, tutte le mosse che portano a risultati negativi dovrebbero essere scoraggiate.

## Q-Learning

Un algoritmo di cui parleremo qui si chiama **Q-Learning**. In questo algoritmo, la politica è definita da una funzione (o da una struttura dati) chiamata **tabella Q**. che registra quanto è "buona" ciascuna azione in un determinato stato.

Si chiama tabella Q perché spesso è comodo rappresentarla come una tabella o un array multidimensionale. Poiché la nostra scacchiera ha dimensioni `width` x `height`, possiamo rappresentare la tabella Q usando un array numpy con forma `width` x `height` x `len(actions)`: (blocco di codice 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Nota che inizializziamo tutti i valori della tabella Q con lo stesso valore, nel nostro caso - 0.25. Questo corrisponde alla politica della "passeggiata casuale", perché tutte le mosse in ciascuno stato sono ugualmente valide. Possiamo passare la tabella Q alla `plot` funzione per visualizzare la tabella sulla scacchiera: `m.plot(Q)`.

![L'ambiente di Peter](../../../../translated_images/it/env_init.04e8f26d2d60089e.webp)

Al centro di ogni casella c'è una "freccia" che indica la direzione di movimento preferita. Poiché tutte le direzioni sono equivalenti, viene visualizzato un punto.

Ora dobbiamo eseguire la simulazione, esplorare il nostro ambiente e imparare una distribuzione migliore dei valori della tabella Q, che ci permetterà di trovare il percorso verso la mela molto più rapidamente.

## Il principio fondamentale del Q-Learning: l'equazione di Bellman

Una volta iniziato a muoverci, ogni azione avrà una ricompensa corrispondente: in teoria potremmo selezionare l'azione successiva in base alla ricompensa immediata più alta. Tuttavia, nella maggior parte degli stati, la mossa non ci permetterà di raggiungere il nostro obiettivo, cioè la mela, e quindi non possiamo decidere subito quale direzione sia migliore.

> Ricorda che non conta il risultato immediato, ma quello finale, che otterremo al termine della simulazione.

Per tenere conto di questa ricompensa ritardata, dobbiamo usare i principi della **[programmazione dinamica](https://en.wikipedia.org/wiki/Dynamic_programming)**, che ci permettono di ragionare sul nostro problema in modo ricorsivo.

Supponiamo di trovarci ora nello stato *s*, e di voler passare allo stato successivo *s'*. Così facendo, riceveremo la ricompensa immediata *r(s,a)*, definita dalla funzione di ricompensa, più una ricompensa futura. Se supponiamo che la nostra tabella Q rifletta correttamente l'"attrattiva" di ciascuna azione, allora nello stato *s'* sceglieremo un'azione *a* corrispondente al valore massimo di *Q(s',a')*. La migliore ricompensa futura possibile che potremmo ottenere nello stato *s* sarà quindi definita come `max`<sub>a'</sub>*Q(s',a')* (qui il massimo è calcolato su tutte le azioni possibili *a'* nello stato *s'*).

Questo ci dà la **formula di Bellman** per calcolare il valore della tabella Q nello stato *s*, data l'azione *a*:

<img src="../../../../translated_images/it/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Qui γ è il cosiddetto **fattore di sconto** che determina in che misura preferire la ricompensa attuale a quella futura, e viceversa.

## Algoritmo di apprendimento

Data l'equazione qui sopra, possiamo ora scrivere lo pseudocodice del nostro algoritmo di apprendimento:

* Inizializza la tabella Q con valori uguali per tutti gli stati e tutte le azioni
* Imposta il tasso di apprendimento α ← 1
* Ripeti la simulazione molte volte
   1. Inizia da una posizione casuale
   1. Ripeti
        1. Seleziona un'azione *a* nello stato *s*
        2. Esegui l'azione spostandoti in un nuovo stato *s'*
        3. Se si verifica una condizione di fine partita o la ricompensa totale è troppo bassa, termina la simulazione  
        4. Calcola la ricompensa *r* nel nuovo stato
        5. Aggiorna la funzione Q secondo l'equazione di Bellman: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Aggiorna la ricompensa totale e riduci α.

## Sfruttare o esplorare

Nell'algoritmo qui sopra non abbiamo specificato esattamente come scegliere un'azione al passaggio 2.1. Se scegliamo l'azione casualmente, esploreremo **l'ambiente** a caso, e probabilmente moriremo spesso, oltre a esplorare aree in cui normalmente non andremmo. Un approccio alternativo sarebbe **sfruttare** i valori della tabella Q che già conosciamo e quindi scegliere l'azione migliore (con il valore Q più alto) nello stato *s*. Questo, però, ci impedirà di esplorare altri stati ed è probabile che non troveremo la soluzione ottimale.

L'approccio migliore consiste quindi nel trovare un equilibrio tra esplorazione e sfruttamento. Si può fare scegliendo l'azione nello stato *s* con probabilità proporzionali ai valori della tabella Q. All'inizio, quando tutti i valori della tabella Q sono uguali, la scelta sarà casuale; man mano che impariamo di più sul nostro ambiente, sarà più probabile seguire il percorso ottimale, lasciando comunque all'agente la possibilità di scegliere ogni tanto un percorso inesplorato.

## Implementazione in Python

Ora siamo pronti a implementare l'algoritmo di apprendimento. Prima di farlo, ci serve anche una funzione che converta numeri arbitrari della tabella Q in un vettore di probabilità per le azioni corrispondenti.

1. Crea una funzione `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Aggiungiamo alcuni `eps` al vettore originale per evitare la divisione per 0 nel caso iniziale, quando tutte le componenti del vettore sono identiche.

Eseguiamo l'algoritmo di apprendimento per 5000 esperimenti, chiamati anche **epoche**: (blocco di codice 8)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

Dopo aver eseguito questo algoritmo, la tabella Q dovrebbe essere aggiornata con valori che indicano l'attrattiva delle diverse azioni a ogni passaggio. Possiamo provare a visualizzare la tabella Q tracciando in ogni casella un vettore che punti nella direzione di movimento desiderata. Per semplicità, disegniamo un piccolo cerchio al posto della punta di una freccia.

<img src="../../../../translated_images/it/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Verifica della politica

Poiché la Q-Table elenca l'«attrattiva» di ciascuna azione in ogni stato, è abbastanza facile usarla per definire una navigazione efficace nel nostro mondo. Nel caso più semplice, possiamo selezionare l'azione corrispondente al valore più alto della Q-Table: (blocco di codice 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Se provi il codice qui sopra più volte, potresti notare che a volte si «blocca» e devi premere il pulsante STOP nel notebook per interromperlo. Questo accade perché potrebbero verificarsi situazioni in cui due stati «puntano» l'uno all'altro in termini di Q-Value ottimale; in tal caso, l'agente finisce per spostarsi tra quegli stati all'infinito.

## 🚀Sfida

> **Attività 1:** Modifica la `walk` funzione per limitare la lunghezza massima del percorso a un certo numero di passaggi (ad esempio, 100), e osserva il codice qui sopra restituire questo valore di tanto in tanto.

> **Attività 2:** Modifica la `walk` funzione in modo che non torni nei luoghi in cui è già stato. Questo impedirà `walk` all'agente di entrare in un ciclo; tuttavia, potrebbe comunque restare «intrappolato» in un luogo da cui non è in grado di uscire.

## Navigazione

Una strategia di navigazione migliore sarebbe quella che abbiamo usato durante l'addestramento, che combina sfruttamento ed esplorazione. Con questa strategia, selezioneremo ogni azione con una certa probabilità, proporzionale ai valori della Q-Table. Questa strategia può comunque portare l'agente a tornare in una posizione che ha già esplorato, ma, come puoi vedere dal codice qui sotto, produce un percorso medio molto breve verso la posizione desiderata (ricorda che `print_statistics` esegue la simulazione 100 volte): (blocco di codice 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Dopo aver eseguito questo codice, dovresti ottenere una lunghezza media del percorso molto inferiore a quella precedente, compresa tra 3 e 6.

## Analisi del processo di apprendimento

Come abbiamo detto, il processo di apprendimento consiste nel trovare un equilibrio tra l'esplorazione e lo sfruttamento delle conoscenze acquisite sulla struttura dello spazio del problema. Abbiamo visto che i risultati dell'apprendimento (la capacità di aiutare un agente a trovare un percorso breve verso l'obiettivo) sono migliorati, ma è interessante osservare anche come varia la lunghezza media del percorso durante il processo di apprendimento:

<img src="../../../../translated_images/it/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

I risultati dell'apprendimento si possono riassumere così:

- **La lunghezza media del percorso aumenta**. Qui vediamo che, inizialmente, la lunghezza media del percorso aumenta. Probabilmente ciò è dovuto al fatto che, quando non sappiamo nulla dell'ambiente, è facile finire in stati sfavorevoli, come quelli con acqua o lupi. Man mano che impariamo e iniziamo a usare queste conoscenze, possiamo esplorare l'ambiente più a lungo, ma non sappiamo ancora bene dove si trovino le mele.

- **La lunghezza del percorso diminuisce man mano che impariamo**. Una volta appreso abbastanza, per l'agente diventa più facile raggiungere l'obiettivo e la lunghezza del percorso inizia a diminuire. Tuttavia, siamo ancora inclini a esplorare, quindi spesso ci allontaniamo dal percorso migliore e proviamo nuove opzioni, rendendo il percorso più lungo di quello ottimale.

- **La lunghezza aumenta bruscamente**. In questo grafico osserviamo anche che, a un certo punto, la lunghezza aumenta bruscamente. Ciò indica la natura stocastica del processo e il fatto che, a un certo punto, possiamo «compromettere» i coefficienti della Q-Table sovrascrivendoli con nuovi valori. Idealmente, questo fenomeno dovrebbe essere ridotto diminuendo il tasso di apprendimento (ad esempio, verso la fine dell'addestramento, modifichiamo i valori della Q-Table solo di poco).

In generale, è importante ricordare che il successo e la qualità del processo di apprendimento dipendono in modo significativo da parametri quali il tasso di apprendimento, il decadimento del tasso di apprendimento e il fattore di sconto. Questi sono spesso chiamati **iperparametri**, per distinguerli dai **parametri**, che ottimizziamo durante l'addestramento (ad esempio, i coefficienti della Q-Table). Il processo per trovare i valori migliori degli iperparametri si chiama **ottimizzazione degli iperparametri**, e merita un argomento a sé.

## [Quiz finale](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Compito 
[Un mondo più realistico](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->