# Pattinare con CartPole

Il problema che abbiamo affrontato nella lezione precedente potrebbe sembrare un problema giocattolo, poco applicabile a scenari reali. Non è così, perché molti problemi del mondo reale presentano una situazione simile, tra cui giocare a scacchi o a Go. Sono simili perché abbiamo anche una scacchiera con regole definite e uno **stato discreto**.

## [Quiz preliminare](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introduzione

In questa lezione applicheremo gli stessi principi del Q-Learning a un problema con uno **stato continuo**, cioè uno stato definito da uno o più numeri reali. Affronteremo il seguente problema:

> **Problema**: Se Peter vuole sfuggire al lupo, deve riuscire a muoversi più velocemente. Vedremo come Peter può imparare a pattinare e, in particolare, a mantenere l'equilibrio usando il Q-Learning.

![La grande fuga!](../../../../translated_images/it/escape.18862db9930337e3.webp)

> Peter e i suoi amici escogitano un piano per sfuggire al lupo! Immagine di [Jen Looper](https://twitter.com/jenlooper)

Useremo una versione semplificata del mantenimento dell'equilibrio, nota come problema **CartPole** . Nel mondo di CartPole, abbiamo un carrello orizzontale che può muoversi a sinistra o a destra e l'obiettivo è mantenere in equilibrio un'asta verticale sopra il carrello.

<img alt="a cartpole" src="../../../../translated_images/it/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Prerequisiti

In questa lezione useremo **Gymnasium** (il successore mantenuto della versione legacy di OpenAI Gym) per simulare diversi **ambienti**. Puoi eseguire il codice di questa lezione in locale (ad esempio, da Visual Studio Code o Jupyter Notebook), nel qual caso la creazione di un ambiente con `render_mode="human"` apre la simulazione in una nuova finestra. Se esegui il codice in un ambiente senza interfaccia grafica o cloud, ometti `render_mode` durante l'addestramento oppure usa `render_mode="rgb_array"` per acquisire i fotogrammi come immagini.

## Gymnasium

Nella lezione precedente, le regole del gioco e lo stato erano definiti dalla `Board` classe che abbiamo definito noi. Qui useremo uno speciale **ambiente di simulazione**, che simulerà la fisica alla base dell'asta in equilibrio. Una delle librerie di simulazione più diffuse per l'addestramento di algoritmi di apprendimento per rinforzo è [Gymnasium](https://gymnasium.farama.org/), mantenuta dalla [Farama Foundation](https://farama.org/). Con Gymnasium possiamo creare diversi **ambienti**, che spaziano dai classici problemi di controllo come CartPole ai giochi Atari.

> **Nota**: Puoi esplorare altri classici ambienti di controllo nella [documentazione di Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Per prima cosa, installiamo Gymnasium (incluso l'extra `classic-control` per il rendering di CartPole) e importiamo le librerie necessarie (blocco di codice 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Esercizio: inizializzare un ambiente CartPole

Per lavorare a un problema di equilibrio con CartPole, dobbiamo inizializzare l'ambiente corrispondente. Ogni ambiente è associato a uno:

- **spazio delle osservazioni** che definisce la struttura delle informazioni che riceviamo dall'ambiente. Nel problema CartPole riceviamo la posizione dell'asta, la velocità e alcuni altri valori.

- **spazio delle azioni** che definisce le azioni possibili. Nel nostro caso lo spazio delle azioni è discreto e consiste in due azioni: **sinistra** e **destra**. (blocco di codice 2)

1. Per inizializzare l'ambiente con una finestra di visualizzazione locale, passa `render_mode="human"` a `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Per vedere come funziona l'ambiente, eseguiamo una breve simulazione di 100 passaggi. A ogni passaggio forniamo una delle azioni da eseguire; in questa simulazione ne selezioniamo una casualmente da `action_space`. 

1. Esegui il codice qui sotto e osserva il risultato. Poiché l'ambiente è stato creato con `render_mode="human"`, Gymnasium visualizza automaticamente ogni passaggio: non è necessario chiamare `env.render()` manualmente. Reimposta l'ambiente ogni volta che un episodio termina (`terminated or truncated`).

    ✅ Ricorda che è preferibile eseguire questo codice con un'installazione locale di Python! (blocco di codice 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Dovresti vedere qualcosa di simile a questa immagine:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Durante la simulazione dobbiamo ottenere osservazioni per decidere come agire. In Gymnasium, `reset()` restituisce `(observation, info)`e `step()` restituisce cinque valori: le osservazioni correnti, una ricompensa, un `terminated` indicatore (che segnala se l'asta è caduta o il carrello è uscito dai limiti), un `truncated` indicatore (che segnala se l'episodio ha raggiunto il numero massimo di passaggi)e un `info` dizionario. Un episodio termina quando uno dei due `terminated` o `truncated` è `True`: (blocco di codice 4)

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"{obs} -> {rew}")

    env.close()
    ```

    Nell'output del notebook dovresti vedere qualcosa di simile:

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    Il vettore delle osservazioni restituito a ogni passaggio della simulazione contiene i seguenti valori:
    - Posizione del carrello
    - Velocità del carrello
    - Angolo dell'asta
    - Velocità di rotazione dell'asta

1. Ottieni i valori minimi e massimi di questi numeri: (blocco di codice 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Potresti anche notare che il valore della ricompensa a ogni passaggio della simulazione è sempre 1. Questo perché il nostro obiettivo è sopravvivere il più a lungo possibile, ovvero mantenere l'asta in una posizione ragionevolmente verticale per il maggior tempo possibile.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Discretizzazione dello stato

Nel Q-Learning dobbiamo costruire una Q-Table che definisca cosa fare in ogni stato. Per poterlo fare, lo stato deve essere **discreto**, più precisamente, deve contenere un numero finito di valori discreti. Dobbiamo quindi **discretizzare** le nostre osservazioni, mappandole su un insieme finito di stati.

Ci sono diversi modi per farlo:

- **Suddivisione in intervalli**. Se conosciamo l'intervallo di un determinato valore, possiamo suddividerlo in un certo numero di **intervalli**, e poi sostituire il valore con il numero dell'intervallo a cui appartiene. Questo si può fare usando il metodo [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) di numpy. In questo caso conosceremo esattamente la dimensione dello stato, perché dipenderà dal numero di intervalli scelti per la discretizzazione.
  
✅ Possiamo usare l'interpolazione lineare per riportare i valori a un intervallo finito (ad esempio, da -20 a 20), e poi convertire i numeri in interi arrotondandoli. In questo modo abbiamo un po' meno controllo sulla dimensione dello stato, soprattutto se non conosciamo gli intervalli esatti dei valori di input. Per esempio, nel nostro caso 2 dei 4 valori non hanno limiti superiori/o inferiori, il che può comportare un numero infinito di stati.

Nel nostro esempio useremo il secondo approccio. Come noterai più avanti, nonostante non siano definiti limiti superiori/o inferiori, questi valori raramente escono da determinati intervalli finiti; gli stati con valori estremi saranno quindi molto rari.

1. Ecco la funzione che riceverà l'osservazione del nostro modello e produrrà una tupla di 4 valori interi: (blocco di codice 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Esploriamo anche un altro metodo di discretizzazione basato sugli intervalli: (blocco di codice 7)

    ```python
    def create_bins(i, num):
        return np.arange(num + 1) * (i[1] - i[0]) / num + i[0]

    print("Sample bins for interval (-5,5) with 10 bins\n", create_bins((-5, 5), 10))

    ints = [(-5, 5), (-2, 2), (-0.5, 0.5), (-2, 2)]  # intervals of values for each parameter
    nbins = [20, 20, 10, 10]  # number of bins for each parameter
    bins = [create_bins(ints[i], nbins[i]) for i in range(4)]

    def discretize_bins(x):
        return tuple(int(np.digitize(x[i], bins[i])) for i in range(4))
    ```

1. Eseguiamo ora una breve simulazione e osserviamo i valori discreti dell'ambiente. Prova entrambi `discretize` e `discretize_bins` e verifica se c'è una differenza.

    ✅ discretize_bins restituisce il numero dell'intervallo, indicizzato a partire da 0. Quindi, per valori della variabile di input prossimi a 0, restituisce il numero al centro dell'intervallo (10). In discretize non ci siamo preoccupati dell'intervallo dei valori di output, consentendo che fossero negativi; perciò i valori dello stato non vengono traslati e 0 corrisponde a 0. (blocco di codice 8)

    ```python
    env = gym.make("CartPole-v1")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        # print(discretize_bins(obs))
        print(discretize(obs))

    env.close()
    ```

    ✅ Poiché omettiamo `render_mode`, questa simulazione viene eseguita in background senza interfaccia grafica né apertura di una finestra, il che è molto più veloce. Passa `render_mode="human"` a `gym.make` se vuoi osservare l'esecuzione. Useremo questa modalità senza interfaccia grafica durante il ciclo di addestramento del Q-Learning.

## Struttura della Q-Table

Nella lezione precedente, lo stato era una semplice coppia di numeri da 0 a 8; era quindi comodo rappresentare la Q-Table con un tensore numpy di forma 8x8x2. Se usiamo la discretizzazione in intervalli, conosciamo anche la dimensione del vettore dello stato, quindi possiamo usare lo stesso approccio e rappresentare lo stato con un array di forma 20x20x10x10x2 (dove 2 è la dimensione dello spazio delle azioni e le prime dimensioni corrispondono al numero di intervalli che abbiamo scelto per ciascun parametro nello spazio delle osservazioni).

Tuttavia, a volte non conosciamo le dimensioni precise dello spazio delle osservazioni. Nel caso della funzione `discretize` , potremmo non essere mai certi che il nostro stato rimanga entro determinati limiti, perché alcuni dei valori originali non sono limitati. Useremo quindi un approccio leggermente diverso e rappresenteremo la Q-Table con un dizionario. 

1. Usa la coppia *(stato,azione)* come chiave del dizionario; il valore corrisponderà alla voce della Q-Table. (blocco di codice 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Qui definiamo anche una funzione `qvalues()`, che restituisce un elenco di valori della Q-Table per uno stato specifico, corrispondenti a tutte le azioni possibili. Se la voce non è presente nella Q-Table, restituiremo 0 come valore predefinito.

## Iniziamo il Q-Learning

Ora siamo pronti a insegnare a Peter a mantenere l'equilibrio!

1. Per prima cosa, impostiamo alcuni iperparametri: (blocco di codice 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Qui, `alpha` è il **tasso di apprendimento** che definisce in che misura dobbiamo modificare i valori correnti della Q-Table a ogni passaggio. Nella lezione precedente siamo partiti da 1 e poi abbiamo ridotto `alpha` a valori più bassi durante l'addestramento. In questo esempio lo manterremo costante per semplicità, ma puoi provare a modificare i valori di `alpha` in seguito.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Migliorare l'algoritmo

Possiamo anche apportare due miglioramenti all'algoritmo della lezione precedente:

- **Calcolare la ricompensa cumulativa media**, su un certo numero di simulazioni. Stamperemo i progressi ogni 5000 episodi e calcoleremo la ricompensa cumulativa media per ogni finestra di 5000 episodi. Su Gymnasium `CartPole-v1`, gli episodi possono arrivare fino a 500 passaggi e la soglia di ricompensa registrata è **475**.
  
- **Calcolare il risultato cumulativo medio massimo**, `Qmax`e memorizzare una copia della Q-Table corrispondente a quel risultato (`Qbest`). Durante l'addestramento noterai che a volte il risultato cumulativo medio inizia a diminuire; vogliamo conservare i valori della Q-Table corrispondenti al modello migliore osservato durante l'addestramento.

1. Raccogliere tutte le ricompense cumulative di ogni simulazione nel `rewards` vettore per tracciarle in seguito. (blocco di codice 11)

    ```python
    def probs(v, eps=1e-4):
        v = v - v.min() + eps
        v = v / v.sum()
        return v

    env = gym.make("CartPole-v1")
    Qmax = 0
    Qbest = {}
    cum_rewards = []
    rewards = []

    for epoch in range(100000):
        obs, info = env.reset()
        terminated = False
        truncated = False
        cum_reward = 0

        # == do the simulation ==
        while not (terminated or truncated):
            s = discretize(obs)
            if random.random() < epsilon:
                # exploitation - choose an action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions, weights=v)[0]
            else:
                # exploration - choose a random action
                a = random.choice(actions)

            obs, rew, terminated, truncated, info = env.step(a)
            cum_reward += rew
            ns = discretize(obs)
            future_q = 0 if terminated else max(qvalues(ns))
            Q[(s, a)] = (1 - alpha) * Q.get((s, a), 0) + alpha * (rew + gamma * future_q)

        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)

        # == Periodically print results and calculate average reward ==
        if (epoch + 1) % 5000 == 0:
            avg_reward = np.mean(cum_rewards)
            print(f"{epoch + 1}: {avg_reward:.2f}, alpha={alpha}, epsilon={epsilon}")
            if avg_reward > Qmax:
                Qmax = avg_reward
                Qbest = Q.copy()
            cum_rewards = []

    env.close()
    ```

Ecco alcune osservazioni che potresti trarre da questi risultati:

- **Confrontare le medie di addestramento con la soglia**. Durante l'addestramento esploriamo ancora in modo casuale (`1 - epsilon` del tempo) e calcoliamo la media su 5000 episodi; le medie di addestramento possono quindi essere inferiori a quelle ottenute valutando in modo greedy la policy appresa. Per verificare se la policy raggiunge la soglia di ricompensa di `CartPole-v1`di Gymnasium, pari a **475** (su un massimo di 500 passaggi), valuta `Qbest` su 100 episodi indipendenti senza esplorazione.
  
- **La ricompensa inizia a diminuire**. A volte la ricompensa inizia a diminuire, il che significa che potremmo "distruggere" i valori già appresi nella Q-Table sostituendoli con valori che peggiorano la situazione.

Questa osservazione è più evidente se rappresentiamo graficamente i progressi dell'addestramento.

## Rappresentare graficamente i progressi dell'addestramento

Durante l'addestramento abbiamo raccolto i valori delle ricompense cumulative di ciascuna iterazione nel `rewards` vettore. Ecco come appare quando lo rappresentiamo rispetto al numero di iterazioni:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![progressi grezzi](../../../../translated_images/it/train_progress_raw.2adfdf2daea09c59.webp)

Da questo grafico non è possibile dedurre nulla, perché, data la natura del processo di addestramento stocastico, la durata delle sessioni di addestramento varia notevolmente. Per interpretare meglio questo grafico, possiamo calcolare la **media mobile** su una serie di esperimenti, ad esempio 100. È possibile farlo comodamente usando `np.convolve`: (blocco di codice 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![progresso dell'addestramento](../../../../translated_images/it/train_progress_runav.c71694a8fa9ab359.webp)

## Variazione degli iperparametri

Per rendere l'apprendimento più stabile, è opportuno modificare alcuni dei nostri iperparametri durante l'addestramento. In particolare:

- **Per il tasso di apprendimento**, `alpha`, possiamo iniziare con valori vicini a 1 e poi continuare a ridurre il parametro. Col tempo otterremo buoni valori di probabilità nella Q-Table e quindi dovremmo modificarli leggermente, senza sovrascriverli del tutto con nuovi valori.

- **Aumentare epsilon**. Potremmo voler aumentare `epsilon` lentamente, così da esplorare meno e sfruttare di più. Probabilmente ha senso iniziare con un valore più basso di `epsilon`e avvicinarsi gradualmente a 1.

> **Attività 1**: Prova diversi valori degli iperparametri e verifica se riesci a ottenere una ricompensa cumulativa più alta. Quanto riesci ad avvicinarti alla `CartPole-v1` soglia di ricompensa di 475 (massimo 500)?

> **Attività 2**: Valuta la politica addestrata (`Qbest`) su 100 episodi indipendenti (con l'esplorazione disattivata) e verifica se la ricompensa media raggiunge la `CartPole-v1` soglia di 475!

## Osservare il risultato in azione

Sarebbe interessante vedere concretamente come si comporta il modello addestrato. Eseguiamo la simulazione e seguiamo la stessa strategia di selezione delle azioni usata durante l'addestramento, campionando secondo la distribuzione di probabilità nella Q-Table: (blocco di codice 13)

```python
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    s = discretize(obs)
    v = probs(np.array(qvalues(s)))
    a = random.choices(actions, weights=v)[0]
    obs, _, terminated, truncated, info = env.step(a)

env.close()
```

Dovresti vedere qualcosa di simile:

![un carrello con asta in equilibrio](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Sfida

> **Attività 3**: Qui abbiamo usato la copia finale della Q-Table, che potrebbe non essere la migliore. Ricorda che abbiamo salvato la Q-Table con le prestazioni migliori nella `Qbest` variabile! Prova lo stesso esempio copiando la Q-Table con le prestazioni migliori `Qbest` in `Q` e verifica se noti la differenza.

> **Attività 4**: Qui non abbiamo selezionato l'azione migliore a ogni passaggio, ma abbiamo invece campionato secondo la distribuzione di probabilità corrispondente. Avrebbe più senso selezionare sempre l'azione migliore, ovvero quella con il valore più alto nella Q-Table? È possibile farlo usando la `np.argmax` funzione per trovare il numero dell'azione corrispondente al valore più alto nella Q-Table. Implementa questa strategia e verifica se migliora il bilanciamento.

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Compito
[Addestra un Mountain Car](assignment.md)

## Conclusione

Abbiamo imparato ad addestrare agenti affinché ottengano buoni risultati semplicemente fornendo loro una funzione di ricompensa che definisce lo stato desiderato del gioco e dando loro la possibilità di esplorare lo spazio di ricerca in modo intelligente. Abbiamo applicato con successo l'algoritmo Q-Learning in ambienti discreti e continui, ma con azioni discrete.

È importante studiare anche situazioni in cui lo stato delle azioni è continuo e lo spazio delle osservazioni è molto più complesso, come nel caso dell'immagine dello schermo di un gioco Atari. In questi problemi spesso dobbiamo ricorrere a tecniche di machine learning più potenti, come le reti neurali, per ottenere buoni risultati. Questi argomenti più avanzati saranno trattati nel nostro prossimo corso avanzato di IA.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->