# Pattinaggio con CartPole

Il problema che abbiamo affrontato nella lezione precedente potrebbe sembrare un problema giocattolo, non davvero applicabile a situazioni reali. Non è così, perché molti problemi del mondo reale presentano uno scenario simile, come giocare a scacchi o a Go. Sono simili perché abbiamo anche una scacchiera con regole definite e uno **stato discreto**.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introduzione

In questa lezione applicheremo gli stessi principi del Q-Learning a un problema con uno **stato continuo**, cioè uno stato definito da uno o più numeri reali. Affronteremo il seguente problema:

> **Problema**: Se Peter vuole sfuggire al lupo, deve essere in grado di muoversi più velocemente. Vedremo come Peter può imparare a pattinare e, in particolare, a mantenere l'equilibrio usando il Q-Learning.

![La grande fuga!](../../../../translated_images/it/escape.18862db9930337e3.webp)

> Peter e i suoi amici escogitano un piano creativo per sfuggire al lupo! Immagine di [Jen Looper](https://twitter.com/jenlooper)

Useremo una versione semplificata del problema dell'equilibrio, nota come problema **CartPole** . Nel mondo CartPole abbiamo una piattaforma orizzontale che può spostarsi a sinistra o a destra, e l'obiettivo è mantenere in equilibrio un'asta verticale sopra la piattaforma.

<img alt="a cartpole" src="../../../../translated_images/it/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Prerequisiti

In questa lezione useremo una libreria chiamata **OpenAI Gym** diversi **ambienti**. Puoi eseguire il codice di questa lezione in locale (ad esempio da Visual Studio Code), nel qual caso la simulazione si aprirà in una nuova finestra. Quando esegui il codice online, potrebbe essere necessario apportare alcune modifiche, come descritto [qui](https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7).

## OpenAI Gym

Nella lezione precedente, le regole del gioco e lo stato erano definiti dalla `Board` classe che abbiamo definito noi. Qui useremo uno speciale **ambiente di simulazione**, che simulerà la fisica alla base dell'asta in equilibrio. Uno degli ambienti di simulazione più diffusi per addestrare algoritmi di apprendimento per rinforzo si chiama [Gym](https://gym.openai.com/), gestito da [OpenAI](https://openai.com/). Usando questo Gym possiamo creare diversi **ambienti** da una simulazione di CartPole ai giochi Atari.

> **Nota**: Puoi vedere altri ambienti disponibili in OpenAI Gym [qui](https://gym.openai.com/envs/#classic_control). 

Per prima cosa, installiamo Gym e importiamo le librerie necessarie (blocco di codice 1):

```python
import sys
!{sys.executable} -m pip install gym 

import gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Esercizio: inizializzare un ambiente CartPole

Per lavorare con un problema di equilibrio CartPole, dobbiamo inizializzare l'ambiente corrispondente. Ogni ambiente è associato a uno spazio di:

- **osservazione** che definisce la struttura delle informazioni che riceviamo dall'ambiente. Nel problema CartPole riceviamo la posizione dell'asta, la velocità e alcuni altri valori.

- **azione** che definisce le azioni possibili. Nel nostro caso lo spazio delle azioni è discreto e consiste in due azioni: **sinistra** e **destra**. (blocco di codice 2)

1. Per inizializzarlo, inserisci il seguente codice:

    ```python
    env = gym.make("CartPole-v1")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Per vedere come funziona l'ambiente, eseguiamo una breve simulazione di 100 passaggi. A ogni passaggio forniamo una delle azioni da eseguire: in questa simulazione ne selezioniamo una a caso da `action_space`. 

1. Esegui il codice qui sotto e osserva il risultato.

    ✅ Ricorda: è preferibile eseguire questo codice con un'installazione locale di Python! (blocco di codice 3)

    ```python
    env.reset()
    
    for i in range(100):
       env.render()
       env.step(env.action_space.sample())
    env.close()
    ```

    Dovresti vedere qualcosa di simile a questa immagine:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Durante la simulazione dobbiamo ottenere osservazioni per decidere come agire. In effetti, la funzione step restituisce le osservazioni correnti, una funzione di ricompensa e il flag done, che indica se ha senso continuare la simulazione: (blocco di codice 4)

    ```python
    env.reset()
    
    done = False
    while not done:
       env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       print(f"{obs} -> {rew}")
    env.close()
    ```

    Nell'output del notebook vedrai qualcosa di simile:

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

    Il vettore di osservazione restituito a ogni passaggio della simulazione contiene i seguenti valori:
    - Posizione del carrello
    - Velocità del carrello
    - Angolo dell'asta
    - Velocità di rotazione dell'asta

1. Ottieni i valori minimi e massimi di questi numeri: (blocco di codice 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Potresti anche notare che il valore della ricompensa a ogni passaggio della simulazione è sempre 1. Questo perché il nostro obiettivo è sopravvivere il più a lungo possibile, cioè mantenere l'asta in una posizione ragionevolmente verticale per il maggior tempo possibile.

    ✅ In fact, the CartPole simulation is considered solved if we manage to get the average reward of 195 over 100 consecutive trials.

## Discretizzazione dello stato

Nel Q-Learning dobbiamo costruire una Q-Table che definisca cosa fare in ogni stato. Per poterlo fare, lo stato deve essere **discreto**, più precisamente, deve contenere un numero finito di valori discreti. Dobbiamo quindi in qualche modo **discretizzare** le nostre osservazioni, mappandole su un insieme finito di stati.

Possiamo farlo in diversi modi:

- **Suddivisione in intervalli**. Se conosciamo l'intervallo di un determinato valore, possiamo suddividerlo in un certo numero di **intervalli**, e poi sostituire il valore con il numero dell'intervallo a cui appartiene. Si può fare usando il metodo di numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . In questo caso conosceremo con precisione la dimensione dello stato, perché dipenderà dal numero di intervalli scelti per la discretizzazione.
  
✅ Possiamo usare l'interpolazione lineare per ricondurre i valori a un intervallo finito (ad esempio da -20 a 20), e poi convertire i numeri in interi arrotondandoli. In questo modo abbiamo un po' meno controllo sulla dimensione dello stato, soprattutto se non conosciamo gli intervalli esatti dei valori di input. Per esempio, nel nostro caso 2 valori su 4 non hanno un limite superiore/né inferiore, il che può portare a un numero infinito di stati.

Nel nostro esempio adotteremo il secondo approccio. Come noterai più avanti, nonostante l'assenza di limiti superiori/e inferiori, questi valori raramente escono da determinati intervalli finiti; quindi gli stati con valori estremi saranno molto rari.

1. Ecco la funzione che prende l'osservazione del nostro modello e restituisce una tupla di 4 valori interi: (blocco di codice 6)

    ```python
    def discretize(x):
        return tuple((x/np.array([0.25, 0.25, 0.01, 0.1])).astype(np.int))
    ```

1. Esploriamo anche un altro metodo di discretizzazione che usa gli intervalli: (blocco di codice 7)

    ```python
    def create_bins(i,num):
        return np.arange(num+1)*(i[1]-i[0])/num+i[0]
    
    print("Sample bins for interval (-5,5) with 10 bins\n",create_bins((-5,5),10))
    
    ints = [(-5,5),(-2,2),(-0.5,0.5),(-2,2)] # intervals of values for each parameter
    nbins = [20,20,10,10] # number of bins for each parameter
    bins = [create_bins(ints[i],nbins[i]) for i in range(4)]
    
    def discretize_bins(x):
        return tuple(np.digitize(x[i],bins[i]) for i in range(4))
    ```

1. Eseguiamo ora una breve simulazione e osserviamo questi valori discreti dell'ambiente. Prova pure entrambi `discretize` e `discretize_bins` e verifica se c'è qualche differenza.

    ✅ discretize_bins restituisce il numero dell'intervallo, che parte da 0. Quindi, per valori della variabile di input intorno a 0, restituisce il numero corrispondente al punto centrale dell'intervallo (10). Con discretize non ci siamo preoccupati dell'intervallo dei valori di output, consentendo che fossero negativi; pertanto i valori dello stato non vengono traslati e 0 corrisponde a 0. (blocco di codice 8)

    ```python
    env.reset()
    
    done = False
    while not done:
       #env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       #print(discretize_bins(obs))
       print(discretize(obs))
    env.close()
    ```

    ✅ Decommenta la riga che inizia con env.render se vuoi vedere l'esecuzione dell'ambiente. Altrimenti puoi eseguirlo in background, che è più veloce. Durante il processo di Q-Learning useremo questa modalità di esecuzione «invisibile».

## Struttura della Q-Table

Nella lezione precedente, lo stato era una semplice coppia di numeri da 0 a 8, quindi era pratico rappresentare la Q-Table con un tensore numpy di forma 8x8x2. Se usiamo la discretizzazione in intervalli, anche la dimensione del vettore dello stato è nota; possiamo quindi usare lo stesso approccio e rappresentare lo stato con un array di forma 20x20x10x10x2 (dove 2 è la dimensione dello spazio delle azioni e le prime dimensioni corrispondono al numero di intervalli scelti per ciascuno dei parametri dello spazio delle osservazioni).

Tuttavia, a volte non si conoscono le dimensioni precise dello spazio delle osservazioni. Nel caso della funzione `discretize` , potremmo non essere mai certi che il nostro stato resti entro determinati limiti, perché alcuni dei valori originali non sono limitati. Useremo quindi un approccio leggermente diverso e rappresenteremo la Q-Table con un dizionario. 

1. Usa la coppia *(state,action)* come chiave del dizionario; il valore corrisponderà alla voce della Q-Table. (blocco di codice 9)

    ```python
    Q = {}
    actions = (0,1)
    
    def qvalues(state):
        return [Q.get((state,a),0) for a in actions]
    ```

    Qui definiamo anche una funzione `qvalues()`, che restituisce un elenco di valori della Q-Table per un determinato stato, corrispondenti a tutte le azioni possibili. Se la voce non è presente nella Q-Table, restituiremo 0 come valore predefinito.

## Iniziamo il Q-Learning

Ora siamo pronti a insegnare a Peter a mantenere l'equilibrio!

1. Per prima cosa, impostiamo alcuni iperparametri: (blocco di codice 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Qui, `alpha` è il **tasso di apprendimento** che definisce quanto dobbiamo modificare i valori correnti della Q-Table a ogni passaggio. Nella lezione precedente siamo partiti da 1 e poi lo abbiamo diminuito `alpha` fino a valori più bassi durante l'addestramento. In questo esempio lo manterremo costante per semplicità; puoi provare a modificare i valori di `alpha` in seguito.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Migliorare l'algoritmo

Possiamo anche apportare due miglioramenti all'algoritmo della lezione precedente:

- **Calcolare la ricompensa cumulativa media**, su un certo numero di simulazioni. Stamperemo i progressi ogni 5000 iterazioni e calcoleremo la media delle ricompense cumulative in quel periodo. Ciò significa che, se otteniamo più di 195 punti, possiamo considerare il problema risolto, con una qualità persino superiore a quella richiesta.
  
- **Calcolare il massimo risultato cumulativo medio**, `Qmax`, e memorizzare la Q-Table corrispondente a quel risultato. Durante l'addestramento noterai che a volte il risultato cumulativo medio inizia a diminuire; vogliamo quindi conservare i valori della Q-Table corrispondenti al modello migliore osservato durante l'addestramento.

1. Raccogli tutte le ricompense cumulative di ogni simulazione nel `rewards` vettore, per tracciarle in seguito. (blocco di codice 11)

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    
    Qmax = 0
    cum_rewards = []
    rewards = []
    for epoch in range(100000):
        obs = env.reset()
        done = False
        cum_reward=0
        # == do the simulation ==
        while not done:
            s = discretize(obs)
            if random.random()<epsilon:
                # exploitation - chose the action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions,weights=v)[0]
            else:
                # exploration - randomly chose the action
                a = np.random.randint(env.action_space.n)
    
            obs, rew, done, info = env.step(a)
            cum_reward+=rew
            ns = discretize(obs)
            Q[(s,a)] = (1 - alpha) * Q.get((s,a),0) + alpha * (rew + gamma * max(qvalues(ns)))
        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)
        # == Periodically print results and calculate average reward ==
        if epoch%5000==0:
            print(f"{epoch}: {np.average(cum_rewards)}, alpha={alpha}, epsilon={epsilon}")
            if np.average(cum_rewards) > Qmax:
                Qmax = np.average(cum_rewards)
                Qbest = Q
            cum_rewards=[]
    ```

Ecco cosa potresti notare da questi risultati:

- **Siamo vicini all'obiettivo**. Siamo molto vicini a raggiungere l'obiettivo di ottenere 195 ricompense cumulative in oltre 100 simulazioni consecutive, oppure potremmo averlo già raggiunto! Anche se otteniamo valori più bassi, non possiamo ancora esserne certi, perché calcoliamo la media su 5000 simulazioni e i criteri formali ne richiedono solo 100.
  
- **La ricompensa inizia a diminuire**. A volte la ricompensa inizia a diminuire, il che significa che potremmo «rovinare» i valori già appresi nella Q-Table sostituendoli con altri che peggiorano la situazione.

Questa osservazione è più evidente se tracciamo i progressi dell'addestramento.

## Tracciare i progressi dell'addestramento

Durante l'addestramento abbiamo raccolto il valore della ricompensa cumulativa a ogni iterazione nel `rewards` vettore. Ecco come appare quando lo tracciamo rispetto al numero di iterazioni:

```python
plt.plot(rewards)
```

![progressi grezzi](../../../../translated_images/it/train_progress_raw.2adfdf2daea09c59.webp)

Da questo grafico non è possibile dedurre nulla, perché, data la natura stocastica del processo di addestramento, la durata delle sessioni varia notevolmente. Per rendere il grafico più significativo, possiamo calcolare la **media mobile** su una serie di esperimenti, ad esempio 100. Possiamo farlo facilmente usando `np.convolve`: (blocco di codice 12)

```python
def running_average(x,window):
    return np.convolve(x,np.ones(window)/window,mode='valid')

plt.plot(running_average(rewards,100))
```

![progressi dell'addestramento](../../../../translated_images/it/train_progress_runav.c71694a8fa9ab359.webp)

## Variare gli iperparametri

Per rendere l'apprendimento più stabile, è utile modificare alcuni iperparametri durante l'addestramento. In particolare:

- **Per il tasso di apprendimento**, `alpha`, possiamo partire da valori vicini a 1 e poi continuare a diminuire il parametro. Col tempo otterremo buoni valori di probabilità nella Q-Table e dovremo quindi modificarli solo leggermente, senza sovrascriverli completamente con nuovi valori.

- **Aumentare epsilon**. Potremmo voler aumentare `epsilon` lentamente, per esplorare meno e sfruttare di più. Probabilmente ha senso partire da un valore basso di `epsilon`e arrivare gradualmente quasi a 1.

> **Attività 1**: Prova diversi valori degli iperparametri e verifica se riesci a ottenere una ricompensa cumulativa più alta. Superi 195?

> **Attività 2**: Per risolvere formalmente il problema, devi ottenere una ricompensa media di 195 in 100 esecuzioni consecutive. Misurala durante l'addestramento e assicurati di aver risolto formalmente il problema!

## Vedere il risultato in azione

Sarebbe interessante vedere come si comporta effettivamente il modello addestrato. Avviamo la simulazione e seguiamo la stessa strategia di selezione delle azioni usata durante l'addestramento, campionando in base alla distribuzione di probabilità nella tabella Q: (blocco di codice 13)

```python
obs = env.reset()
done = False
while not done:
   s = discretize(obs)
   env.render()
   v = probs(np.array(qvalues(s)))
   a = random.choices(actions,weights=v)[0]
   obs,_,done,_ = env.step(a)
env.close()
```

Dovresti vedere qualcosa di simile:

![un cartpole in equilibrio](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Sfida

> **Attività 3**: Qui abbiamo usato la copia finale della tabella Q, che potrebbe non essere la migliore. Ricorda che abbiamo salvato la tabella Q con le prestazioni migliori nella `Qbest` variabile! Prova lo stesso esempio con la tabella Q con le prestazioni migliori copiando `Qbest` in `Q` e verifica se noti la differenza.

> **Attività 4**: Qui non abbiamo selezionato l'azione migliore a ogni passaggio, ma abbiamo invece campionato in base alla distribuzione di probabilità corrispondente. Avrebbe più senso selezionare sempre l'azione migliore, quella con il valore più alto nella tabella Q? È possibile farlo usando la `np.argmax` funzione per trovare il numero dell'azione corrispondente al valore più alto nella tabella Q. Implementa questa strategia e verifica se migliora il bilanciamento.

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Compito
[Addestra un Mountain Car](assignment.md)

## Conclusione

Ora abbiamo imparato ad addestrare gli agenti affinché ottengano buoni risultati fornendo loro una funzione di ricompensa che definisce lo stato desiderato del gioco e dando loro l'opportunità di esplorare intelligentemente lo spazio di ricerca. Abbiamo applicato con successo l'algoritmo Q-Learning in ambienti discreti e continui, ma con azioni discrete.

È importante studiare anche situazioni in cui lo stato delle azioni è continuo e lo spazio delle osservazioni è molto più complesso, come nel caso dell'immagine della schermata di un gioco Atari. In questi problemi spesso dobbiamo usare tecniche di machine learning più potenti, come le reti neurali, per ottenere buoni risultati. Questi argomenti più avanzati sono trattati nel nostro prossimo corso di IA avanzato.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->