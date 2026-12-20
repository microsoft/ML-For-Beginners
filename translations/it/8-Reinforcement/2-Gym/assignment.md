# Addestra Mountain Car

[Gymnasium](https://gymnasium.farama.org/) è stato progettato in modo tale che tutti gli ambienti forniscano la stessa API, ovvero gli stessi metodi `reset`, `step` e `render`, e le stesse astrazioni dello **spazio delle azioni** e **spazio delle osservazioni**. Nello specifico, `reset()` restituisce `(observation, info)`, `step(action)` restituisce `(observation, reward, terminated, truncated, info)`, e il rendering viene configurato tramite `render_mode` quando si chiama `gym.make(...)`. Pertanto, dovrebbe essere possibile adattare gli stessi algoritmi di apprendimento per rinforzo a diversi ambienti con modifiche minime al codice.

## Un ambiente Mountain Car

[ambiente Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) contiene un'auto bloccata in una valle:

<img src="../../../../translated_images/it/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

L'obiettivo è uscire dalla valle e raggiungere la bandiera, scegliendo a ogni passo una delle seguenti azioni:

| Valore | Significato |
|---|---|
| 0 | Accelera verso sinistra |
| 1 | Non accelerare |
| 2 | Accelera verso destra |

Il problema principale, tuttavia, è che il motore dell'auto non è abbastanza potente da risalire la montagna in un solo tentativo. Pertanto, l'unico modo per riuscirci è guidare avanti e indietro per acquisire slancio.

Lo spazio delle osservazioni è costituito da soli due valori:

| N. | Osservazione  | Min | Max |
|-----|--------------|-----|-----|
|  0  | Posizione dell'auto | -1.2| 0.6 |
|  1  | Velocità dell'auto | -0.07 | 0.07 |

Il sistema di ricompense di Mountain Car è piuttosto insidioso:

 * L'agente riceve una ricompensa di `-1` a ogni passo temporale fino alla fine dell'episodio, incoraggiandolo a raggiungere la bandiera nel minor numero possibile di passi (la soglia di ricompensa registrata è `-110`).

L'episodio termina quando l'auto raggiunge la bandiera alla posizione `>= 0.5` (`terminated=True`), oppure quando viene raggiunto il limite di 200 passi (`truncated=True`).
## Istruzioni

Adatta il nostro algoritmo di apprendimento per rinforzo per risolvere il problema Mountain Car. Parti dal codice esistente di [notebook.ipynb](notebook.ipynb) e sostituisci l'ambiente, modifica le funzioni di discretizzazione dello stato e prova a far addestrare l'algoritmo esistente con modifiche minime al codice. Ottimizza il risultato regolando gli iperparametri.

> **Nota**: Probabilmente sarà necessario regolare gli iperparametri affinché l'algoritmo converga. 
## Criteri di valutazione

| Criteri | Eccellente | Adeguato | Da migliorare |
| -------- | --------- | -------- | ----------------- |
|          | L'algoritmo Q-Learning è stato adattato correttamente dall'esempio CartPole, con modifiche minime al codice, e riesce a risolvere il problema di raggiungere la bandiera in meno di 200 passi. | È stato adottato un nuovo algoritmo Q-Learning trovato su Internet, ma è ben documentato; oppure è stato adattato l'algoritmo esistente, ma non si sono ottenuti i risultati desiderati | Lo studente non è riuscito ad adottare correttamente alcun algoritmo, ma ha compiuto progressi sostanziali verso la soluzione (implementato la discretizzazione dello stato, la struttura dati Q-Table, ecc.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->