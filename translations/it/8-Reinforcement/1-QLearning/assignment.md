# Un mondo più realistico

Nella nostra situazione, Peter riusciva a spostarsi quasi senza stancarsi o avere fame. In un mondo più realistico, dobbiamo fermarci e riposare di tanto in tanto, e anche nutrirci. Rendiamo il nostro mondo più realistico implementando le seguenti regole:

1. Spostandosi da un luogo all’altro, Peter perde **energia** e accumula un po’ di **stanchezza**.
2. Peter può recuperare energia mangiando mele.
3. Peter può liberarsi della stanchezza riposando sotto l’albero o sull’erba (cioè, spostandosi su una casella del tabellone con un albero o dell’erba: un campo verde)
4. Peter deve trovare e uccidere il lupo
5. Per uccidere il lupo, Peter deve avere determinati livelli di energia e stanchezza, altrimenti perde lo scontro.
## Istruzioni

Usa il [notebook.ipynb](notebook.ipynb) originale come punto di partenza per la tua soluzione.

Modifica la funzione di ricompensa qui sopra in base alle regole del gioco, esegui l’algoritmo di apprendimento per rinforzo per imparare la strategia migliore per vincere la partita e confronta i risultati della camminata casuale con quelli del tuo algoritmo in termini di partite vinte e perse.

> **Nota**: Nel tuo nuovo mondo, lo stato è più complesso e, oltre alla posizione dell’essere umano, include anche i livelli di stanchezza ed energia. Puoi scegliere di rappresentare lo stato come una tupla (Tabellone,energia,stanchezza), oppure definire una classe per lo stato (potresti anche volerla derivare da `Board`), o persino modificare l’originale `Board` classe contenuta in [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Nella tua soluzione, mantieni il codice responsabile della strategia di camminata casuale e confronta i risultati del tuo algoritmo con quelli della camminata casuale al termine.

> **Nota**: Potrebbe essere necessario modificare gli iperparametri per far funzionare l’algoritmo, in particolare il numero di epoche. Poiché la riuscita della partita (combattere il lupo) è un evento raro, puoi aspettarti tempi di addestramento molto più lunghi.
## Criteri di valutazione

| Criteri | Eccellente                                                                                                                                                                                             | Adeguato                                                                                                                                                                                | Da migliorare                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Viene presentato un notebook con la definizione delle nuove regole del mondo, l’algoritmo Q-Learning e alcune spiegazioni testuali. Q-Learning è in grado di migliorare significativamente i risultati rispetto alla camminata casuale. | Viene presentato un notebook e Q-Learning è implementato e migliora i risultati rispetto alla camminata casuale, ma non in modo significativo; oppure il notebook è documentato in modo insufficiente e il codice non è ben strutturato. | È stato fatto qualche tentativo di ridefinire le regole del mondo, ma l’algoritmo Q-Learning non funziona oppure la funzione di ricompensa non è definita completamente. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->