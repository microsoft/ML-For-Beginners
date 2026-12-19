# Introduzione all'apprendimento per rinforzo

L'apprendimento per rinforzo, RL, è considerato uno dei paradigmi fondamentali dell'apprendimento automatico, insieme all'apprendimento supervisionato e a quello non supervisionato. L'RL riguarda le decisioni: prendere quelle giuste o, almeno, imparare da esse.

Immagina di avere un ambiente simulato, come il mercato azionario. Cosa succede se imponi una determinata regolamentazione? Ha un effetto positivo o negativo? Se succede qualcosa di negativo, devi considerare questo _rinforzo negativo_, imparare da esso e cambiare rotta. Se il risultato è positivo, devi basarti su questo _rinforzo positivo_.

![Pierino e il lupo](../../../translated_images/it/peter.779730f9ba3a8a8d.webp)

> Pierino e i suoi amici devono sfuggire al lupo affamato! Immagine di [Jen Looper](https://twitter.com/jenlooper)

## Argomento regionale: Pierino e il lupo (Russia)

[Pierino e il lupo](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) è una fiaba musicale scritta dal compositore russo [Sergej Prokof'ev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). È la storia del giovane pioniere Pierino, che esce coraggiosamente di casa per raggiungere una radura nel bosco e dare la caccia al lupo. In questa sezione addestreremo algoritmi di apprendimento automatico che aiuteranno Pierino a:

- **Esplorare** i dintorni e creare una mappa di navigazione ottimale
- **Imparare** a usare uno skateboard e a mantenersi in equilibrio, per spostarsi più velocemente.

[![Pierino e il lupo](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Fai clic sull'immagine qui sopra per ascoltare Pierino e il lupo di Prokof'ev

## Apprendimento per rinforzo

Nelle sezioni precedenti hai visto due esempi di problemi di apprendimento automatico:

- **Supervisionato**, quando disponiamo di insiemi di dati che suggeriscono soluzioni di esempio al problema che vogliamo risolvere. [La classificazione](../4-Classification/README.md) e [la regressione](../2-Regression/README.md) sono attività di apprendimento supervisionato.
- **Non supervisionato**, quando non disponiamo di dati di addestramento etichettati. L'esempio principale di apprendimento non supervisionato è [il clustering](../5-Clustering/README.md).

In questa sezione ti presenteremo un nuovo tipo di problema di apprendimento che non richiede dati di addestramento etichettati. Esistono diversi tipi di problemi di questo genere:

- **[Apprendimento semi-supervisionato](https://wikipedia.org/wiki/Semi-supervised_learning)**, quando disponiamo di molti dati non etichettati che possono essere usati per preaddestrare il modello.
- **[Apprendimento per rinforzo](https://wikipedia.org/wiki/Reinforcement_learning)**, in cui un agente impara come comportarsi conducendo esperimenti in un ambiente simulato.

### Esempio: videogioco

Supponiamo che tu voglia insegnare a un computer a giocare a un gioco, come gli scacchi o [Super Mario](https://wikipedia.org/wiki/Super_Mario). Per far giocare il computer, dobbiamo fargli prevedere quale mossa effettuare in ciascuno stato del gioco. Anche se può sembrare un problema di classificazione, non lo è, perché non disponiamo di un insieme di dati con stati e azioni corrispondenti. Potremmo avere alcuni dati, come partite di scacchi già giocate o registrazioni di persone che giocano a Super Mario, ma è probabile che non coprano un numero sufficientemente ampio di stati possibili.

Invece di cercare dati di gioco già esistenti, **l'apprendimento per rinforzo** ((RL)) si basa sull'idea di *far giocare il computer* molte volte e osservarne il risultato. Pertanto, per applicare l'apprendimento per rinforzo, servono due elementi:

- **Un ambiente** e **un simulatore** che ci consentano di giocare molte volte. Questo simulatore definisce tutte le regole del gioco, nonché gli stati e le azioni possibili.

- **Una funzione di ricompensa**, che ci indichi quanto bene abbiamo agito durante ogni mossa o partita.

La differenza principale tra gli altri tipi di apprendimento automatico e l'RL è che, di solito, nell'RL non sappiamo se abbiamo vinto o perso fino alla fine della partita. Di conseguenza, non possiamo dire se una singola mossa sia buona o meno: riceviamo una ricompensa solo alla fine della partita. Il nostro obiettivo è progettare algoritmi che ci consentano di addestrare un modello in condizioni di incertezza. Vedremo un algoritmo di RL chiamato **Q-learning**.

## Lezioni

1. [Introduzione all'apprendimento per rinforzo e al Q-Learning](1-QLearning/README.md)
2. [Uso di un ambiente di simulazione Gymnasium](2-Gym/README.md)

## Riconoscimenti

«Introduzione all'apprendimento per rinforzo» è stato scritto con ♥️ da [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->