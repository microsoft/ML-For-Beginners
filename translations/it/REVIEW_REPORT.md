# Revisione dello stato del repository

Data della revisione: **9 dicembre 2026**. Baseline originale: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Le correzioni successive e le convalide delle candidate sono state effettuate sui branch identificati singolarmente descritti di seguito; questa **non è** una certificazione unica e completa di tutti i tutorial dopo le correzioni.

La revisione ha seguito `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, e `TROUBLESHOOTING.md`. Il checkout parziale escludeva gli elementi generati `translations/` e `translated_images/`. Le correzioni riguardano solo le fonti in inglese; le traduzioni del curriculum generate devono essere risincronizzate tramite Co-op Translator. Sono stati preservati autori, ringraziamenti, licenze e segnaposto degli esercizi per gli studenti già esistenti.

## 1. Riepilogo esecutivo

**Stato complessivo: 5/10, provvisorio.** È un giudizio dei manutentori, non un punteggio statistico di qualità. Esecuzione, accuratezza tecnica, link, convalida della sicurezza e automazione della manutenzione ricevono ciascuno 1/2: sono stati verificati miglioramenti sostanziali, ma nessuna di queste aree è stata completamente risolta. Il punteggio non va interpretato come approvazione per il rilascio.

Il registro iniziale delle esecuzioni contiene **51 notebook: 20 superati, 22 non superati e 9 bloccati perché R non era disponibile**. Dei 42 notebook Python, inizialmente 20 sono stati completati; gli esercizi vuoti sono inclusi in questi conteggi grezzi. Le riesecuzioni mirate hanno successivamente verificato le soluzioni corrette, la struttura ripristinata degli starter, le predizioni effettive di Flask, l'inferenza ONNX, l'applicazione dei quiz e la navigazione di Docsify. Il superamento di uno starter vuoto è solo un controllo rapido dell'esecuzione del parser/e non indica che la lezione sia stata completata.

Sono state aperte nove PR di correzione mirate. GitHub ha successivamente segnalato che tutte e nove sono state unite; le fusioni sono avvenute al di fuori dei comandi di merge di questa sessione. Tutte le 25 PR aperte preesistenti sono state sottoposte a revisione con controllo della head; due revisioni di runtime sono state aggiornate dopo il completamento delle loro lunghe esecuzioni. Le sette issue originali restano aperte, con esiti e commenti redatti riportati di seguito.

### I 10 principali rischi e decisioni ancora in sospeso

1. **Dispersione nella valutazione:** i dati di classificazione vengono ricampionati prima della divisione tra training/e test nella fonte originale. #1069 è la correzione sostanziale; la convalida Python combinata con #1070 è stata superata, ma serve ancora la revisione di un manutentore.
2. **Qualificazione incompleta tra linguaggi:** nove notebook R e nove sorgenti Rmd non sono stati eseguiti né/renderizzati. La compatibilità dei pacchetti R e l'HTML generato da R non possono essere certificati con esecuzioni Python.
3. **API legacy di reinforcement learning:** #La soluzione Gymnasium di 1087 viene eseguita, ma la migrazione resta una PR funzionale esistente che richiede revisione. Una singola esecuzione stocastica ha ottenuto una ricompensa media di 190.17; non dimostra che CartPole-v1 sia stato risolto.
4. **Backlog di sicurezza irrisolto:** la baseline conteneva 26 avvisi Dependabot e 60 di code scanning. Gli audit locali senza problemi di ambienti selezionati non chiudono tali avvisi né attestano la sicurezza dell'intero repository.
5. **HTML R generato:** 57 avvisi di code scanning riguardano HTML R generato/e contenuti di terze parti. Rigenerare con una toolchain R supportata ed eseguire nuovamente la scansione; non modificare manualmente le librerie/minificate incluse.
6. **Prerequisiti di dati esterni:** Le soluzioni sulle recensioni degli hotel richiedono il dataset Kaggle ottenuto separatamente e i file derivati. Non è stato aggirato alcun prerequisito di autenticazione, licenza o download del dataset.
7. **Semantica di ARIMA:** La compatibilità del tensore/orario è stata corretta, ma le correzioni degli assi dell'orizzonte nel README/in #1072 restano una decisione di revisione separata. Non unire la tabella con il target aggiuntivo in #1065.
8. **Debito residuo dei link:** 29 destinazioni esterne univoche restituivano inizialmente 404/410 e 32 non sono state verificate. Undici endpoint ritirati dei quiz R sono stati sostituiti, ma la verifica completa dei link non è stata rieseguita su un'unica revisione finale combinata.
9. **Controlli automatizzati incompleti:** i workflow di build attuali non qualificano ogni soluzione Python/e R, prerequisito del dataset e link in ogni PR. L'unione automatica del repository è disattivata e non è stata aggirata.
10. **La provenienza dei rilasci usa ancora artefatti modello:** il collegamento dell'output SLSA è stato corretto, ma il workflow crea ancora artefatti segnaposto. Un manutentore deve selezionare i soggetti reali del rilascio o dismettere il modello inutilizzato.

### Ambiente e copertura

| Area | Risultato misurato |
|---|---|
| Python | Ambiente Python 3.11.14 isolato; esecuzione delle fonti in copie usa e getta |
| Stack principale testato | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Altri runtime testati | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` non disponibile; motore Linux di Docker non disponibile. Nessuna affermazione di build per R 4.x o devcontainer |
| Integrità dei quiz | 52 ID di quiz in inglese, 156 domande, esattamente una chiave di risposta per domanda |
| Inventario dei link | 1.409 occorrenze di link estratte; 570 URL esterni univoci: 509 riusciti, 29 HTTP 404/410, 32 bloccati/non verificati; quattro destinazioni interne effettivamente mancanti |
| Docsify | Versione 4.13.1 renderizzata; sidebar principale con 19 link; navigazione renderizzata della lezione sugli strumenti di regressione con 15 link nella sidebar e ID quiz 9/10 |
| Revisione dei contenuti | Revisione tecnica mirata di errori, API, ordine della valutazione, semantica delle previsioni e quiz; non è una verifica indipendente esaustiva di ogni affermazione testuale, grafico o attribuzione agli autori |

Dipendenze/l'inventario delle importazioni comprende helper Python e celle dei notebook, il manifest dei requisiti Python, entrambi i manifest npm/i file di lock e le dichiarazioni delle librerie R. I conteggi e le API deprecate riportati di seguito sono più affidabili che presumere che ogni dipendenza dichiarata sia fissata o testata in modo indipendente.

## 2. Risultati lezione per lezione

La tabella distingue una soluzione eseguita da uno starter che contiene esercizi. **R bloccato** significa che né il notebook R né il corrispondente Rmd sono stati qualificati. **N/A** significa che nella lezione non esiste un notebook corrispondente, non che il testo sia stato certificato in modo indipendente.

La colonna dei link non funzionanti conta le destinazioni esterne univoche che restituiscono 404/410 nella fotografia originale all'interno dell'albero della lezione. Zero non esclude richieste bloccate, contenuti soft-404, link generici alla pagina iniziale dei quiz o destinazioni interne mancanti. Tutte le 26 coppie inglesi di README e quiz delle lezioni valutate sono state corrette e verificate rispetto ai titoli attivi in #1097.

| Lezione | Esecuzioni (Py/R) | Problemi di accuratezza / limiti | API obsolete | Link non funzionanti, baseline | Intervento |
|---|---|---|---|---:|---|
| 1. Introduzione al ML | N/A / N/A | Tre concetti dei quiz richiedevano una formulazione più circoscritta; nessuna affermazione secondo cui tutto il ML simula un cervello | Nessuno stabilito nella revisione mirata del testo | 0 | #1104 modifica quattro stringhe dei quiz in inglese |
| 2. Storia del ML | N/A / N/A | Nessun difetto tecnico mirato accertato; le affermazioni storiche non sono state verificate esaustivamente con nuove fonti | N/A | 0 | Link dei quiz corretti; mantenere il follow-up della revisione dei contenuti |
| 3. Equità | N/A / N/A | Le sostituzioni delle risorse sull'IA responsabile sono state risolte in modo indipendente | Destinazioni di risorse ritirate | 0 | #1046 revisionata; unione automatica rifiutata dalle policy del repository |
| 4. Tecniche di ML | N/A / N/A | Nessun difetto mirato accertato; non è una certificazione completa dell'accuratezza | N/A | 0 | Link dei quiz corretti |
| 5. Strumenti di regressione | La soluzione è stata superata; superato anche il controllo rapido dello starter ripristinato / R bloccato | Lo starter vuoto deve rimanere un esercizio, non diventare una soluzione copiata | Nessun problema che blocchi la soluzione Python | 1 | #1096 unita; convalida R ancora necessaria |
| 6. Dati di regressione | Starter Python/soluzione superata / R bloccato | Nessun nuovo difetto di esecuzione accertato | Nessuna API Python bloccante individuata | 0 | Mantenere la distinzione tra output della soluzione ed esercizio per principianti |
| 7. Regressione / polinomiale lineare | Python superato / R bloccato | La sostituzione proposta in #1057 rimanda a una sezione sulla trasformazione logaritmica | Link a una risorsa, non API del modello | 3 | Suggerimento di ancoraggio inline per i polinomi pubblicato; #1048 riguarda diversi link R/immagini |
| 8. Regressione logistica | Python superato / R bloccato | Nessun nuovo difetto di esecuzione accertato | La destinazione alla documentazione pandas rimossa richiede una sostituzione corrispondente | 1 | Preservare la semantica del modello; completare la qualificazione/dei link R |
| 9. App web UFO | Soluzione superata; superato il controllo rapido dello starter / N/A | Predizione effettiva/test dell'ordine delle feature superati dopo le correzioni di/convalida e setup; nessuna affermazione di accuratezza | Restano avvisi nel notebook di addestramento non modificato | 0 | #1096 e #1100 unite |
| 10. Introduzione alla classificazione | Soluzione superata; rieseguita anche con le correzioni candidate / R bloccato | SMOTE deve essere applicato dopo la divisione dei dati originali; il vecchio CSV bilanciato va rigenerato | Correzione dell'ordine di valutazione, non solo della sintassi | 2 | #1069 revisionata; quattro esecuzioni combinate della soluzione Python superate |
| 11. Primi classificatori | La baseline non è stata superata; la soluzione candidata è stata superata / R bloccato | Preservare l'intento esplicito di OvR rimuovendo l'argomento deprecato | Rimosso `multi_class` | 3 | #1070 + #Esecuzione combinata con 1069 superata; non è una CI indipendente sull'head della PR |
| 12. Altri classificatori | Soluzione superata; superata la riesecuzione della candidata / R bloccato | Eredita il problema dell'ordine di valutazione/dei dati di classificazione | Nessuna API bloccante distinta accertata | 2 | #1069; la qualificazione di R e delle fonti dei link è ancora necessaria |
| 13. Classificazione applicata | Soluzione superata; inferenza ONNX nativa e nel browser superate / N/A | Stessa preoccupazione per la dispersione dei dati; il controllo rapido dell'inferenza non convalida l'accuratezza | Anche il runtime CDN del browser esistente ha caricato il modello | 0 | #1069 revisionata; il vettore della salsa di soia ha prodotto `japanese` lo stesso risultato in entrambi i runtime |
| 14. Visualizzazione del clustering | La baseline non è stata superata; la soluzione completa corretta è stata superata / R bloccato | Limitare la correlazione alle feature numeriche | `corr` tipi misti; seaborn `FacetGrid(size=...)` | 3 | #1098 unita; invarianti del/grafico numerico superate |
| 15. K-means | La baseline non è stata superata; la soluzione completa corretta è stata superata / R bloccato | Il notebook tester classifica erroneamente un target continuo; non è stato riprogettato intenzionalmente | Seaborn posizionale `lineplot`; cella di testo indicata come Python | 2 | #1098 unita; controlli del gomito/e dei cluster superati; il tester richiede una decisione di modellazione |
| 16. Introduzione alla NLP | N/A / N/A | È necessario installare le risorse NLTK oltre ai pacchetti Python | Corpus/prerequisiti delle risorse | 0 | Non considerare l'installazione dei pacchetti equivalente all'installazione del corpus |
| 17. Attività NLP | N/A / N/A | Nessuna affermazione mirata sull'esecuzione degli esempi costituiti solo da testo | Destinazione esterna della risorsa corpus/ritirata | 1 | Selezionare una risorsa sostitutiva |
| 18. Traduzione / del sentiment | La baseline non conteneva testo locale; tutte e sei le celle della soluzione sono state successivamente superate con i prerequisiti / N/A | Libro di pubblico dominio + `punkt_tab` necessario; il servizio di traduzione sostitutivo ha restituito un errore di limitazione della frequenza | Rimosso `TextBlob.translate()` nel testo | 0 | #1071/#1062 revisionata; approvazione della dipendenza ancora in sospeso in via riservata |
| 19. Recensioni di hotel 1 | Controllo rapido dello starter superato; soluzione bloccata da un prerequisito / N/A | È richiesto il dataset Kaggle; la soluzione completa non è stata qualificata | Nessuna conclusione sulle API oltre al blocco dei dati | 0 | #1096 unita; ottenere un dataset consentito ed eseguire di nuovo |
| 20. Recensioni di hotel 2 | Controllo rapido dello starter superato; tre soluzioni bloccate da prerequisiti / N/A | Fonte/sono necessari dati filtrati sugli hotel; accuratezza dell'output non verificata | Nessuna conclusione sulle API oltre al blocco dei dati | 0 | #1096 unita; eseguire tutte le fasi dopo la preparazione consentita dei dati |
| 21. Introduzione alle serie temporali | La baseline non è stata superata; la soluzione completa corretta è stata superata in 46.25s / N/A | Verificata la conservazione esatta dell'input di 26,304 righe | Frequenza oraria in maiuscolo | 0 | #1101 unita; tutte le copie degli helper incluse |
| 22. ARIMA | La baseline non è stata superata; la soluzione completa compatibile è stata superata in 581.67s / N/A | Orizzonte/testo/il problema degli assi resta separato; il MAPE riportato dipende dall'esecuzione | `H` frequenza, rimossa `as_matrix` | 0 | #1101 unita; #1072 revisionata, #1065 richiede modifiche |
| 23. SVR | La baseline non è stata superata; soluzione superata in 45.81s / N/A | Il notebook funzionante si interrompe intenzionalmente a `x_train, y_train = None`; non è un difetto di una soluzione completata | Rimosso `as_matrix`, valori predefiniti orari | 0 | #1101 unita; resta l'avviso sui nomi delle feature |
| 24. Q-learning | La baseline non è stata superata; entrambe le soluzioni candidate sono state superate / N/A | Principale 78.5s, esercizio 156.9s; tempi e output stocastici non sono garanzie deterministiche | Rimosso `np.float`; indentazione del README | 0 | #1088 revisionata con evidenze dell'esecuzione completa finale |
| 25. Gym | La baseline non è stata superata; la soluzione completa candidata è stata superata in 1,207.9s / N/A | 100,000 episodi di addestramento; ricompensa media di valutazione 190.17/100 episodi, non un'affermazione che il compito sia stato risolto | Da Gym a Gymnasium; API di reset/step/render | 1 | #1087 revisionata; consolidare #1082; interfaccia desktop non verificata |
| 26. Applicazioni nel mondo reale | N/A / N/A | Nessun difetto tecnico mirato accertato | Risorse di distribuzione/e segmentazione ritirate | 2 | Link dei quiz corretti; resta da selezionare la risorsa |
| Postscript aggiuntivo di debug | N/A / N/A | Nessuna coppia di quiz in inglese definita; non inventare né riutilizzare ID di valutazione non pertinenti | N/A | 0 | Il responsabile del curriculum deve decidere se la sezione è una lezione valutata o un postscript non valutato |
| Supplemento: fondamenti di PyTorch | Notebook completo superato in 18,6 s / N/A | L'esecuzione non costituisce una certificazione completa dei contenuti didattici/dei contenuti didattici | Nessuna API bloccante in PyTorch testato | Vedi inventario principale | Mantieni separato dalle 26 valutazioni classiche di ML |

Tutti i 27 file README/postscript delle lezioni contenevano indicatori di assegnazione/sfida/revisione o verifica delle conoscenze. Questo controllo strutturale non dimostra la qualità o la completezza di ciascun esercizio. La navigazione principale elenca 25 lezioni numerate e due postscript, mentre il repository descrive 26 lezioni valutate; chiarisci questa presentazione senza modificare i crediti degli autori né inventare valutazioni.

### Verifiche applicative

La correzione di Flask include dieci test mirati che esercitano un modello addestrato dal notebook della soluzione effettiva in un albero di dati temporaneo. Coprono input validi/riordinati/con caratteristiche decimali, cardinalità esatta, valori mancanti/aggiuntivi/duplicati/non numerici/non finiti/e fuori intervallo, limiti inclusivi, posizione del modello da una directory di lavoro esterna, indicazioni in caso di modello mancante e avvio diretto non in modalità debug. Il vecchio pickle tracciato non è stato sostituito né presentato come modello portabile.

Il modello ONNX di classificazione applicata è stato caricato con ONNX Runtime 1.32.0 e ha restituito `thai` per un test rapido con vettore di zeri float32 di forma `(1, 380)`. Anche la vera applicazione browser ha caricato il runtime dalla CDN/modello: selezionando salsa di soia ha prodotto `japanese`, in linea con l'inferenza nativa con la feature 327 impostata. La selezione vuota ha prodotto il messaggio di convalida previsto, senza errori di inferenza registrati. Si tratta di verifiche rapide del caricamento/dell'input/dell'output e dell'interfaccia utente, non di accuratezza o di convalida di tutte le combinazioni di input.

## 3. Triage dei problemi

Tutti e sette i problemi aperti sono stati recuperati con `gh issue list --state open --limit 500` e campi strutturati. Tutti e sette sono validi rispetto alla baseline originale pertinente; nessuno è stato chiuso tacitamente come obsoleto o contrassegnato come risolto solo perché esiste una PR candidata.

I commenti seguenti sono bozze, non commenti pubblicati sui problemi. Le etichette sono consigli, non affermazioni che siano state applicate. Nei commenti pubblici sui problemi non vanno incluse informazioni sulle vulnerabilità.

| # | Titolo | Categoria | Riproduzione / stato | Azione consigliata |
|---|---|---|---|---|
| #1084 | Il link al dataset dell'assegnazione non funziona (Licenza poetica / Emily Dickinson) | Link non funzionante / prerequisito dei dati | Valido; l'endpoint sostitutivo di PoetryDB ha restituito 446 poesie e il test rapido del sentiment locale è riuscito | Link #1085; revisione del manutentore, poi chiudere dopo l'unione/confermato |
| #1081 | 8-Rinforzo/2-Gym obsoleto | Bug / dipendenza | Errore API legacy valido; #la candidata 1087 viene eseguita completamente | Consolidare #1087/#1082; non unire automaticamente la migrazione |
| #1063 | 7-Serie temporali/2-Bug ARIMA | Contenuto / correttezza delle previsioni | Orizzonte valido/problema del grafico, indipendente dalla compatibilità pandas corretta | Esaminare #1072; preferire rispetto a #1065; lasciare aperto finché la correzione semantica non è verificata |
| #1061 | funzione translate non trovata in textblob | Bug / API rimossa | Valido con TextBlob corrente; la sostituzione proposta ha incontrato limitazioni di frequenza | Consolidare #1071/#1062; la decisione sulla dipendenza resta privata |
| #1059 | multi_class usato nel tutorial, deprecato in sklearn 1.5 | Bug / API rimossa | La soluzione attuale non funziona; la candidata con OvR esplicito è riuscita | Esaminare #1070 con #1069; preferire rispetto a #1060 |
| #1056 | Il link all'esempio di regressione polinomiale non è aggiornato | Link non funzionante | Valido; la nuova pagina proposta risolve il problema, ma la sua sottosezione è errata | Applica il suggerimento in linea su #1057; attività documentale contenuta adatta ai principianti, con PR attiva |
| #1055 | SMOTE prima della train_test_split contamina la valutazione | Contenuto / correttezza della valutazione | Valido; i campioni sintetici non devono entrare nella distribuzione di test | Esaminare #1069, rigenerare i dati ed esaminare le metriche; non è una modifica di modellazione adatta ai principianti |

**Bozza per #1084:** «Grazie per aver segnalato il problema. Il link al corpus dell'assegnazione deve essere sostituito. Ho verificato l'endpoint PoetryDB proposto in #1085: il JSON espone titoli e versi delle poesie, e l'esempio di sentiment di TextBlob sul file salvato/funziona. Esamina questa sostituzione mirata; il problema dovrebbe restare aperto finché l'aggiornamento dell'assegnazione non viene unito e verificato.»

**Bozza per #1081:** «Confermato con le dipendenze attuali. La soluzione completa #1087 ora funziona con Gymnasium, inclusi i 100.000 episodi di addestramento e l'output GIF in un ambiente headless. Questo convalida l'esecuzione, non il punteggio del compito risolto né la visualizzazione desktop. Consolida le modifiche sovrapposte di #1082 e chiudi il problema solo dopo che la migrazione è stata esaminata e unita.»

**Bozza per #1063:** «Confermato. Le correzioni di compatibilità in #1101 non risolvono di per sé la semantica del target di previsione e dei grafici nel README. #1072 affronta questi aspetti; #1065 aggiunge invece un target aggiuntivo per un orizzonte di tre passi. Verifica gli orizzonti 1 e 3 e mantieni coerenti README e soluzione prima di chiudere il problema.»

**Bozza per #1061:** «Confermato: TextBlob attuale non espone più translate(). #1071 offre una dipendenza di traduzione separata, mentre #1062 rende non eseguibile la chiamata precedente. La richiesta al servizio sostitutivo in tempo reale ha subito una limitazione di frequenza durante la revisione, quindi non viene dichiarata pienamente qualificata. Definisci un approccio supportato per il servizio opzionale prima di chiudere il problema.»

**Bozza per #1059:** «Confermato nell'ambiente scikit-learn attuale. Con #1070 e la correzione separata dell'ordine di valutazione in #1069 applicate insieme, tutte e quattro le soluzioni Python di classificazione vengono eseguite. Si tratta di prove con la patch combinata, non di CI indipendente sulle head delle PR. Esamina la modifica esplicita a OneVsRestClassifier invece di mantenere la chiamata principale obsoleta.»

**Bozza per #1056:** «Confermato. La pagina sostitutiva proposta in #1057 esiste, ma il relativo frammento rimanda alla trasformazione logaritmica anziché agli esempi polinomiali. Un suggerimento in linea ora punta alla sezione attiva sugli esempi di regressione polinomiale. Applica questa correzione mirata e lascia che le traduzioni generate si risincronizzino dall'inglese.»

**Bozza per #1055:** «Confermato. Suddividere i dati dopo il ricampionamento compromette la distribuzione di valutazione. #1069 sposta il ricampionamento nei dati di addestramento; tutti e quattro i notebook Python della soluzione vengono eseguiti con questa modifica e #1070. Rigenera il CSV originale pulito e sbilanciato invece di riutilizzare un artefatto già bilanciato e in precedenza, ed esamina le metriche risultanti sul set di verifica prima di chiudere il problema.»

## 4. Revisione delle pull request

L'inventario originale usava `gh pr list --state open --limit 200`. Tutte le 25 PR esistenti sono state esaminate per ambito, revisione della head, controlli, CLA, conflitti,/stato di merge, traduzioni generate ed età. Le revisioni sono state pubblicate solo dopo aver confermato che la PR fosse ancora aperta alla head esaminata; l'ancora polinomiale errata ha ricevuto un suggerimento GitHub effettivo in linea.

La colonna CI qui sotto contiene i controlli riportati da GitHub nell'istantanea acquisita. Un controllo CLA o CodeQL superato non equivale all'esecuzione di un notebook. I metadati di merge originali indicavano che era possibile effettuare il merge, ma che era bloccato in attesa della revisione/richiesta; le risposte successive degli elenchi talvolta restituivano `UNKNOWN`, che non dimostra che un conflitto o un requisito di revisione fosse venuto meno.

Età e inattività sono differenze in giorni di calendario UTC fino al 9 dicembre 2026, calcolate usando gli orari di creazione/e aggiornamento acquisiti prima della pubblicazione di queste revisioni. Non sono misurazioni in ore trascorse né un motivo per chiudere automaticamente una correzione altrimenti valida.

<!-- PR_TABLE -->

| # | Titolo | Età / giorni di inattività | Istantanea CI | Rischio | Decisione / revisione effettiva |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Correggi np.float rimosso ed errore di indentazione in 1-QLearning | 8 / 8 | licenza/cla: SUCCESS | Modifica funzionale alla lezione | La candidata completa è stata superata; revisione umana; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migra la lezione 2-Gym da Gym legacy a Gymnasium | 8 / 8 | licenza/cla: SUCCESS | Migrazione funzionale; apprendimento non deterministico | La candidata completa è stata superata; consolidare #1082; revisione umana; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Correggi il caricamento dei dati orari con pandas 3 | 8 / 8 | licenza/cla: SUCCESS | Copertura parziale della compatibilità | Consigliata la chiusura; superata da #1101; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Ripristina un corpus di poesie scaricabile per l'assegnazione di sentiment NLP | 13 / 13 | licenza/cla: SUCCESS | Modifica contenuta alla documentazione delle risorse dati | Endpoint/sentiment locale verificato; decisione del manutentore; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Aggiornamento del codice nel README sul clustering | 19 / 19 | licenza/cla: SUCCESS | Ambito del flusso misto; notebook non valido | Modifiche richieste; separare/rimuovere le modifiche superate; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migra gli esempi Gym a Gymnasium | 31 / 18 | licenza/cla: QUEUED | Migrazione funzionale sovrapposta | Consolidare con #1087; head distinta non eseguita; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | manutenzione(i18n): sincronizza le traduzioni con le modifiche più recenti alla fonte | 33 / 32 | Analisi (azioni): SUCCESS; Analisi (javascript-typescript): SUCCESS; Analisi (python): SUCCESS; licenza/cla: QUEUED; CodeQL: SUCCESS | Traduzioni generate; fuori dall'ambito di modifica | Revisione del manutentore delle traduzioni; nessun merge automatico; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Correggi i target delle previsioni ARIMA e gli assi dei grafici | 33 / 0 | Analisi (azioni): SUCCESS; Analisi (javascript-typescript): SUCCESS; Analisi (python): SUCCESS; CodeQL: SUCCESS; licenza/cla: SUCCESS | Correttezza delle previsioni | Orizzonte suggerito/convalida dei grafici; revisione umana; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Sostituisci l'API di traduzione rimossa di TextBlob | 33 / 0 | Analisi (azioni): SUCCESS; Analisi (javascript-typescript): SUCCESS; Analisi (python): SUCCESS; CodeQL: SUCCESS; licenza/cla: SUCCESS | Nuovo servizio/dipendenza; limitazione di frequenza in fase di esecuzione | Modifiche suggerite; decisione privata sulla dipendenza in sospeso; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Sostituisci il parametro deprecato di LogisticRegression multi_class parametro | 33 / 0 | Analisi (azioni): SUCCESS; Analisi (javascript-typescript): SUCCESS; Analisi (python): SUCCESS; CodeQL: SUCCESS; licenza/cla: SUCCESS | API rimossa; preservare la semantica OvR | Esecuzioni Python combinate superate; revisione umana; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Applica SMOTE solo dopo aver suddiviso i dati di addestramento e test | 33 / 0 | Analisi (azioni): SUCCESS; Analisi (javascript-typescript): SUCCESS; Analisi (python): SUCCESS; CodeQL: SUCCESS; licenza/cla: SUCCESS | Dispersione di informazioni nella valutazione / metriche | Esecuzioni Python combinate superate; revisione umana/R; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Correggi la tabella dei risultati e i grafici della lezione ARIMA | 33 / 33 | licenza/cla: SUCCESS | Quarto target errato | Modifiche richieste; preferire #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Correggi l'esempio translate di TextBlob in 3-Translation-Sentiment | 35 / 33 | licenza/cla: SUCCESS | L'esercizio resta non eseguibile | Consolidare l'approccio supportato con #1071; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Correzione: multi_class bug del parametro deprecato | 38 / 32 | licenza/cla: SUCCESS | La chiamata principale obsoleta è mantenuta | Modifiche richieste; preferire #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Correggi il link non funzionante agli esempi di regressione polinomiale (#1056) | 41 / 33 | licenza/cla: SUCCESS | Destinazione della sottosezione errata | Modifiche richieste; sostituzione in linea pubblicata; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licenza/cla: QUEUED | Progetto principale estraneo e non integrato | Consigliare la chiusura o una proposta separata e circoscritta; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Correggi il notebook vuoto ripristinando una struttura JSON valida (#1010) | 62 / 33 | licenza/cla: QUEUED | La soluzione svolta sostituisce l'esercizio per gli studenti | Consigliare la chiusura; superata da #1096; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Correggi percorsi e link alle immagini non funzionanti nei notebook delle soluzioni R | 63 / 33 | licenza/cla: SUCCESS | Link alla documentazione nei sorgenti R | Rebase suggerito; rendering R non disponibile; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Indirizza il link di STAT 501 Polynomial Regression Examples alla pagina attuale | 72 / 33 | licenza/cla: SUCCESS | Traduzioni generate; sottosezione errata | Modifiche richieste; consolidare la correzione inglese; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Sostituisci il link ritirato di Microsoft Responsible AI | 72 / 26 | licenza/cla: SUCCESS | Modifica banale del link a una risorsa | Merge automatico protetto rifiutato; decisione del manutentore; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | correggi pandas deprecato as_matrix utilizzo | 88 / 33 | licenza/cla: SUCCESS | Parziale/modifica helper duplicata | Consigliare la chiusura; superata da #1101; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Aggiungere al README una guida rapida a GitHub Codespaces e la roadmap dei percorsi del curriculum | 88 / 33 | licenza/cla: SUCCESS | Aggiunta sostanziale alla configurazione/della roadmap | Suddivisione suggerita/chiarimento dei requisiti; revisione del responsabile; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | correggere(documenti): aggiornare la formattazione del testo nel notebook 2-Regression tools | 90 / 33 | licenza/cla: QUEUED | L'esempio completo sostituisce lo scheletro iniziale | Si consiglia la chiusura; superata da #1096; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Sostituire as_matrix() con to_numpy() per gli array | 121 / 33 | licenza/cla: SUCCESS | Modifica duplicata dell'helper centrale | Si consiglia la chiusura; superata da #1101; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Sostituire as_matrix() con to_numpy() per la compatibilità | 121 / 33 | licenza/cla: SUCCESS | Solo un helper locale | Si consiglia la chiusura; superata da #1101; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Azioni di merge

L'unico tentativo di merge era protetto da una condizione `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, dopo averne verificato l'ambito ristretto e le destinazioni sostitutive. GitHub lo ha rifiutato perché il merge automatico non è abilitato per questo repository. Non sono seguiti merge immediati, ricorsi ad API alternative per il merge, force push o aggiramenti delle protezioni.

In questa sessione non è stato eseguito automaticamente alcun merge di migrazioni di versione principale, modifiche ai workflow, PR di traduzioni generate o modifiche sostanziali alla modellazione. In seguito GitHub ha segnalato il merge di PR di correzione appena aperte; i relativi stati correnti sono elencati sotto senza attribuire tali azioni di merge esterne a questa revisione.

## 5. Rilievi e limiti di sicurezza

I record sensibili dello scanner e le ricerche sull'applicabilità sono stati conservati in artefatti privati della sessione. Non sono stati pubblicati dettagli sulle vulnerabilità nelle issue pubbliche. La bozza privata di triage incentrata su MSRC **non è** un avviso inviato e non afferma che i rilievi dello scanner siano stati convalidati come vulnerabilità sfruttabili.

La situazione iniziale presentava **26 avvisi Dependabot aperti** (3 critici, 8 alti, 13 medi, 2 bassi), **60 avvisi di code scanning aperti** (43 alti, 17 medi), e nessun record di avviso di secret scanning restituito nella risposta API acquisita. I conteggi dei diversi scanner si sovrappongono e non devono essere sommati per ottenere il numero di vulnerabilità sfruttabili distinte. Una risposta vuota del secret scanning non dimostra che nella cronologia non esistano segreti.

| Gravità | Ambito | Rilievo / stato delle prove | Correzione o azione successiva | PR |
|---|---|---|---|---|
| CRITICO / ALTO / MEDIO / BASSO, assegnato dallo scanner | Avvisi sulle dipendenze | 26 avvisi iniziali; non è stato stabilito se riguardino l'intero repository né se siano stati risolti | Eseguire di nuovo la scansione dei grafi uniti; svolgere in privato il triage degli avvisi rimanenti specifici dei manifest | #1102 sostituisce il grafo dei quiz, non tutte le dipendenze del repository |
| ALTO / MEDIO, assegnato dallo scanner | Code scanning | 60 avvisi iniziali; 57 riguardano HTML R generato/contenuto vendor | Rigenerare con una toolchain R supportata e ripetere la scansione; valutare privatamente i record rimanenti di prima parte | Nessun rifiuto generalizzato né patch manuale di librerie minificate |
| Rilievo dell'audit delle dipendenze, non un'affermazione di sfruttabilità | Grafo npm dei quiz | Audit originale: 41 rilievi; nuovo grafo bloccato: zero segnalazioni | Installazione pulita, build, lint, test mirati e scansione completa del browser superati | #1102 |
| RAFFORZAMENTO BASSO | Ambiti dei token del workflow esistente | Limitazione/La build SLSA non specificava gli ambiti minimi | Il job di blocco delle issue è limitato alla scrittura delle issue; le autorizzazioni predefinite della build sono state impostate in sola lettura; gli ambiti di provenienza esistenti sono stati mantenuti | #1103 |
| CORRETTEZZA BASSA / integrità | Output del workflow di provenienza | Il passaggio hash ha prodotto una chiave diversa da quella letta dal consumatore dell'output del job | Collegare la chiave `digests` prodotta e verificare gli hash effettivi dei file | #1103; è ancora necessaria una decisione sui soggetti di release effettivi |
| Rafforzamento; non è stato dimostrato alcun exploit remoto | Tutorial Flask locale | Input/configurazione/il comportamento di debug era fragile; è stato osservato solo il caricamento di modelli locali attendibili | Feature finite con nome/con intervallo controllato, errori espliciti, percorso deterministico del modello e avvio senza modalità debug | #1100 |
| Applicabilità non confermata | Dipendenza facoltativa solo per la convalida | L'intervallo illimitato di un avviso storico ha generato un flag aggiuntivo; non è stata accertata la natura malevola delle versioni successive | L'aggiunta è stata rimossa senza sopprimere l'avviso; l'audit dell'ambiente ripristinato non segnala problemi; mantenuto il follow-up privato | Questa revisione non ha aggiunto nuove dipendenze derivanti da quell'esperimento |
| Non verificato | Strumenti PDF root | L'audit npm root non è riuscito con "must provide string spec" sia tramite i tentativi con registry configurato sia con quelli diretti | Correggere/riprodurre l'audit/del grafo degli strumenti separatamente; non è un esito pulito | Follow-up del manutentore |

Tutti e cinque i workflow attuali esaminati usavano già riferimenti alle action basati su SHA di commit. Non è stato accertato alcun `pull_request_target` uso né alcuna interpolazione diretta nelle shell di espressioni di eventi non attendibili. La revisione limitata del codice sorgente non costituisce una garanzia esaustiva per future modifiche ai workflow o per gli interni di action di terze parti.

I report finali nell'ambiente isolato `pip-audit` indicano zero vulnerabilità note **dopo la rimozione della dipendenza facoltativa usata solo per la convalida**. Questo non dimostra che le esecuzioni precedenti fossero sicure, non stabilisce la provenienza degli artefatti, non verifica tutte le possibili installazioni degli studenti e non sostituisce il triage degli avvisi GitHub. Ricreare ambienti di convalida usa e getta prima di svolgere altre attività su dipendenze non attendibili.

### Formato riepilogativo della revisione di sicurezza

L'osservazione confermata sul rafforzamento riportata sotto ha gravità bassa; non si tratta di una nuova vulnerabilità sfruttabile dimostrata. I soli record dello scanner restano distinti da questa osservazione a livello di codice sorgente.

| # | Gravità | File | Righe | Vulnerabilità | Affidabilità |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ BASSA | `.github/workflows/lock.yml` | 10-11, ambito corretto | Ambito minimo del token non esplicitato; corretto | 10/10 per l'osservazione sulla configurazione |

Durante la revisione, il manutentore ha selezionato "Fix all issues". Le correzioni circoscritte sopra sono state implementate; l'applicabilità non risolta degli avvisi, la rigenerazione R e la qualificazione dell'ambiente restano esplicitamente aperte, anziché essere presentate come vulnerabilità corrette.

## 6. PR di correzione aperte

Ogni correzione usa un branch separato/tema e conserva il modello completo della PR di traduzione del repository, con contesto N/A. Il sorgente inglese del quiz in `quiz-app/src/assets/translations/en.json` non è una traduzione root generata. I file sorgente dei quiz non inglesi non sono stati modificati.

Gli stati sotto sono istantanee attuali, non promesse sullo stato futuro. Tutte le prove e i limiti rimanenti sono riportati nel corpo di ciascuna PR; il report va aggiornato, senza considerare tacitamente ogni modifica successiva al repository come parte di questa revisione.

<!-- FIX_PR_TABLE -->

| PR | Tema | Stato attuale | Convalida |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Ripristinare quattro notebook iniziali vuoti validi | UNITO | Quattro controlli rapidi nbformat/di collegamento/nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Collegare 26 coppie di quiz nel README inglese | UNITO | 52 titoli attivi/ID; allowlist esatta dei soli contenuti |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilità pandas/seaborn per il clustering | UNITO | Due soluzioni complete più grafico/invarianti del cluster |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Correggere i vecchi link ai quiz nei sorgenti R inglesi | UNITO | 14 file / 22 sostituzioni; 11 titoli endpoint attivi |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Input di previsione Flask e configurazione locale | UNITO | 10 test di regressione con il modello effettivo |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Compatibilità del loader/dell'helper delle serie temporali | UNITO | Cinque helper, tre test mirati, tre soluzioni complete |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Allineamento della/runtime Vue dei quiz/build | UNITO | Installazione pulita, audit, test/lint/build e scansione completa del DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Ambiti del workflow e output di provenienza | UNITO | Pipeline hash Bash effettiva e invarianti YAML/dei pin |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Accuratezza dei quiz introduttivi in inglese | UNITO | Solo quattro stringhe; integrità dei quiz/lint/build |

Verifiche degli esiti principali:

- Quattro file iniziali da zero byte sono diventati notebook vuoti validi di formato 4. Tutti e quattro hanno superato i controlli rapidi nbformat e nbconvert; negli esercizi non sono state copiate soluzioni complete né dataset esterni.
- Tutti i 52 endpoint dei quiz del README inglese verificati hanno restituito HTTP 200 **e il titolo H1 previsto del quiz**, non una semplice pagina di fallback della SPA. Il follow-up sui sorgenti R ha corretto 22 sostituzioni in 14 file e verificato tutti gli 11 titoli endpoint distinti; non ha affermato di aver eseguito R.
- Entrambe le soluzioni di clustering sono state eseguite dopo le correzioni per correlazioni numeriche, seaborn moderno e tipi di cella. Sono stati verificati dieci valori dell'elbow non crescenti e l'assegnazione completa a tre cluster.
- Tutti e cinque gli helper/dei loader di serie temporali hanno mantenuto i valori orari esatti e gli invarianti dei tensori, inclusi più orizzonti. Le tre soluzioni complete sono state superate; i limiti esistenti del filtro degli avvisi relativi ai nomi delle feature e alla/covarianza/sono documentati in #1101.
- La scansione finale del DOM di produzione dei quiz ha completato tutti i 52 quiz inglesi, 156 clic sulle risposte corrette, 52 verifiche del feedback alle risposte errate, un quiz per ciascuna delle sette lingue, reimpostazioni delle route, inizializzazione diretta della lingua francese, fallback della lingua tramite chiavi ereditate e rendering delle route sconosciute. Anche la distribuzione in sottodirectory ha mostrato contenuti francesi con la base corretta del router/per gli asset.
- La successiva correzione di accuratezza dei quiz, limitata a quattro stringhe, ha superato i test di integrità, lint e build. Non si deve affermare erroneamente che la precedente scansione del browser dei 52 quiz sia stata eseguita dopo tali modifiche testuali successive.

## 7. Decisioni e follow-up dei manutentori

Questa revisione non ha chiuso issue in modo tacito, eliminato branch di altri collaboratori, alterato la paternità/o le licenze, né modificato manualmente le traduzioni generate. Gli elementi rimanenti sono limiti reali di convalida/e responsabilità, non affermazioni secondo cui un prerequisito mancante costituisca necessariamente un difetto del codice.

La qualificazione successiva dovrebbe usare un'unica revisione combinata dopo l'integrazione delle correzioni approvate. Non calcolare un nuovo totale tutto verde sommando esecuzioni di branch, ambienti, dataset e criteri di esecuzione diversi.

| Decisione / lavoro | Esito richiesto |
|---|---|
| Modellazione di classificazione | Rivedere #1069/#1070 insieme, rigenerare il CSV sorgente sbilanciato, rieseguire Python e R e valutare le metriche sui dati di test |
| Semantica ARIMA | Rivedere #1072 dopo #1101; testare gli orizzonti 1/3 e i grafici; chiudere l'alternativa errata con target aggiuntivo solo dopo aver raggiunto un accordo |
| Migrazione del reinforcement learning | Consolidare #1087/#1082, ispezionare il rendering desktop, documentare le prestazioni di apprendimento non deterministiche; valutare #1088 separatamente |
| Esercizio di traduzione | Scegliere un servizio facoltativo supportato/dipendenza dopo la revisione privata delle dipendenze e la gestione dei limiti di frequenza; consolidare #1071/#1062 |
| Toolchain R | Fornire R 4.x, pacchetti CRAN e un kernel R per Jupyter; eseguire nove notebook R e renderizzare tutte e nove le sorgenti Rmd |
| HTML R generato | Rigenerare e ripetere la scansione; conservare privatamente le prove sull'applicabilità dello scanner |
| Dataset alberghieri | Ottenere i dati nel rispetto dei relativi termini, generare i file filtrati prerequisiti e quindi eseguire tutte le fasi delle recensioni alberghiere |
| Link a risorse interne/mancanti | Rivedere #1048, applicare #la correzione inline di 1057 e selezionare le restanti risorse esterne elencate in appendice |
| Struttura delle valutazioni | Decidere se la correzione di bug è oggetto di valutazione; conciliare le 25 lezioni numerate più i postscript con la presentazione delle 26 valutazioni; sincronizzare deliberatamente il sorgente localizzato dei quiz |
| Release/Strumenti PDF | Sostituire i soggetti segnaposto di SLSA con artefatti reali o rimuovere il modello inutilizzato; riprodurre la build PDF root/e l'audit prima di dichiararla supportata |
| Criteri di merge | Mantenere il divieto attuale oppure abilitare esplicitamente il merge automatico secondo i normali criteri del repository; non aggirarli mai |
| Completezza dei contenuti | Completare in modo indipendente i grafici/la prosa/e la revisione della disponibilità di Python e R da parte dell'autore; le scansioni dei marcatori strutturali e l'esecuzione non certificano ogni spiegazione/Suggerimento CI, non implementato né integrato |

### Proporre una PR separata

per un workflow di qualificazione settimanale/e una pianificazione settimanale, con autorizzazioni predefinite in sola lettura, action bloccate a SHA e concorrenza limitata `pull_request` timeout e caricamento delle prove dei fallimenti. Dovrebbe eseguire l'installazione pulita dei quiz/i test/il lint/la build e i controlli degli asset generati, i controlli dei link, le soluzioni Python complete tramite nbconvert e i notebook R/e gli Rmd in un job R 4.x configurato./Classificare separatamente i segnaposto degli scheletri iniziali e le soluzioni complete. Esplicitare i requisiti dei dataset esterni e usare fixture memorizzate nella cache consentite o job dedicati con accesso ai dati; non simulare mai un risultato positivo saltando celle di codice non riuscite, sopprimendo globalmente gli avvisi o usando senza dirlo un dataset diverso. Escludere credenziali e dataset con accesso limitato dall'esecuzione delle PR provenienti da fork. Questo workflow complessivo è solo una proposta;

1103 modifica due workflow esistenti, non questo nuovo controllo proposto. #Prove e appendice sulle dipendenze

## Le prove leggibili automaticamente sono conservate in artefatti privati della sessione: inventario iniziale, risultati di tutti i 51 notebook

tempi/log, risultati dei link estratti, risultati finali del browser, esecuzioni delle PR candidate, verifiche degli hash dei workflow, versioni delle dipendenze/risultati non aggiornati e ID delle revisioni pubblicate. I JSON grezzi degli avvisi di sicurezza, le note private sugli avvisi e i dati scaricati del corpus/non sono **inclusi nel commit di questo report.** Le sezioni generate sotto mostrano solo prove non sensibili sull'esecuzione

dipendenze/e link. Un controllo bloccato o non riuscito viene mantenuto intenzionalmente, invece di essere sostituito da un riepilogo che sembri un successo./A. Inventario delle dipendenze e decisioni sulle versioni

<!-- GENERATED_EVIDENCE -->

### Gli import Python sotto sono associati alle distribuzioni ove applicabile. I moduli della libreria standard e quelli locali al repository sono separati; un inventario lessicale degli import non può individuare tutte le possibili dipendenze caricate dinamicamente. Le versioni installate descrivono l'ambiente isolato di revisione, non un lockfile universale incluso nel repository.

L'inventario delle dipendenze leggibile automaticamente

delle dipendenze [include gli import per sorgente](../../REVIEW_DEPENDENCIES.json) e le corrispondenze ai pacchetti R, ogni voce di entrambi i lockfile npm/senza credenziali del registry (URL/i manifest diretti, i requisiti e l'ambiente di convalida isolato. I valori SHA-256 dei lockfile legano l'inventario ai file esaminati.)Import root

| Distribuzione | versione installata / File sorgente | Import root |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Libreria standard Python | 1 |
| `collections` | Libreria standard Python | 5 |
| `common` | modulo locale del repository | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Libreria standard Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Libreria standard Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Libreria standard Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Libreria standard Python | 2 |
| `random` | Libreria standard Python | 8 |
| `rlboard` | modulo locale del repository | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Libreria standard Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Libreria standard Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Libreria standard Python | 4 |
| `zipfile` | Libreria standard Python | 4 |

L'unico file dei requisiti Python tracciato individuato nell'ambito dell'analisi è `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, senza specificare versioni. Le altre lezioni si basano sulle istruzioni/di importazione anziché su un file di lock condiviso completo.

**Inventario dei pacchetti R diretti:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Le versioni/e il loro stato di obsolescenza non sono stati verificati senza R; i pacchetti transitivi installati da questi metapacchetti non sono bloccati individualmente qui.

| manifest npm | Dipendenza diretta | Intervallo dichiarato |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Sono stati inventariati sia il file di lock principale sia quello dei quiz. Il manifest PDF principale dichiara docsify-to-pdf 0.0.5; anche il registro indicava 0.0.5 come ultima versione, ma ciò non dimostra che il relativo grafo transitivo o l'esecuzione del PDF siano sicuri. L'esito negativo dell'audit resta irrisolto.

| Dipendenza del quiz segnalata da npm outdated | Attuale | Desiderata | Ultima versione nel registro |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Non sono stati adottati il compilatore Vue 3.6 RC né Vue I18n 12 alpha. Router 5 ed ESLint 10 sono ulteriori candidati a un aggiornamento di versione principale: non sono stati aggiornati senza segnalarlo né presentati come verificati con Router 4 / ed ESLint 9. Tutti gli intervalli dichiarati esistenti erano soddisfatti. L'unico pacchetto Python installato segnalato come obsoleto era mpmath 1.3.0 rispetto a 1.4.1; SymPy installato richiede `mpmath>=1.1.0,<1.4`, quindi un aggiornamento alla cieca violerebbe tale vincolo.

**Interfacce deprecate/o rimosse riprodotte:** sklearn `multi_class`; frequenza oraria di pandas `H` e `as_matrix`; NumPy `np.float`; `corr`; seaborn `FacetGrid(size=...)` e indicizzati per posizione `lineplot`; TextBlob `translate`; contratto reset legacy di Gym/step/render. Non è stata individuata alcuna `mean_squared_error(squared=...)` chiamata nelle fonti inglesi ispezionate sulle serie temporali, quindi non è stata apportata alcuna sostituzione ipotetica.

**Dipendenze/CDN del browser:** Docsify 4.13.1 è stato rilevato durante l'esecuzione. L'HTML della cucina fa riferimento a ONNX Runtime Web 1.9.0. L'applicazione browser effettiva ha caricato quel runtime/del modello, ha rifiutato una selezione vuota e ha restituito japanese per la salsa di soia, in accordo con l'inferenza ONNX nativa. Questi test preliminari non dimostrano la compatibilità con tutte le combinazioni, l'accuratezza, l'integrità della CDN o il supporto delle future versioni del browser.

### B. Registro di esecuzione dei notebook originali

Questi sono i risultati della baseline originale, non i totali aggiornati dopo le correzioni indipendenti. Le durate sono misurazioni per processo di ciascun notebook, non tempi complessivi cumulativi.

| Notebook | Risultato della baseline | Secondi |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | non riuscito | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | bloccato: R non disponibile | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | riuscito | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | riuscito | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | bloccato: R non disponibile | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | riuscito | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | riuscito | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | bloccato: R non disponibile | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | riuscito | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | riuscito | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | bloccato: R non disponibile | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | riuscito | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | non riuscito | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | riuscito | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | riuscito | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | bloccato: R non disponibile | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | riuscito | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | riuscito | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | bloccato: R non disponibile | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | non riuscito | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | riuscito | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | bloccato: R non disponibile | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | riuscito | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | riuscito | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | riuscito | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | riuscito | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | bloccato: R non disponibile | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | non riuscito | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | riuscito | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | bloccato: R non disponibile | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | non riuscito | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | non riuscito | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | non riuscito | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | non riuscito | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | non riuscito | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | non riuscito | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | non riuscito | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | non riuscito | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | non riuscito | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | non riuscito | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | riuscito | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | non riuscito | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | riuscito | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | non riuscito | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | non riuscito | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | non riuscito | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | non riuscito | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | non riuscito | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | non riuscito | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | non riuscito | 41.7 |
| `PyTorch_Fundamentals.ipynb` | riuscito | 18.6 |

Sono state inventariate anche le nove fonti Rmd, ma non sono state renderizzate. Gli errori grezzi, gli avvisi e le copie eseguite restano privati. Alcuni notebook originali disattivano internamente gli avvisi, quindi la raccolta degli avvisi non è esaustiva. Le/notifiche del ciclo di eventi di Jupyter su Windows e gli avvisi non fatali dei modelli non sono stati riclassificati come interventi di correzione delle deprecazioni riusciti.

### C. Destinazioni esterne che restituiscono 404/410 nella baseline

Lo stato HTTP è un'istantanea, non una prova del ritiro permanente. Gli URL sono mostrati come codice affinché questa appendice probatoria non presenti destinazioni notoriamente non funzionanti come link didattici consigliati. Undici destinazioni ritirate dei quiz R sono state sostituite in #1099; le restanti destinazioni della baseline richiedono ancora revisione e/nuova verifica.

| Stato | Destinazione originale |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Quattro riferimenti interni mancanti erano i due percorsi delle immagini del notebook R di regressione (`../images/slope.png`, `../images/calculation.png`) e la mancanza di `https://` sull’URL di janitor nel notebook R e nel file Rmd. #1048 copre questi percorsi e quelli correlati delle lezioni precedenti; non è stato considerato come già integrato.

### D. Famiglie di comandi riproducibili e limiti

Gli script di sessione conservati registrano gli argomenti esatti e la preparazione di copie usa e getta. Quelli che seguono sono famiglie di comandi, non l’affermazione che ogni invocazione facoltativa sia riuscita.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

I comandi del quiz riportati sopra sono stati eseguiti correttamente sul nuovo grafo; il test degli asset di produzione è stato superato due volte. Anche la `/ml-test/` compilazione documentata con base-path e la route del browser sono state superate. Il vecchio harness proxy congelato di PR-1089 non è un test generico di Vite e non è stato presentato come superato dalla nuova applicazione.

Classificazione dei candidati/le esecuzioni di rinforzo hanno usato copie usa e getta. I comandi di installazione sono stati esclusi per evitare di modificare l’ambiente di convalida condiviso; le celle miste di installazione e/importazione hanno mantenuto le relative importazioni. I cicli di addestramento non sono stati abbreviati. Il fallimento iniziale di Gym dovuto all’importazione saltata e il timeout del Q-learning con budget breve erano problemi di budget dell’harness/corretti; gli esiti delle esecuzioni complete finali sono registrati separatamente, non cancellati.

La soluzione per il sentiment ha successivamente superato tutte e sei le celle dopo la preparazione locale del libro di pubblico dominio Project Gutenberg 1342 e l’installazione della risorsa NLTK `punkt_tab` . Questo fixture locale non è stato salvato nel repository ed è distinto da una richiesta riuscita al servizio di traduzione esterno, che è stata limitata per frequenza.

L’audit npm alla radice non è riuscito; il rendering R/e le esecuzioni del kernel, la compilazione del container, le soluzioni complete per le recensioni degli hotel e una singola riesecuzione unificata di tutti i contenuti dopo le correzioni restano incomplete. Queste lacune impediscono di dichiarare che tutto sia a posto o che tutti i problemi di sicurezza siano stati risolti.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->