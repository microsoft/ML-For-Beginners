# Revisione dello stato del repository

Data della revisione: **9 dicembre 2026**. Baseline originale: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Le correzioni successive e le convalide delle candidate sono state effettuate sui branch identificati singolarmente descritti di seguito; questa **non** è una certificazione unica e completa, successiva alle correzioni, di tutti i tutorial.

La revisione ha seguito `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, e `TROUBLESHOOTING.md`. Il checkout parziale ha escluso gli elementi generati `translations/` e `translated_images/`. Le correzioni riguardano solo le fonti in inglese; le traduzioni generate del curriculum devono essere risincronizzate tramite Co-op Translator. Sono stati mantenuti gli autori, i riconoscimenti, le licenze e i segnaposto degli esercizi per gli studenti già presenti.

## 1. Sintesi esecutiva

**Stato complessivo: 5/10, provvisorio.** È un giudizio del manutentore, non un punteggio statistico di qualità. Esecuzione, accuratezza tecnica, link, convalida della sicurezza e automazione della manutenzione ricevono ciascuno un punteggio da 1/a 2: sono stati verificati miglioramenti sostanziali, ma nessuno di questi ambiti è stato completamente verificato. Il punteggio non deve essere interpretato come approvazione per il rilascio.

Il registro iniziale delle esecuzioni riporta **51 notebook: 20 superati, 22 non superati e 9 bloccati perché R non era disponibile**. Dei 42 notebook Python, inizialmente 20 sono stati completati; nei conteggi grezzi sono inclusi gli esercizi vuoti. Le riesecuzioni mirate hanno successivamente verificato le soluzioni riparate, il ripristino della struttura iniziale, le predizioni reali di Flask, l'inferenza ONNX, l'applicazione del quiz e la navigazione Docsify. Il superamento di un avvio vuoto è solo un controllo di esecuzione del parser/e non significa che la lezione sia stata completata.

Sono state aperte nove PR di correzione mirate. GitHub ha successivamente indicato che tutte e nove erano state unite; queste fusioni sono avvenute al di fuori dei comandi di merge di questa sessione. Tutte le 25 PR aperte già esistenti sono state sottoposte a revisione con verifica dell'head; due revisioni di runtime sono state aggiornate dopo il completamento delle rispettive lunghe esecuzioni. I sette issue originali restano aperti, con esiti e commenti redatti riportati di seguito.

### I 10 principali rischi e decisioni ancora aperti

1. **Perdita di dati nella valutazione:** i dati di classificazione vengono ricampionati prima della divisione in train/e test nel sorgente originale. #1069 è la correzione sostanziale; la convalida combinata Python con #1070 è riuscita, ma serve ancora la revisione del manutentore.
2. **Qualificazione incompleta tra linguaggi:** nove notebook R e nove sorgenti Rmd non sono stati eseguiti né/renderizzati. La compatibilità dei pacchetti R e l'HTML generato da R non possono essere certificati sulla base delle esecuzioni Python.
3. **API legacy di reinforcement learning:** #La soluzione Gymnasium di 1087 viene eseguita, ma la migrazione resta una PR funzionale già esistente che richiede revisione. Una singola esecuzione stocastica ha avuto una ricompensa media di 190.17; ciò non dimostra che CartPole-v1 sia stato risolto.
4. **Arretrato di sicurezza irrisolto:** la baseline conteneva 26 avvisi Dependabot e 60 avvisi di code scanning. Gli audit locali senza rilievi di ambienti selezionati non chiudono tali avvisi né attestano la sicurezza dell'intero repository.
5. **HTML R generato:** 57 avvisi di code scanning riguardano contenuti vendor in HTML R generato/. Rigenerare con una toolchain R supportata ed eseguire nuovamente la scansione; non modificare manualmente le librerie/minificate incluse.
6. **Prerequisiti per dati esterni:** Le soluzioni per le recensioni degli hotel richiedono il dataset Kaggle ottenuto separatamente e i file derivati. Non sono stati aggirati prerequisiti di autenticazione, licenza o download del dataset.
7. **Semantica di ARIMA:** La compatibilità dei tensori orari/è stata ripristinata, ma la correzione degli assi dell'orizzonte nel README/in #1072 resta una decisione di revisione separata. Non unire la tabella con target aggiuntivi in #1065.
8. **Debito residuo sui link:** inizialmente 29 destinazioni esterne univoche restituivano 404/o 410 e 32 non hanno potuto essere verificate. Undici endpoint ritirati dei quiz R sono stati sostituiti, ma la verifica completa dei link non è stata ripetuta su un'unica revisione finale combinata.
9. **Controlli automatici incompleti:** gli attuali workflow di build non qualificano ogni soluzione Python/R, ogni prerequisito di dataset e ogni link in ciascuna PR. Il merge automatico del repository è disabilitato; non è stato aggirato.
10. **La provenienza del rilascio usa ancora artefatti modello:** il collegamento all'output SLSA è stato riparato, ma il workflow crea ancora artefatti segnaposto. Un manutentore deve scegliere i soggetti reali del rilascio o dismettere il modello inutilizzato.

### Ambiente e copertura

| Area | Risultato misurato |
|---|---|
| Python | Ambiente Python 3.11.14 isolato; esecuzione dei sorgenti in copie temporanee |
| Stack principale testato | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Altri runtime testati | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` non disponibile; il motore Linux di Docker non è disponibile. Nessuna dichiarazione di build con R 4.x o devcontainer |
| Integrità dei quiz | 52 ID di quiz in inglese, 156 domande, esattamente una chiave di risposta per domanda |
| Inventario dei link | 1.409 occorrenze di link estratte; 570 URL esterni univoci: 509 raggiungibili, 29 con HTTP 404/o 410, 32 bloccati/non verificati; quattro destinazioni interne effettivamente mancanti |
| Docsify | Renderizzata la versione 4.13.1; la sidebar principale aveva 19 link; la navigazione della lezione sugli strumenti di regressione è stata renderizzata con 15 link nella sidebar e ID quiz 9/10 |
| Revisione dei contenuti | Revisione tecnica mirata di errori, API, ordine di valutazione, semantica delle previsioni e quiz; non è una verifica indipendente ed esaustiva di ogni affermazione, grafico o attribuzione d'autore |

Dipendenze/L'inventario degli import include gli helper Python e le celle dei notebook, il manifest dei requisiti Python, entrambi i manifest npm/i file lock e le dichiarazioni delle librerie R. I conteggi e le API deprecate riportati di seguito sono più affidabili che presumere che ogni dipendenza dichiarata sia bloccata a una versione specifica o testata in modo indipendente.

## 2. Risultati lezione per lezione

La tabella distingue una soluzione eseguita da un avvio contenente esercizi. **R bloccato** significa che né il notebook R né il corrispondente Rmd sono stati qualificati. **N/A** significa che non esiste un notebook corrispondente per quella lezione, non che il testo sia stato verificato in modo indipendente.

La colonna dei link non funzionanti conta le destinazioni esterne univoche che restituivano 404/o 410 nell'istantanea originale all'interno dell'albero della lezione. Zero non esclude richieste bloccate, contenuti soft-404, link generici alla pagina iniziale dei quiz o destinazioni interne mancanti. Tutte le 26 coppie README-quiz delle lezioni in inglese valutate sono state corrette e verificate rispetto ai titoli attivi in #1097.

| Lezione | Esecuzioni (Py/R) | Problemi di accuratezza / Limiti | API obsolete | Link non funzionanti, baseline | Azione |
|---|---|---|---|---:|---|
| 1. Introduzione al ML | N/A / N/A | Tre concetti dei quiz richiedevano una formulazione più circoscritta; nessuna affermazione secondo cui tutto il ML simuli un cervello | Nessuno rilevato nella revisione mirata del testo | 0 | #1104 modifica quattro stringhe dei quiz in inglese |
| 2. Storia del ML | N/A / N/A | Nessun difetto tecnico mirato rilevato; le affermazioni storiche non sono state interamente verificate tramite nuove fonti | N/A | 0 | Link dei quiz corretti; mantenere il follow-up sulla revisione dei contenuti |
| 3. Equità | N/A / N/A | Le sostituzioni delle risorse sull'IA responsabile hanno risolto indipendentemente il problema | Destinazioni di risorse ritirate | 0 | #1046 revisionata; merge automatico rifiutato dalle policy del repository |
| 4. Tecniche di ML | N/A / N/A | Nessun difetto mirato rilevato; non è una certificazione completa dell'accuratezza | N/A | 0 | Link dei quiz corretti |
| 5. Strumenti di regressione | Soluzione superata; controllo di avvio della struttura ripristinata superato / R bloccato | L'avvio vuoto deve restare un esercizio, non diventare una soluzione copiata | Nessuno che blocchi la soluzione Python | 1 | #1096 unita; convalida R ancora necessaria |
| 6. Dati di regressione | Avvio Python/soluzione superata / R bloccato | Nessun nuovo difetto di esecuzione rilevato | Nessuna API Python bloccante rilevata | 0 | Mantenere la distinzione tra l'output della soluzione e l'esercizio per principianti |
| 7. Regressione / polinomiale | Python superato / R bloccato | La sostituzione proposta in #1057 rimanda a una sezione sulla trasformazione logaritmica | Link a una risorsa, non API del modello | 3 | Suggerimento per un'ancora inline relativa ai polinomi pubblicato; #1048 riguarda diversi link R/e immagini |
| 8. Regressione logistica | Python superato / R bloccato | Nessun nuovo difetto di esecuzione rilevato | La destinazione alla documentazione pandas rimossa richiede una sostituzione appropriata | 1 | Preservare la semantica del modello; completare la qualificazione R/e dei link |
| 9. Applicazione web UFO | Soluzione superata; controllo di avvio dell'esercizio superato / N/A | Predizione reale/test dell'ordine delle feature superati dopo le correzioni di convalida/e configurazione; nessuna affermazione sull'accuratezza | Restano avvisi nel notebook di addestramento non modificato | 0 | #1096 e #1100 uniti |
| 10. Introduzione alla classificazione | Soluzione superata; rieseguita anche con le correzioni candidate / R bloccato | SMOTE deve essere applicato dopo la divisione dei dati originali; il vecchio CSV bilanciato deve essere rigenerato | Correzione dell'ordine di valutazione, non solo della sintassi | 2 | #1069 revisionata; superate quattro esecuzioni combinate della soluzione Python |
| 11. Primi classificatori | La baseline non è stata superata; la soluzione candidata è stata superata / R bloccato | Mantenere l'intento esplicito di OvR rimuovendo l'argomento deprecato | Rimosso `multi_class` | 3 | #1070 + #Esecuzione combinata con 1069 superata; non è CI indipendente sulla testa della PR |
| 12. Altri classificatori | Soluzione superata; riesecuzione candidata superata / R bloccato | Eredita i dati di classificazione/e il problema dell'ordine di valutazione | Nessuna API bloccante separata rilevata | 2 | #1069; R e i link alle fonti richiedono ancora una verifica |
| 13. Classificazione applicata | Soluzione superata; inferenza ONNX nativa e nel browser superata / N/A | Stessa preoccupazione per la perdita di dati; il controllo di inferenza non convalida l'accuratezza | Anche il runtime CDN del browser già esistente ha caricato il modello | 0 | #1069 revisionata; il vettore della salsa di soia ha prodotto risultati `japanese` in entrambi i runtime |
| 14. Visualizzazione del clustering | La baseline non è stata superata; soluzione completa corretta superata / R bloccato | Limitare la correlazione alle feature numeriche | `corr` di tipo misto; seaborn `FacetGrid(size=...)` | 3 | #1098 unita; invarianti numerici/del grafico superati |
| 15. K-means | La baseline non è stata superata; soluzione completa corretta superata / R bloccato | Il notebook di test classifica erroneamente un target continuo; non è stato riprogettato intenzionalmente | Seaborn posizionale `lineplot`; cella di testo indicata come Python | 2 | #1098 unita; controlli del gomito/e dei cluster superati; serve una decisione sulla modellazione del notebook di test |
| 16. Introduzione all'NLP | N/A / N/A | Le risorse NLTK devono essere installate oltre ai pacchetti Python | Corpus/prerequisiti delle risorse | 0 | Non considerare l'installazione dei pacchetti equivalente all'installazione del corpus |
| 17. Attività NLP | N/A / N/A | Nessuna dichiarazione mirata sull'esecuzione degli esempi presenti solo nel testo | Corpus esterno ritirato/destinazione della risorsa | 1 | Selezionare una risorsa sostitutiva |
| 18. Traduzione / del sentiment | La baseline non includeva testo locale; tutte le sei celle della soluzione sono state poi superate con i prerequisiti / N/A | Libro di pubblico dominio + `punkt_tab` richiesti; il servizio di traduzione sostitutivo ha restituito una limitazione delle richieste | Rimosso `TextBlob.translate()` dal testo | 0 | #1071/#1062 revisionata; approvazione della dipendenza ancora in sospeso in privato |
| 19. Recensioni di hotel 1 | Controllo di avvio superato; soluzione bloccata dai prerequisiti / N/A | È richiesto il dataset Kaggle; soluzione completa non qualificata | Nessuna conclusione sulle API oltre al blocco dovuto ai dati | 0 | #1096 unita; ottenere il dataset consentito ed eseguire di nuovo |
| 20. Recensioni di hotel 2 | Controllo di avvio superato; tre soluzioni bloccate dai prerequisiti / N/A | I dati degli hotel filtrati dalla fonte/sono necessari; accuratezza dell'output non verificata | Nessuna conclusione sulle API oltre al blocco dovuto ai dati | 0 | #1096 unita; eseguire tutte le fasi dopo la preparazione consentita dei dati |
| 21. Introduzione alle serie temporali | La baseline non è stata superata; soluzione completa corretta superata in 46.25 s / N/A | Verificata la conservazione esatta dell'input di 26.304 righe | Frequenza oraria maiuscola | 0 | #1101 unita; incluse tutte le copie degli helper |
| 22. ARIMA | La baseline non è stata superata; soluzione completa compatibile superata in 581.67 s / N/A | Orizzonte/nel testo/il problema degli assi resta separato; il MAPE riportato dipende dall'esecuzione | `H` frequenza, rimossa `as_matrix` | 0 | #1101 unita; #1072 revisionata, #1065 modifiche richieste |
| 23. SVR | La baseline non è stata superata; soluzione superata in 45.81 s / N/A | Il notebook funzionante si interrompe intenzionalmente a `x_train, y_train = None`; non è un difetto di una soluzione completata | Rimosso `as_matrix`, valori orari predefiniti | 0 | #1101 unita; resta un avviso sui nomi delle feature |
| 24. Q-learning | La baseline non è stata superata; entrambe le soluzioni candidate superate / N/A | Principale: 78.5 s, esercizio: 156.9 s; tempi e output stocastici non sono garanzie deterministiche | Rimosso `np.float`; indentazione del README | 0 | #1088 revisionata con evidenze dell'esecuzione completa finale |
| 25. Gym | La baseline non è stata superata; soluzione candidata completa superata in 1,207.9 s / N/A | 100.000 episodi di addestramento; ricompensa media di valutazione 190.17/100 episodi, non è un'affermazione che il compito sia stato risolto | Da Gym a Gymnasium; API reset/step/e render | 1 | #1087 revisionata; consolidare #1082; interfaccia desktop non verificata |
| 26. Applicazioni nel mondo reale | N/A / N/A | Nessun difetto tecnico mirato rilevato | risorsa di distribuzione/per la segmentazione ritirata | 2 | Link dei quiz corretti; la selezione delle risorse resta da completare |
| Postilla aggiuntiva sul debugging | N/A / N/A | Nessuna coppia di quiz in inglese definita; non inventare né riutilizzare ID di valutazioni non pertinenti | N/A | 0 | Il responsabile del curriculum deve decidere se debba essere una lezione valutata o una postilla non valutata |
| Supplemento: fondamenti di PyTorch | Notebook completo eseguito correttamente in 18,6 s / N/A | L'esecuzione non costituisce una certificazione completa dei contenuti/didattici | Nessuna API bloccante nelle versioni di PyTorch testate | Vedi l'inventario principale | Mantenere separato dalle 26 valutazioni classiche di ML |

Tutti i 27 file README di/postscript delle lezioni presentavano indicatori di/esercizi/da revisionare o di verifica delle conoscenze. Questo controllo strutturale non dimostra la qualità o la completezza di ogni esercizio. La navigazione principale elenca 25 lezioni numerate e due postscript, mentre il repository descrive 26 lezioni valutate; chiarire questa presentazione senza modificare i crediti degli autori né inventare valutazioni.

### Verifiche dell'applicazione

La correzione di Flask include dieci test mirati che usano un modello addestrato dal notebook della soluzione effettiva in una struttura dati temporanea. Coprono caratteristiche valide/riordinate/decimali, cardinalità esatta, valori mancanti/extra/duplicati/non numerici/non finiti/input fuori intervallo, limiti inclusivi, posizione del modello da una directory di lavoro esterna, indicazioni per il modello mancante e avvio diretto senza modalità debug. Il vecchio file pickle tracciato non è stato sostituito né presentato come modello portabile.

Il modello ONNX di classificazione applicata è stato caricato con ONNX Runtime 1.32.0 e ha restituito `thai` per un test rapido con input vettoriale di zeri float32 di forma `(1, 380)`. Anche l'applicazione browser reale ha caricato il runtime CDN/il modello: selezionando la salsa di soia ha prodotto `japanese`, in linea con l'inferenza nativa con la caratteristica 327 impostata. La selezione vuota ha prodotto il messaggio di convalida previsto, senza errori di inferenza rilevati. Si tratta di controlli rapidi di caricamento/input/output e interfaccia utente, non di accuratezza o di convalida di tutte le combinazioni di input.

## 3. Smistamento dei problemi

Tutti e sette i problemi aperti sono stati recuperati con `gh issue list --state open --limit 500` e campi strutturati. Tutti e sette sono validi rispetto alla baseline originale pertinente; nessuno è stato chiuso tacitamente come obsoleto né etichettato come risolto solo perché esiste una PR candidata.

I commenti seguenti sono bozze, non commenti pubblicati nei problemi. Le etichette sono raccomandazioni, non affermazioni che siano state applicate. Questi commenti pubblici sui problemi non devono contenere informazioni sulle vulnerabilità.

| # | Titolo | Categoria | Riproduzione / stato | Azione consigliata |
|---|---|---|---|---|
| #1084 | Il collegamento al dataset dell'esercizio non funziona (Licenza poetica / Emily Dickinson) | Collegamento non funzionante / prerequisito dei dati | Valido; l'endpoint sostitutivo di PoetryDB ha restituito 446 record di poesie e il test rapido locale dell'analisi del sentiment è riuscito | Collegamento #1085; revisione del manutentore, poi chiudere dopo l'unione/confermato |
| #1081 | 8-Rinforzo/2-Gym non aggiornato | Bug / dipendenza | API legacy valida non funzionante; #la candidata 1087 viene eseguita interamente | Consolidare #1087/#1082; non unire automaticamente la migrazione |
| #1063 | 7-Serie temporale/2-Bug ARIMA | Contenuto / correttezza delle previsioni | Problema valido relativo all'orizzonte/del grafico, indipendente dalla compatibilità pandas corretta | Revisionare #1072; preferibile a #1065; lasciare aperto finché la correzione semantica non è verificata |
| #1061 | funzione translate non trovata in textblob | Bug / API rimossa | Valido con TextBlob attuale; la sostituzione proposta ha incontrato una limitazione di frequenza | Consolidare #1071/#1062; la decisione sulla dipendenza resta privata |
| #1059 | multi_class usato nell'esercitazione, deprecato in sklearn 1.5 | Bug / API rimossa | La soluzione attuale non riusciva; la candidata OvR esplicita ha funzionato | Revisionare #1070 con #1069; preferibile a #1060 |
| #1056 | Il collegamento all'esempio di regressione polinomiale non è aggiornato | Collegamento non funzionante | Valido; la nuova pagina proposta risolve il problema, ma la sua sottosezione è errata | Applicare il suggerimento inline su #1057; adatto come piccolo intervento di documentazione, ha già una PR attiva |
| #1055 | SMOTE prima della train_test_split contamina la valutazione | Contenuto / correttezza della valutazione | Valido; i campioni sintetici non devono entrare nella distribuzione di test | Revisionare #1069, rigenerare i dati e revisionare le metriche; non è una modifica di modellazione adatta a un issue per principianti |

**Bozza per #1084:** «Grazie per aver segnalato il problema. Il collegamento al corpus dell'esercizio va sostituito. Ho verificato l'endpoint PoetryDB proposto in #1085: il JSON espone i titoli e i versi delle poesie, e l'esempio di analisi del sentiment con TextBlob sul file salvato/funziona. Esaminate questa sostituzione mirata; il problema dovrebbe restare aperto finché l'aggiornamento dell'esercizio non sarà integrato e confermato.»

**Bozza per #1081:** «Confermato rispetto alle dipendenze attuali. La soluzione completa di #1087 ora funziona con Gymnasium, inclusi i 100.000 episodi di addestramento e l'output GIF in un ambiente headless. Questo convalida l'esecuzione, non il punteggio di un'attività risolta né la visualizzazione su desktop. Consolidate le modifiche sovrapposte di #1082 e chiudete questo problema solo dopo aver revisionato e integrato la migrazione.»

**Bozza per #1063:** «Confermato. Le correzioni di compatibilità in #1101 non risolvono da sole la semantica dell'obiettivo delle previsioni e dei grafici nel README. #1072 affronta questi aspetti; #1065 aggiunge invece un obiettivo in più per un orizzonte di tre passi. Verificate gli orizzonti 1 e 3 e mantenete coerenti README e soluzione prima di chiudere questo problema.»

**Bozza per #1061:** «Confermato: TextBlob attuale non espone più translate(). #1071 propone una dipendenza di traduzione separata, mentre #1062 rende non eseguibile la vecchia chiamata. Durante la revisione, la richiesta al servizio sostitutivo in tempo reale è stata limitata; pertanto non viene dichiarato che sia completamente qualificata. Definite un approccio supportato per il servizio opzionale prima di chiudere questo problema.»

**Bozza per #1059:** «Confermato nell'ambiente scikit-learn attuale. Applicando #1070 insieme alla correzione separata dell'ordine di valutazione in #1069, tutte e quattro le soluzioni Python di classificazione vengono eseguite. È una verifica con la patch combinata, non con la CI indipendente delle singole revisioni delle PR. Esaminate la modifica esplicita a OneVsRestClassifier invece di mantenere la chiamata principale obsoleta.»

**Bozza per #1056:** «Confermato. La pagina sostitutiva proposta in #1057 esiste, ma il relativo frammento rimanda alla trasformazione logaritmica anziché agli esempi polinomiali. Un suggerimento inline ora punta alla sezione attiva degli esempi di regressione polinomiale. Applicate questa correzione mirata e lasciate che le traduzioni generate si sincronizzino nuovamente dall'inglese.»

**Bozza per #1055:** «Confermato. Suddividere i dati dopo il ricampionamento compromette la distribuzione di valutazione. #1069 sposta il ricampionamento nei dati di addestramento; tutti e quattro i notebook delle soluzioni Python vengono eseguiti con questa modifica e #1070. Rigenerate il CSV originale ripulito e non bilanciato invece di riutilizzare un artefatto precedentemente bilanciato, e revisionate le metriche sui dati tenuti da parte prima di chiudere questo problema.»

## 4. Revisione delle pull request

L'inventario originale usava `gh pr list --state open --limit 200`. Tutte le 25 PR esistenti sono state esaminate per ambito, revisione head, controlli, CLA, conflitti,/stato di unione, traduzioni generate ed età. Le revisioni sono state pubblicate solo dopo aver confermato che la PR fosse ancora aperta alla revisione head ispezionata; l'ancora polinomiale errata ha ricevuto un vero suggerimento inline su GitHub.

La colonna CI qui sotto contiene i controlli segnalati da GitHub nell'istantanea acquisita. Un controllo CLA o CodeQL superato non equivale all'esecuzione di un notebook. I metadati di unione originali indicavano che l'unione era possibile ma bloccata/dalla revisione obbligatoria; le risposte successive dell'elenco talvolta restituivano `UNKNOWN`, il che non dimostra che un conflitto o un blocco di revisione sia scomparso.

Età e inattività sono differenze in giorni di calendario UTC fino al 9 dicembre 2026, calcolate usando gli orari di creazione/e aggiornamento acquisiti prima della pubblicazione di queste revisioni. Non sono misure di ore trascorse né un motivo per chiudere automaticamente una correzione altrimenti valida.

<!-- PR_TABLE -->

| # | Titolo | Età / giorni di inattività | Istantanea CI | Rischio | Decisione / revisione effettiva |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Correzione di np.float rimosso ed errore di indentazione in 1-QLearning | 8 / 8 | licenza/cla: SUCCESS | Modifica funzionale dell'esercitazione | Candidata completa superata; revisione umana; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrare l'esercitazione 2-Gym da Gym legacy a Gymnasium | 8 / 8 | licenza/cla: SUCCESS | Migrazione funzionale; apprendimento non deterministico | Candidata completa superata; consolidare #1082; revisione umana; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Correggere il caricamento dei dati orari con pandas 3 | 8 / 8 | licenza/cla: SUCCESS | Copertura parziale della compatibilità | Si consiglia la chiusura; superata da #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Ripristinare un corpus di poesie scaricabile per l'esercizio di analisi del sentiment in NLP | 13 / 13 | licenza/cla: SUCCESS | Modifica contenuta alla documentazione delle risorse dati | Endpoint/sentiment locale verificato; decisione del manutentore; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Aggiornamento del codice nel README di clustering | 19 / 19 | licenza/cla: SUCCESS | Ambito del flusso di lavoro misto; notebook non valido | Modifiche richieste; suddividere/rimuovere le modifiche superate; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrare gli esempi Gym a Gymnasium | 31 / 18 | licenza/cla: QUEUED | Migrazione funzionale sovrapposta | Consolidare con #1087; revisione head distinta non eseguita; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | manutenzione(i18n): sincronizzare le traduzioni con le ultime modifiche alla sorgente | 33 / 32 | Analizza (azioni): SUCCESS; Analizza (javascript-typescript): SUCCESS; Analizza (python): SUCCESS; licenza/cla: QUEUED; CodeQL: SUCCESS | Traduzioni generate; ambito di modifica escluso | Revisione del manutentore delle traduzioni; nessuna unione automatica; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Correggere gli obiettivi delle previsioni ARIMA e gli assi dei grafici | 33 / 0 | Analizza (azioni): SUCCESS; Analizza (javascript-typescript): SUCCESS; Analizza (python): SUCCESS; CodeQL: SUCCESS; licenza/cla: SUCCESS | Correttezza delle previsioni | Orizzonte suggerito/convalida del grafico; revisione umana; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Sostituire l'API di traduzione rimossa di TextBlob | 33 / 0 | Analizza (azioni): SUCCESS; Analizza (javascript-typescript): SUCCESS; Analizza (python): SUCCESS; CodeQL: SUCCESS; licenza/cla: SUCCESS | Nuovo servizio/dipendenza; limitazione di frequenza runtime | Modifiche suggerite; decisione privata sulla dipendenza in attesa; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Sostituire il parametro deprecato di LogisticRegression multi_class parametro | 33 / 0 | Analizza (azioni): SUCCESS; Analizza (javascript-typescript): SUCCESS; Analizza (python): SUCCESS; CodeQL: SUCCESS; licenza/cla: SUCCESS | API rimossa; preservare la semantica OvR | Esecuzioni combinate Python superate; revisione umana; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Applicare SMOTE solo dopo aver suddiviso i dati di addestramento e test | 33 / 0 | Analizza (azioni): SUCCESS; Analizza (javascript-typescript): SUCCESS; Analizza (python): SUCCESS; CodeQL: SUCCESS; licenza/cla: SUCCESS | Perdita di informazioni nella valutazione / metriche | Esecuzioni combinate Python superate; revisione umana/R [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Correggere la tabella dei risultati e i grafici dell'esercitazione ARIMA | 33 / 33 | licenza/cla: SUCCESS | Quarto obiettivo errato | Modifiche richieste; preferire #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Correggere l'esempio TextBlob translate in 3-Translation-Sentiment | 35 / 33 | licenza/cla: SUCCESS | L'esercizio resta non eseguibile | Consolidare l'approccio supportato con #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Correzione: multi_class bug del parametro deprecato | 38 / 32 | licenza/cla: SUCCESS | Chiamata principale obsoleta mantenuta | Modifiche richieste; preferire #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Correggere il collegamento non funzionante agli esempi di regressione polinomiale (#1056) | 41 / 33 | licenza/cla: SUCCESS | Destinazione alla sottosezione errata | Modifiche richieste; sostituzione inline pubblicata; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licenza/cla: QUEUED | Progetto principale estraneo non integrato | Si consiglia la chiusura o una proposta separata e circoscritta; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Correggere il notebook vuoto ripristinando una struttura JSON valida (#1010) | 62 / 33 | licenza/cla: QUEUED | La soluzione completa sostituisce l'esercizio per gli studenti | Si consiglia la chiusura; superata da #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Correggere i percorsi delle immagini e i collegamenti non funzionanti nei notebook delle soluzioni R | 63 / 33 | licenza/cla: SUCCESS | Collegamenti alla documentazione nei sorgenti R | Ribase consigliata; rendering R non disponibile; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Indirizzare il collegamento agli esempi di regressione polinomiale STAT 501 alla pagina attuale | 72 / 33 | licenza/cla: SUCCESS | Traduzioni generate; sottosezione errata | Modifiche richieste; consolidare la correzione inglese; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Sostituire il collegamento ritirato di Microsoft Responsible AI | 72 / 26 | licenza/cla: SUCCESS | Modifica banale al collegamento di una risorsa | Unione automatica protetta rifiutata; decisione del manutentore; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | correzione di pandas deprecato as_matrix utilizzo | 88 / 33 | licenza/cla: SUCCESS | Parziale/modifica duplicata dell'helper | Si consiglia la chiusura; superata da #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Aggiungere al README la guida rapida di GitHub Codespaces e la roadmap dei percorsi formativi | 88 / 33 | licenza/cla: SUCCESS | Aggiunta sostanziale della configurazione/alla roadmap | Divisione suggerita/chiarimento dei requisiti; revisione del responsabile; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | correzione(della documentazione): aggiornare la formattazione del testo nel notebook 2-Regression tools | 90 / 33 | licenza/cla: QUEUED | L'esempio svolto sostituisce quello iniziale | Si consiglia la chiusura; superata da #1096; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Sostituire as_matrix() con to_numpy() per gli array | 121 / 33 | licenza/cla: SUCCESS | Modifica duplicata dell'helper centrale | Si consiglia la chiusura; superata da #1101; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Sostituire as_matrix() con to_numpy() per la compatibilità | 121 / 33 | licenza/cla: SUCCESS | Solo un helper locale | Si consiglia la chiusura; superata da #1101; [COMMENTO](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Azioni di merge

L'unico tentativo di merge era protetto da condizioni `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, dopo averne verificato l'ambito limitato e le destinazioni sostitutive. GitHub lo ha rifiutato perché il merge automatico non è abilitato per questo repository. Non sono seguiti merge immediati, uso di API alternative per il merge, force push o aggiramenti delle protezioni.

Questa sessione non ha eseguito automaticamente il merge di migrazioni a versioni principali, modifiche ai workflow, PR di traduzione generate o modifiche sostanziali alla modellazione. In seguito GitHub ha segnalato il merge di PR di correzione aperte di recente; i relativi stati correnti sono riportati di seguito, senza attribuire a questa revisione tali azioni di merge esterne.

## 5. Risultati e limiti della revisione di sicurezza

I dati sensibili dello scanner e le ricerche sull'applicabilità sono stati conservati in artefatti privati della sessione. Non sono stati pubblicati dettagli sulle vulnerabilità in issue pubbliche. La bozza privata di triage orientata a MSRC **non è** un avviso inviato e non sostiene che i risultati dello scanner siano stati convalidati come vulnerabilità sfruttabili.

La baseline presentava **26 avvisi Dependabot aperti** (3 critici, 8 elevati, 13 medi, 2 bassi), **60 avvisi aperti di scansione del codice** (43 elevati, 17 medi), e nessun record di avvisi della scansione dei segreti nella risposta API acquisita. I conteggi di scanner diversi si sovrappongono e non vanno sommati per ottenere il numero di vulnerabilità sfruttabili distinte. Una risposta vuota della scansione dei segreti non dimostra che nella cronologia non esistano segreti.

| Gravità | Ambito | Rilievo / stato delle evidenze | Correzione o azione successiva | PR |
|---|---|---|---|---|
| CRITICO / ELEVATO / MEDIO / BASSO, assegnato dallo scanner | Avvisi sulle dipendenze | 26 avvisi nella baseline; non sono stati accertati né l'impatto sull'intero repository né la risoluzione | Ripetere la scansione dei grafi uniti; esaminare privatamente gli avvisi rimanenti specifici dei manifest | #1102 sostituisce il grafo del quiz, non tutte le dipendenze del repository |
| ELEVATO / MEDIO, assegnato dallo scanner | Scansione del codice | 60 avvisi nella baseline; 57 riguardano HTML R generato/contenuti vendor | Rigenerare con una toolchain R supportata e ripetere la scansione; valutare privatamente i record rimanenti di prima parte | Nessun rigetto generalizzato o patch manuale di librerie minificate |
| Rilievo dell'audit delle dipendenze, non un'affermazione di sfruttabilità | Grafo npm del quiz | Audit originale: 41 rilievi; nuovo grafo bloccato: zero segnalati | Installazione pulita, build, lint, test mirati e verifica completa nel browser superati | #1102 |
| Rafforzamento BASSO | Ambiti dei token dei workflow esistenti | Lock/La build SLSA non specificava gli ambiti minimi | Job issue-lock limitato alle sole scritture sulle issue; permessi predefiniti della build impostati in sola lettura; mantenuti gli ambiti di provenienza esistenti | #1103 |
| Correttezza BASSA / integrità | Output del workflow di provenienza | Il passaggio hash produceva una chiave diversa da quella usata dal consumatore dell'output del job | Collegare la chiave `digests` prodotta e verificare gli hash effettivi dei file | #1103; è ancora necessaria una decisione sui soggetti effettivi delle release |
| Rafforzamento, nessuno sfruttamento remoto accertato | Tutorial Flask locale | Input/configurazione/il comportamento di debug era fragile; è stato osservato solo il caricamento locale di modelli attendibili | Intervallo finito specificato/feature sottoposte a controllo dell'intervallo, errori espliciti, percorso deterministico del modello e avvio senza modalità debug | #1100 |
| Applicabilità non confermata | Dipendenza facoltativa, solo per la convalida | L'intervallo aperto di un avviso storico ha prodotto un'ulteriore segnalazione; non è stata accertata la natura malevola delle versioni successive | Aggiunta rimossa senza sopprimere l'avviso; l'audit dell'ambiente ripristinato non segnala nulla; mantenuto il follow-up privato | Questa revisione non ha aggiunto nuove dipendenze derivanti da quell'esperimento |
| Non verificato | Tooling PDF della root | L'audit npm della root non è riuscito con "must provide string spec" sia tramite i registri configurati sia tramite tentativi diretti | Riparare/riprodurre l'audit/separatamente per il grafo del tooling; non è un esito pulito | Follow-up dei responsabili |

Tutti e cinque i workflow attuali esaminati usavano già riferimenti alle action basati su SHA di commit. La revisione limitata delle sorgenti non ha accertato alcun `pull_request_target` uso né interpolazione diretta in comandi shell di espressioni non attendibili provenienti da eventi. Ciò non costituisce una garanzia completa per le future modifiche ai workflow né per gli interni delle action di terze parti.

I report finali dell'ambiente isolato `pip-audit` non rilevano vulnerabilità note **dopo la rimozione della dipendenza facoltativa, usata solo per la convalida**. Non dimostrano che l'esecuzione precedente fosse sicura, non attestano la provenienza degli artefatti, non sottopongono ad audit tutte le possibili installazioni degli studenti e non sostituiscono il triage degli avvisi GitHub. Ricreare ambienti di convalida temporanei prima di ulteriori attività con dipendenze non attendibili.

### Formato riepilogativo della revisione di sicurezza

L'osservazione di rafforzamento confermata qui sotto è di gravità bassa; non si tratta di una vulnerabilità sfruttabile dimostrata ex novo. I record rilevati solo dagli scanner restano separati da questa osservazione a livello di sorgente.

| # | Gravità | File | Righe | Vulnerabilità | Livello di confidenza |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ BASSA | `.github/workflows/lock.yml` | 10-11, ambito corretto | Ambito minimo del token non esplicitato; corretto | 10/10 per l'osservazione sulla configurazione |

Durante la revisione, il responsabile ha selezionato "Fix all issues". Le correzioni circoscritte sopra sono state implementate; l'applicabilità irrisolta degli avvisi, la rigenerazione R e la qualificazione dell'ambiente restano esplicitamente aperte, invece di essere presentate come vulnerabilità corrette.

## 6. PR di correzione aperte

Ogni correzione usa un tema di branch separato/e mantiene il modello completo per le PR di traduzione del repository, con contesto N/A. Il sorgente inglese del quiz in `quiz-app/src/assets/translations/en.json` non è una traduzione generata nella root. I file sorgente dei quiz non in inglese non sono stati modificati.

Gli stati qui sotto sono istantanee aggiornate, non promesse sullo stato futuro. Le evidenze complete e i limiti residui sono riportati nel corpo di ciascuna PR; il rapporto va aggiornato, anziché considerare tacitamente ogni modifica successiva al repository come parte di questa revisione.

<!-- FIX_PR_TABLE -->

| PR | Tema | Stato corrente | Convalida |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Ripristinare quattro notebook iniziali vuoti e validi | UNIONE ESEGUITA | Quattro controlli smoke con nbformat/collegamenti/e nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Collegare 26 coppie di quiz nel README inglese | UNIONE ESEGUITA | 52 titoli correnti/ID; allowlist esatta basata solo sui contenuti |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilità di pandas/e seaborn per il clustering | UNIONE ESEGUITA | Due soluzioni complete più invarianti/dei grafici |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Correggere i collegamenti legacy ai quiz nei sorgenti R inglesi | UNIONE ESEGUITA | 14 file / 22 sostituzioni; 11 titoli di endpoint correnti |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Input di previsione Flask e configurazione locale | UNIONE ESEGUITA | 10 test di regressione con il modello effettivo |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Helper di serie temporali/compatibilità del loader | UNIONE ESEGUITA | Cinque helper, tre test mirati, tre soluzioni complete |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Allineamento della/runtime/build di Vue per i quiz | UNIONE ESEGUITA | Installazione pulita, audit, test/lint/build e verifica completa del DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Ambiti dei workflow e output di provenienza | UNIONE ESEGUITA | Pipeline hash Bash effettiva e invarianti YAML/dei pin |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Correttezza dei quiz introduttivi in inglese | UNIONE ESEGUITA | Solo quattro stringhe; integrità dei quiz/lint/build |

Verifiche dei risultati principali:

- I quattro file iniziali da zero byte sono diventati notebook validi e vuoti nel formato 4. Tutti e quattro hanno superato i controlli smoke con nbformat e nbconvert; negli esercizi non sono state copiate soluzioni complete né raccolte di dati esterne.
- Tutti i 52 endpoint dei quiz del README inglese verificati hanno restituito HTTP 200 **e il titolo H1 previsto del quiz**, non un semplice fallback SPA. Il follow-up sui sorgenti R ha corretto 22 sostituzioni in 14 file e verificato tutti gli 11 titoli distinti degli endpoint; non ha dichiarato di aver eseguito R.
- Entrambe le soluzioni di clustering sono state eseguite dopo le correzioni per correlazioni numeriche, seaborn moderno e tipi di celle. Sono stati verificati dieci valori dell'elbow non crescenti e l'assegnazione completa ai tre cluster.
- Tutti e cinque gli helper/dei loader di serie temporali hanno mantenuto i valori orari esatti e le invarianti dei tensori, anche con più orizzonti. Le tre soluzioni complete sono state superate; i limiti esistenti dei filtri di avviso relativi a nomi delle feature e/covarianza/sono documentati in #1101.
- La verifica finale del DOM di produzione ha completato tutti e 52 i quiz inglesi, 156 clic sulle risposte corrette, 52 verifiche del feedback alle risposte errate, un quiz in ciascuna delle sette lingue, reset delle route, inizializzazione diretta della lingua francese, fallback della lingua tramite chiavi ereditate e rendering delle route sconosciute. Anche il deployment in una sottodirectory ha visualizzato i contenuti in francese con la corretta base/degli asset del router.
- La successiva correzione di accuratezza dei quiz, limitata a quattro stringhe, ha superato i test d'integrità, il lint e la build. Non va affermato erroneamente che la verifica nel browser dei 52 quiz sia stata eseguita dopo tali modifiche successive ai testi.

## 7. Decisioni del manutentore umano e follow-up

Questa revisione non ha chiuso issue tacitamente, eliminato i branch di altri collaboratori, alterato la paternità/o le licenze, né modificato manualmente le traduzioni generate. Gli elementi rimanenti riguardano autentici limiti di convalida/e responsabilità, non affermazioni secondo cui un prerequisito mancante sia necessariamente un difetto del codice.

La qualificazione successiva dovrebbe usare un'unica revisione combinata dopo l'integrazione delle correzioni esaminate. Non calcolare un nuovo risultato complessivo tutto positivo sommando esecuzioni provenienti da branch, ambienti, set di dati e criteri di esecuzione diversi.

| Decisione / Attività | Esito richiesto |
|---|---|
| Modellazione per classificazione | Esaminare #1069/#1070 insieme, rigenerare il CSV sorgente non bilanciato, rieseguire Python e R e valutare le metriche sul set di validazione |
| Semantica ARIMA | Esaminare #1072 dopo #1101; verificare gli orizzonti 1/e 3 e i grafici; chiudere l'alternativa errata con target aggiuntivo solo dopo aver raggiunto un accordo |
| Migrazione del reinforcement learning | Consolidare #1087/#1082, esaminare il rendering desktop, documentare le prestazioni di apprendimento non deterministiche; valutare #1088 separatamente |
| Esercizio di traduzione | Scegliere un servizio facoltativo supportato/e una dipendenza dopo la revisione privata delle dipendenze e la gestione dei limiti di frequenza; consolidare #1071/#1062 |
| Toolchain R | Fornire R 4.x, pacchetti CRAN e un kernel Jupyter R; eseguire nove notebook R e renderizzare tutte e nove le sorgenti Rmd |
| HTML R generato | Rigenerare e ripetere la scansione; conservare privatamente le evidenze sull'applicabilità dello scanner |
| Set di dati degli hotel | Ottenere i dati nel rispetto dei relativi termini, generare i file filtrati prerequisiti, quindi eseguire tutte le fasi delle recensioni degli hotel |
| Collegamenti a risorse/interne mancanti | Esaminare #1048, applicare #la correzione inline di 1057 e selezionare le risorse esterne rimanenti elencate nell'appendice |
| Struttura delle valutazioni | Decidere se la fase di debug è oggetto di valutazione; conciliare le 25 lezioni numerate più i postscript con la presentazione delle 26 valutazioni; sincronizzare deliberatamente il sorgente localizzato dei quiz |
| Release/Tooling PDF | Sostituire i soggetti segnaposto SLSA con artefatti reali o rimuovere il modello inutilizzato; riprodurre la build PDF della root/e l'audit prima di dichiararlo supportato |
| Politica di merge | Mantenere il divieto attuale oppure abilitare esplicitamente il merge automatico tramite la normale politica del repository; non aggirarla mai |
| Completezza dei contenuti | Completare una revisione indipendente di grafici/testi/autorialità/e disponibilità di Python e R; le scansioni dei marcatori strutturali e l'esecuzione non certificano ogni spiegazione |

### CI suggerita, non implementata né integrata

Proporre una PR separata/per un workflow di qualificazione settimanale su `pull_request` e una pianificazione settimanale, con permessi predefiniti di sola lettura, action con SHA fissato, concorrenza limitata/timeout e caricamento delle evidenze degli errori. Dovrebbe eseguire l'installazione pulita dei quiz/i test/il lint/la build e i controlli degli asset generati, i controlli dei collegamenti, le soluzioni Python complete tramite nbconvert e i notebook R/e gli Rmd in un job configurato con R 4.x.

Classificare separatamente i segnaposto dei file iniziali dalle soluzioni complete. Esplicitare i requisiti dei set di dati esterni e usare fixture memorizzate nella cache e consentite oppure job dedicati con accesso ai dati; non creare mai un risultato positivo saltando celle di codice non riuscite, sopprimendo globalmente gli avvisi o usando tacitamente un set di dati diverso. Tenere credenziali e set di dati con accesso controllato fuori dall'esecuzione delle PR provenienti da fork. Questo workflow complessivo è solo una proposta; #1103 modifica due workflow esistenti, non questo nuovo controllo proposto.

## Appendice sulle evidenze e le dipendenze

Le evidenze leggibili automaticamente sono conservate in artefatti privati della sessione: inventario di base, risultati di tutti i 51 notebook/tempi di esecuzione/log, risultati dei collegamenti estratti, risultati finali del browser, esecuzioni delle PR candidate, verifiche degli hash dei workflow, versioni delle dipendenze/risultati non aggiornati e ID delle revisioni inviate. Il JSON grezzo degli avvisi di sicurezza, le note private sugli avvisi e i dati del corpus scaricati **non** sono inclusi in questo rapporto.

Le sezioni generate qui sotto espongono solo evidenze non sensibili di esecuzione/dipendenze/e collegamenti. I controlli bloccati o non riusciti vengono mantenuti intenzionalmente, anziché sostituiti con un riepilogo che suggerisca un esito positivo.

<!-- GENERATED_EVIDENCE -->

### A. Inventario delle dipendenze e decisioni sulle versioni

Le importazioni Python qui sotto sono associate alle distribuzioni, ove applicabile. I moduli della libreria standard e quelli locali al repository sono separati; un inventario lessicale delle importazioni non può rilevare ogni possibile dipendenza caricata dinamicamente. Le versioni installate descrivono l'ambiente isolato della revisione, non un file di lock universale incluso nel repository.

L'inventario leggibile automaticamente delle [dipendenze](../../REVIEW_DEPENDENCIES.json) include le importazioni per ciascun sorgente/le associazioni ai pacchetti R e tutte le voci di entrambi i file di lock npm (senza credenziali del registro/URL), i manifest diretti, i requisiti e l'ambiente isolato di convalida. I valori SHA-256 dei file di lock associano tale inventario ai file esaminati.

| Importazione root | Distribuzione / versione installata | File sorgente |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Libreria standard di Python | 1 |
| `collections` | Libreria standard di Python | 5 |
| `common` | modulo locale del repository | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Libreria standard di Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Libreria standard di Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Libreria standard di Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Libreria standard di Python | 2 |
| `random` | Libreria standard di Python | 8 |
| `rlboard` | modulo locale del repository | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Libreria standard di Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Libreria standard di Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Libreria standard di Python | 4 |
| `zipfile` | Libreria standard di Python | 4 |

L'unico file dei requisiti Python tracciato individuato nell'ambito dell'analisi è `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, senza vincoli di versione. Le altre lezioni si basano su istruzioni/per gli import, anziché su un file di lock condiviso e completo.

**Inventario dei pacchetti R diretti:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Le versioni/e lo stato di aggiornamento non sono stati verificati senza R; i pacchetti transitivi installati da questi metapacchetti non sono vincolati singolarmente qui.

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

Sono stati inventariati sia il file di lock principale sia quelli dei quiz. Il manifest PDF principale dichiara docsify-to-pdf 0.0.5; il registro ha indicato anche 0.0.5 come versione più recente, ma ciò non dimostra che il suo grafo delle dipendenze transitive o l'esecuzione PDF siano sicuri. L'esito negativo dell'audit resta irrisolto.

| Dipendenza dei quiz segnalata da npm outdated | Attuale | Desiderata | Ultima versione nel registro |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Il compilatore 3.6 RC e Vue I18n 12 alpha non sono stati adottati. Router 5 ed ESLint 10 sono ulteriori candidati a un aggiornamento di versione principale: non sono stati aggiornati in modo implicito né indicati come testati dalla validazione con Router 4 / ed ESLint 9. Tutti gli intervalli dichiarati esistenti risultavano soddisfatti. L'unico pacchetto Python installato segnalato come obsoleto era mpmath 1.3.0 rispetto a 1.4.1; SymPy installato richiede `mpmath>=1.1.0,<1.4`, quindi un aggiornamento alla cieca violerebbe tale vincolo.

**Deprecate/interfacce rimosse riprodotte:** sklearn `multi_class`; frequenza oraria di pandas `H` e `as_matrix`; NumPy `np.float`; tipi misti `corr`; seaborn `FacetGrid(size=...)` e posizionali `lineplot`; TextBlob `translate`; contratti legacy di reset di Gym/step/render. Nessuna `mean_squared_error(squared=...)` chiamata era presente nelle fonti inglesi sulle serie temporali esaminate, quindi non è stata introdotta alcuna sostituzione ipotetica.

**Browser/dipendenze CDN:** Docsify 4.13.1 è stato rilevato in fase di esecuzione. L'HTML della cucina fa riferimento a ONNX Runtime Web 1.9.0. L'applicazione browser effettiva ha caricato quel runtime/e il modello, ha rifiutato una selezione vuota e ha restituito japanese per la salsa di soia, in linea con l'inferenza ONNX nativa. Questi test rapidi non dimostrano la compatibilità di tutte le combinazioni, l'accuratezza, l'integrità della CDN o il supporto delle future versioni dei browser.

### B. Registro di esecuzione dei notebook originali

Si tratta dei risultati della baseline originale, non di totali aggiornati dopo correzioni indipendenti. Le durate sono misurazioni del singolo processo per notebook e non vanno sommate per ottenere il tempo totale trascorso.

| Notebook | Risultato della baseline | Secondi |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | non riuscito | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | bloccato: R non disponibile | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | superato | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | superato | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | bloccato: R non disponibile | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | superato | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | superato | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | bloccato: R non disponibile | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | superato | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | superato | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | bloccato: R non disponibile | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | superato | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | non riuscito | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | superato | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | superato | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | bloccato: R non disponibile | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | superato | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | superato | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | bloccato: R non disponibile | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | non riuscito | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | superato | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | bloccato: R non disponibile | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | superato | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | superato | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | superato | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | superato | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | bloccato: R non disponibile | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | non riuscito | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | superato | 15.7 |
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
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | superato | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | non riuscito | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | superato | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | non riuscito | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | non riuscito | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | non riuscito | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | non riuscito | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | non riuscito | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | non riuscito | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | non riuscito | 41.7 |
| `PyTorch_Fundamentals.ipynb` | superato | 18.6 |

Sono state inventariate anche le nove fonti Rmd, ma non sono state renderizzate. Gli errori grezzi, gli avvisi e le copie eseguite restano privati. Alcuni notebook originali sopprimono internamente gli avvisi, quindi la raccolta degli avvisi non è esaustiva. Gli avvisi di Windows/sull'event loop di Jupyter e gli avvisi non fatali dei modelli non sono stati riclassificati come correzioni riuscite delle deprecazioni.

### C. Destinazioni esterne che restituiscono 404/410 nella baseline

Lo stato HTTP è una fotografia del momento, non una prova della dismissione permanente. Gli URL sono mostrati come codice affinché questa appendice di prove non presenti destinazioni notoriamente non funzionanti come link didattici consigliati. Undici destinazioni ritirate dei quiz R sono state sostituite in #1099; le destinazioni rimanenti della baseline richiedono ancora una revisione editoriale/e una nuova verifica.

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

Quattro riferimenti interni mancanti erano i due percorsi delle immagini del notebook R di regressione (`../images/slope.png`, `../images/calculation.png`) e il riferimento mancante `https://` sull'URL di janitor nel notebook R e nel file Rmd. #1048 copre questi percorsi e altri percorsi correlati delle lezioni precedenti; non è stato considerato già unito.

### D. Famiglie di comandi riproducibili e limiti

Gli script di sessione conservati registrano gli argomenti esatti e la preparazione di copie usa e getta. Quelli che seguono sono famiglie di comandi, non l'affermazione che ogni invocazione facoltativa sia stata completata con successo.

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

I comandi dei quiz qui sopra sono stati completati con successo sul nuovo grafo; il test degli asset di produzione è stato superato due volte. Anche la compilazione documentata `/ml-test/` con percorso di base e la route del browser sono state completate con successo. Il vecchio harness proxy congelato di PR-1089 non è un test generico di Vite e non è stato presentato come superato dalla nuova applicazione.

Classificazione dei candidati/le esecuzioni di rinforzo hanno usato copie usa e getta. I comandi di installazione sono stati esclusi per evitare di modificare l'ambiente di convalida condiviso; le celle miste di installazione e/importazione hanno mantenuto le proprie importazioni. I cicli di addestramento non sono stati abbreviati. Il fallimento iniziale di Gym dovuto all'importazione saltata e il timeout del Q-learning con budget breve erano problemi di/budget dell'harness; gli esiti finali delle esecuzioni complete sono riportati separatamente, non cancellati.

La soluzione per l'analisi del sentimenti ha poi superato tutte e sei le celle dopo aver preparato localmente il libro di pubblico dominio 1342 del Project Gutenberg e installato la risorsa `punkt_tab` di NLTK. Questo fixture locale non è stato aggiunto al repository ed è distinto da una richiesta riuscita al servizio di traduzione esterno, che è stata limitata per frequenza.

L'audit npm alla radice non è riuscito; il rendering R/le esecuzioni del kernel, la compilazione del container, le soluzioni complete per le recensioni degli hotel e una singola nuova esecuzione unificata di tutti i contenuti dopo le correzioni restano incomplete. Queste lacune impediscono di dichiarare che tutto sia stato superato o che tutti i problemi di sicurezza siano stati risolti.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->