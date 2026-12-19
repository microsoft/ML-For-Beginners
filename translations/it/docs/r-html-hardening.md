# Messa in sicurezza dell'HTML delle lezioni R generato

I file inclusi nel repository `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
e `lesson_12.html` incorporano Bootstrap 3.3.5 e jQuery UI 1.11.4 (lezioni 1–2) oppure
1.13.2 (lezioni 4, 11–12). Si tratta di patch locali e mirate per i componenti di terze parti, non di un aggiornamento della
libreria upstream. Gli avvisi di licenza esistenti vengono mantenuti.

Dopo aver eseguito il rendering di uno qualsiasi dei relativi `.Rmd` file con `rmarkdown::render`, esegui
questi comandi dalla radice del repository (Node.js 18 o versione successiva):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Il comando elabora i cinque percorsi espliciti elencati nello script. Mantiene
le terminazioni di riga, il contenuto delle lezioni, gli stili, la navigazione e il payload incorporato per il download del sorgente.
Le applicazioni ripetute non apportano modifiche. Convalida ogni input prima di
scrivere, rifiuta codice Bootstrap imprevisto o pattern di patch UI duplicati/o mancanti,
e termina con esito negativo anziché ignorare silenziosamente un bundle di terze parti modificato.
Quando gli strumenti di rendering modificano questi bundle, esamina il nuovo codice prima di aggiornare
l'hash o i pattern di patch previsti. L'impronta SHA-256 di Bootstrap viene verificata
dopo aver normalizzato CRLF in LF, così sono supportate le terminazioni di riga sia del rendering sia del checkout.

## Criteri per le patch locali

- Le schede UI eseguono l'escape delle barre rovesciate **prima della** punteggiatura. Il raggruppamento dei radio button della UI legacy
  confronta letteralmente i nomi DOM anziché interpolarli nei selettori,
  mantenendo gli ambiti esistenti per i moduli e per gli elementi esterni ai moduli.
- I target di alert, carousel, collapse, dropdown, modal e tab di Bootstrap usano
  ricerche basate solo su selettori anziché la creazione di stringhe jQuery che possono contenere HTML.
  Le schede accettano ancora i target DOM/jQuery esistenti.
- Tooltip/e le aree visibili di popover e i target di affix trattano le stringhe come selettori, mantenendo
  i target DOM, jQuery e window predefinito. I callback del viewport vengono ancora eseguiti
  una sola volta con il contesto e l'argomento originali; anche i risultati stringa usano
  una ricerca basata solo su selettori.
- Il posizionamento della UI legacy tratta le stringhe come `of` target selettori, come nella
  versione più recente della UI inclusa nel bundle. Entrambe le versioni della UI usano inoltre ricerche basate solo su selettori per i
  contenitori stringa `within` mantenendo i contenitori costituiti da elementi, window e document.
  Il posizionamento legacy usa offset pari a zero per i contenitori window e/document,
  evitando di chiamare un metodo jQuery riservato agli elementi `offset()` su tali oggetti.
- I titoli dei tooltip e i titoli dei popover/e i contenuti sono **solo testo**, compresi i valori
  provenienti da attributi DOM o callback, anche quando viene fornito `html: true` oppure `data-html="true"`
  . Il markup viene visualizzato letteralmente. La creazione dei template predefiniti di Bootstrap per tooltip/e popover
  viene mantenuta; i template personalizzati restano codice attendibile.

Si tratta di modifiche di difesa in profondità per i sette problemi di escape incompleto e i trenta
problemi ad alta gravità di gestione del DOM di Bootstrap, oltre a dodici problemi di gravità media relativi a
viewport, affix e posizionamento legacy. Anche la gestione dei contenitori, strettamente correlata, `within`
è stata resa più sicura. Non è stato confermato alcun percorso di input controllato da un utente malintenzionato in queste pagine statiche.
La gestione già protetta della UI moderna `of` e la navigazione basata solo sui frammenti dell'URL
non cambiano; i relativi otto avvisi sembrano
falsi positivi, non motivi per rimuovere il codice protettivo. Il superamento di questi controlli
non dimostra che gli avvisi CodeQL siano stati risolti; esegui nuovamente CodeQL per verificarlo
separatamente. Questo comando non ignora alcun avviso.

## Convalida

I test Node.js, senza dipendenze, verificano la sintassi del JavaScript inline effettivo, confrontano
il contenuto non di terze parti con Git `HEAD`e controllano la ripetibilità dell'applicazione e il rifiuto di
input imprevisti. Se Chrome o Edge è installato, eseguono anche gli **effettivi
script di terze parti incorporati** in Chromium headless: stringhe pericolose, nomi radio
letterali nei selettori,/normale navigazione verso i target, indice flottante,
la policy del testo di tooltip/e popover, callback del viewport, opzioni affix, target di posizionamento,
contenitori,/e il payload del nome file del download del sorgente/.

I test individuano le installazioni standard di Chrome per Windows/e Edge, oppure usano il percorso
dell'eseguibile indicato in `R_HTML_BROWSER`. I test del browser vengono esplicitamente saltati se non ne viene trovato nessuno;
un test saltato non equivale a una convalida nel browser. Gli harness del browser e i profili isolati vengono
creati in `.github\tests` e rimossi al termine. Il runner richiede un
rapporto del browser completato entro 40 secondi e termina solo i processi che usano
il profilo isolato, così i processi in background del gestore degli arresti anomali del browser/non possono tenere il test in attesa indefinitamente.
Questa suite non esegue R, il rendering di R Markdown né CodeQL.
.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->