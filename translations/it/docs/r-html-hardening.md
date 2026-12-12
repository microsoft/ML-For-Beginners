# Rafforzamento dell’HTML delle lezioni R generate

I file inclusi nel repository `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
e `lesson_12.html` incorporano Bootstrap 3.3.5 e jQuery UI 1.11.4 (lezioni 1–2) oppure
1.13.2 (lezioni 4, 11–12). Si tratta di patch locali e mirate ai componenti di terze parti, non di un
aggiornamento delle librerie upstream. Gli avvisi di licenza esistenti vengono mantenuti.

Dopo aver generato una qualsiasi delle `.Rmd` lezioni adiacenti con `rmarkdown::render`, esegui
questi comandi dalla radice del repository (Node.js 18 o versione successiva):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Il comando elabora i cinque percorsi espliciti elencati nello script. Preserva
le terminazioni di riga, i contenuti delle lezioni, gli stili, la navigazione e il payload incorporato per il download del sorgente.
Le esecuzioni ripetute non apportano modifiche. Convalida ogni input prima di
scrivere, rifiuta codice Bootstrap imprevisto o la mancanza di/pattern duplicati delle patch UI
e termina con un errore anziché ignorare silenziosamente un bundle di terze parti modificato.
Quando gli strumenti di generazione modificano questi bundle, esamina il nuovo codice prima di aggiornare
l’hash previsto o i pattern delle patch. L’impronta SHA-256 di Bootstrap viene verificata
dopo aver normalizzato CRLF in LF, quindi funzionano sia le terminazioni di riga generate sia quelle del checkout.

## Criteri per le patch locali

- Le schede UI effettuano l’escape delle barre rovesciate **prima della** punteggiatura. Il raggruppamento dei pulsanti radio della UI legacy
  confronta letteralmente i nomi DOM invece di interpolarli nei selettori,
  mantenendo l’ambito esistente, sia con sia senza form.
- I target degli alert, carousel, collapse, dropdown, modal e tab di Bootstrap usano
  ricerche basate solo su selettori anziché la creazione di stringhe jQuery in grado di interpretare HTML.
  Le schede accettano ancora i target DOM/jQuery esistenti.
- Tooltip/e popover trattano le viewport e i target di affix come selettori quando sono stringhe,
  mantenendo i target DOM, jQuery e window predefiniti. I callback della viewport continuano a essere eseguiti
  una volta con il contesto e l’argomento originali; anche i risultati stringa vengono
  ricercati solo tramite selettori.
- Il posizionamento della UI legacy tratta i target stringa `of` come selettori, in linea con la versione più recente della UI inclusa. Entrambe le versioni della UI usano inoltre ricerche basate solo su selettori per i
  container stringa, preservando al contempo i container di elementi, window e document.
  I container `within` di posizionamento legacy usano offset pari a zero per i container window e
  document, evitando una chiamata jQuery riservata agli elementi/e document
  su tali oggetti. `offset()` Tooltip e popover trattano i titoli dei tooltip e i contenuti dei popover
- come/solo testo **compresi i valori**, provenienti da attributi DOM o callback, anche quando viene fornito
  o `html: true` . Il markup viene visualizzato letteralmente. La creazione predefinita dei template di tooltip e `data-html="true"`
  popover di Bootstrap/viene mantenuta; i template personalizzati restano codice attendibile.
  Si tratta di modifiche di difesa in profondità contro i sette casi di escaping incompleto e i trenta casi gravi di gestione del DOM di Bootstrap, oltre ai dodici casi di gravità media relativi a viewport, affix e posizionamento legacy.

La gestione strettamente correlata dei
container è stata rafforzata anch’essa. Non è stato confermato alcun percorso di input controllabile da un utente malintenzionato
in queste pagine statiche. La gestione già protetta della UI moderna `within`
e
la navigazione basata solo su frammenti nell’URL non sono state modificate; i relativi otto avvisi sembrano `of` falsi positivi, non motivi per rimuovere il codice protettivo. Il superamento di questi controlli
non dimostra che gli avvisi CodeQL siano stati risolti; esegui di nuovo CodeQL per verificarlo
separatamente. Questo comando non ignora alcun avviso.
Validazione
I test Node, senza dipendenze aggiuntive, verificano la sintassi del JavaScript inline effettivo, confrontano

## i contenuti non di terze parti con Git

e controllano la ripetibilità dell’esecuzione e il rifiuto di
input imprevisti. Se Chrome o Edge è installato, eseguono anche gli `HEAD`effettivi
script delle librerie di terze parti incorporati **in Chromium headless: stringhe pericolose,
nomi radio letterali usati come selettori, navigazione ordinaria dei target, indice dei contenuti flottante, criteri per il testo dei tooltip e dei** popover, callback delle viewport, opzioni di affix, target di posizionamento,
container e payload del nome file per il download del sorgente./I test individuano le installazioni standard di Chrome per Windows e
di Edge, oppure usano il percorso dell’eseguibile/indicato in
. I test del browser vengono esplicitamente saltati se non ne viene trovato alcuno;/un test saltato non costituisce una validazione nel browser. Gli harness del browser e i profili isolati vengono/creati in

e rimossi in seguito. Il runner richiede un report completo del browser entro 40 secondi e termina solo i/processi che usano il suo profilo isolato, così i processi in background del browser
relativi alla gestione degli arresti anomali non possono lasciare il test in attesa `R_HTML_BROWSER`indefinitamente. Questa suite non esegue R, il rendering di R Markdown né CodeQL.
creati in
e rimossi in seguito. `.github\tests` Il runner richiede un report completo del browser entro 40 secondi e termina solo i processi che usano
il suo profilo isolato, così i processi in background del browser
relativi alla gestione degli arresti anomali non possono lasciare/il test in attesa indefinitamente. Questa suite non esegue R, il rendering di R Markdown né CodeQL.
non sono
avviati da questa suite.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->