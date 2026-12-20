# Întărirea HTML-ului generat pentru lecțiile R

Fișierele incluse în repository `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
și `lesson_12.html` încorporează Bootstrap 3.3.5 și jQuery UI 1.11.4 (lecțiile 1–2) sau
1.13.2 (lecțiile 4, 11–12). Acestea sunt patch-uri locale, specifice furnizorilor, nu o
actualizare a bibliotecilor din amonte. Notificările de licență existente sunt păstrate.

După randarea oricăruia dintre fișierele adiacente `.Rmd` cu `rmarkdown::render`, executați
aceste comenzi din rădăcina repository-ului (Node.js 18 sau o versiune ulterioară):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Comanda procesează cele cinci căi explicite enumerate în script. Păstrează
terminatorii de linie, conținutul lecțiilor, stilurile, navigarea și payload-ul încorporat pentru descărcarea sursei.
Aplicarea repetată nu face nicio modificare. Validează fiecare intrare înainte de
scriere, respinge codul Bootstrap neașteptat sau tiparele de patch pentru UI/duplicate ori lipsă,
și se încheie cu eșec, în loc să ignore în mod silențios un bundle de furnizor modificat.
Când instrumentele de randare modifică aceste bundle-uri, examinați noul cod înainte de a actualiza
hash-ul așteptat sau tiparele de patch. Amprenta SHA-256 Bootstrap este verificată
după normalizarea CRLF la LF, astfel încât să funcționeze atât cu terminatorii de linie de la randare, cât și cu cei din checkout.

## Politica patch-urilor locale

- Filele UI escapează barele oblice inverse **înainte de** punctuație. Gruparea butoanelor radio din UI-ul vechi
  compară literal numele din DOM, în loc să le interpoleze în selectori,
  păstrând domeniul existent pentru formulare și pentru situațiile fără formulare.
- Țintele pentru alertă, carusel, colapsare, meniu derulant, modal și filă din Bootstrap folosesc
  căutări exclusiv prin selectori, în loc de construirea unor șiruri jQuery capabile să conțină HTML.
  Filele acceptă în continuare ținte DOM/jQuery existente.
- Viewport-urile tooltipurilor și popoverurilor/și țintele affix tratează șirurile ca selectori, păstrând țintele DOM, jQuery și fereastra implicită. Callback-urile viewport-ului se execută în continuare
  o singură dată, cu contextul și argumentul originale; rezultatele de tip șir folosesc și ele
  căutarea exclusiv prin selectori.
  Poziționarea din UI-ul vechi tratează țintele de tip șir
- ca selectori, la fel ca versiunea mai nouă a UI-ului inclusă în bundle. Ambele versiuni UI folosesc și căutarea exclusiv prin selectori pentru `of` containerele de tip șir, păstrând containerele de tip element, fereastră și document.
  Poziționarea veche folosește decalaje zero pentru containerele de tip fereastră și
  document, `within` evitând apelarea unei funcții jQuery care funcționează doar cu elemente pentru aceste obiecte.
  Titlurile tooltipurilor și titlurile/și conținutul popoverurilor sunt
  doar text, `offset()` inclusiv valorile
- din atributele DOM sau din callback-uri, chiar și atunci când este furnizat/sau **. Marcajul este afișat literal. Construcția implicită a șabloanelor tooltipurilor și**, popoverurilor
  din Bootstrap este păstrată; șabloanele personalizate rămân cod de încredere. `html: true` Acestea sunt modificări de apărare în profunzime pentru cele șapte constatări privind escaparea incompletă și cele treizeci `data-html="true"`
  de constatări de severitate ridicată privind manipularea DOM-ului în Bootstrap, plus douăsprezece constatări de severitate medie privind viewport-ul, affix și poziționarea veche. Tratarea strâns înrudită a/containerelor
  este și ea întărită. Nu a fost confirmată nicio cale de intrare controlată de un atacator în aceste pagini statice. Tratarea UI-ului modern, deja protejată,

și navigarea bazată exclusiv pe fragmentele din adresă rămân neschimbate; cele opt alerte aferente par
a fi rezultate fals pozitive, nu motive pentru eliminarea codului de protecție. Trecerea acestor verificări
nu confirmă rezolvarea alertelor CodeQL; rulați din nou CodeQL pentru a confirma acest lucru `within`
separat. Nicio alertă nu este ignorată de această comandă.
Validare `of` Testele Node fără dependențe verifică sintaxa JavaScript-ului inline efectiv, compară
conținutul care nu provine de la furnizori cu Git
și verifică aplicarea repetată și respingerea intrărilor
neașteptate. Dacă este instalat Chrome sau Edge, testele rulează și
scripturile efective ale furnizorilor

## în Chromium fără interfață grafică: șiruri periculoase, nume literale de butoane radio

folosite ca selectori, navigarea obișnuită către ținte, cuprins flotant,
politica pentru textul tooltipurilor și popoverurilor, callback-uri de viewport, opțiuni affix, ținte de poziționare, `HEAD`containere și payload-ul numelui fișierului pentru descărcarea sursei.
Testele detectează instalările standard de Chrome pentru Windows **și Edge
sau folosesc calea executabilului** din
. Testele pentru browser sunt omise explicit dacă nu este găsit niciunul;/omiterea nu înseamnă validare în browser. Harness-urile browserului și profilurile izolate sunt
create în/și eliminate ulterior. Runner-ul necesită un raport complet al browserului în cel mult 40 de secunde și încheie doar procesele care folosesc
profilul izolat, astfel încât procesele browserului din fundal pentru gestionarea/blocărilor să nu țină/testul în așteptare la nesfârșit. Această suită nu apelează R, randarea R Markdown sau CodeQL.

The tests find standard Windows Chrome/Edge installations, or use the executable
path in `R_HTML_BROWSER`. Browser tests are explicitly skipped if none is found;
a skip is not browser validation. Browser harnesses and isolated profiles are
created under `.github\tests` and removed afterwards. The runner requires a
completed browser report within 40 seconds and terminates only processes using
its isolated profile, so background browser/crash-handler processes cannot keep
the test waiting indefinitely. R, R Markdown rendering, and CodeQL are not
invoked by this suite.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->