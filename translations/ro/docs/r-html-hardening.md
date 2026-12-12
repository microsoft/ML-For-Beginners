# Consolidarea securității HTML-ului lecțiilor R generate

Incluse în depozit, `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
și `lesson_12.html` încorporează Bootstrap 3.3.5 și jQuery UI 1.11.4 (lecțiile 1–2) sau
1.13.2 (lecțiile 4, 11–12). Acestea sunt patch-uri locale, țintite, pentru biblioteci terțe, nu o
actualizare a bibliotecii din amonte. Notificările de licență existente sunt păstrate.

După randarea oricăruia dintre fișierele alăturate `.Rmd` cu `rmarkdown::render`, executați
aceste comenzi din rădăcina depozitului (Node.js 18 sau o versiune ulterioară):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Comanda procesează cele cinci căi explicite listate în script. Păstrează
terminatorii de linie, conținutul lecțiilor, stilurile, navigarea și payloadul sursă
încorporat pentru descărcare. Aplicarea repetată nu face nicio modificare. Validează fiecare intrare înainte de
a scrie, respinge codul Bootstrap neașteptat sau modelele duplicate de patch UI lipsă,/precum și modelele duplicate de patch UI lipsă,
și se încheie cu eșec în loc să omită în tăcere un pachet de bibliotecă terță modificat.
Când instrumentele de randare modifică aceste pachete, verificați codul nou înainte de a actualiza
amprenta hash sau modelele de patch așteptate. Amprenta SHA-256 Bootstrap este verificată
după normalizarea CRLF la LF, astfel încât să funcționeze atât terminatorii de linie la randare, cât și cei din checkout.

## Politica patch-urilor locale

- Filele UI escapează barele oblice inverse **înaintea** semnelor de punctuație. Gruparea butoanelor radio din UI vechi
  compară literal numele din DOM, în loc să le interpoleze în selectori,
  păstrând domeniul existent, cu sau fără formular.
- Țintele pentru alert, carousel, collapse, dropdown, modal și tab din Bootstrap folosesc
  căutări exclusiv prin selectori, în locul construirii de șiruri jQuery care pot conține HTML.
  Filele acceptă în continuare țintele DOM/jQuery existente.
- Tooltipurile,/viewporturile popoverurilor și țintele affix tratează șirurile ca selectori, păstrând
  ținte DOM, jQuery și window implicite. Callbackurile viewportului se execută în continuare
  o singură dată, cu contextul și argumentul originale; rezultatele de tip șir folosesc și ele
  căutarea exclusiv prin selectori.
- Poziționarea UI veche tratează țintele de tip șir `of` ca selectori, la fel ca versiunea UI mai nouă inclusă în pachet. Ambele versiuni UI folosesc și ele căutarea exclusiv prin selectori pentru
  containerele de tip șir, păstrând containerele element, window și document.
  de tip șir, `within` păstrând containerele element, window și document.
  containere. Poziționarea veche folosește decalaje zero pentru containerele window și/document
  , evitând apelarea unei metode jQuery destinată exclusiv elementelor `offset()` asupra acestor obiecte.
- Titlurile tooltipurilor și conținutul popoverurilor/sunt **doar text,**, inclusiv valorile
  din atributele DOM sau callbackuri, chiar și când se furnizează `html: true` sau `data-html="true"`
  . Marcajul este afișat literal. Construcția implicită a șablonului tooltipului din Bootstrap/și a popoverului
  este păstrată; șabloanele personalizate rămân cod de încredere.

Acestea sunt măsuri de apărare în profunzime pentru cele șapte constatări privind escaparea incompletă și cele treizeci
de constatări de severitate ridicată privind manipularea DOM în Bootstrap, precum și pentru cele douăsprezece constatări de severitate medie privind
viewportul, affix și poziționarea veche. Și manipularea strâns înrudită a `within`
containerelor este securizată. Nu a fost confirmată nicio cale de intrare controlată de un atacator în aceste pagini statice.
Manipularea UI modernă, deja protejată, `of` și
navigarea bazată exclusiv pe fragmente de locație rămân neschimbate; cele opt alerte ale acestora par să
fie rezultate fals pozitive, nu motive pentru a elimina codul de protecție. Trecerea acestor verificări
nu confirmă rezolvarea alertelor CodeQL; rulați din nou CodeQL pentru a verifica acest lucru
separat. Această comandă nu respinge nicio alertă.

## Validare

Testele Node fără dependențe verifică sintaxa JavaScript-ului inline efectiv și compară
conținutul care nu provine de la biblioteci terțe cu Git `HEAD`, precum și aplicarea repetată și respingerea
intrărilor neașteptate. Dacă Chrome sau Edge este instalat, testele rulează și **scripturile efective
ale bibliotecilor terțe încorporate,** în Chromium fără interfață grafică: șiruri periculoase, nume de
selector/pentru butoane radio, navigarea obișnuită către ținte, cuprinsul flotant,
politica textului pentru tooltipuri și popoveruri, callbackurile viewportului, opțiunile affix,/ținte de poziționare,
containere și/payloadul pentru numele fișierului descărcat/.

Testele găsesc instalările standard de Chrome pentru Windows și/Edge sau folosesc calea executabilului
din `R_HTML_BROWSER`. Testele de browser sunt omise explicit dacă nu este găsit niciun browser;
omiterea nu înseamnă validarea în browser. Harnessurile de browser și profilurile izolate sunt
create în `.github\tests` și eliminate ulterior. Runnerul solicită un
raport de browser complet în cel mult 40 de secunde și termină doar procesele care folosesc
profilul său izolat, astfel încât procesele de fundal ale/gestionarului de blocări al browserului să nu poată ține
testul în așteptare pe termen nelimitat. Această suită nu invocă R, randarea R Markdown sau
CodeQL.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->