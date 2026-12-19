# Herding av generert R-leksjons-HTML

De innsjekkede `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
og `lesson_12.html` bygger inn Bootstrap 3.3.5 og jQuery UI 1.11.4 (leksjonene 1–2) eller
1.13.2 (leksjonene 4, 11–12). Dette er lokale, målrettede leverandørrettinger, ikke en
oppgradering av oppstrømsbibliotekene. Eksisterende lisensmerknader beholdes.

Etter å ha rendret en av de tilhørende `.Rmd` filene med `rmarkdown::render`, kjør
disse kommandoene fra rotmappen til repositoriet (Node.js 18 eller nyere):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Kommandoen behandler de fem eksplisitte banene som er oppført i skriptet. Den bevarer
linjeskift, leksjonsinnhold, stiler, navigasjon og den innebygde kilden som kan lastes ned
nyttelasten. Gjentatt kjøring gjør ingen endringer. Den validerer hver inndata før
den skriver, avviser uventet Bootstrap-kode eller manglende/dupliserte UI-rettingsmønstre,
og avsluttes med feil i stedet for å hoppe over en endret leverandørpakke uten varsel.
Når verktøyene for rendring endrer disse pakkene, må du gjennomgå den nye koden før du oppdaterer
forventet hash eller rettingsmønstre. SHA-256-fingeravtrykket for Bootstrap kontrolleres
etter normalisering av CRLF til LF, slik at linjeskift fra både rendring og utsjekking fungerer.

## Retningslinjer for lokale rettinger

- UI-faner escaper omvendte skråstreker **før** tegnsetting. Gruppering av radioknapper i eldre UI
  sammenligner DOM-navn bokstavelig i stedet for å interpolere dem i selektorer,
  og beholder eksisterende omfang for skjemaer og elementer uten skjema.
- Bootstrap-mål for alert, carousel, collapse, dropdown, modal og tab bruker
  oppslag som bare bruker selektorer, i stedet for å bygge jQuery-strenger som kan tolkes som HTML.
  Faner godtar fortsatt eksisterende DOM-/jQuery-mål.
- Tooltip- og/popover-visningsområder og affix-mål behandler strenger som selektorer, samtidig som
  DOM-, jQuery- og standardmål for vindu beholdes. Tilbakeringinger for visningsområder kjøres fortsatt
  én gang med den opprinnelige konteksten og argumentet; strengresultater bruker også
  oppslag som bare bruker selektorer.
- Posisjonering i eldre UI behandler strenger som `of` mål som er selektorer, i tråd med den
  nyere medfølgende UI-versjonen. Begge UI-versjonene bruker også oppslag som bare bruker selektorer for
  strengbaserte `within` beholdere, samtidig som element-, vindus- og dokumentbeholdere beholdes.
  Posisjonering i eldre versjoner bruker nullforskyvninger for vindus- og/dokument-
  beholdere, slik at et jQuery-kall som bare fungerer på elementer, `offset()` unngås for disse objektene.
- Tooltip-titler og popover-titler//-innhold er **kun tekst**, også for verdier
  fra DOM-attributter eller tilbakeringinger, selv når `html: true` eller `data-html="true"`
  er oppgitt. Markup vises bokstavelig. Bootstraps standardmal for tooltip og/popover
  beholdes; egendefinerte maler regnes fortsatt som betrodd kode.

Dette er forsvar-i-dybden-endringer for de sju funnene med ufullstendig escaping og de tretti
funnene med høy alvorlighetsgrad knyttet til Bootstrap DOM-håndtering, samt tolv funn med middels alvorlighetsgrad knyttet til
visningsområder, affix og posisjonering i eldre versjoner. Den nært beslektede `within`
håndteringen av beholdere er også herdet. Ingen angriperkontrollert inndatabane er
bekreftet på disse statiske sidene. Allerede beskyttet håndtering i moderne UI `of` og
navigasjon som bare bruker fragmenter i URL-en, er uendret; de åtte varslene ser ut til å
være falske positiver, ikke grunner til å fjerne beskyttende kode. At disse kontrollene består,
bekrefter ikke at CodeQL-varslene er løst; kjør CodeQL på nytt for å bekrefte dette
separat. Denne kommandoen avviser ingen varsler.

## Validering

Node-testene uten eksterne avhengigheter kontrollerer syntaksen til faktisk innebygd JavaScript og sammenligner
innhold som ikke kommer fra leverandører, med Git `HEAD`, og kontrollerer gjentatt kjøring og avvisning av
uventede inndata. Hvis Chrome eller Edge er installert, kjører de også de **faktiske
innebygde skriptene fra leverandørene** i hodeløs Chromium: farlige strenger, bokstavelige
selektor-/radioknapper, vanlig målnavigasjon, flytende innholdsfortegnelse,
tooltip- og/popover-tekstpolicy, tilbakeringinger for visningsområder, affix-alternativer, posisjonerings-
mål,/beholdere og filnavn/for nyttelasten som kan lastes ned.

Testene finner standardinstallasjoner av Chrome for Windows/og Edge, eller bruker den kjørbare filen
på `R_HTML_BROWSER`. Nettlesertestene hoppes uttrykkelig over hvis ingen finnes;
et slikt hopp er ikke nettleservalidering. Nettlesertestkjørere og isolerte profiler
opprettes under `.github\tests` og fjernes etterpå. Kjøreprogrammet krever en
fullført nettleserrapport innen 40 sekunder og avslutter bare prosesser som bruker
den isolerte profilen, slik at nettleserprosesser for håndtering av krasj i bakgrunnen ikke kan få/testen til å vente på ubestemt tid.
R, rendring av R Markdown og CodeQL
kjøres ikke av denne testserien.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->