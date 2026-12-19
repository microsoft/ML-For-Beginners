# Sikring af genereret HTML til R-lektioner

De indcheckede `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
og `lesson_12.html` indlejrer Bootstrap 3.3.5 og jQuery UI 1.11.4 (lektion 1–2) eller
1.13.2 (lektion 4, 11–12). Dette er lokale, målrettede leverandørrettelser, ikke en
opgradering af upstream-biblioteket. Eksisterende licensmeddelelser bevares.

Efter gengivelse af en af deres tilhørende `.Rmd` filer med `rmarkdown::render`, kør
disse kommandoer fra repository-roden (Node.js 18 eller nyere):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Kommandoen behandler de fem eksplicitte stier, der er angivet i scriptet. Den bevarer
linjeskift, lektionsindhold, typografier, navigation og den indlejrede payload til kildenedlasting.
Gentagen anvendelse foretager ingen ændringer. Den validerer alle input før
skrivning, afviser uventet Bootstrap-kode eller manglende/duplikerede UI-patchmønstre,
og afslutter med fejlstatus i stedet for lydløst at springe en ændret leverandørpakke over.
Når gengivelsesværktøjer ændrer disse pakker, skal du gennemgå den nye kode, før du opdaterer
den forventede hash eller patchmønstrene. Bootstrap SHA-256-fingeraftrykket kontrolleres
efter normalisering af CRLF til LF, så både linjeskift fra gengivelse og checkout fungerer.

## Lokal patchpolitik

- UI-faner undslipper omvendte skråstreger **før** tegnsætning. Ældre UI-radio-gruppering
  sammenligner DOM-navne bogstaveligt i stedet for at interpolere dem i selektorer,
  og bevarer eksisterende formular- og ikke-formular-scope.
- Mål for Bootstrap-alerts, karruseller, sammenklapninger, rullemenuer, modaler og faner bruger
  selektorbaserede opslag i stedet for konstruktion af jQuery-strenge, der kan indeholde HTML.
  Faner accepterer stadig eksisterende DOM-/jQuery-mål.
- Tooltip-/og popover-visningsområder samt affix-mål behandler strenge som selektorer, samtidig med at
  DOM-, jQuery- og standardvinduemål bevares. Viewport-callbacks køres stadig
  én gang med den oprindelige kontekst og det oprindelige argument; strengresultater bruger også selektorbaserede
  opslag.
- Ældre UI-positionering behandler streng- `of` mål som selektorer, i overensstemmelse med den
  nyere medfølgende UI-version. Begge UI-versioner bruger også selektorbaserede opslag for
  streng- `within` containere, samtidig med at element-, vindues- og dokument-
  containere bevares. Ældre positionering bruger nul-offsets for vindues-/og dokument-
  containere, så et jQuery-kald, der kun virker på elementer, undgås `offset()` for disse objekter.
- Tooltip-titler og popover-titler/samt indhold er **kun tekst**, også når værdierne kommer
  fra DOM-attributter eller callbacks, selv når `html: true` eller `data-html="true"`
  er angivet. Markup vises bogstaveligt. Bootstraps standardkonstruktion af tooltip-/og popover-
  skabeloner bevares; brugerdefinerede skabeloner betragtes fortsat som betroet kode.

Dette er forsvar i dybden mod de syv fund af ufuldstændig escaping og de tredive
Bootstrap-fund af høj alvorlighedsgrad vedrørende DOM-håndtering samt tolv fund af middel alvorlighedsgrad vedrørende
viewport, affix og ældre positionering. Den nært beslægtede `within`
container-håndtering er også hærdet. Ingen sti med angriberkontrolleret input er blevet
bekræftet på disse statiske sider. Allerede beskyttet moderne UI- `of` håndtering og
fragmentbaseret lokationsnavigation er uændret; de otte alarmer ser ud til at
være falske positiver, ikke grunde til at fjerne beskyttende kode. At bestå disse kontroller
fastslår ikke, at CodeQL-alarmer er løst; kør CodeQL igen for at bekræfte det
separat. Denne kommando afviser ingen alarmer.

## Validering

Node-testene, der ikke kræver afhængigheder, kontrollerer syntaksen i faktisk inline-JavaScript og sammenligner
indhold, der ikke er fra leverandører, med Git `HEAD`, og kontrollerer gentagen anvendelse og afvisning af
uventet input. Hvis Chrome eller Edge er installeret, kører de også de **faktiske
indlejrede leverandørscripts** i headless Chromium: farlige strenge, bogstavelige
selektor-/radionavne, almindelig målnavigation, flydende indholdsfortegnelse,
tooltip- og/popover-tekstpolitik, viewport-callbacks, affix-indstillinger, positionerings-
mål,/containere og filnavn for kildenedlastningens/payload.

Testene finder standardinstallationer af Chrome på Windows/og Edge eller bruger den eksekverbare
sti i `R_HTML_BROWSER`. Browsertest springes udtrykkeligt over, hvis ingen findes;
et spring over er ikke browservalidering. Browser-harnesses og isolerede profiler
oprettes under `.github\tests` og fjernes bagefter. Køreren kræver en
færdig browserrapport inden for 40 sekunder og afslutter kun processer, der bruger
den isolerede profil, så baggrundsprocesser for browserens/nedbrudshåndtering ikke kan få
testen til at vente på ubestemt tid. R, gengivelse af R Markdown og CodeQL bliver ikke
kørt af denne testpakke.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->