# Härdning av genererad R-lektions-HTML

De incheckade `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
och `lesson_12.html` bäddar in Bootstrap 3.3.5 och jQuery UI 1.11.4 (lektionerna 1–2) eller
1.13.2 (lektionerna 4, 11–12). Det här är lokala, riktade korrigeringar av leverantörskod, inte en
uppgradering av uppströmsbibliotek. Befintliga licensmeddelanden behålls.

Efter att ha renderat någon av deras intilliggande `.Rmd` filer med `rmarkdown::render`, kör
dessa kommandon från repositoryts rot (Node.js 18 eller senare):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Kommandot bearbetar de fem uttryckligen angivna sökvägarna i skriptet. Det bevarar
radslut, lektionsinnehåll, formatmallar, navigering och den inbäddade nyttolasten för källnedladdning.
Upprepad körning gör inga ändringar. Det validerar varje indata innan det
skriver, avvisar oväntad Bootstrap-kod eller saknade/dubblerade UI-korrigeringsmönster,
och avslutas med felstatus i stället för att i tysthet hoppa över ett ändrat leverantörsbibliotek.
När renderingsverktygen ändrar dessa bibliotek ska du granska den nya koden innan du uppdaterar
den förväntade hashen eller korrigeringsmönstren. Bootstrap SHA-256-fingeravtrycket kontrolleras
efter normalisering av CRLF till LF, så både radslut från rendering och utcheckning fungerar.

## Policy för lokala korrigeringar

- UI-flikar escape:ar omvända snedstreck **före** skiljetecken. Äldre gruppering av UI-radioknappar
  jämför DOM-namn bokstavligt i stället för att interpolera dem i väljare,
  och behåller befintlig omfattning för formulär och när formulär saknas.
- Målen för Bootstrap alert, carousel, collapse, dropdown, modal och tab använder
  sökningar som enbart använder väljare i stället för jQuery-strängkonstruktion som kan hantera HTML.
  Flikar godtar fortfarande befintliga DOM-/jQuery-mål.
- Tooltip- och/popover-vyer och affix-mål behandlar strängar som väljare samtidigt som
  DOM-, jQuery- och standardmålen för window behålls. Vykallbackar körs fortfarande
  en gång med det ursprungliga sammanhanget och argumentet; strängresultat använder också
  sökning som enbart använder väljare.
- Äldre UI-positionering behandlar sträng- `of` mål som väljare, i likhet med den
  nyare medföljande UI-versionen. Båda UI-versionerna använder också sökning som enbart använder väljare för
  sträng- `within` containrar, samtidigt som element, window och document
  bevaras som containrar. Äldre positionering använder nollförskjutningar för window-/och document-
  containrar, vilket undviker ett jQuery- `offset()` anrop som endast fungerar för element på dessa objekt.
- Tooltip-titlar och popover-titlar/och innehåll är **endast text**, även värden
  från DOM-attribut eller återanrop, även när `html: true` eller `data-html="true"`
  anges. Markup visas bokstavligen. Bootstraps standardkonstruktion av tooltip-/och popover-
  mallar behålls; anpassade mallar betraktas fortfarande som betrodd kod.

Det här är försvar på djupet för de sju fynden med ofullständig escaping och de trettio
allvarliga fynden av Bootstrap-DOM-hantering, samt tolv fynd med medelhög allvarlighetsgrad som rör
viewport, affix och äldre positionering. Den närbesläktade `within`
hanteringen av containrar har också härdats. Ingen väg för indata som kontrolleras av en angripare har
bekräftats på dessa statiska sidor. Redan skyddad modern UI- `of` hantering och
platsnavigering som endast använder fragment är oförändrade; deras åtta varningar verkar
vara falska positiva, inte skäl att ta bort skyddande kod. Att klara dessa kontroller
fastställer inte att CodeQL-varningarna är lösta; kör om CodeQL för att bekräfta det
separat. Inga varningar avfärdas av det här kommandot.

## Validering

De Node-tester som inte kräver beroenden syntaxkontrollerar faktisk inline-JavaScript och jämför
innehåll som inte kommer från leverantörer med Git `HEAD`, samt kontrollerar upprepad körning och avvisning av
oväntad indata. Om Chrome eller Edge är installerat kör de också de **faktiska
inbäddade leverantörsskripten** i headless Chromium: farliga strängar, bokstavliga
väljare,/radioknappsnamn, vanlig målnavigering, flytande innehållsförteckning,
tooltip- och/popover-textpolicy, vyåteranrop, affix-alternativ, positionerings-
mål och/containrar samt nyttolasten för källnedladdningens filnamn/.

Testerna hittar standardinstallationer av Windows Chrome/och Edge, eller använder den körbara filens
sökväg i `R_HTML_BROWSER`. Webbläsartester hoppas uttryckligen över om ingen hittas;
ett överhoppat test är inte webbläsarvalidering. Webbläsartestmiljöer och isolerade profiler
skapas under `.github\tests` och tas bort efteråt. Testköraren kräver en
slutförd webbläsarrapport inom 40 sekunder och avslutar endast processer som använder
dess isolerade profil, så webbläsarens bakgrundsprocesser för/kraschhantering inte kan få
testet att vänta på obestämd tid. R, R Markdown-rendering och CodeQL
körs inte av den här testsviten.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->