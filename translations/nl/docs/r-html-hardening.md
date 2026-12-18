# De HTML van gegenereerde R-lessen beveiligen

De ingecheckte `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
en `lesson_12.html` bevatten Bootstrap 3.3.5 en jQuery UI 1.11.4 (lessen 1–2) of
1.13.2 (lessen 4, 11–12). Dit zijn lokale, gerichte patches voor leverancierscode, geen
upgrade van upstreambibliotheken. Bestaande licentievermeldingen blijven behouden.

Voer na het renderen van een van de bijbehorende `.Rmd` bestanden met `rmarkdown::render`uit
voer deze opdrachten uit vanuit de hoofdmap van de repository (Node.js 18 of hoger):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

De opdracht verwerkt de vijf expliciete paden die in het script staan. De opdracht behoudt
regeleinden, lesinhoud, stijlen, navigatie en de ingesloten payload voor het downloaden van de broncode.
Herhaald uitvoeren brengt geen wijzigingen aan. De opdracht valideert alle invoer voordat er wordt geschreven,
wijst onverwachte Bootstrap-code of ontbrekende/dubbele UI-patchpatronen af,
en wordt zonder succes beëindigd in plaats van stilzwijgend een gewijzigde leveranciersbundel over te slaan.
Wanneer renderhulpmiddelen deze bundels wijzigen, controleer dan de nieuwe code voordat je de verwachte hash of patchpatronen bijwerkt.
De SHA-256-vingerafdruk van Bootstrap wordt gecontroleerd
nadat CRLF is genormaliseerd naar LF, zodat zowel regeleinden tijdens het renderen als bij het uitchecken werken.

## Beleid voor lokale patches

- UI-tabbladen escapen backslashes **vóór** leestekens. Bij het groeperen van legacy-UI-radioknoppen
  worden DOM-namen letterlijk vergeleken in plaats van ze in selectors te interpoleren,
  waarbij de bestaande scope voor formulieren en elementen buiten formulieren behouden blijft.
- Bootstrap-doelen voor alert, carousel, collapse, dropdown, modal en tab gebruiken
  opzoekacties die uitsluitend selectors gebruiken in plaats van jQuery-strings te construeren die HTML kunnen bevatten.
  Tabbladen accepteren nog steeds bestaande DOM-/en jQuery-doelen.
- Tooltip/-/popover-weergavevensters en affix-doelen behandelen tekenreeksen als selectors, met behoud van DOM-, jQuery- en standaardvensterdoelen. Viewport-callbacks worden nog steeds
  eenmaal uitgevoerd met de oorspronkelijke context en argumenten; tekenreeksresultaten worden ook uitsluitend via selectors
  opgezocht.
  Legacy-UI-positionering behandelt tekenreeks-
- doelen als selectors, overeenkomstig de `of` nieuwere gebundelde UI-versie. Beide UI-versies gebruiken ook uitsluitend selectors voor het opzoeken van
  tekenreeks-
  containers, met behoud van element-, venster- en document- `within` containers. Legacy-positionering gebruikt offsets van nul voor venster- en
  document-/containers, zodat een jQuery-aanroep die alleen voor elementen bedoeld is
  op die objecten wordt vermeden. `offset()` Tooltip-titels en popover-titels en -inhoud zijn
- uitsluitend tekst/ook voor waarden **die uit DOM-attributen of callbacks komen, zelfs wanneer**, of
  is opgegeven. Markup wordt letterlijk weergegeven. De standaardtemplateconstructie van Bootstrap voor tooltips en `html: true` popovers `data-html="true"`
  blijft behouden; aangepaste templates blijven vertrouwde code./Dit zijn diepgaande verdedigingsmaatregelen tegen de zeven bevindingen met onvolledige escaping en de dertig bevindingen met hoge ernst rond Bootstrap-DOM-verwerking, plus twaalf bevindingen met gemiddelde ernst rond
  viewports, affix en legacy-positionering. Ook de nauw verwante verwerking van

containers is beveiligd. Er is geen pad bevestigd waarlangs aanvallers invoer in deze statische pagina's kunnen beïnvloeden. De al beveiligde moderne UI-
verwerking en
locatienavigatie die alleen fragmenten gebruikt, zijn ongewijzigd; de bijbehorende acht meldingen lijken fout-positieven en vormen geen reden om beschermende code te verwijderen. Als deze controles slagen, is daarmee niet vastgesteld dat CodeQL-meldingen zijn opgelost; voer CodeQL opnieuw uit om dat `within`
afzonderlijk te bevestigen. Deze opdracht negeert geen meldingen.
Validatie `of` De Node-tests zonder afhankelijkheden controleren de syntaxis van echte inline JavaScript, vergelijken
niet-leveranciersinhoud met Git
en controleren herhaalde uitvoering en het afwijzen van onverwachte invoer. Als Chrome of Edge is geïnstalleerd, voeren de tests ook de
echte
ingesloten leveranciersscripts

## uit in headless Chromium: gevaarlijke tekenreeksen, letterlijke

selector-
radioknoppenamen, gewone doelnavigatie, zwevende inhoudsopgave, beleid voor tooltip- en `HEAD`popover-tekst, viewport-callbacks, affix-opties, positioneringsdoelen,
containers en de bestandsnaampayload voor het downloaden van de broncode. **De tests vinden standaardinstallaties van Windows Chrome en
Edge, of gebruiken het uitvoerbare bestand op het pad** in
. Browsertests worden expliciet overgeslagen als er geen browser wordt gevonden;/een overgeslagen test is geen browservalidatie. De browserharnassen en geïsoleerde profielen worden
aangemaakt onder/en daarna verwijderd. De runner vereist een
voltooid browserresultaat binnen 40 seconden en beëindigt alleen processen die het geïsoleerde profiel gebruiken, zodat achtergrondprocessen van de browser-crashhandler/de test niet eindeloos kunnen laten wachten. R, het renderen van R Markdown en CodeQL worden/niet door deze testsuite

uitgevoerd./De testsuite roept R, het renderen van R Markdown en CodeQL niet aan.
De testsuite voert deze onderdelen niet uit. `R_HTML_BROWSER`De testsuite voert R, het renderen van R Markdown en CodeQL niet uit.
De testsuite roept R, het renderen van R Markdown en CodeQL niet aan.
De testsuite voert deze niet uit. `.github\tests` De testsuite roept R, het renderen van R Markdown en CodeQL niet aan.
De testsuite voert deze onderdelen niet uit.
De testsuite roept R, het renderen van R Markdown en CodeQL niet aan./De testsuite voert deze onderdelen niet uit.
R, het renderen van R Markdown en CodeQL worden niet door deze testsuite
aangeroepen.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->