# Härtung des generierten R-Lektions-HTML

Die eingecheckten `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
und `lesson_12.html` betten Bootstrap 3.3.5 und jQuery UI 1.11.4 ein (Lektionen 1–2) oder
1.13.2 (Lektionen 4, 11–12). Dies sind lokale, gezielte Hersteller-Patches, kein Upgrade einer Upstream-Bibliothek
. Vorhandene Lizenzhinweise bleiben erhalten.

Führen Sie nach dem Rendern beliebiger benachbarter `.Rmd` Dateien mit `rmarkdown::render`die folgenden Befehle aus
Führen Sie diese Befehle vom Repository-Stammverzeichnis aus (Node.js 18 oder höher):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Der Befehl verarbeitet die fünf expliziten, im Skript aufgeführten Pfade. Er erhält
Zeilenenden, Lektionsinhalte, Stile, Navigation und die eingebettete Quelldownload-
Nutzlast. Wiederholte Ausführung nimmt keine Änderungen vor. Der Befehl validiert alle Eingaben vor dem
Schreiben, weist unerwarteten Bootstrap-Code oder fehlende/doppelte UI-Patch-Muster zurück
und schlägt fehl, statt ein geändertes Hersteller-Bundle stillschweigend zu überspringen.
Wenn Rendering-Tools diese Bundles ändern, prüfen Sie den neuen Code, bevor Sie
den erwarteten Hash oder die Patch-Muster aktualisieren. Der SHA-256-Fingerabdruck von Bootstrap wird nach
Normalisierung von CRLF zu LF geprüft, sodass Zeilenenden beim Rendern und beim Checkout funktionieren.

## Richtlinie für lokale Patches

- UI-Tabs escapen umgekehrte Schrägstriche **vor** der Interpunktion. Die Gruppierung von Legacy-UI-Radiobuttons
  vergleicht DOM-Namen wörtlich, statt sie in Selektoren zu interpolieren,
  wobei der vorhandene Formular- und formularlose Geltungsbereich erhalten bleibt.
- Die Ziele von Bootstrap alert, carousel, collapse, dropdown, modal und tab verwenden
  ausschließlich selektorbasierte Suchvorgänge statt der jQuery-String-Konstruktion, die HTML interpretieren kann.
  Tabs akzeptieren weiterhin vorhandene DOM-/jQuery-Ziele.
- Tooltip-/und Popover-Viewports sowie Affix-Ziele behandeln Zeichenfolgen als Selektoren und
  behalten DOM-, jQuery- und standardmäßige window-Ziele bei. Viewport-Callbacks werden weiterhin
  einmal mit dem ursprünglichen Kontext und Argument aufgerufen; Zeichenfolgenergebnisse verwenden ebenfalls eine ausschließlich selektorbasierte
  Suche.
- Die Legacy-UI-Positionierung behandelt Zeichenfolgen- `of` Ziele als Selektoren, wie in der
  neueren gebündelten UI-Version. Beide UI-Versionen verwenden außerdem ausschließlich selektorbasierte Suchvorgänge für
  Zeichenfolgen- `within` Container und erhalten dabei Element-, window- und document-
  Container. Die Legacy-Positionierung verwendet Offsets von null für window/document
  Container und vermeidet so einen nur für Elemente geeigneten jQuery- `offset()` Aufruf für diese Objekte.
- Tooltip-Titel und Popover-Titel-/inhalte sind **ausschließlich Text**, einschließlich Werten
  aus DOM-Attributen oder Callbacks, selbst wenn `html: true` oder `data-html="true"`
  angegeben wird. Markup wird wörtlich angezeigt. Die standardmäßige Tooltip-/Popover-
  Vorlagenkonstruktion von Bootstrap bleibt erhalten; benutzerdefinierte Vorlagen gelten weiterhin als vertrauenswürdiger Code.

Dies sind zusätzliche Schutzmaßnahmen für die sieben unvollständig maskierten und dreißig
schwerwiegenden Bootstrap-Befunde zur DOM-Verarbeitung sowie zwölf mittelschwere Befunde zu
Viewport, Affix und Legacy-Positionierung. Auch die eng verwandte `within`
Container-Verarbeitung wird gehärtet. In diesen statischen Seiten wurde kein Pfad für angreifergesteuerte Eingaben
bestätigt. Die bereits abgesicherte moderne UI- `of` Verarbeitung und
die ausschließlich fragmentbasierte Standortnavigation bleiben unverändert; ihre acht Warnungen scheinen
Fehlalarme zu sein und sind kein Grund, Schutzcode zu entfernen. Das Bestehen dieser Prüfungen
belegt nicht, dass CodeQL-Warnungen behoben sind; führen Sie CodeQL erneut aus, um dies
separat zu bestätigen. Dieser Befehl verwirft keine Warnungen.

## Validierung

Die Node-Tests ohne Abhängigkeiten prüfen die Syntax des tatsächlichen Inline-JavaScript, vergleichen
Nicht-Herstellerinhalte mit Git `HEAD`und prüfen die wiederholte Anwendung sowie die Zurückweisung
unerwarteter Eingaben. Wenn Chrome oder Edge installiert ist, führen sie außerdem die **tatsächlichen
eingebetteten Hersteller-Skripte** in headless Chromium aus: gefährliche Zeichenfolgen, wörtliche
Selektor-/Radiobutton-Namen, gewöhnliche Zielnavigation, schwebendes Inhaltsverzeichnis,
Tooltip-/Popover-Textregeln, Viewport-Callbacks, Affix-Optionen, Positionierungs-
Ziele/Container und den Dateinamen der Quelldownload-/Nutzlast.

Die Tests erkennen Standardinstallationen von Windows Chrome/und Edge oder verwenden den Pfad zur ausführbaren Datei
in `R_HTML_BROWSER`. Browser-Tests werden ausdrücklich übersprungen, wenn keine gefunden wird;
ein Überspringen gilt nicht als Browser-Validierung. Browser-Testumgebungen und isolierte Profile werden
unter `.github\tests` erstellt und anschließend entfernt. Der Runner verlangt einen
innerhalb von 40 Sekunden abgeschlossenen Browserbericht und beendet nur Prozesse, die das isolierte Profil verwenden, sodass Browser-
Absturzbehandlungsprozesse im Hintergrund nicht dazu führen können, dass/der Test unbegrenzt wartet. R, das Rendern von R Markdown und CodeQL werden von dieser Testsuite
nicht
aufgerufen.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->