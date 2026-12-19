# Repository-Zustandsprüfung

Prüfdatum: **9. Dezember 2026**. Ursprüngliche Basis: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Spätere Korrekturen und Validierungen von Kandidaten erfolgten anhand der unten einzeln bezeichneten Branches; dies ist **keine** einheitliche, saubere Zertifizierung aller Tutorials nach den Korrekturen.

Die Prüfung folgte `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, und `TROUBLESHOOTING.md`. Beim Sparse-Checkout waren generierte `translations/` und `translated_images/`ausgeschlossen. Korrekturen betreffen nur englischsprachige Quellen; generierte Übersetzungen des Lehrplans müssen über Co-op Translator erneut synchronisiert werden. Bestehende Autor:innen, Danksagungen, Lizenzangaben und Platzhalter für Lernübungen blieben erhalten.

## 1. Zusammenfassung

**Gesamtzustand: 5/10, vorläufig.** Dies ist eine Einschätzung der Maintainer und keine statistische Qualitätsbewertung. Ausführung, technische Korrektheit, Links, Sicherheitsvalidierung und Wartungsautomatisierung erhalten jeweils 1/2: Wesentliche Verbesserungen sind verifiziert, aber keiner dieser Bereiche ist vollständig freigegeben. Die Bewertung darf nicht als Release-Freigabe verstanden werden.

Das anfängliche Ausführungsprotokoll enthält **51 Notebooks: 20 bestanden, 22 schlugen fehl und 9 waren blockiert, weil R nicht verfügbar war**. Von 42 Python-Notebooks wurden zunächst 20 erfolgreich ausgeführt; leere Übungen sind in diesen Rohzahlen enthalten. Gezielte erneute Ausführungen verifizierten anschließend korrigierte Lösungen, wiederhergestellte Starter-Strukturen, echte Flask-Vorhersagen, ONNX-Inferenz, die Quiz-Anwendung und die Docsify-Navigation. Ein bestandener leerer Starter ist lediglich ein Parser-/Smoke-Test der Ausführung, nicht die vollständige Bearbeitung der Lektion.

Neun gezielte Korrektur-PRs wurden eröffnet. GitHub meldete anschließend, dass alle neun gemergt wurden; diese Merges erfolgten außerhalb der Merge-Befehle dieser Sitzung. Alle 25 bereits zuvor offenen PRs erhielten Reviews mit Head-Guard. Zwei Runtime-Reviews wurden aktualisiert, nachdem ihre langen Ausführungen abgeschlossen waren. Die sieben ursprünglichen Issues sind mit Bewertungen und unten formulierten Kommentaren weiterhin offen.

### Die 10 wichtigsten verbleibenden Risiken und Entscheidungen

1. **Datenleck bei der Evaluation:** Klassifikationsdaten werden in der ursprünglichen Quelle vor der Aufteilung in Trainings-/und Testdaten neu abgetastet. #1069 ist die wesentliche Korrektur; die kombinierte Python-Validierung mit #1070 war erfolgreich, benötigt aber noch ein Maintainer-Review.
2. **Unvollständige sprachübergreifende Qualifizierung:** Neun R-Notebooks und neun Rmd-Quellen wurden weder ausgeführt/noch gerendert. Die Kompatibilität von R-Paketen und von R generiertem HTML kann anhand von Python-Ausführungen nicht zertifiziert werden.
3. **Veraltete Reinforcement-Learning-APIs:** #Die Gymnasium-Lösung in 1087 wird ausgeführt, aber die Migration ist weiterhin ein bestehender funktionaler PR, der geprüft werden muss. Ein stochastischer Lauf erzielte eine durchschnittliche Belohnung von 190,17; damit ist nicht nachgewiesen, dass CartPole-v1 gelöst wurde.
4. **Offener Sicherheitsrückstand:** Die Basis enthielt 26 Dependabot- und 60 Code-Scanning-Warnungen. Saubere lokale Audits ausgewählter Umgebungen schließen diese Warnungen nicht und belegen auch nicht die Sicherheit des gesamten Repositorys.
5. **Generiertes R-HTML:** 57 Code-Scanning-Warnungen betreffen generiertes R-HTML/und Vendor-Inhalte. Mit einer unterstützten R-Toolchain neu generieren und erneut scannen; gebündelte/minifizierte Bibliotheken nicht manuell bearbeiten.
6. **Externe Datenvoraussetzungen:** Lösungen zu Hotelbewertungen benötigen den separat beschafften Kaggle-Datensatz und daraus abgeleitete Dateien. Es wurden keine Voraussetzungen für Authentifizierung, Lizenzierung oder den Datensatz-Download umgangen.
7. **ARIMA-Semantik:** Stündliche/Tensor-Kompatibilität ist wiederhergestellt, aber die Korrekturen an den README-Prognosehorizont-/Achsen in #1072 sind eine separate Review-Entscheidung. Die Tabelle mit zusätzlichen Zielwerten in #1065.
8. **Verbleibende Link-Probleme:** 29 eindeutige externe Ziele lieferten zunächst den Status 404/410, und 32 konnten nicht verifiziert werden. Elf nicht mehr verfügbare R-Quiz-Endpunkte wurden ersetzt, aber die vollständige Link-Prüfung wurde nicht auf einer einzigen endgültigen kombinierten Revision erneut ausgeführt.
9. **Unvollständige automatisierte Gates:** Aktuelle Build-Workflows qualifizieren nicht bei jedem PR alle Python-/und R-Lösungen, Datensatzvoraussetzungen und Links. Das automatische Mergen im Repository ist deaktiviert und wurde nicht umgangen.
10. **Die Release-Provenienz verwendet weiterhin Vorlagenartefakte:** Die Verbindung zur SLSA-Ausgabe wurde repariert, aber der Workflow erstellt weiterhin Platzhalterartefakte. Ein Maintainer muss echte Release-Objekte auswählen oder die ungenutzte Vorlage entfernen.

### Umgebung und Abdeckung

| Bereich | Gemessenes Ergebnis |
|---|---|
| Python | Isolierte Python-3.11.14-Umgebung; Quellausführung in temporären Kopien |
| Getesteter Kern-Stack | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Weitere getestete Laufzeitumgebungen | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / Container | `Rscript` nicht verfügbar; die Linux-Engine von Docker war nicht verfügbar. Keine Aussage zu einem R-4.x- oder Devcontainer-Build |
| Quiz-Integrität | 52 englische Quiz-IDs, 156 Fragen, genau ein Lösungsschlüssel pro Frage |
| Link-Inventar | 1.409 extrahierte Link-Vorkommen; 570 eindeutige externe URLs: 509 erfolgreich, 29 mit HTTP 404/410, 32 blockiert/nicht verifiziert; vier tatsächlich fehlende interne Ziele |
| Docsify | Version 4.13.1 gerendert; Root-Sidebar mit 19 Links; Navigation der Regression-Tools-Lektion mit 15 Sidebar-Links und Quiz-IDs 9 gerendert/10 |
| Inhaltsprüfung | Gezielte technische Prüfung von Fehlern, APIs, Evaluationsreihenfolge, Prognosesemantik und Quizfragen; keine umfassende unabhängige Überprüfung jeder Prosa-Aussage, Grafik oder Autorenzuordnung |

Abhängigkeiten/Das Importinventar umfasst Python-Hilfsfunktionen und Notebook-Zellen, das Python-Anforderungsmanifest, beide npm-Manifeste/und Lockfiles sowie R-Bibliotheksdeklarationen. Die unten angegebenen Zahlen und veralteten APIs sind verlässlicher, als anzunehmen, dass jede deklarierte Abhängigkeit unabhängig fixiert oder getestet wurde.

## 2. Ergebnisse nach Lektion

Die Tabelle unterscheidet eine ausgeführte Lösung von einem Starter, der Übungen enthält. **R blockiert** bedeutet, dass weder das R-Notebook noch die entsprechende Rmd-Datei qualifiziert wurde. **N/A** bedeutet, dass es in dieser Lektion kein entsprechendes Notebook gibt, nicht, dass die Prosa unabhängig zertifiziert wurde.

Die Spalte zu fehlerhaften Links zählt eindeutige externe Ziele, die im ursprünglichen Snapshot innerhalb des jeweiligen Lektionsbaums den Status 404/410 zurückgaben. Null schließt blockierte Anfragen, Soft-404-Inhalte, allgemeine Quiz-Startseitenlinks oder fehlende interne Ziele nicht aus. Alle 26 geprüften englischen Quiz-Paare aus README-Dateien der Lektionen wurden korrigiert und anhand der aktuellen Titel in #1097.

| Lektion | Ausführungen (Python/R) | Korrektheitsprobleme / Grenzen | Veraltete APIs | Fehlerhafte Links, Basis | Maßnahme |
|---|---|---|---|---:|---|
| 1. Einführung in ML | N/A / N/A | Drei Quizkonzepte erforderten eine präzisere Formulierung; es wird nicht behauptet, dass alles maschinelle Lernen ein Gehirn simuliert | Bei der gezielten Prüfung der Prosa wurden keine festgestellt | 0 | #1104 ändert vier englische Quiz-Strings |
| 2. Geschichte des ML | N/A / N/A | Bei der gezielten Prüfung wurden keine technischen Mängel festgestellt; historische Aussagen wurden nicht umfassend anhand von Quellen überprüft | N/A | 0 | Quiz-Links korrigiert; Prüfung der Inhalte als Folgemaßnahme beibehalten |
| 3. Fairness | N/A / N/A | Ersatzlinks zu Ressourcen für verantwortungsvolle KI wurden unabhängig überprüft | Zieladressen der nicht mehr verfügbaren Ressourcen | 0 | #1046 geprüft; automatisches Mergen gemäß Repository-Richtlinie abgelehnt |
| 4. ML-Techniken | N/A / N/A | Kein gezielter Mangel festgestellt; keine vollständige Korrektheitszertifizierung | N/A | 0 | Quiz-Links korrigiert |
| 5. Regressionstools | Lösung bestanden; Smoke-Test des wiederhergestellten Starters bestanden / R blockiert | Der leere Starter muss eine Übung bleiben und darf keine kopierte Lösung enthalten | Keine, die die Python-Lösung blockieren | 1 | #1096 gemergt; R-Validierung weiterhin erforderlich |
| 6. Regressionsdaten | Python-Starter/Lösung bestanden / R blockiert | Kein neuer Ausführungsfehler festgestellt | Keine blockierende Python-API gefunden | 0 | Unterscheidung zwischen Lösungsausgabe und Anfängerübung beibehalten |
| 7. Lineare / polynomiale Regression | Python bestanden / R blockiert | Der in #1057 vorgeschlagene Ersatz verweist auf einen Abschnitt zur Log-Transformation | Ressourcenlink, keine Modell-API | 3 | Vorschlag für einen Inline-Anker zur Polynomregression gepostet; #1048 behandelt mehrere R-Links/und Bilder |
| 8. Logistische Regression | Python bestanden / R blockiert | Kein neuer Ausführungsfehler festgestellt | Das entfernte pandas-Dokumentationsziel benötigt einen passend ausgewählten Ersatz | 1 | Modellsemantik erhalten; R-/und Link-Prüfung abschließen |
| 9. UFO-Web-App | Lösung bestanden; Smoke-Test des Starters bestanden / N/A | Echte Vorhersage-/und Feature-Reihenfolge-Tests nach Korrekturen an der Validierung/und Einrichtung bestanden; keine Aussage zur Genauigkeit | Warnungen im unveränderten Trainings-Notebook bestehen fort | 0 | #1096 und #1100 gemergt |
| 10. Einführung in Klassifikation | Lösung bestanden; außerdem mit Korrekturkandidaten erneut ausgeführt / R blockiert | SMOTE muss auf die Aufteilung der ursprünglichen Daten folgen; die alte ausgeglichene CSV-Datei muss neu erstellt werden | Korrektur der Evaluationsreihenfolge, nicht nur der Syntax | 2 | #1069 geprüft; vier kombinierte Python-Lösungsläufe bestanden |
| 11. Erste Klassifikatoren | Basisversion fehlgeschlagen; Kandidatenlösung bestanden / R blockiert | Die ausdrückliche OvR-Absicht beibehalten und zugleich das veraltete Argument entfernen | Entfernt `multi_class` | 3 | #1070 + #Kombinierter Lauf mit 1069 bestanden; keine unabhängige CI für den PR-Head |
| 12. Weitere Klassifikatoren | Lösung bestanden; erneuter Lauf des Kandidaten bestanden / R blockiert | Übernimmt das Problem mit der/Evaluationsreihenfolge der Klassifikationsdaten | Keine separate blockierende API festgestellt | 2 | #1069; R- und Quelllinks müssen noch geprüft werden |
| 13. Angewandte Klassifikation | Lösung bestanden; native ONNX-Inferenz und Browser-ONNX-Inferenz bestanden / N/A | Dasselbe Bedenken hinsichtlich Datenlecks; der Inferenz-Smoke-Test ist keine Genauigkeitsvalidierung | Die vorhandene CDN-Laufzeit im Browser lud das Modell ebenfalls | 0 | #1069 geprüft; der Sojasaucen-Vektor ergab `japanese` in beiden Laufzeitumgebungen dasselbe Ergebnis |
| 14. Clustering visualisieren | Basisversion fehlgeschlagen; vollständige korrigierte Lösung bestanden / R blockiert | Korrelation auf numerische Features beschränken | `corr` gemischten Typs; seaborn `FacetGrid(size=...)` | 3 | #1098 gemergt; numerische/Diagramm-Invarianten bestanden |
| 15. K-Means | Basisversion fehlgeschlagen; vollständige korrigierte Lösung bestanden / R blockiert | Das Tester-Notebook klassifiziert fälschlicherweise ein kontinuierliches Ziel; wurde bewusst nicht umgestaltet | Positionsbasiertes seaborn `lineplot`; Prosa-Zelle als Python gekennzeichnet | 2 | #1098 gemergt; Elbow-/und Clusterprüfungen bestanden; für das Tester-Notebook ist eine Modellierungsentscheidung nötig |
| 16. Einführung in NLP | N/A / N/A | Neben Python-Paketen müssen auch NLTK-Ressourcen installiert werden | Korpus-/Ressourcenvoraussetzungen | 0 | Die Paketinstallation darf nicht mit der Korpusinstallation gleichgesetzt werden |
| 17. NLP-Aufgaben | N/A / N/A | Keine gezielte Ausführungsbehauptung zu Beispielen, die nur aus Prosa bestehen | Ziel der nicht mehr verfügbaren externen Korpus-/Ressource | 1 | Ersatz für die Ressource kuratieren |
| 18. Übersetzung / Stimmungsanalyse | In der Basisversion fehlte lokaler Text; nach Erfüllung der Voraussetzungen bestanden später alle sechs Lösungszellen / N/A | Buch gemeinfreien Ursprungs + `punkt_tab` erforderlich; der ersetzende Übersetzungsdienst gab eine Rate-Limit-Meldung zurück | Entfernt `TextBlob.translate()` in der Prosa | 0 | #1071/#1062 geprüft; Genehmigung der Abhängigkeit intern noch offen |
| 19. Hotelbewertungen 1 | Smoke-Test des Starters bestanden; Lösung wegen einer Voraussetzung blockiert / N/A | Kaggle-Datensatz erforderlich; vollständige Lösung nicht qualifiziert | Über die Datenblockade hinaus keine Schlussfolgerung zur API | 0 | #1096 gemergt; zulässigen Datensatz beschaffen und erneut ausführen |
| 20. Hotelbewertungen 2 | Smoke-Test des Starters bestanden; drei Lösungen wegen Voraussetzungen blockiert / N/A | Quelldaten/und gefilterte Hoteldaten erforderlich; Genauigkeit der Ausgabe nicht verifiziert | Über die Datenblockade hinaus keine Schlussfolgerung zur API | 0 | #1096 gemergt; nach zulässiger Datenaufbereitung alle Schritte ausführen |
| 21. Einführung in Zeitreihen | Basisversion fehlgeschlagen; vollständige korrigierte Lösung in 46,25 s bestanden / N/A | Die exakte Beibehaltung der 26.304 Eingabezeilen wurde verifiziert | Großgeschriebene Stundenfrequenz | 0 | #1101 gemergt; alle Kopien der Hilfsfunktionen berücksichtigt |
| 22. ARIMA | Basisversion fehlgeschlagen; vollständige Kompatibilitätslösung in 581,67 s bestanden / N/A | Prognosehorizont-/Prosa-/Achsenproblem besteht separat fort; der gemeldete MAPE-Wert ist laufabhängig | `H` Frequenz, entfernt `as_matrix` | 0 | #1101 gemergt; #1072 geprüft, #1065 fordert Änderungen |
| 23. SVR | Basisversion fehlgeschlagen; Lösung in 45,81 s bestanden / N/A | Das Notebook beendet sich absichtlich bei `x_train, y_train = None`; kein Fehler einer vollständig ausgearbeiteten Lösung | Entfernt `as_matrix`, Standardwerte für Stundenfrequenz | 0 | #1101 gemergt; Warnung zu Feature-Namen besteht fort |
| 24. Q-Learning | Basisversion fehlgeschlagen; beide Kandidatenlösungen bestanden / N/A | Hauptlauf 78,5 s, Aufgabe 156,9 s; stochastische Laufzeiten und Ausgaben sind nicht deterministisch garantiert | Entfernt `np.float`; README-Einrückung | 0 | #1088 mit Nachweis des abschließenden vollständigen Laufs geprüft |
| 25. Gym | Basisversion fehlgeschlagen; vollständige Kandidatenlösung in 1.207,9 s bestanden / N/A | 100.000 Trainingsdurchläufe; mittlere Evaluierungsbelohnung 190,17/100 Durchläufe; keine Behauptung, die Aufgabe sei gelöst | Gym zu Gymnasium; reset-/step-/und render-APIs | 1 | #1087 geprüft; Zusammenführung von #1082; Desktop-Benutzeroberfläche nicht geprüft |
| 26. Anwendungen in der Praxis | N/A / N/A | Kein gezielter technischer Mangel festgestellt | Ressourcen für nicht mehr verfügbare Bereitstellungs-/und Segmentierungsfunktionen | 2 | Quiz-Links korrigiert; Kuratierung der Ressourcen steht noch aus |
| Zusätzlicher Debugging-Nachtrag | N/A / N/A | Kein definiertes englisches Quiz-Paar; keine sachfremden Bewertungs-IDs erfinden oder wiederverwenden | N/A | 0 | Verantwortliche für den Lehrplan müssen entscheiden, ob dies eine bewertete Lektion oder ein unbewerteter Nachtrag sein soll |
| Ergänzung: PyTorch-Grundlagen | Vollständiges Notebook in 18,6 s erfolgreich ausgeführt / N/A | Die Ausführung ist keine vollständige pädagogische/Inhaltszertifizierung | Keine blockierende API in der getesteten PyTorch-Version | Siehe Gesamtübersicht | Getrennt von den 26 klassischen ML-Bewertungen belassen |

Alle 27 README-Dateien der Lektionen/enthielten Zuweisungs-/Herausforderungs-/oder Wissensüberprüfungsmarker. Diese strukturelle Prüfung belegt weder die Qualität noch die Vollständigkeit jeder Übung. Die Navigation auf oberster Ebene führt 25 nummerierte Lektionen und zwei Ergänzungen auf, während das Repository 26 bewertete Lektionen beschreibt; diese Darstellung sollte ohne Änderung der Autorenangaben oder Erfindung von Bewertungen klargestellt werden.

### Anwendungsprüfungen

Die Flask-Reparatur umfasst zehn gezielte Tests, die ein Modell aus dem tatsächlichen Lösungs-Notebook in einem temporären Datenverzeichnis trainieren. Sie decken gültige/neu angeordnete/Dezimalmerkmale, exakte Kardinalität, fehlende/zusätzliche/doppelte/nicht numerische/nicht endliche/oder außerhalb des Wertebereichs liegende Eingaben, einschließlich der Grenzen, den Modellpfad aus einem fremden Arbeitsverzeichnis, Hinweise bei fehlendem Modell sowie einen direkten Start ohne Debug-Modus ab. Das alte versionierte Pickle wurde weder ersetzt noch als portables Modell dargestellt.

Das ONNX-Modell für die angewandte Klassifikation wurde in ONNX Runtime 1.32.0 geladen und gab `thai` bei einem Smoke-Test mit einem Float32-Nullvektor der Form `(1, 380)`zurück. Auch die echte Browseranwendung lud ihre CDN-Laufzeitumgebung/Modell: Bei Auswahl von Sojasauce wurde `japanese`zurückgegeben, was mit der nativen Inferenz bei gesetztem Merkmal 327 übereinstimmt. Bei leerer Auswahl erschien die erwartete Validierungsmeldung; es wurden keine Inferenzfehler erfasst. Dies sind Smoke-Tests für Laden,/Eingabe,/Ausgabe und Benutzeroberfläche, keine Validierung der Genauigkeit oder aller Eingabekombinationen.

## 3. Triage der Issues

Alle sieben offenen Issues wurden abgerufen, einschließlich `gh issue list --state open --limit 500` sowie strukturierter Felder. Alle sieben sind im jeweils relevanten ursprünglichen Stand gültig; keines wurde stillschweigend als veraltet geschlossen oder allein deshalb als behoben bezeichnet, weil ein möglicher PR existiert.

Die folgenden Kommentare sind Entwürfe und wurden nicht als Issue-Kommentare veröffentlicht. Labels sind Empfehlungen und keine Behauptung, dass sie angewendet wurden. In diese öffentlichen Issue-Kommentare gehören keine Informationen zu Sicherheitslücken.

| # | Titel | Kategorie | Reproduktions- / status | Empfohlene Maßnahme |
|---|---|---|---|---|
| #1084 | Link zum Aufgabendatensatz ist defekt (Poetic license / Emily Dickinson) | Defekter Link / Datenvoraussetzung | Gültig; der Ersatz-Endpunkt von PoetryDB lieferte 446 Gedichtdatensätze und der lokale Sentiment-Smoke-Test war erfolgreich | Link #1085; Prüfung durch Maintainer, anschließend nach dem Merge schließen/bestätigt |
| #1081 | 8-Reinforcement/2-Gym veraltet | Fehler / Abhängigkeit | Gültiger Fehler in der alten API; #der mögliche Fix für 1087 wird vollständig ausgeführt | Zusammenführen #1087/#1082; Migration nicht automatisch zusammenführen |
| #1063 | 7-TimeSeries/2-ARIMA-Fehler | Inhalt / Korrektheit der Prognose | Gültiger Horizont-/Plot-Fehler, unabhängig von der reparierten pandas-Kompatibilität | Prüfen #1072 bevorzugen gegenüber #1065; offen lassen, bis die semantische Korrektur verifiziert ist |
| #1061 | translate-Funktion in textblob nicht gefunden | Fehler / entfernte API | Mit aktuellem TextBlob gültig; der vorgeschlagene Ersatz wurde durch Ratenbegrenzung blockiert | Zusammenführen #1071/#1062; Entscheidung zur Abhängigkeit bleibt intern |
| #1059 | multi_class im Tutorial verwendet, seit sklearn 1.5 veraltet | Fehler / entfernte API | Aktuelle Lösung schlug fehl; expliziter OvR-Kandidat war erfolgreich | Prüfen #1070 mit #1069 bevorzugen gegenüber #1060 |
| #1056 | Link zum Polynomregressionsbeispiel veraltet | Defekter Link | Gültig; die vorgeschlagene neue Seite funktioniert, aber der Unterabschnitt ist falsch | Inline-Vorschlag anwenden auf #1057; geeignete kleine Dokumentationsaufgabe, bereits mit aktivem PR |
| #1055 | SMOTE vor train_test_split verfälscht die Auswertung | Inhalt / Korrektheit der Auswertung | Gültig; synthetische Stichproben dürfen nicht in die Testverteilung gelangen | Prüfen #1069, Daten neu erzeugen und Metriken prüfen; keine gute Modellierungsänderung für ein Good First Issue |

**Entwurf für #1084:** „Vielen Dank für den Hinweis. Der Korpus-Link der Aufgabe muss ersetzt werden. Ich habe den in #1085 vorgeschlagenen PoetryDB-Endpunkt geprüft: Das JSON enthält Titel und Gedichtzeilen, und das gespeicherte Beispiel zur TextBlob-Stimmungsanalyse/wird ausgeführt. Bitte prüfen Sie diesen gezielten Ersatz; dieses Issue sollte offen bleiben, bis die Aufgabenaktualisierung zusammengeführt und bestätigt wurde.“

**Entwurf für #1081:** „Mit den aktuellen Abhängigkeiten bestätigt. Die vollständige Lösung in #1087 wird jetzt mit Gymnasium ausgeführt, einschließlich der 100.000 Trainings-Episoden und der GIF-Ausgabe in einer Umgebung ohne Headless-Desktop. Dies bestätigt die Ausführung, nicht den Erfolg beim Lösen der Aufgabe oder die Darstellung auf einem Desktop. Bitte führen Sie die überlappenden Änderungen aus #1082 zusammen und schließen Sie dieses Issue erst, nachdem die Migration geprüft und zusammengeführt wurde.“

**Entwurf für #1063:** „Bestätigt. Die Kompatibilitätskorrekturen in #1101 beheben nicht von selbst die Semantik des Prognoseziels und der Diagramme in der README. #1072 berücksichtigt diese Punkte; #1065 fügt stattdessen ein zusätzliches Ziel für einen Prognosehorizont von drei Schritten hinzu. Bitte überprüfen Sie die Horizonte 1 und 3 und sorgen Sie dafür, dass README und Lösung übereinstimmen, bevor Sie dieses Issue schließen.“

**Entwurf für #1061:** „Bestätigt: Aktuelles TextBlob stellt translate nicht mehr bereit(). #1071 bietet eine separate Übersetzungsabhängigkeit, während #1062 den alten Aufruf nicht ausführbar macht. Die Anfrage an den Live-Ersatz wurde während der Prüfung durch eine Ratenbegrenzung blockiert; daher wird nicht behauptet, dass sie vollständig qualifiziert ist. Bitte legen Sie vor dem Schließen fest, welcher unterstützte optionale Dienst verwendet werden soll.“

**Entwurf für #1059:** „In der aktuellen scikit-learn-Umgebung bestätigt. Mit #1070 und der separaten Korrektur der Auswertungsreihenfolge in #1069 werden alle vier Python-Klassifikationslösungen ausgeführt. Dies belegt die Ausführung mit dem kombinierten Patch, nicht mit unabhängigem CI auf den PR-Ständen. Bitte prüfen Sie die explizite Änderung zu OneVsRestClassifier, statt den veralteten Hauptaufruf beizubehalten.“

**Entwurf für #1056:** „Bestätigt. Die vorgeschlagene Ersatzseite in #1057 existiert, aber ihr Abschnitt verweist auf logarithmische Transformation statt auf Polynom-Beispiele. Ein Inline-Vorschlag verweist jetzt auf den aktuellen Abschnitt mit Polynomregressionsbeispielen. Bitte übernehmen Sie diese gezielte Korrektur und synchronisieren Sie die generierten Übersetzungen erneut aus dem Englischen.“

**Entwurf für #1055:** „Bestätigt. Eine Aufteilung nach dem Resampling beeinträchtigt die Auswertungsverteilung. #1069 verschiebt das Resampling auf die Trainingsdaten; alle vier Python-Lösungsnotebooks werden damit und mit #1070 ausgeführt. Bitte erzeugen Sie die ursprüngliche, unausgewogene bereinigte CSV-Datei neu, statt ein bereits ausgeglichenes Artefakt wiederzuverwenden, und prüfen Sie die resultierenden Metriken auf den zurückgehaltenen Daten, bevor Sie dieses Issue schließen.“

## 4. Prüfung der Pull Requests

Die ursprüngliche Übersicht verwendete `gh pr list --state open --limit 200`. Alle 25 bestehenden PRs wurden hinsichtlich Umfang, Head-Revision, Prüfungen, CLA, Konflikten,/Merge-Status, generierten Übersetzungen und Alter geprüft. Reviews wurden nur veröffentlicht, nachdem bestätigt worden war, dass der PR am geprüften Stand noch offen war; für den falschen Polynom-Link wurde tatsächlich ein Inline-Vorschlag auf GitHub eingereicht.

Die CI-Spalte unten enthält die Prüfungen, die GitHub im erfassten Snapshot meldete. Eine erfolgreiche CLA- oder CodeQL-Prüfung bedeutet nicht, dass ein Notebook ausgeführt wurde. Die ursprünglichen Merge-Metadaten meldeten „mergeable“, aber durch erforderliche/Reviews blockiert; spätere Listenabfragen gaben gelegentlich `UNKNOWN`zurück, was nicht belegt, dass ein Konflikt oder eine Review-Sperre verschwunden ist.

Alter und Inaktivität sind UTC-Kalendertage bis zum 9. Dezember 2026, berechnet anhand der Erstellungs-/und Aktualisierungszeiten, die vor Veröffentlichung dieser Reviews erfasst wurden. Es handelt sich weder um verstrichene Stunden noch um einen Grund, eine ansonsten gültige Korrektur automatisch zu schließen.

<!-- PR_TABLE -->

| # | Titel | Alter / Tage inaktiv | CI-Snapshot | Risiko | Entscheidung / tatsächliches Review |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] np.float und Einrückungsfehler in 1-QLearning beheben | 8 / 8 | Lizenz/cla: SUCCESS | Funktionale Änderung an der Lektion | Vollständiger Kandidat erfolgreich; menschliche Prüfung; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Lektion 2-Gym von altem Gym auf Gymnasium migrieren | 8 / 8 | Lizenz/cla: SUCCESS | Funktionale Migration; nicht deterministisches Lernen | Vollständiger Kandidat erfolgreich; zusammenführen mit #1082; menschliche Prüfung; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Stündliches Laden von Daten mit pandas 3 korrigieren | 8 / 8 | Lizenz/cla: SUCCESS | Teilweise Kompatibilitätsabdeckung | Schließen empfohlen; überholt durch den gemergten #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Herunterladbaren Gedichtkorpus für die NLP-Sentiment-Aufgabe wiederherstellen | 13 / 13 | Lizenz/cla: SUCCESS | Kleine Änderung an Datensatz-Dokumentation | Endpunkt/und lokales Sentiment geprüft; Entscheidung durch Maintainer; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Code in der Clustering-README aktualisieren | 19 / 19 | Lizenz/cla: SUCCESS | Gemischter Workflow-Umfang; ungültiges Notebook | Änderungen angefordert; aufteilen/und überholte Änderungen entfernen; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Gym-Beispiele auf Gymnasium migrieren | 31 / 18 | Lizenz/cla: QUEUED | Überlappende funktionale Migration | Zusammenführen mit #1087; abweichender Stand nicht ausgeführt; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | Wartungsaufgabe(i18n): Übersetzungen mit den neuesten Quelltextänderungen synchronisieren | 33 / 32 | Analysieren (Aktionen): SUCCESS; Analysieren (javascript-typescript): SUCCESS; Analysieren (python): SUCCESS; Lizenz/cla: QUEUED; CodeQL: SUCCESS | Generierte Übersetzungen; Änderungen außerhalb des Umfangs | Prüfung durch Übersetzungs-Maintainer; nicht automatisch zusammenführen; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] ARIMA-Prognoseziele und Diagrammachsen korrigieren | 33 / 0 | Analysieren (Aktionen): SUCCESS; Analysieren (javascript-typescript): SUCCESS; Analysieren (python): SUCCESS; CodeQL: SUCCESS; Lizenz/cla: SUCCESS | Korrektheit der Prognose | Validierung des vorgeschlagenen Horizonts/und Diagramms; menschliche Prüfung; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Entfernte TextBlob-Übersetzungs-API ersetzen | 33 / 0 | Analysieren (Aktionen): SUCCESS; Analysieren (javascript-typescript): SUCCESS; Analysieren (python): SUCCESS; CodeQL: SUCCESS; Lizenz/cla: SUCCESS | Neuer Dienst/Abhängigkeit; Laufzeit-Ratenbegrenzung | Vorgeschlagene Änderungen; interne Entscheidung zur Abhängigkeit ausstehend; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Veralteten LogisticRegression- multi_class Parameter ersetzen | 33 / 0 | Analysieren (Aktionen): SUCCESS; Analysieren (javascript-typescript): SUCCESS; Analysieren (python): SUCCESS; CodeQL: SUCCESS; Lizenz/cla: SUCCESS | Entfernte API; OvR-Semantik beibehalten | Kombinierte Python-Ausführungen erfolgreich; menschliche Prüfung; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] SMOTE erst nach der Aufteilung in Trainings- und Testdaten anwenden | 33 / 0 | Analysieren (Aktionen): SUCCESS; Analysieren (javascript-typescript): SUCCESS; Analysieren (python): SUCCESS; CodeQL: SUCCESS; Lizenz/cla: SUCCESS | Datenleck in der Auswertung / Metriken | Kombinierte Python-Ausführungen erfolgreich; menschliche/Prüfung; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Ausgabetabelle und Diagramme der ARIMA-Lektion korrigieren | 33 / 33 | Lizenz/cla: SUCCESS | Falsches viertes Ziel | Änderungen angefordert; bevorzugen #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] TextBlob-translate-Beispiel in 3-Translation-Sentiment korrigieren | 35 / 33 | Lizenz/cla: SUCCESS | Übung bleibt nicht ausführbar | Unterstützten Ansatz zusammenführen mit #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Fehler beheben: multi_class veralteter Parameter | 38 / 32 | Lizenz/cla: SUCCESS | Veralteter Hauptaufruf bleibt erhalten | Änderungen angefordert; bevorzugen #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Defekten Link zu Polynomregressionsbeispielen korrigieren (#1056) | 41 / 33 | Lizenz/cla: SUCCESS | Falscher Ziel-Unterabschnitt | Änderungen angefordert; Inline-Ersatz veröffentlicht; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | Lizenz/cla: QUEUED | Nicht integriertes, sachfremdes Projekt auf oberster Ebene | Schließen oder einen separat abgegrenzten Vorschlag empfehlen; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Leeres Notebook durch Wiederherstellung einer gültigen JSON-Struktur korrigieren (#1010) | 62 / 33 | Lizenz/cla: QUEUED | Ausgearbeitete Lösung ersetzt die Lernendenübung | Schließen empfohlen; überholt durch #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Defekte Bildpfade und Links in den R-Lösungsnotebooks korrigieren | 63 / 33 | Lizenz/cla: SUCCESS | Dokumentationslinks in den R-Quellen | Rebase vorgeschlagen; R-Rendering nicht verfügbar; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Link zu den STAT-501-Beispielen zur Polynomregression auf die aktuelle Seite verweisen lassen | 72 / 33 | Lizenz/cla: SUCCESS | Generierte Übersetzungen; falscher Unterabschnitt | Änderungen angefordert; englische Korrektur zusammenführen; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Veralteten Microsoft-Link zu Responsible AI ersetzen | 72 / 26 | Lizenz/cla: SUCCESS | Triviale Änderung eines Ressourcenlinks | Geschütztes automatisches Zusammenführen abgelehnt; Entscheidung durch Maintainer; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | Veraltete pandas- as_matrix Verwendung korrigieren | 88 / 33 | Lizenz/cla: SUCCESS | Teilweise/doppelte Hilfsfunktionsänderung | Schließen empfohlen; überholt durch #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] README um einen Schnellstart für GitHub Codespaces und eine Roadmap für Lehrplanpfade ergänzen | 88 / 33 | Lizenz/CLA: ERFOLGREICH | Umfangreiche Ergänzung der Einrichtung/der Roadmap | Vorgeschlagene Aufteilung/Klarstellung der Anforderungen; Prüfung durch Verantwortliche; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | Korrektur(Dokumentation): Textformatierung im Notebook „2-Regression tools“ aktualisieren | 90 / 33 | Lizenz/CLA: AUSSTEHEND | Ausgearbeitetes Beispiel ersetzt den Einstieg | Schließung empfohlen; ersetzt durch #1096; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Ersetzen as_matrix() durch to_numpy() für Arrays | 121 / 33 | Lizenz/CLA: ERFOLGREICH | Duplizierte Änderung an zentraler Hilfsfunktion | Schließung empfohlen; ersetzt durch #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Ersetzen as_matrix() durch to_numpy() aus Kompatibilitätsgründen | 121 / 33 | Lizenz/CLA: ERFOLGREICH | Nur eine lokale Hilfsfunktion | Schließung empfohlen; ersetzt durch #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Merge-Aktionen

Der einzige Merge-Versuch war eingeschränkt `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, nachdem der begrenzte Umfang und die Ersetzungen geprüft worden waren. GitHub lehnte ihn ab, weil Auto-Merge für dieses Repository nicht aktiviert ist. Es folgten weder ein sofortiger Merge noch eine alternative Merge-API, ein Force-Push oder eine Umgehung des Schutzes.

In dieser Sitzung wurden keine Migration auf eine Hauptversion, Workflow-Änderung, automatisch generierte Übersetzungs-PR oder wesentliche Modellierungsänderung zusammengeführt. GitHub meldete später Merges neu geöffneter Korrektur-PRs; ihr aktueller Status ist unten aufgeführt, ohne diese externen Merge-Aktionen dieser Prüfung zuzuschreiben.

## 5. Sicherheitsbefunde und Einschränkungen

Vertrauliche Scanner-Einträge und Recherchen zur Anwendbarkeit wurden in privaten Sitzungsartefakten aufbewahrt. In öffentlichen Issues wurden keine Schwachstellendetails veröffentlicht. Der private, auf MSRC ausgerichtete Triage-Entwurf ist **keine** eingereichte Sicherheitsmeldung und behauptet nicht, dass Scanner-Befunde als ausnutzbare Schwachstellen bestätigt wurden.

Der Ausgangsstand wies **26 offene Dependabot-Warnungen** (3 kritisch, 8 hoch, 13 mittel, 2 niedrig), **60 offene Code-Scanning-Warnungen** (43 hoch, 17 mittel), und in der erfassten API-Antwort wurden keine Einträge für Secret-Scanning-Warnungen zurückgegeben. Die Anzahlen verschiedener Scanner überschneiden sich und dürfen nicht zu einer Anzahl eindeutiger ausnutzbarer Schwachstellen addiert werden. Eine leere Secret-Scanning-Antwort beweist nicht, dass in der Historie keine Secrets vorhanden sind.

| Schweregrad | Bereich | Befund / Belegstatus | Korrektur oder nächste Maßnahme | PR |
|---|---|---|---|---|
| KRITISCH / HOCH / MITTEL / NIEDRIG, vom Scanner zugewiesen | Abhängigkeitswarnungen | 26 Warnungen im Ausgangsstand; Betroffenheit und Behebung repositoryweit nicht festgestellt | Zusammengeführte Abhängigkeitsgraphen erneut scannen; verbleibende manifestbezogene Warnungen vertraulich triagieren | #1102 ersetzt den Quiz-Abhängigkeitsgraphen, nicht alle Repository-Abhängigkeiten |
| HOCH / MITTEL, vom Scanner zugewiesen | Code-Scanning | 60 Warnungen im Ausgangsstand; 57 betreffen generiertes R-HTML/Vendor-Inhalte | Mit einer unterstützten R-Toolchain neu generieren und erneut scannen; verbleibende First-Party-Einträge vertraulich prüfen | Keine pauschale Zurückweisung oder manuelle Änderung minifizierter Bibliotheken |
| Befund des Abhängigkeitsaudits, keine Behauptung einer Ausnutzbarkeit | npm-Abhängigkeitsgraph des Quiz | Ursprüngliches Audit: 41 Befunde; neuer gesperrter Graph: keine gemeldet | Saubere Installation, Build, Linting, gezielte Tests und vollständige Browserprüfung erfolgreich | #1102 |
| Härtung mit niedriger Priorität | Token-Berechtigungsbereiche des bestehenden Workflows | Die Sperre des/SLSA-Builds hatte keine ausdrücklich festgelegten Mindestberechtigungen | Issue-Sperrjob auf Schreibzugriff für Issues beschränkt; Standardberechtigung des Builds auf schreibgeschützt gesetzt; bestehende Provenance-Berechtigungen beibehalten | #1103 |
| Korrektheit mit niedriger Priorität / Integrität | Ausgabe des Provenance-Workflows | Der Hash-Schritt gab einen anderen Schlüssel aus als der Workflow-Ausgabeverbraucher erwartete | Den ausgegebenen `digests` Schlüssel verbinden und tatsächliche Datei-Hashes überprüfen | #1103; für tatsächliche Release-Artefakte ist noch eine Entscheidung erforderlich |
| Härtung; kein Remote-Exploit nachgewiesen | Lokales Flask-Tutorial | Eingaben/Einrichtung/und Debug-Verhalten waren fragil; beobachtet wurde nur das Laden eines vertrauenswürdigen lokalen Modells | Benannte, endliche/Merkmale mit Bereichsprüfung, explizite Fehler, deterministischer Modellpfad und Start ohne Debug-Modus | #1100 |
| Anwendbarkeit nicht bestätigt | Optionale Abhängigkeit nur zur Validierung | Der offene Versionsbereich einer älteren Sicherheitsmeldung führte zu einem zusätzlichen Hinweis; eine Bösartigkeit späterer Versionen wurde nicht festgestellt | Ergänzung entfernt, ohne die Sicherheitsmeldung zu unterdrücken; Audit der wiederhergestellten Umgebung meldet null; vertrauliche Nachverfolgung beibehalten | Durch dieses Experiment wurde bei dieser Prüfung keine neue Abhängigkeit hinzugefügt |
| Nicht verifiziert | PDF-Tooling des Stammverzeichnisses | Das npm-Audit im Stammverzeichnis scheiterte mit „must provide string spec“ sowohl über die konfigurierten als auch über direkte Registry-Versuche | Reparieren/das Audit-Tooling/separat reproduzieren; kein erfolgreiches Ergebnis | Nachverfolgung durch Maintainer |

Alle fünf geprüften aktuellen Workflows verwendeten bereits Action-Referenzen mit Commit-SHA. Es wurde weder `pull_request_target` eine Verwendung noch eine direkte Interpolation nicht vertrauenswürdiger Event-Ausdrücke in Shell-Befehle im Rahmen der begrenzten Quellcodeprüfung festgestellt. Dies ist keine umfassende Zusicherung für künftige Workflow-Änderungen oder interne Abläufe von Drittanbieter-Actions.

Die abschließenden isolierten Umgebungsberichte `pip-audit` weisen null bekannte Schwachstellen aus **nach Entfernung der optionalen Abhängigkeit, die nur zur Validierung diente**. Dies beweist weder, dass frühere Ausführungen sicher waren, noch belegt es die Herkunft von Artefakten, prüft alle möglichen Installationen durch Lernende oder ersetzt die Triage von GitHub-Warnungen. Vor weiteren Arbeiten mit nicht vertrauenswürdigen Abhängigkeiten sind entbehrliche Validierungsumgebungen neu zu erstellen.

### Zusammenfassung der Sicherheitsprüfung

Die unten bestätigte Härtungsbeobachtung hat niedrige Kritikalität; es handelt sich nicht um eine neu nachgewiesene ausnutzbare Schwachstelle. Reine Scanner-Einträge bleiben von dieser quelltextbasierten Beobachtung getrennt.

| # | Schweregrad | Datei | Zeilen | Schwachstelle | Vertrauen |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ NIEDRIG | `.github/workflows/lock.yml` | 10–11, festgelegter Geltungsbereich | Ausdrückliche Mindestberechtigung für Token fehlte; korrigiert | 10/10 für die Konfigurationsbeobachtung |

Der Maintainer wählte während der Prüfung „Alle Probleme beheben“. Die oben beschriebenen, klar abgegrenzten Korrekturen wurden umgesetzt; die ungeklärte Anwendbarkeit der Scanner-Befunde, die R-Neugenerierung und die Qualifizierung der Umgebung bleiben ausdrücklich offen, statt als behobene Schwachstellen dargestellt zu werden.

## 6. Korrektur-PRs eröffnet

Jede Korrektur verwendet einen eigenen Branch/und behält die vollständige Übersetzungsvorlage des Repositorys für PRs mit N/A-Kontext bei. Die englische Quiz-Quelldatei unter `quiz-app/src/assets/translations/en.json` ist keine generierte Übersetzung im Stammverzeichnis. Nicht-englische Quiz-Quelldateien wurden nicht bearbeitet.

Die unten aufgeführten Status sind Momentaufnahmen und keine Zusagen für den künftigen Status. Alle Belege und verbleibenden Einschränkungen sind im Text der jeweiligen PR enthalten; der Bericht sollte aktualisiert werden, statt jede spätere Änderung am Repository stillschweigend als Teil dieser Prüfung zu behandeln.

<!-- FIX_PR_TABLE -->

| PR | Thema | Aktueller Status | Validierung |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Vier gültige leere Starter-Notebooks wiederhergestellt | ZUSAMMENGEFÜHRT | Vier nbformat-/Link-/Smoke-Tests mit nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | 26 englische README-Quizpaare verlinkt | ZUSAMMENGEFÜHRT | 52 aktuelle Titel/IDs; exakte inhaltsbasierte Zulassungsliste |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kompatibilität von Clustering mit pandas/und seaborn | ZUSAMMENGEFÜHRT | Zwei vollständige Lösungen plus Diagramm/Cluster-Invarianten |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Veraltete Quizlinks in englischen R-Quellen repariert | ZUSAMMENGEFÜHRT | 14 Dateien / 22 Ersetzungen; 11 aktuelle Endpunkttitel |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask-Vorhersageeingaben und lokale Einrichtung | ZUSAMMENGEFÜHRT | 10 Regressionstests mit tatsächlichem Modell |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Zeitreihen-Hilfsfunktionen/Loader-Kompatibilität | ZUSAMMENGEFÜHRT | Fünf Hilfsfunktionen, drei gezielte Tests, drei vollständige Lösungen |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Vue-Quiz/Laufzeit/Build-Ausrichtung | ZUSAMMENGEFÜHRT | Saubere Installation, Audit, Tests/Linting/Build und vollständige DOM-Prüfung |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Workflow-Berechtigungen und Provenance-Ausgabe | ZUSAMMENGEFÜHRT | Tatsächliche Bash-Hash-Pipeline und YAML-/Pinning-Invarianten |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Korrektheit der englischen Einstiegsquizze | ZUSAMMENGEFÜHRT | Nur vier Zeichenfolgen; Quiz-Integrität/Linting/Build |

Wichtige Prüfergebnisse:

- Vier leere Starter-Dateien mit null Byte wurden in gültige, leere Notebooks im Format 4 umgewandelt. Alle vier bestanden die Smoke-Tests mit nbformat und nbconvert; vollständige Lösungen oder externe Datensätze wurden nicht in die Übungen kopiert.
- Alle 52 geprüften englischen Quiz-Endpunkte im README gaben HTTP 200 zurück **und den erwarteten Quiz-H1-Titel**, und nicht lediglich ein SPA-Fallback. Die Nacharbeit an den R-Quellen korrigierte 22 Ersetzungen in 14 Dateien und prüfte alle 11 unterschiedlichen Endpunkttitel; sie behauptete nicht, dass R ausgeführt wurde.
- Beide Clustering-Lösungen wurden nach Korrekturen für numerische Korrelation, modernes seaborn und Zelltypen ausgeführt. Zehn nicht zunehmende Elbow-Werte und die vollständige Zuordnung zu drei Clustern wurden geprüft.
- Alle fünf Zeitreihen-Loader-/Hilfsfunktionen behielten exakte Stundenwerte und Tensor-Invarianten bei, einschließlich mehrerer Horizonte. Die drei vollständigen Lösungen bestanden; bestehende Einschränkungen des Warnungsfilters für Feature-Namen und/Kovarianz/sind dokumentiert in #1101.
- Die abschließende Produktions-DOM-Prüfung der Quizze umfasste alle 52 englischen Quizze, 156 Klicks auf richtige Antworten, 52 Prüfungen des Feedbacks für falsche Antworten, je ein Quiz in sieben Gebietsschemata, Zurücksetzen von Routen, direkte Initialisierung des französischen Gebietsschemas, Fallback auf geerbte Gebietsschema-Schlüssel und Darstellung unbekannter Routen. Auch bei der Bereitstellung in einem Unterverzeichnis wurde französischer Inhalt mit der korrekten Router-/Asset-Basis dargestellt.
- Die spätere Korrektur der Quiz-Korrektheit mit vier Zeichenfolgen bestand die Integritätstests, das Linting und den Build. Es darf nicht fälschlich behauptet werden, die vorherige Browserprüfung mit 52 Quizzen sei nach diesen späteren Textänderungen ausgeführt worden.

## 7. Entscheidungen und Nachverfolgung durch menschliche Maintainer

Diese Prüfung schloss Issues nicht stillschweigend, löschte keine Branches anderer Mitwirkender und änderte weder Urheberschaft/noch Lizenzierung oder generierte Übersetzungen manuell. Die verbleibenden Punkte sind tatsächliche Einschränkungen bei Validierung/und Zuständigkeit; sie besagen nicht, dass eine fehlende Voraussetzung zwangsläufig ein Codefehler ist.

Die nächste Qualifizierung sollte nach Umsetzung der geprüften Korrekturen auf einem gemeinsamen Revisionsstand erfolgen. Keine neue Gesamtbewertung, bei der alles erfolgreich ist, durch Addition von Durchläufen verschiedener Branches, Umgebungen, Datensätze und Ausführungsrichtlinien berechnen.

| Entscheidung / Aufgabe | Erforderliches Ergebnis |
|---|---|
| Klassifikationsmodellierung | Prüfen #1069/#1070 gemeinsam; unausgewogene Quelldatei im CSV-Format neu generieren, Python und R erneut ausführen und Metriken für zurückgehaltene Daten bewerten |
| ARIMA-Semantik | Prüfen #1072 nach #1101; Horizonte 1/und 3 sowie Diagramme testen; die falsche Alternative mit zusätzlichem Ziel erst nach Einigung schließen |
| Migration der Reinforcement-Übung | Zusammenführen #1087/#1082, Desktop-Darstellung prüfen, nichtdeterministische Lernleistung dokumentieren; #1088 separat erwägen |
| Übersetzungsübung | Unterstützten optionalen Dienst/nach vertraulicher Prüfung der Abhängigkeit und Behandlung von Ratenbegrenzungen auswählen; zusammenführen #1071/#1062 |
| R-Toolchain | R 4.x, CRAN-Pakete und einen R-Jupyter-Kernel bereitstellen; neun R-Notebooks ausführen und alle neun Rmd-Quellen rendern |
| Generiertes R-HTML | Neu generieren und erneut scannen; Belege zur Scanner-Anwendbarkeit vertraulich aufbewahren |
| Hoteldatensätze | Daten gemäß ihren Nutzungsbedingungen beschaffen, erforderliche gefilterte Dateien generieren und anschließend alle Schritte der Hotelbewertung ausführen |
| Fehlende interne/Ressourcenlinks | Prüfen #1048, #die Inline-Korrektur von 1057 anwenden und die übrigen externen Ressourcen aus dem Anhang kuratieren |
| Struktur der Bewertung | Entscheiden, ob Debugging bewertet wird; 25 nummerierte Lektionen plus Postscripts mit der Darstellung von 26 Bewertungen abgleichen; lokalisierte Quizquellen bewusst synchronisieren |
| Release-/PDF-Tooling | SLSA-Platzhalter für Artefakte durch echte Artefakte ersetzen oder die ungenutzte Vorlage entfernen; PDF-Build im Stammverzeichnis/vor der Behauptung, es werde unterstützt, erneut prüfen |
| Merge-Richtlinie | Das aktuelle Verbot beibehalten oder Auto-Merge ausdrücklich über die übliche Repository-Richtlinie aktivieren; niemals die Richtlinie umgehen |
| Vollständigkeit der Inhalte | Unabhängige Diagramm-/Texte/sowie die Prüfung der Verfügbarkeit von Python und R abschließen; strukturelle Markerprüfungen und Ausführung zertifizieren nicht jede Erklärung/Vollständigkeit der Inhalte |

### Vorgeschlagene CI, nicht implementiert oder zusammengeführt

Einen separaten PR vorschlagen/für einen wöchentlichen Qualifizierungs-Workflow auf `pull_request` und einen wöchentlichen Zeitplan mit standardmäßig schreibgeschützten Berechtigungen, SHA-gepinnten Actions sowie begrenzter Nebenläufigkeit,/Zeitüberschreitungen und hochgeladenen Fehlerbelegen. Er sollte die saubere Quiz-Installation ausführen,/Tests,/Linting,/Build- und generierte Asset-Prüfungen, Link-Prüfungen, vollständige Python-Lösungen mit nbconvert sowie R-Notebooks/und Rmd-Dateien in einem konfigurierten R-4.x-Job.

Platzhalter in Starter-Dateien getrennt von vollständigen Lösungen klassifizieren. Anforderungen an externe Datensätze ausdrücklich angeben und zulässige zwischengespeicherte Fixtures oder spezielle Jobs mit Datenzugriff verwenden; niemals ein erfolgreiches Ergebnis erzeugen, indem fehlgeschlagene Codezellen übersprungen, Warnungen global unterdrückt oder stillschweigend andere Datensätze verwendet werden. Zugangsdaten und zugangsbeschränkte Datensätze dürfen nicht in der Ausführung für Fork-PRs verwendet werden. Dieser übergreifende Workflow ist lediglich ein Vorschlag; #1103 ändert zwei bestehende Workflows, nicht diese vorgeschlagene Prüfbarriere.

## Anhang zu Belegen und Abhängigkeiten

Maschinenlesbare Belege werden in privaten Sitzungsartefakten aufbewahrt: das Inventar des Ausgangsstands, alle 51 Notebook-Ergebnisse,/Laufzeiten,/Protokolle, extrahierte Link-Ergebnisse, abschließende Browser-Ergebnisse, Durchläufe der vorgeschlagenen PRs, Workflow-Hash-Prüfungen, Abhängigkeitsversionen,/veraltete Ergebnisse und veröffentlichte Prüf-IDs. Unbearbeitete JSON-Daten zu Sicherheitswarnungen, private Hinweise zu Sicherheitsmeldungen und heruntergeladene Korpusdaten werden **nicht** mit diesem Bericht eingecheckt.

Die generierten Abschnitte unten zeigen ausschließlich nicht vertrauliche Ausführungs-/Abhängigkeits-/und Link-Belege. Eine blockierte oder fehlgeschlagene Prüfung bleibt absichtlich erhalten und wird nicht durch eine wie ein Erfolg formulierte Zusammenfassung ersetzt.

<!-- GENERATED_EVIDENCE -->

### A. Abhängigkeitsinventar und Versionsentscheidungen

Die unten aufgeführten Python-Importe sind, sofern zutreffend, den Distributionen zugeordnet. Module der Standardbibliothek und lokale Repository-Module sind getrennt aufgeführt; ein lexikalisches Importinventar kann nicht jede mögliche dynamisch geladene Abhängigkeit erkennen. Die installierten Versionen beschreiben die isolierte Prüfungsumgebung und sind keine allgemein gültige, eingecheckte Sperrdatei.

Das maschinenlesbare [Abhängigkeitsinventar](../../REVIEW_DEPENDENCIES.json) enthält Zuordnungen von Importen je Quelldatei,/R-Paketzuordnungen sowie jeden Eintrag in beiden npm-Sperrdateien (ohne Zugangsdaten für die Registry/URLs). SHA-256-Werte der Sperrdateien binden dieses Inventar an die geprüften Dateien.

| Import im Stammverzeichnis | Distribution / installierte Version | Quelldateien |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python-Standardbibliothek | 1 |
| `collections` | Python-Standardbibliothek | 5 |
| `common` | repositorylokales Modul | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python-Standardbibliothek | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python-Standardbibliothek | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python-Standardbibliothek | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python-Standardbibliothek | 2 |
| `random` | Python-Standardbibliothek | 8 |
| `rlboard` | repositorylokales Modul | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python-Standardbibliothek | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python-Standardbibliothek | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python-Standardbibliothek | 4 |
| `zipfile` | Python-Standardbibliothek | 4 |

Die einzige im Geltungsbereich gefundene nachverfolgte Python-Anforderungsdatei ist `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, wobei keine Versionen festgelegt sind. Andere Lektionen verwenden Anweisungen/und Importe statt einer vollständigen gemeinsamen Sperrdatei.

**Direktes R-Paketinventar:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versionen und/Aktualität wurden ohne R nicht überprüft; durch diese Metapakete installierte transitive Pakete sind hier nicht unabhängig festgelegt.

| npm-Manifest | Direkte Abhängigkeit | Deklarierter Bereich |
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

Sowohl die Sperrdateien im Stammverzeichnis als auch die Quiz-Sperrdateien wurden inventarisiert. Das PDF-Manifest im Stammverzeichnis deklariert docsify-to-pdf 0.0.5; laut Registry war 0.0.5 ebenfalls die neueste Version. Daraus lässt sich nicht ableiten, dass der transitive Abhängigkeitsgraph oder die PDF-Ausführung sicher ist. Der Audit-Fehler ist weiterhin ungelöst.

| Vom Quiz gemeldete, laut npm veraltete Abhängigkeit | Aktuell | Gewünscht | Neueste Registry-Version |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Der Vue-Compiler 3.6 RC und Vue I18n 12 Alpha wurden nicht übernommen. Router 5 und ESLint 10 sind weitere Kandidaten für Hauptversions-Upgrades, die weder stillschweigend aktualisiert noch als durch die Router-4- / und ESLint-9-Validierung getestet dargestellt wurden. Alle vorhandenen deklarierten Versionsbereiche waren erfüllt. Das einzige installierte Python-Paket, das als veraltet gemeldet wurde, war mpmath 1.3.0 statt 1.4.1; die installierte SymPy erfordert `mpmath>=1.1.0,<1.4`, daher würde ein blindes Upgrade diese Einschränkung verletzen.

**Veraltet/entfernte Schnittstellen nachgebildet:** sklearn `multi_class`; pandas-Stundenfrequenz `H` und `as_matrix`; NumPy `np.float`; gemischte Typen `corr`; seaborn `FacetGrid(size=...)` und positionsbasierte `lineplot`; TextBlob `translate`; Gym-Reset-Verträge der älteren API/Step/und Render-Verträge. Kein `mean_squared_error(squared=...)` Aufruf war in den untersuchten englischsprachigen Zeitreihenquellen vorhanden, daher wurde kein spekulativer Ersatz vorgenommen.

**Browser/CDN-Abhängigkeiten:** Docsify 4.13.1 wurde zur Laufzeit beobachtet. Das HTML der Cuisine-Anwendung verweist auf ONNX Runtime Web 1.9.0. Die tatsächliche Browseranwendung lud diese Laufzeit/sowie das Modell, lehnte eine leere Auswahl ab und gab japanese zurück, was mit der nativen ONNX-Inferenz übereinstimmt. Diese Smoke-Tests belegen weder alle Kombinationen noch die Genauigkeit, CDN-Integrität oder zukünftige Unterstützung durch Browserversionen.

### B. Ausführungsprotokoll der ursprünglichen Notebooks

Dies sind die ursprünglichen Ergebnisse der Basisversion und keine nach unabhängigen Korrekturen aktualisierten Gesamtwerte. Die Laufzeiten sind Messungen pro Notebook-Prozess und keine addierbaren Gesamtlaufzeiten.

| Notebook | Ergebnis der Basisversion | Sekunden |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | fehlgeschlagen | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blockiert – R nicht verfügbar | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | bestanden | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | bestanden | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blockiert – R nicht verfügbar | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | bestanden | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | bestanden | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blockiert – R nicht verfügbar | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | bestanden | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | bestanden | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blockiert – R nicht verfügbar | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | bestanden | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | fehlgeschlagen | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | bestanden | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | bestanden | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blockiert – R nicht verfügbar | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | bestanden | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | bestanden | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blockiert – R nicht verfügbar | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | fehlgeschlagen | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | bestanden | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blockiert – R nicht verfügbar | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | bestanden | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | bestanden | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | bestanden | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | bestanden | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blockiert – R nicht verfügbar | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | fehlgeschlagen | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | bestanden | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blockiert – R nicht verfügbar | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | fehlgeschlagen | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | fehlgeschlagen | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | fehlgeschlagen | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | fehlgeschlagen | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | fehlgeschlagen | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | fehlgeschlagen | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | fehlgeschlagen | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | fehlgeschlagen | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | fehlgeschlagen | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | fehlgeschlagen | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | bestanden | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | fehlgeschlagen | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | bestanden | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | fehlgeschlagen | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | fehlgeschlagen | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | fehlgeschlagen | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | fehlgeschlagen | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | fehlgeschlagen | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | fehlgeschlagen | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | fehlgeschlagen | 41.7 |
| `PyTorch_Fundamentals.ipynb` | bestanden | 18.6 |

Auch die neun Rmd-Quellen wurden inventarisiert, aber nicht gerendert. Rohfehler, Warnungen und ausgeführte Kopien bleiben privat. Einige ursprüngliche Notebooks unterdrücken intern Warnungen, daher ist die Erfassung von Warnungen nicht vollständig. Windows-/Hinweise zur Jupyter-Ereignisschleife und nicht schwerwiegende Modellwarnungen wurden nicht fälschlich als erfolgreiche Behebung von Veraltungen eingestuft.

### C. Externe Ziele mit Status 404/410 in der Basisversion

Der HTTP-Status ist eine Momentaufnahme und kein Beweis für eine dauerhafte Stilllegung. URLs werden als Code dargestellt, damit dieser Nachweisanhang bekannte ungültige Ziele nicht als empfohlene Lernlinks präsentiert. Elf stillgelegte R-Quizziele wurden ersetzt in #1099; die übrigen Ziele aus der Basisversion müssen weiterhin kuratiert und/erneut überprüft werden.

| Status | Ursprüngliches Ziel |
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

Vier fehlende interne Verweise waren die beiden Bildpfade der R-Notebook-Regression (`../images/slope.png`, `../images/calculation.png`) und der fehlende `https://` Verweis auf die janitor-URL im R-Notebook und Rmd. #1048 deckt diese und verwandte Pfade aus früheren Lektionen ab; der Eintrag wurde nicht als bereits zusammengeführt behandelt.

### D. Reproduzierbare Befehlsfamilien und Einschränkungen

Die beibehaltenen Sitzungsskripte dokumentieren die exakten Argumente und die Vorbereitung der temporären Kopien. Bei den folgenden Einträgen handelt es sich um Befehlsfamilien, nicht um die Behauptung, dass jede optionale Ausführung erfolgreich war.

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

Die obigen Quiz-Befehle liefen mit dem neuen Graphen erfolgreich; der Produktionstest für Assets lief zweimal erfolgreich. Der dokumentierte `/ml-test/` Build mit Basispfad und die Browser-Route liefen ebenfalls erfolgreich. Der alte, eingefrorene Proxy-Test-Harness für PR-1089 ist kein allgemeiner Test für Vite und wurde nicht als erfolgreicher Test der neuen Anwendung dargestellt.

Klassifizierung der Kandidaten/Verstärkungsausführungen verwendeten temporäre Kopien. Installationsbefehle wurden ausgeschlossen, um die gemeinsam genutzte Validierungsumgebung nicht zu verändern; gemischte Installations-/Import-Zellen behielten ihre Imports bei. Trainingsschleifen wurden nicht verkürzt. Der anfängliche Gym-Fehler durch übersprungene Imports und das Timeout beim Q-Learning mit kurzem Zeitbudget waren Fehler im Harness-/Zeitbudget; die Ergebnisse der abschließenden vollständigen Ausführungen sind separat dokumentiert und wurden nicht unterschlagen.

Die Sentiment-Lösung bestand später alle sechs Zellen, nachdem das gemeinfreie Project-Gutenberg-Buch 1342 lokal bereitgestellt und die NLTK- `punkt_tab` Ressource installiert worden war. Dieses lokale Fixture wurde nicht eingecheckt und ist von einer erfolgreichen Anfrage an einen externen Übersetzungsdienst zu unterscheiden, die aufgrund von Ratenbegrenzung abgewiesen wurde.

Das Audit von npm auf Root-Ebene schlug fehl; R-Render-/Kernel-Ausführungen, der Container-Build, vollständige Lösungen für Hotelbewertungen und ein einzelner, einheitlicher erneuter Durchlauf aller Inhalte nach den Korrekturen sind weiterhin unvollständig. Diese Lücken verhindern eine pauschale Aussage, alles sei erfolgreich oder alle Sicherheitsprobleme seien behoben.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->