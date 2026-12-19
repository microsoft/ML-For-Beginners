# Nachtrag: Modelldebugging im maschinellen Lernen mit Komponenten des Responsible-AI-Dashboards
 

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/)
 
## Einführung

Maschinelles Lernen beeinflusst unseren Alltag. KI findet Eingang in einige der wichtigsten Systeme, die uns als Einzelpersonen und als Gesellschaft betreffen – von Gesundheitswesen, Finanzen, Bildung und Beschäftigung. Systeme und Modelle sind beispielsweise an täglichen Entscheidungsprozessen beteiligt, etwa bei medizinischen Diagnosen oder der Betrugserkennung. Infolgedessen gehen die Fortschritte im Bereich KI und ihre beschleunigte Einführung mit sich wandelnden gesellschaftlichen Erwartungen und zunehmender Regulierung einher. Wir sehen immer wieder Bereiche, in denen KI-Systeme Erwartungen nicht erfüllen, neue Herausforderungen entstehen und Regierungen damit beginnen, KI-Lösungen zu regulieren. Daher ist es wichtig, diese Modelle zu analysieren, um faire, zuverlässige, inklusive, transparente und rechenschaftspflichtige Ergebnisse für alle zu erzielen.

In diesem Lehrplan betrachten wir praktische Tools, mit denen sich feststellen lässt, ob ein Modell Probleme im Bereich Responsible AI aufweist. Herkömmliche Debugging-Techniken für maschinelles Lernen basieren in der Regel auf quantitativen Berechnungen wie aggregierter Genauigkeit oder durchschnittlichem Fehlerverlust. Stellen Sie sich vor, was passieren kann, wenn den Daten, die Sie zum Erstellen dieser Modelle verwenden, bestimmte demografische Gruppen fehlen, etwa nach ethnischer Zugehörigkeit, Geschlecht, politischer Einstellung oder Religion, oder solche Gruppen unverhältnismäßig stark vertreten sind. Was passiert, wenn die Modellausgabe so interpretiert wird, dass sie eine demografische Gruppe bevorzugt? Dies kann zu einer Über- oder Unterrepräsentation dieser sensiblen Merkmalsgruppen führen und Fairness-, Inklusivitäts- oder Zuverlässigkeitsprobleme des Modells verursachen. Ein weiterer Faktor ist, dass Modelle des maschinellen Lernens als Blackboxen gelten. Dadurch ist es schwierig zu verstehen und zu erklären, was die Vorhersage eines Modells beeinflusst. All dies sind Herausforderungen, denen sich Data Scientists und KI-Entwickler stellen müssen, wenn sie nicht über geeignete Tools verfügen, um die Fairness oder Vertrauenswürdigkeit eines Modells zu debuggen und zu bewerten.

In dieser Lektion lernen Sie, wie Sie Ihre Modelle mithilfe der folgenden Komponenten debuggen:

-	**Fehleranalyse**: ermitteln, an welchen Stellen Ihrer Datenverteilung das Modell hohe Fehlerraten aufweist.
-	**Modellübersicht**: vergleichende Analysen verschiedener Datengruppen durchführen, um Ungleichheiten bei den Leistungsmetriken Ihres Modells aufzudecken.
-	**Datenanalyse**: untersuchen, wo Ihre Daten über- oder unterrepräsentiert sein könnten, sodass Ihr Modell eine demografische Gruppe gegenüber einer anderen bevorzugt.
-	**Merkmalswichtigkeit**: verstehen, welche Merkmale die Vorhersagen Ihres Modells auf globaler oder lokaler Ebene beeinflussen.

## Voraussetzung

Bitte sehen Sie sich als Voraussetzung die Wiederholung zu [Responsible-AI-Tools für Entwickler](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF zu Responsible-AI-Tools](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Fehleranalyse

Herkömmliche Modellleistungsmetriken zur Messung der Genauigkeit beruhen größtenteils auf Berechnungen korrekter und falscher Vorhersagen. So kann beispielsweise eine Genauigkeit von 89 % bei einem Fehlerverlust von 0,001 als gute Leistung gelten. Fehler sind in Ihrem zugrunde liegenden Datensatz oft nicht gleichmäßig verteilt. Sie können eine Modellgenauigkeit von 89 % erzielen und dennoch feststellen, dass das Modell in bestimmten Bereichen Ihrer Daten in 42 % der Fälle versagt. Diese Fehlermuster bei bestimmten Datengruppen können zu Fairness- oder Zuverlässigkeitsproblemen führen. Es ist wichtig zu verstehen, in welchen Bereichen das Modell gut oder schlecht abschneidet. Bereiche mit einer hohen Anzahl von Ungenauigkeiten in Ihrem Modell können sich als wichtige demografische Gruppe herausstellen.  

![Modellfehler analysieren und debuggen](../../../../translated_images/de/ea-error-distribution.117452e1177c1dd8.webp)

Die Komponente „Fehleranalyse“ im RAI-Dashboard veranschaulicht mithilfe einer Baumvisualisierung, wie sich Modellfehler auf verschiedene Datengruppen verteilen. Das ist hilfreich, um Merkmale oder Bereiche mit einer hohen Fehlerrate in Ihrem Datensatz zu ermitteln. Wenn Sie sehen, woher die meisten Ungenauigkeiten des Modells stammen, können Sie beginnen, die Ursache zu untersuchen. Außerdem können Sie Datengruppen für Analysen erstellen. Diese Datengruppen helfen beim Debugging, damit Sie ermitteln können, warum die Modellleistung in einer Gruppe gut, in einer anderen jedoch fehlerhaft ist.   

![Fehleranalyse](../../../../translated_images/de/ea-error-cohort.6886209ea5d438c4.webp)

Die visuellen Hinweise in der Baumkarte helfen dabei, Problembereiche schneller zu finden. Je dunkler beispielsweise der Rotton eines Baumknotens ist, desto höher ist die Fehlerrate.  

Eine Heatmap ist eine weitere Visualisierungsfunktion, mit der Nutzer anhand eines oder zweier Merkmale die Fehlerrate untersuchen und Faktoren ermitteln können, die zu Modellfehlern im gesamten Datensatz oder in bestimmten Datengruppen beitragen.

![Heatmap der Fehleranalyse](../../../../translated_images/de/ea-heatmap.8d27185e28cee383.webp)

Verwenden Sie die Fehleranalyse, wenn Sie Folgendes benötigen:

* Ein tiefes Verständnis dafür gewinnen, wie sich Modellfehler über einen Datensatz und verschiedene Eingabe- und Merkmalsdimensionen verteilen.
* Aggregierte Leistungsmetriken aufschlüsseln, um fehlerhafte Datengruppen automatisch zu ermitteln und gezielte Maßnahmen zur Fehlerbehebung zu unterstützen.

## Modellübersicht

Zur Bewertung der Leistung eines Modells für maschinelles Lernen ist ein ganzheitliches Verständnis seines Verhaltens erforderlich. Dazu können mehrere Metriken wie Fehlerrate, Genauigkeit, Trefferquote, Präzision oder MAE betrachtet werden (mittlerer absoluter Fehler) um Ungleichheiten zwischen Leistungsmetriken zu erkennen. Eine Leistungsmetrik kann sehr gut aussehen, während eine andere Ungenauigkeiten offenbart. Außerdem hilft der Vergleich der Metriken über den gesamten Datensatz oder verschiedene Datengruppen hinweg, zu erkennen, wo das Modell gut oder schlecht abschneidet. Dies ist besonders wichtig, um die Leistung des Modells bei sensiblen und nicht sensiblen Merkmalen zu betrachten (z. B. ethnische Zugehörigkeit, Geschlecht oder Alter von Patienten) und mögliche Ungerechtigkeiten des Modells aufzudecken. Wenn sich beispielsweise herausstellt, dass das Modell in einer Datengruppe mit sensiblen Merkmalen häufiger Fehler macht, kann dies auf mögliche Ungerechtigkeiten des Modells hinweisen.

Die Komponente „Modellübersicht“ des RAI-Dashboards hilft nicht nur bei der Analyse der Leistungsmetriken für die Datendarstellung in einer Datengruppe, sondern ermöglicht Nutzern auch, das Verhalten des Modells in verschiedenen Datengruppen zu vergleichen.

![Datensatzgruppen – Modellübersicht im RAI-Dashboard](../../../../translated_images/de/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Mit der merkmalsbasierten Analysefunktion der Komponente können Nutzer Datensubgruppen innerhalb eines bestimmten Merkmals eingrenzen, um Anomalien auf granularer Ebene zu erkennen. Das Dashboard kann beispielsweise automatisch Datengruppen für ein vom Nutzer ausgewähltes Merkmal erstellen (z. B. *"time_in_hospital < 3"* oder *"time_in_hospital >= 7"*). So kann ein Nutzer ein bestimmtes Merkmal aus einer größeren Datengruppe herauslösen und feststellen, ob es ein wesentlicher Einflussfaktor für fehlerhafte Ergebnisse des Modells ist.

![Merkmalsgruppen – Modellübersicht im RAI-Dashboard](../../../../translated_images/de/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Die Komponente „Modellübersicht“ unterstützt zwei Klassen von Ungleichheitsmetriken:

**Ungleichheit bei der Modellleistung**: Diese Metriksätze berechnen die Ungleichheit (Differenz) der Werte der ausgewählten Leistungsmetrik zwischen Datensubgruppen. Hier einige Beispiele:

* Ungleichheit bei der Genauigkeitsrate
* Ungleichheit bei der Fehlerrate
* Ungleichheit bei der Präzision
* Ungleichheit bei der Trefferquote
* Ungleichheit beim mittleren absoluten Fehler (MAE)

**Ungleichheit bei der Auswahlrate**: Diese Metrik erfasst die Differenz der Auswahlrate (günstige Vorhersage) zwischen Datensubgruppen. Ein Beispiel hierfür sind Unterschiede bei den Kreditgenehmigungsraten. Die Auswahlrate ist der Anteil der Datenpunkte jeder Klasse, die als 1 klassifiziert werden (bei binärer Klassifikation) oder der Verteilung der Vorhersagewerte (bei Regression).

## Datenanalyse

> „Wenn man die Daten lange genug foltert, werden sie alles gestehen.“ – Ronald Coase

Diese Aussage klingt extrem, doch es stimmt, dass Daten manipuliert werden können, um jede beliebige Schlussfolgerung zu stützen. Eine solche Manipulation kann manchmal unbeabsichtigt geschehen. Wir alle haben Vorurteile, und oft ist es schwierig, bewusst zu erkennen, wann wir Verzerrungen in Daten einbringen. Fairness in KI und maschinellem Lernen zu gewährleisten, bleibt eine komplexe Herausforderung. 

Daten sind ein großer blinder Fleck herkömmlicher Modellleistungsmetriken. Sie können hohe Genauigkeitswerte erzielen, doch diese spiegeln nicht immer die zugrunde liegenden Datenverzerrungen wider, die in Ihrem Datensatz enthalten sein könnten. Wenn beispielsweise in einem Datensatz von Beschäftigten 27 % der Führungspositionen eines Unternehmens von Frauen und 73 % von Männern besetzt sind, könnte ein mit diesen Daten trainiertes KI-Modell für Stellenanzeigen überwiegend männliche Zielgruppen für Führungspositionen ansprechen. Dieses Ungleichgewicht in den Daten hat die Vorhersagen des Modells zugunsten eines Geschlechts verzerrt. Dies zeigt ein Fairnessproblem: Das KI-Modell weist eine geschlechtsspezifische Verzerrung auf.  

Die Komponente „Datenanalyse“ im RAI-Dashboard hilft dabei, Bereiche mit einer Über- oder Unterrepräsentation im Datensatz zu erkennen. Sie unterstützt Nutzer dabei, die Ursachen von Fehlern und Fairnessproblemen zu diagnostizieren, die durch Datenungleichgewichte oder die fehlende Repräsentation einer bestimmten Datengruppe entstehen. Nutzer können Datensätze anhand vorhergesagter und tatsächlicher Ergebnisse, Fehlergruppen und bestimmter Merkmale visualisieren. Manchmal zeigt die Entdeckung einer unterrepräsentierten Datengruppe auch, dass das Modell nicht gut lernt, was die hohe Zahl an Ungenauigkeiten erklärt. Ein Modell mit Datenverzerrungen ist nicht nur ein Fairnessproblem, sondern zeigt auch, dass das Modell nicht inklusiv oder zuverlässig ist.

![Komponente „Datenanalyse“ im RAI-Dashboard](../../../../translated_images/de/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Verwenden Sie die Datenanalyse, wenn Sie Folgendes benötigen:

* Die Statistiken Ihres Datensatzes untersuchen, indem Sie verschiedene Filter auswählen, um Ihre Daten nach unterschiedlichen Dimensionen aufzuschlüsseln (auch als Datengruppen bezeichnet).
* Die Verteilung Ihres Datensatzes über verschiedene Datengruppen und Merkmalsgruppen hinweg verstehen.
* Feststellen, ob Ihre Erkenntnisse zu Fairness, Fehleranalyse und Kausalität (die sich aus anderen Dashboard-Komponenten ergeben) auf die Verteilung Ihres Datensatzes zurückzuführen sind.
* Entscheiden, in welchen Bereichen mehr Daten erhoben werden sollten, um Fehler aufgrund von Repräsentationsproblemen, Label-Rauschen, Merkmalsrauschen, Label-Verzerrungen und ähnlichen Faktoren zu beheben.

## Modellinterpretierbarkeit

Modelle des maschinellen Lernens sind häufig Blackboxen. Es kann schwierig sein zu verstehen, welche wichtigen Datenmerkmale die Vorhersage eines Modells beeinflussen. Es ist wichtig, transparent zu machen, warum ein Modell eine bestimmte Vorhersage trifft. Wenn ein KI-System beispielsweise vorhersagt, dass bei einem Patienten mit Diabetes das Risiko besteht, innerhalb von weniger als 30 Tagen erneut in ein Krankenhaus aufgenommen zu werden, sollte es die Daten angeben können, auf denen diese Vorhersage beruht. Solche Datenhinweise schaffen Transparenz und helfen Ärzten oder Krankenhäusern, fundierte Entscheidungen zu treffen. Außerdem ermöglicht die Erklärung, warum ein Modell eine Vorhersage für einen einzelnen Patienten getroffen hat, die Einhaltung von Gesundheitsvorschriften nachzuweisen. Wenn Sie Modelle des maschinellen Lernens auf eine Weise einsetzen, die das Leben von Menschen beeinflusst, ist es entscheidend zu verstehen und zu erklären, welche Faktoren das Verhalten eines Modells beeinflussen. Die Erklärbarkeit und Interpretierbarkeit von Modellen helfen bei der Beantwortung von Fragen in Szenarien wie den folgenden:

* Modelldebugging: Warum hat mein Modell diesen Fehler gemacht? Wie kann ich mein Modell verbessern?
* Zusammenarbeit zwischen Mensch und KI: Wie kann ich die Entscheidungen des Modells verstehen und ihnen vertrauen?
* Einhaltung gesetzlicher Vorschriften: Erfüllt mein Modell die rechtlichen Anforderungen?

Die Komponente „Merkmalswichtigkeit“ des RAI-Dashboards hilft Ihnen, das Verhalten eines Modells bei Vorhersagen zu debuggen und umfassend zu verstehen. Sie ist außerdem ein nützliches Tool für Fachleute des maschinellen Lernens und Entscheidungsträger, um den Einfluss von Merkmalen auf das Modellverhalten zu erklären und für die Einhaltung gesetzlicher Vorschriften zu belegen. Anschließend können Nutzer globale und lokale Erklärungen untersuchen, um zu überprüfen, welche Merkmale die Vorhersage eines Modells beeinflussen. Globale Erklärungen listen die wichtigsten Merkmale auf, die die Gesamtvorhersage eines Modells beeinflusst haben. Lokale Erklärungen zeigen, welche Merkmale zur Vorhersage des Modells für einen Einzelfall geführt haben. Die Möglichkeit, lokale Erklärungen auszuwerten, ist auch beim Debuggen oder Überprüfen eines bestimmten Falls hilfreich, um besser zu verstehen und zu interpretieren, warum ein Modell eine korrekte oder fehlerhafte Vorhersage getroffen hat. 

![Komponente „Merkmalswichtigkeit“ des RAI-Dashboards](../../../../translated_images/de/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globale Erklärungen: Welche Merkmale beeinflussen beispielsweise das Gesamtverhalten eines Modells zur Vorhersage von Wiederaufnahmen von Diabetespatienten ins Krankenhaus?
* Lokale Erklärungen: Warum wurde beispielsweise für einen über 60-jährigen Diabetespatienten mit früheren Krankenhausaufenthalten vorhergesagt, dass er innerhalb von 30 Tagen erneut in ein Krankenhaus aufgenommen wird oder nicht?

Beim Debuggen der Modellleistung in verschiedenen Datengruppen zeigt die Merkmalswichtigkeit, wie stark sich ein Merkmal auf die jeweiligen Gruppen auswirkt. Sie hilft, Anomalien aufzudecken, indem sie den Einfluss eines Merkmals auf fehlerhafte Vorhersagen des Modells vergleichbar macht. Die Komponente „Merkmalswichtigkeit“ kann anzeigen, welche Werte eines Merkmals das Modellergebnis positiv oder negativ beeinflusst haben. Wenn ein Modell beispielsweise eine fehlerhafte Vorhersage getroffen hat, können Sie die Details aufrufen und genau ermitteln, welche Merkmale oder Merkmalswerte zu dieser Vorhersage geführt haben. Diese Detailtiefe hilft nicht nur beim Debugging, sondern sorgt auch für Transparenz und Rechenschaftspflicht bei Überprüfungen. Schließlich kann die Komponente dabei helfen, Fairnessprobleme zu erkennen. Wenn etwa ein sensibles Merkmal wie ethnische Zugehörigkeit oder Geschlecht die Vorhersage eines Modells stark beeinflusst, kann dies auf eine rassistische oder geschlechtsspezifische Verzerrung im Modell hindeuten.

![Merkmalswichtigkeit](../../../../translated_images/de/9-features-influence.3ead3d3f68a84029.webp)

Verwenden Sie die Interpretierbarkeit, wenn Sie Folgendes benötigen:

* Die Vertrauenswürdigkeit der Vorhersagen Ihres KI-Systems bestimmen, indem Sie verstehen, welche Merkmale für die Vorhersagen am wichtigsten sind.
* Beim Debuggen Ihres Modells zunächst verstehen, wie es funktioniert, und feststellen, ob es sinnvolle Merkmale oder lediglich falsche Korrelationen nutzt.
* Mögliche Ursachen für Ungerechtigkeit aufdecken, indem Sie feststellen, ob das Modell seine Vorhersagen auf sensible Merkmale oder auf stark damit korrelierte Merkmale stützt.
* Vertrauen der Nutzer in die Entscheidungen Ihres Modells aufbauen, indem Sie lokale Erklärungen erstellen, die die Ergebnisse veranschaulichen.
* Eine regulatorische Prüfung eines KI-Systems durchführen, um Modelle zu validieren und die Auswirkungen von Modellentscheidungen auf Menschen zu überwachen.

## Fazit

Alle Komponenten des RAI-Dashboards sind praktische Tools, mit denen Sie Modelle des maschinellen Lernens entwickeln können, die der Gesellschaft weniger schaden und vertrauenswürdiger sind. Sie helfen dabei, Bedrohungen der Menschenrechte, die Diskriminierung oder den Ausschluss bestimmter Gruppen von Lebenschancen sowie das Risiko körperlicher oder psychischer Schäden zu verhindern. Außerdem tragen sie dazu bei, Vertrauen in die Entscheidungen Ihres Modells aufzubauen, indem sie lokale Erklärungen erstellen, die die Ergebnisse veranschaulichen. Zu den möglichen Schäden gehören:

- **Zuteilung**, wenn beispielsweise ein Geschlecht oder eine ethnische Gruppe gegenüber einer anderen bevorzugt wird.
- **Servicequalität**. Wenn Sie die Daten für ein bestimmtes Szenario trainieren, die Realität aber viel komplexer ist, führt dies zu einer schlecht funktionierenden Dienstleistung.
- **Stereotypisierung**. Einer bestimmten Gruppe vorab festgelegte Eigenschaften zuschreiben.
- **Herabwürdigung**. Etwas oder jemanden ungerechtfertigt kritisieren und abstempeln.
- **Über- oder Unterrepräsentation**. Die Idee dahinter ist, dass eine bestimmte Gruppe in einem bestimmten Beruf nicht vertreten ist und jeder Dienst oder jede Funktion, die dies weiterhin fördert, zu Schaden beiträgt.

### Azure-RAI-Dashboard
 
[Azure-RAI-Dashboard](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) basiert auf Open-Source-Tools, die von führenden akademischen Einrichtungen und Organisationen entwickelt wurden. Diese Tools, darunter auch die von Microsoft, helfen Datenwissenschaftlern und KI-Entwicklern dabei, das Modellverhalten besser zu verstehen und unerwünschte Probleme von KI-Modellen zu erkennen und zu beheben.

- Mehr zur Verwendung der verschiedenen Komponenten finden Sie in der [Dokumentation.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Sehen Sie sich einige [Beispielnotebooks](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) an, um weitere Szenarien für verantwortungsvolle KI in Azure Machine Learning zu untersuchen. 
  
---
## 🚀 Herausforderung 
 
Um zu verhindern, dass statistische oder datenbezogene Verzerrungen überhaupt erst entstehen, sollten wir: 

- dafür sorgen, dass unter den Personen, die an Systemen arbeiten, unterschiedliche Hintergründe und Perspektiven vertreten sind 
- in Datensätze investieren, die die Vielfalt unserer Gesellschaft widerspiegeln 
- bessere Methoden entwickeln, um Verzerrungen zu erkennen und zu korrigieren, wenn sie auftreten 

Denken Sie an Beispiele aus dem Alltag, in denen Ungerechtigkeit bei der Entwicklung und Nutzung von Modellen deutlich wird. Was sollten wir noch berücksichtigen? 

## [Quiz nach der Vorlesung](https://ff-quizzes.netlify.app/en/ml/)
## Wiederholung und Selbststudium 
 
In dieser Lektion haben Sie einige praktische Tools kennengelernt, mit denen sich Prinzipien verantwortungsvoller KI in maschinelles Lernen integrieren lassen.  

Sehen Sie sich diesen Workshop an, um tiefer in die Themen einzutauchen: 

- Responsible AI Dashboard: Alles aus einer Hand, um RAI in die Praxis umzusetzen – von Besmira Nushi und Mehrnoosh Sameki

[![Responsible AI Dashboard: Alles aus einer Hand, um RAI in die Praxis umzusetzen](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Klicken Sie auf das Bild oben, um ein Video anzusehen: Responsible AI Dashboard: Alles aus einer Hand, um RAI in die Praxis umzusetzen – von Besmira Nushi und Mehrnoosh Sameki
 
In den folgenden Materialien erfahren Sie mehr über verantwortungsvolle KI und darüber, wie Sie vertrauenswürdigere Modelle entwickeln: 

- Tools des Microsoft RAI-Dashboards zum Debuggen von ML-Modellen: [Ressourcen zu Responsible-AI-Tools](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Entdecken Sie das Responsible-AI-Toolkit: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Microsofts RAI-Ressourcenzentrum: [Ressourcen zu verantwortungsvoller KI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofts FATE-Forschungsgruppe: [FATE: Fairness, Verantwortlichkeit, Transparenz und Ethik in der KI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Aufgabe

[Entdecken Sie das RAI-Dashboard](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->