# Nachwort: Maschinelles Lernen in der Praxis


![Zusammenfassung zu maschinellem Lernen in der Praxis als Sketchnote](../../../../translated_images/de/ml-realworld.26ee274671615577.webp)
> Sketchnote von [Tomomi Imura](https://www.twitter.com/girlie_mac)

In diesem Curriculum hast du viele Möglichkeiten kennengelernt, Daten für das Training aufzubereiten und Modelle für maschinelles Lernen zu erstellen. Du hast eine Reihe klassischer Modelle für Regression, Clustering, Klassifikation, Verarbeitung natürlicher Sprache und Zeitreihen erstellt. Glückwunsch! Vielleicht fragst du dich jetzt, wozu das alles gut ist … Was sind die praktischen Einsatzmöglichkeiten dieser Modelle?

Zwar hat KI in der Industrie viel Interesse auf sich gezogen und nutzt häufig Deep Learning, aber auch klassische Modelle des maschinellen Lernens bieten weiterhin wertvolle Anwendungsmöglichkeiten. Vielleicht nutzt du einige davon sogar heute schon! In dieser Lektion erfährst du, wie acht verschiedene Branchen und Fachgebiete solche Modelle nutzen, um ihre Anwendungen leistungsfähiger, zuverlässiger und intelligenter zu machen und den Nutzern mehr Mehrwert zu bieten.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanzen

Der Finanzsektor bietet viele Möglichkeiten für maschinelles Lernen. Viele Probleme in diesem Bereich lassen sich mit ML modellieren und lösen.

### Erkennung von Kreditkartenbetrug

Wir haben [K-means-Clustering](../../5-Clustering/2-K-Means/README.md) bereits früher im Kurs kennengelernt. Doch wie lässt es sich zur Lösung von Problemen im Zusammenhang mit Kreditkartenbetrug einsetzen?

K-means-Clustering ist bei einer Methode zur Erkennung von Kreditkartenbetrug hilfreich, die **Ausreißererkennung**. genannt wird. Ausreißer oder Abweichungen in den Beobachtungen eines Datensatzes können darauf hinweisen, ob eine Kreditkarte normal verwendet wird oder ob etwas Ungewöhnliches vor sich geht. Wie in der unten verlinkten Studie gezeigt, lassen sich Kreditkartendaten mit einem K-means-Clustering-Algorithmus sortieren und jeder Transaktion lässt sich anhand ihres Ausreißergrads ein Cluster zuordnen. Anschließend können die risikoreichsten Cluster auf betrügerische und legitime Transaktionen hin untersucht werden.
[Quelle](https://ijariie.com/manuscript/4783)

### Vermögensverwaltung

Bei der Vermögensverwaltung verwaltet eine Einzelperson oder ein Unternehmen im Auftrag seiner Kunden deren Geldanlagen. Ziel ist es, das Vermögen langfristig zu erhalten und zu vermehren. Daher ist es wichtig, Anlagen auszuwählen, die sich gut entwickeln.

Eine Möglichkeit, die Wertentwicklung einer bestimmten Anlage zu beurteilen, ist die statistische Regression. [Lineare Regression](../../2-Regression/1-Tools/README.md) ist ein wertvolles Werkzeug, um zu verstehen, wie sich ein Fonds im Vergleich zu einer bestimmten Benchmark entwickelt. Wir können außerdem feststellen, ob die Regressionsergebnisse statistisch signifikant sind und wie stark sie sich auf die Anlagen eines Kunden auswirken würden. Du kannst deine Analyse sogar um eine multiple Regression erweitern, bei der zusätzliche Risikofaktoren berücksichtigt werden. Ein Beispiel dafür, wie das bei einem bestimmten Fonds funktioniert, findest du in der unten verlinkten Studie zur Bewertung der Fondsperformance mithilfe von Regression.
[Quelle](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Bildung

Auch der Bildungssektor ist ein sehr interessantes Anwendungsgebiet für ML. Hier gibt es spannende Probleme zu lösen, etwa das Erkennen von Betrug bei Tests oder Aufsätzen oder den Umgang mit Voreingenommenheit – ob absichtlich oder nicht – bei der Bewertung.

### Vorhersage des Verhaltens von Schülern und Studierenden

[Coursera](https://www.coursera.org/), ein Anbieter von offenen Online-Kursen, hat einen großartigen Tech-Blog, in dem zahlreiche technische Entscheidungen erläutert werden. In dieser Fallstudie zeichnete das Team eine Regressionsgerade, um einen möglichen Zusammenhang zwischen einem niedrigen NPS (Net Promoter Score) und dem Verbleib im Kurs oder dem Abbruch des Kurses zu untersuchen.
[Quelle](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Verringerung von Voreingenommenheit

[Grammarly](https://grammarly.com), ein Schreibassistent, der Rechtschreib- und Grammatikfehler überprüft, nutzt in seinen Produkten ausgefeilte [Systeme zur Verarbeitung natürlicher Sprache](../../6-NLP/README.md) . In ihrem Tech-Blog veröffentlichten sie eine interessante Fallstudie darüber, wie sie mit geschlechtsspezifischer Voreingenommenheit beim maschinellen Lernen umgegangen sind – ein Thema, das du in unserer [Einführungslektion zu Fairness](../../1-Introduction/3-fairness/README.md).
[Quelle](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Einzelhandel

Der Einzelhandel kann definitiv vom Einsatz von ML profitieren – von der Verbesserung des Kundenerlebnisses bis hin zur optimalen Lagerhaltung.

### Personalisierung des Kundenerlebnisses

Bei Wayfair, einem Unternehmen, das Wohnartikel wie Möbel verkauft, ist es von entscheidender Bedeutung, Kunden dabei zu helfen, die passenden Produkte für ihren Geschmack und ihre Bedürfnisse zu finden. In diesem Artikel beschreiben Ingenieure des Unternehmens, wie sie ML und NLP einsetzen, um „Kunden die passenden Ergebnisse zu präsentieren“. Bemerkenswert ist, dass die Query Intent Engine so entwickelt wurde, dass sie Entitätsextraktion, das Training von Klassifikatoren, die Extraktion von Merkmalen und Meinungen sowie die Kennzeichnung von Stimmungen nutzt. Dies ist ein klassischer Anwendungsfall für NLP im Onlinehandel.
[Quelle](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Bestandsverwaltung

Innovative, agile Unternehmen wie [StitchFix](https://stitchfix.com), ein Service, der Kleidung in Boxen an Verbraucher versendet, setzen stark auf ML für Empfehlungen und die Bestandsverwaltung. Ihre Styling-Teams arbeiten tatsächlich mit den Merchandising-Teams zusammen: „Einer unserer Datenwissenschaftler hat mit einem genetischen Algorithmus experimentiert und ihn auf Kleidung angewendet, um vorherzusagen, welches Kleidungsstück erfolgreich sein könnte, das es heute noch gar nicht gibt. Wir haben das dem Merchandising-Team vorgestellt, und jetzt kann es das als Werkzeug nutzen.“
[Quelle](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Gesundheitswesen

Der Gesundheitssektor kann ML nutzen, um Forschungsaufgaben sowie logistische Probleme zu optimieren, etwa die Wiederaufnahme von Patienten ins Krankenhaus zu verhindern oder die Ausbreitung von Krankheiten einzudämmen.

### Management klinischer Studien

Die Toxizität in klinischen Studien ist für Arzneimittelhersteller ein großes Anliegen. Wie viel Toxizität ist tolerierbar? Die Analyse verschiedener Methoden für klinische Studien führte in dieser Studie zur Entwicklung eines neuen Ansatzes, mit dem sich die Wahrscheinlichkeit bestimmter Ergebnisse klinischer Studien vorhersagen lässt. Konkret konnten die Forschenden Random Forest einsetzen, um einen [Klassifikator](../../4-Classification/README.md) zu erstellen, der verschiedene Arzneimittelgruppen voneinander unterscheiden kann.
[Quelle](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Management von Wiederaufnahmen ins Krankenhaus

Die Krankenhausversorgung ist kostspielig, insbesondere wenn Patienten erneut aufgenommen werden müssen. In dieser Studie wird ein Unternehmen vorgestellt, das mithilfe von ML das Risiko einer Wiederaufnahme anhand von [Clustering-](../../5-Clustering/README.md) Algorithmen vorhersagt. Diese Cluster helfen Analysten dabei, „Gruppen von Wiederaufnahmen zu erkennen, die möglicherweise eine gemeinsame Ursache haben“.
[Quelle](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Krankheitsmanagement

Während der COVID-19-Pandemie verglichen Forschende SIR-, lineare Regressions-, logistische Funktions- und ARIMA-Modelle, um die Fallzahlen vorherzusagen.
[Quelle](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ökologie und grüne Technologien

Natur und Ökologie umfassen viele empfindliche Systeme, in denen das Zusammenspiel von Tieren und Natur im Mittelpunkt steht. Es ist wichtig, diese Systeme genau zu messen und angemessen zu reagieren, wenn etwas passiert, etwa ein Waldbrand ausbricht oder die Tierpopulation zurückgeht.

### Waldmanagement

Du hast [bestärkendes Lernen](../../8-Reinforcement/README.md) in früheren Lektionen kennengelernt. Es kann sehr nützlich sein, wenn man Muster in der Natur vorhersagen möchte. Insbesondere lässt es sich einsetzen, um ökologische Probleme wie Waldbrände und die Ausbreitung invasiver Arten zu verfolgen. In Kanada nutzte eine Gruppe von Forschenden bestärkendes Lernen, um anhand von Satellitenbildern Modelle zur Dynamik von Waldbränden zu erstellen. Mit einem innovativen „räumlich ausbreitenden Prozess (SSP)“ betrachteten sie einen Waldbrand als „den Agenten in jeder Zelle der Landschaft“. „Zu jedem Zeitpunkt kann sich das Feuer von einem Ort aus nach Norden, Süden, Osten oder Westen ausbreiten oder sich gar nicht ausbreiten.“

Dieser Ansatz kehrt den üblichen RL-Aufbau um, da die Dynamik des entsprechenden Markov-Entscheidungsprozesses (MDP) eine bekannte Funktion für die unmittelbare Ausbreitung eines Waldbrands ist.“ Unter dem folgenden Link erfährst du mehr über die klassischen Algorithmen, die diese Gruppe verwendet hat.
[Quelle](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Bewegungserfassung bei Tieren

Auch wenn Deep Learning die visuelle Verfolgung von Tierbewegungen revolutioniert hat, (kannst du hier [einen Eisbär-Tracker](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) bauen), hat klassisches ML bei dieser Aufgabe weiterhin seinen Platz.

Sensoren zur Bewegungsverfolgung von Nutztieren und IoT nutzen diese Art der visuellen Verarbeitung, aber auch einfachere ML-Techniken sind für die Vorverarbeitung von Daten nützlich. In dieser Studie wurden beispielsweise die Körperhaltungen von Schafen mithilfe verschiedener Klassifikationsalgorithmen überwacht und analysiert. Vielleicht erkennst du die ROC-Kurve auf Seite 335 wieder.
[Quelle](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energiemanagement
  
In unseren Lektionen zur [Zeitreihenprognose](../../7-TimeSeries/README.md)haben wir das Konzept intelligenter Parkuhren herangezogen, mit denen eine Stadt auf Grundlage des Verständnisses von Angebot und Nachfrage Einnahmen erzielen kann. In diesem Artikel wird ausführlich beschrieben, wie Clustering, Regression und Zeitreihenprognose zusammen eingesetzt wurden, um den künftigen Energieverbrauch in Irland anhand intelligenter Stromzähler vorherzusagen.
[Quelle](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Versicherungen

Auch der Versicherungssektor nutzt ML, um tragfähige Finanz- und Versicherungsmathematikmodelle zu erstellen und zu optimieren. 

### Volatilitätsmanagement

MetLife, ein Lebensversicherer, legt offen dar, wie das Unternehmen Volatilität in seinen Finanzmodellen analysiert und mindert. In diesem Artikel findest du Visualisierungen zur binären und ordinalen Klassifikation. Außerdem entdeckst du Visualisierungen zu Prognosen.
[Quelle](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (archivierte Kopie)

## 🎨 Kunst, Kultur und Literatur

In den Künsten, beispielsweise im Journalismus, gibt es viele interessante Probleme. Die Erkennung von Fake News ist ein großes Problem, da nachweislich die öffentliche Meinung beeinflusst und sogar Demokratien zu Fall gebracht werden können. Auch Museen können ML nutzen – von der Suche nach Verbindungen zwischen Artefakten bis hin zur Ressourcenplanung.

### Erkennung von Fake News

Die Erkennung von Fake News ist in den heutigen Medien zu einem Katz-und-Maus-Spiel geworden. In diesem Artikel schlagen Forschende vor, ein System zu testen, das mehrere der von uns untersuchten ML-Techniken kombiniert, und anschließend das beste Modell einzusetzen: „Dieses System basiert auf der Verarbeitung natürlicher Sprache, um Merkmale aus den Daten zu extrahieren. Diese Merkmale werden dann zum Training von Klassifikatoren des maschinellen Lernens wie Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)und logistischer Regression(LR)."
[Quelle](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Dieser Artikel zeigt, wie die Kombination verschiedener ML-Bereiche interessante Ergebnisse hervorbringen kann, die dazu beitragen, die Verbreitung von Fake News und die dadurch verursachten realen Schäden einzudämmen. In diesem Fall ging es um die Verbreitung von Gerüchten über COVID-Behandlungen, die zu gewalttätigen Ausschreitungen führten.

### ML in Museen

Museen stehen an der Schwelle zu einer KI-Revolution: Mit dem technologischen Fortschritt wird es immer einfacher, Sammlungen zu katalogisieren und zu digitalisieren sowie Verbindungen zwischen Artefakten zu finden. Projekte wie [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) helfen dabei, die Geheimnisse unzugänglicher Sammlungen wie der Vatikanischen Archive zu erschließen. Doch auch der betriebswirtschaftliche Bereich von Museen profitiert von ML-Modellen.

So entwickelte das Art Institute of Chicago Modelle, um vorherzusagen, wofür sich Besucher interessieren und wann sie Ausstellungen besuchen werden. Ziel ist es, bei jedem Museumsbesuch ein individuelles und optimiertes Besuchserlebnis zu schaffen. „Im Geschäftsjahr 2017 sagte das Modell Besucherzahlen und Eintrittskartenverkäufe mit einer Genauigkeit von 99 Prozent voraus“, sagt Andrew Simnick, Senior Vice President des Art Institute.
[Quelle](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Kundensegmentierung

Die wirksamsten Marketingstrategien sprechen verschiedene Kundengruppen gezielt auf unterschiedliche Weise an. Clusteranalysen können dabei helfen, Kundengruppen für ein zielgerichteteres Marketing zu identifizieren. Erfahre mehr in dieser [Übersicht zu Clusteranalysen im Marketing](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Herausforderung

Finde einen weiteren Sektor, der von einigen der in diesem Curriculum behandelten Techniken profitiert, und recherchiere, wie er ML einsetzt.

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Wiederholung und Selbststudium

Das Data-Science-Team von Wayfair hat einige interessante Videos darüber veröffentlicht, wie das Unternehmen ML einsetzt. Es lohnt sich, [einen Blick darauf zu werfen](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Aufgabe

[Eine ML-Schnitzeljagd](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->