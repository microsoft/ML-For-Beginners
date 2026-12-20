# Entwicklung von Machine-Learning-Lösungen mit verantwortungsvoller KI
 
![Zusammenfassung verantwortungsvoller KI im Bereich Machine Learning als Sketchnote](../../../../translated_images/de/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote von [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Einführung

In diesem Lehrplan erfahren Sie, wie Machine Learning unseren Alltag beeinflusst und beeinflussen kann. Schon heute sind Systeme und Modelle an alltäglichen Entscheidungen beteiligt, etwa bei medizinischen Diagnosen, Kreditgenehmigungen oder der Betrugserkennung. Daher ist es wichtig, dass diese Modelle zuverlässig funktionieren und vertrauenswürdige Ergebnisse liefern. Wie jede Softwareanwendung können auch KI-Systeme Erwartungen nicht erfüllen oder unerwünschte Ergebnisse liefern. Deshalb ist es unerlässlich, das Verhalten eines KI-Modells verstehen und erklären zu können. 

Stellen Sie sich vor, die Daten, mit denen Sie diese Modelle erstellen, enthalten bestimmte Bevölkerungsgruppen nicht oder nur unzureichend, etwa nach ethnischer Zugehörigkeit, Geschlecht, politischer Einstellung oder Religion. Was geschieht, wenn die Ausgabe des Modells so interpretiert wird, dass sie eine bestimmte Bevölkerungsgruppe bevorzugt? Welche Folgen hat das für die Anwendung? Und was geschieht, wenn das Modell nachteilige Ergebnisse liefert und Menschen dadurch Schaden erleiden? Wer ist für das Verhalten von KI-Systemen verantwortlich? Dies sind einige der Fragen, die wir in diesem Lehrplan behandeln werden. 

In dieser Lektion werden Sie: 

- ein Bewusstsein für die Bedeutung von Fairness im Machine Learning und für damit verbundene Schäden entwickeln.
- sich mit dem Erkennen von Ausreißern und ungewöhnlichen Szenarien vertraut machen, um Zuverlässigkeit und Sicherheit zu gewährleisten
- verstehen, warum es wichtig ist, alle Menschen durch die Entwicklung inklusiver Systeme zu befähigen
- erkunden, wie wichtig der Schutz der Privatsphäre und der Sicherheit von Daten und Menschen ist
- die Bedeutung eines Glass-Box-Ansatzes für die Erklärung des Verhaltens von KI-Modellen erkennen
- bedenken, wie wichtig Verantwortlichkeit für den Aufbau von Vertrauen in KI-Systeme ist

## Voraussetzung

Bitte absolvieren Sie als Voraussetzung den Lernpfad „Prinzipien verantwortungsvoller KI“ und sehen Sie sich das folgende Video zu diesem Thema an:

Erfahren Sie mehr über verantwortungsvolle KI, indem Sie diesem [Lernpfad](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsofts Ansatz für verantwortungsvolle KI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Klicken Sie auf das Bild oben, um das Video „Microsofts Ansatz für verantwortungsvolle KI“ anzusehen

## Fairness

KI-Systeme sollten alle Menschen fair behandeln und ähnliche Personengruppen nicht unterschiedlich beeinflussen. Wenn KI-Systeme beispielsweise Empfehlungen zu medizinischen Behandlungen, Kreditanträgen oder einer Beschäftigung geben, sollten sie allen Menschen mit ähnlichen Symptomen, finanziellen Verhältnissen oder beruflichen Qualifikationen dieselben Empfehlungen geben. Wir alle tragen als Menschen ererbte Vorurteile in uns, die unsere Entscheidungen und Handlungen beeinflussen. Diese Vorurteile können sich in den Daten zeigen, mit denen wir KI-Systeme trainieren. Eine solche Verzerrung kann manchmal unbeabsichtigt entstehen. Oft ist es schwierig, bewusst zu erkennen, wann man Verzerrungen in Daten einbringt. 

**“Unfairness”** umfasst negative Auswirkungen oder „Schäden“ für eine Personengruppe, beispielsweise für Menschen, die nach ethnischer Zugehörigkeit, Geschlecht, Alter oder Behinderung definiert sind. Die wichtigsten mit Fairness verbundenen Schäden lassen sich wie folgt einteilen: 

- **Ressourcenverteilung**, wenn beispielsweise ein Geschlecht oder eine ethnische Gruppe gegenüber einer anderen bevorzugt wird.
- **Servicequalität**. Wenn Sie die Daten für ein bestimmtes Szenario trainieren, die Realität jedoch viel komplexer ist, führt dies zu einem schlecht funktionierenden Service. Ein Beispiel ist ein Seifenspender, der Menschen mit dunkler Haut offenbar nicht erkennen konnte. [Referenz](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Herabwürdigung**. Etwas oder jemanden ungerechtfertigt kritisieren und abwertend bezeichnen. So wurden beispielsweise durch eine Bildbeschriftungstechnologie Bilder dunkelhäutiger Menschen berüchtigterweise fälschlich als Gorillas bezeichnet.
- **Über- oder Unterrepräsentation**. Die Vorstellung, dass eine bestimmte Gruppe in einem bestimmten Beruf nicht vertreten ist, trägt zu Schäden bei, wenn ein Service oder eine Funktion diese Vorstellung immer wieder verstärkt.
- **Stereotypisierung**. Einer bestimmten Gruppe vorab festgelegte Eigenschaften zuzuordnen. Ein Übersetzungssystem zwischen Englisch und Türkisch kann beispielsweise aufgrund von Wörtern mit geschlechtsspezifischen Stereotypen ungenaue Übersetzungen liefern.

![Übersetzung ins Türkische](../../../../translated_images/de/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> Übersetzung ins Türkische

![Rückübersetzung ins Englische](../../../../translated_images/de/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> Rückübersetzung ins Englische

Bei der Entwicklung und dem Testen von KI-Systemen müssen wir sicherstellen, dass die KI fair ist und nicht darauf programmiert wird, voreingenommene oder diskriminierende Entscheidungen zu treffen, die auch Menschen nicht treffen dürfen. Fairness in KI und Machine Learning zu gewährleisten, bleibt eine komplexe soziotechnische Herausforderung. 

### Zuverlässigkeit und Sicherheit

Um Vertrauen aufzubauen, müssen KI-Systeme unter normalen wie auch unerwarteten Bedingungen zuverlässig, sicher und konsistent sein. Es ist wichtig zu wissen, wie sich KI-Systeme in verschiedenen Situationen verhalten, insbesondere bei Ausreißern. Bei der Entwicklung von KI-Lösungen muss besonders darauf geachtet werden, wie eine Vielzahl von Umständen bewältigt werden kann, mit denen die Lösungen konfrontiert werden könnten. Ein autonomes Fahrzeug muss beispielsweise die Sicherheit der Menschen an erste Stelle setzen. Daher muss die KI, die das Fahrzeug steuert, alle möglichen Situationen berücksichtigen, denen es begegnen könnte, etwa Nacht, Gewitter oder Schneestürme, Kinder, die auf die Straße laufen, Haustiere, Straßenbauarbeiten und vieles mehr. Wie zuverlässig und sicher ein KI-System mit einer Vielzahl von Bedingungen umgehen kann, spiegelt wider, wie umfassend Datenwissenschaftler oder KI-Entwickler diese bei der Entwicklung und beim Testen des Systems vorausgesehen haben.  

> [🎥 Klicken Sie hier, um das Video „Zuverlässigkeit und Sicherheit von KI“ anzusehen](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inklusion

KI-Systeme sollten so gestaltet sein, dass sie alle Menschen einbeziehen und befähigen. Bei der Entwicklung und Implementierung von KI-Systemen erkennen Datenwissenschaftler und KI-Entwickler potenzielle Hindernisse im System und beseitigen sie, damit Menschen nicht unbeabsichtigt ausgeschlossen werden. Weltweit leben beispielsweise eine Milliarde Menschen mit Behinderungen. Dank der Fortschritte in der KI können sie im Alltag leichter auf vielfältige Informationen und Möglichkeiten zugreifen. Werden Hindernisse beseitigt, entstehen Innovationsmöglichkeiten und KI-Produkte mit besseren Erfahrungen, von denen alle profitieren. 

> [🎥 Klicken Sie hier, um das Video „Inklusion in der KI“ anzusehen](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Sicherheit und Datenschutz 

KI-Systeme sollten sicher sein und die Privatsphäre der Menschen respektieren. Menschen vertrauen Systemen weniger, wenn diese ihre Privatsphäre, Informationen oder ihr Leben gefährden. Beim Trainieren von Machine-Learning-Modellen stützen wir uns auf Daten, um bestmögliche Ergebnisse zu erzielen. Dabei müssen Herkunft und Integrität der Daten berücksichtigt werden. Wurden die Daten beispielsweise von Nutzern bereitgestellt oder öffentlich zugänglich gemacht? Bei der Arbeit mit den Daten ist es außerdem entscheidend, KI-Systeme zu entwickeln, die vertrauliche Informationen schützen und Angriffen widerstehen können. Mit der zunehmenden Verbreitung von KI wird der Schutz der Privatsphäre und wichtiger persönlicher und geschäftlicher Informationen immer wichtiger und komplexer. Datenschutz- und Datensicherheitsfragen erfordern bei KI besondere Aufmerksamkeit, da der Zugang zu Daten für KI-Systeme unerlässlich ist, um genaue und fundierte Vorhersagen und Entscheidungen über Menschen zu treffen. 

> [🎥 Klicken Sie hier, um das Video „Sicherheit in der KI“ anzusehen](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Als Branche haben wir erhebliche Fortschritte beim Datenschutz und bei der Sicherheit erzielt, insbesondere dank Vorschriften wie der DSGVO (Datenschutz-Grundverordnung). 
- Bei KI-Systemen müssen wir jedoch den Zielkonflikt zwischen dem Bedarf an mehr personenbezogenen Daten, um Systeme persönlicher und effektiver zu machen, und dem Datenschutz anerkennen. 
- Ähnlich wie bei der Entstehung vernetzter Computer mit dem Internet beobachten wir auch einen starken Anstieg der sicherheitsbezogenen Probleme im Zusammenhang mit KI. 
- Gleichzeitig haben wir erlebt, dass KI zur Verbesserung der Sicherheit eingesetzt wird. So basieren die meisten modernen Virenscanner heute auf KI-Heuristiken. 
- Wir müssen sicherstellen, dass unsere Data-Science-Prozesse harmonisch mit den neuesten Datenschutz- und Sicherheitspraktiken zusammenwirken. 


### Transparenz
KI-Systeme sollten verständlich sein. Ein entscheidender Teil der Transparenz besteht darin, das Verhalten von KI-Systemen und ihren Komponenten zu erklären. Um das Verständnis von KI-Systemen zu verbessern, müssen die Beteiligten nachvollziehen können, wie und warum sie funktionieren. So können sie potenzielle Leistungsprobleme, Sicherheits- und Datenschutzbedenken, Verzerrungen, ausschließende Praktiken oder unbeabsichtigte Folgen erkennen. Wir sind außerdem der Meinung, dass diejenigen, die KI-Systeme einsetzen, offen und ehrlich darüber informieren sollten, wann, warum und wie sie sich für deren Einsatz entscheiden – ebenso wie über die Einschränkungen der verwendeten Systeme. Wenn eine Bank beispielsweise ein KI-System zur Unterstützung ihrer Kreditentscheidungen für Verbraucher einsetzt, müssen die Ergebnisse geprüft und die Daten verstanden werden, die die Empfehlungen des Systems beeinflussen. Regierungen beginnen, den Einsatz von KI in verschiedenen Branchen zu regulieren. Daher müssen Datenwissenschaftler und Organisationen darlegen, ob ein KI-System die regulatorischen Anforderungen erfüllt – insbesondere dann, wenn unerwünschte Ergebnisse auftreten. 

> [🎥 Klicken Sie hier, um das Video „Transparenz in der KI“ anzusehen](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Da KI-Systeme so komplex sind, ist es schwierig zu verstehen, wie sie funktionieren und wie ihre Ergebnisse zu interpretieren sind. 
- Dieses mangelnde Verständnis beeinflusst, wie diese Systeme verwaltet, in Betrieb genommen und dokumentiert werden. 
- Noch wichtiger ist, dass dieses mangelnde Verständnis die Entscheidungen beeinflusst, die auf Grundlage der von diesen Systemen erzeugten Ergebnisse getroffen werden. 

### Verantwortlichkeit 
 
Die Menschen, die KI-Systeme entwickeln und einsetzen, müssen für deren Funktionsweise verantwortlich sein. Verantwortlichkeit ist besonders wichtig bei Technologien für sensible Anwendungsbereiche wie der Gesichtserkennung. In letzter Zeit ist die Nachfrage nach Gesichtserkennungstechnologie gestiegen, insbesondere seitens Strafverfolgungsbehörden, die das Potenzial der Technologie beispielsweise bei der Suche nach vermissten Kindern sehen. Diese Technologien könnten jedoch von einer Regierung dazu genutzt werden, die Grundfreiheiten ihrer Bürger zu gefährden, etwa durch die Ermöglichung einer dauerhaften Überwachung bestimmter Personen. Daher müssen Datenwissenschaftler und Organisationen Verantwortung dafür übernehmen, wie sich ihre KI-Systeme auf Einzelpersonen und die Gesellschaft auswirken.

[![Führender KI-Forscher warnt vor Massenüberwachung durch Gesichtserkennung](../../../../translated_images/de/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Klicken Sie auf das Bild oben, um das Video „Warnungen vor Massenüberwachung durch Gesichtserkennung“ anzusehen 

Eine der größten Fragen für unsere Generation – die erste Generation, die KI in die Gesellschaft einführt – lautet letztlich, wie sichergestellt werden kann, dass Computer den Menschen gegenüber rechenschaftspflichtig bleiben und dass diejenigen, die Computer entwickeln, allen anderen gegenüber rechenschaftspflichtig sind.

## Folgenabschätzung 

Vor dem Training eines Machine-Learning-Modells ist es wichtig, eine Folgenabschätzung durchzuführen, um den Zweck des KI-Systems, seine beabsichtigte Verwendung, seinen Einsatzort und die Personen zu verstehen, die mit dem System interagieren werden. Dies ist hilfreich für Gutachter(innen) oder Tester, die das System bewerten, um zu wissen, welche Faktoren bei der Identifizierung potenzieller Risiken und erwarteter Folgen zu berücksichtigen sind.

Bei einer Folgenabschätzung sollten die folgenden Bereiche im Mittelpunkt stehen:

* **Nachteilige Auswirkungen auf Einzelpersonen**.  Es ist wichtig, sich über Einschränkungen oder Anforderungen, nicht unterstützte Anwendungsfälle und bekannte Beschränkungen, die die Leistung des Systems beeinträchtigen, im Klaren zu sein. So wird sichergestellt, dass das System nicht auf eine Weise eingesetzt wird, die Einzelpersonen schaden könnte.
* **Datenanforderungen**.  Wer versteht, wie und wo das System Daten verwenden wird, kann prüfen, welche Datenanforderungen zu berücksichtigen sind (z. B. Datenschutzbestimmungen gemäß DSGVO oder HIPAA). Außerdem sollte geprüft werden, ob Quelle und Umfang der Daten für das Training ausreichen.
* **Zusammenfassung der Auswirkungen**.  Erstellen Sie eine Liste potenzieller Schäden, die durch den Einsatz des Systems entstehen könnten. Prüfen Sie während des gesamten ML-Lebenszyklus, ob die erkannten Probleme gemindert oder behoben werden.
* **Anwendbare Ziele** für jedes der sechs Kernprinzipien. Bewerten Sie, ob die Ziele der einzelnen Prinzipien erreicht werden und ob noch Lücken bestehen.


## Debugging mit verantwortungsvoller KI  

Wie beim Debugging einer Softwareanwendung ist auch beim Debugging eines KI-Systems das Erkennen und Beheben von Problemen im System ein notwendiger Prozess. Zahlreiche Faktoren können dazu führen, dass ein Modell nicht wie erwartet oder nicht verantwortungsvoll funktioniert. Die meisten herkömmlichen Kennzahlen zur Modellleistung sind quantitative Gesamtwerte und reichen nicht aus, um zu analysieren, wie ein Modell gegen die Prinzipien verantwortungsvoller KI verstößt. Außerdem ist ein Machine-Learning-Modell eine Blackbox, sodass nur schwer zu verstehen ist, wodurch seine Ergebnisse zustande kommen, oder zu erklären, warum es einen Fehler macht. Später in diesem Kurs erfahren Sie, wie Sie das Dashboard für verantwortungsvolle KI zum Debuggen von KI-Systemen verwenden können. Das Dashboard bietet Datenwissenschaftlern und KI-Entwicklern ein umfassendes Werkzeug für folgende Aufgaben:

* **Fehleranalyse**.  Ermitteln der Fehlerverteilung des Modells, die sich auf die Fairness oder Zuverlässigkeit des Systems auswirken kann.
* **Modellübersicht**. Ermitteln von Unterschieden in der Modellleistung zwischen verschiedenen Datenkohorten.
* **Datenanalyse**.  Verstehen der Datenverteilung und Erkennen potenzieller Verzerrungen in den Daten, die zu Problemen bei Fairness, Inklusion und Zuverlässigkeit führen könnten.
* **Modellinterpretierbarkeit**. Verstehen, was die Vorhersagen des Modells beeinflusst. Dies hilft dabei, das Verhalten des Modells zu erklären, was für Transparenz und Verantwortlichkeit wichtig ist.


## 🚀 Herausforderung 
 
Um zu verhindern, dass überhaupt erst Schäden entstehen, sollten wir: 

- sicherstellen, dass die an den Systemen arbeitenden Menschen vielfältige Hintergründe und Perspektiven mitbringen 
- in Datensätze investieren, die die Vielfalt unserer Gesellschaft widerspiegeln 
- während des gesamten Machine-Learning-Lebenszyklus bessere Methoden entwickeln, um verantwortungsloses Verhalten von KI zu erkennen und zu korrigieren, wenn es auftritt 

Denken Sie an reale Szenarien, in denen sich die Unzuverlässigkeit eines Modells bei dessen Entwicklung und Nutzung zeigt. Was sollten wir noch berücksichtigen? 

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Wiederholung und Selbststudium 
 
In dieser Lektion haben Sie einige Grundlagen der Konzepte Fairness und Unfairness im Machine Learning kennengelernt.  
 
Sehen Sie sich diesen Workshop an, um tiefer in die Themen einzusteigen: 

- Auf dem Weg zu verantwortungsvoller KI: Prinzipien in die Praxis umsetzen, von Besmira Nushi, Mehrnoosh Sameki und Amit Sharma

[![Responsible-AI-Toolbox: Ein Open-Source-Framework zur Entwicklung verantwortungsvoller KI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Klicken Sie auf das Bild oben, um ein Video anzusehen: RAI Toolbox: Ein Open-Source-Framework zur Entwicklung verantwortungsvoller KI von Besmira Nushi, Mehrnoosh Sameki und Amit Sharma

Lesen Sie außerdem: 

- Microsofts Ressourcenzentrum für verantwortungsvolle KI: [Ressourcen für verantwortungsvolle KI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofts Forschungsgruppe für FATE: [FATE: Fairness, Verantwortlichkeit, Transparenz und Ethik in der KI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [GitHub-Repository der Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Lesen Sie mehr über die Tools in Azure Machine Learning zur Sicherstellung von Fairness:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Aufgabe

[RAI Toolbox erkunden](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->