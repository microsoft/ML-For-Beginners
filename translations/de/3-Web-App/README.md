# Erstellen Sie eine Web-App für Ihr ML-Modell

In diesem Abschnitt des Lehrplans lernen Sie ein angewandtes ML-Thema kennen: wie Sie Ihr Scikit-learn-Modell als Datei speichern, die für Vorhersagen innerhalb einer Webanwendung verwendet werden kann. Nachdem Sie das Modell gespeichert haben, erfahren Sie, wie Sie es in einer mit Flask erstellten Web-App verwenden. Zuerst erstellen Sie ein Modell anhand von Daten zu UFO-Sichtungen! Anschließend erstellen Sie eine Web-App, in der Sie eine Anzahl von Sekunden sowie einen Breiten- und Längengrad eingeben können, um vorherzusagen, welches Land eine UFO-Sichtung gemeldet hat.

![UFO-Parkplatz](../../../translated_images/de/ufo.9e787f5161da9d4d.webp)

Foto von <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> auf <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Lektionen

1. [Eine Web-App erstellen](1-Web-App/README.md)

## Danksagungen

„Eine Web-App erstellen“ wurde mit ♥️ geschrieben von [Jen Looper](https://twitter.com/jenlooper).

♥️ Die Quizfragen wurden von Rohan Raj geschrieben.

Der Datensatz enthält UFO-Sichtungen, die beim National UFO Reporting Center gemeldet wurden (NUFORC). Er wurde ursprünglich veröffentlicht auf [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (archivierte Kopie), und dieses Repository enthält ihn als [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Die Architektur der Web-App wurde teilweise angeregt durch die Arbeit von [Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->