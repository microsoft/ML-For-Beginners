# Einführung in die Verarbeitung natürlicher Sprache

Diese Lektion behandelt einen kurzen Überblick über die Geschichte und wichtige Konzepte der *Verarbeitung natürlicher Sprache*, eines Teilgebiets der *Computerlinguistik*.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Einführung

NLP, wie es allgemein genannt wird, ist eines der bekanntesten Gebiete, in denen maschinelles Lernen angewendet und in Software für den praktischen Einsatz integriert wurde.

✅ Fallen dir Programme ein, die du täglich verwendest und in denen wahrscheinlich NLP integriert ist? Wie sieht es mit Textverarbeitungsprogrammen oder mobilen Apps aus, die du regelmäßig nutzt?

Du lernst Folgendes kennen:

- **Die Idee von Sprachen**. Wie Sprachen entstanden sind und welche die wichtigsten Forschungsgebiete waren.
- **Definitionen und Konzepte**. Du lernst außerdem Definitionen und Konzepte dazu kennen, wie Computer Text verarbeiten, einschließlich Parsing, Grammatik sowie dem Erkennen von Substantiven und Verben. In dieser Lektion gibt es einige Programmieraufgaben und mehrere wichtige Konzepte, deren Umsetzung du später in den folgenden Lektionen programmieren lernst.

## Computerlinguistik

Die Computerlinguistik ist ein Forschungs- und Entwicklungsgebiet, das seit vielen Jahrzehnten untersucht, wie Computer mit Sprachen arbeiten und sie sogar verstehen, übersetzen und zur Kommunikation nutzen können. Die Verarbeitung natürlicher Sprache (NLP) ist ein verwandtes Gebiet, das sich damit befasst, wie Computer „natürliche“, also menschliche, Sprachen verarbeiten können.

### Beispiel – Spracheingabe am Telefon

Wenn du schon einmal etwas in dein Telefon diktiert hast, statt es einzutippen, oder einem virtuellen Assistenten eine Frage gestellt hast, wurde deine Sprache in Text umgewandelt und anschließend verarbeitet oder *geparst* und zwar ausgehend von der Sprache, die du gesprochen hast. Die erkannten Schlüsselwörter wurden dann in ein Format umgewandelt, das das Telefon oder der Assistent verstehen und entsprechend verarbeiten konnte.

![Verständnis](../../../../translated_images/de/comprehension.619708fc5959b0f6.webp)
> Echtes Sprachverständnis ist schwierig! Bild von [Jen Looper](https://twitter.com/jenlooper)

### Wie wird diese Technologie ermöglicht?

Möglich wird dies, weil jemand ein Computerprogramm dafür geschrieben hat. Vor einigen Jahrzehnten sagten Science-Fiction-Autoren voraus, dass Menschen hauptsächlich mit ihren Computern sprechen würden und diese immer genau verstehen würden, was gemeint war. Leider stellte sich heraus, dass dies ein schwierigeres Problem war, als viele gedacht hatten. Obwohl wir es heute viel besser verstehen, gibt es nach wie vor erhebliche Herausforderungen, wenn es darum geht, eine „perfekte“ Verarbeitung natürlicher Sprache zu erreichen und die Bedeutung eines Satzes zu verstehen. Besonders schwierig ist es, Humor zu verstehen oder Emotionen wie Sarkasmus in einem Satz zu erkennen.

Vielleicht erinnerst du dich an dieser Stelle an den Grammatikunterricht in der Schule, in dem die Lehrkraft die Satzglieder und Wortarten behandelt hat. In manchen Ländern lernen Schülerinnen und Schüler Grammatik und Linguistik als eigenes Fach, in vielen anderen gehören diese Themen zum Sprachunterricht: entweder zum Unterricht in der eigenen Muttersprache in der Grundschule (also zum Lesen- und Schreibenlernen) und vielleicht zu einer zweiten Sprache in der Sekundarstufe oder weiterführenden Schule. Mach dir keine Sorgen, wenn du Substantive nicht sicher von Verben oder Adverbien von Adjektiven unterscheiden kannst!

Wenn dir der Unterschied zwischen dem *Simple Present* und dem *Present Progressive*, Schwierigkeiten bereitet, geht es dir wie vielen anderen. Das ist für viele Menschen schwierig, sogar für Muttersprachlerinnen und Muttersprachler. Die gute Nachricht ist, dass Computer formale Regeln sehr gut anwenden können. Du lernst, Code zu schreiben, der einen Satz genauso gut wie ein Mensch *parsen* kann. Die größere Herausforderung, mit der du dich später beschäftigen wirst, besteht darin, die *Bedeutung*, und die *Stimmung*, eines Satzes zu verstehen.

## Voraussetzungen

Die wichtigste Voraussetzung für diese Lektion ist, dass du die Sprache der Lektion lesen und verstehen kannst. Es gibt keine mathematischen Aufgaben oder Gleichungen zu lösen. Die ursprüngliche Fassung dieser Lektion wurde zwar auf Englisch verfasst, sie wurde aber auch in andere Sprachen übersetzt. Vielleicht liest du also eine Übersetzung. Es gibt Beispiele, in denen verschiedene Sprachen verwendet werden (um die unterschiedlichen Grammatikregeln verschiedener Sprachen zu vergleichen). Diese Beispiele sind *nicht* übersetzt, wohl aber die Erläuterungen. Die Bedeutung sollte daher klar sein.

Für die Programmieraufgaben verwendest du Python. Die Beispiele nutzen Python 3.8.

In diesem Abschnitt benötigst und verwendest du Folgendes:

- **Python 3 – Grundkenntnisse**.  Grundkenntnisse in der Programmiersprache Python 3. In dieser Lektion werden Eingaben, Schleifen, das Lesen von Dateien und Arrays verwendet.
- **Visual Studio Code + Erweiterung**. Wir verwenden Visual Studio Code und die Python-Erweiterung. Du kannst auch eine Python-IDE deiner Wahl verwenden.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) ist eine vereinfachte Textverarbeitungsbibliothek für Python. Folge den Anweisungen auf der TextBlob-Website, um sie auf deinem System zu installieren (Installiere auch die Korpora, wie unten gezeigt):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tipp: Du kannst Python direkt in VS-Code-Umgebungen ausführen. Weitere Informationen findest du in der [Dokumentation](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Mit Maschinen sprechen

Die Versuche, Computer dazu zu bringen, menschliche Sprache zu verstehen, reichen Jahrzehnte zurück. Einer der ersten Wissenschaftler, der sich mit der Verarbeitung natürlicher Sprache beschäftigte, war *Alan Turing*.

### Der „Turing-Test“

Als Turing in den 1950er-Jahren *künstliche Intelligenz* erforschte, überlegte er, ob man einen Menschen und einen Computer einem Gesprächstest unterziehen könnte, der (über schriftliche Nachrichten) stattfindet, wobei die menschliche Person im Gespräch nicht weiß, ob sie sich mit einem anderen Menschen oder einem Computer unterhält.

Wenn der Mensch nach einer gewissen Gesprächsdauer nicht feststellen könnte, ob die Antworten von einem Computer stammten, könnte man dann sagen, dass der Computer *denkt*?

### Die Inspiration – „das Imitationsspiel“

Die Idee dazu stammte von einem Gesellschaftsspiel namens *Das Imitationsspiel* Dabei befindet sich eine fragende Person allein in einem Raum und soll herausfinden, welche von zwei Personen (in einem anderen Raum) jeweils männlich beziehungsweise weiblich ist. Die fragende Person kann Nachrichten schicken und muss versuchen, Fragen zu stellen, deren schriftliche Antworten das Geschlecht der unbekannten Person erkennen lassen. Natürlich versuchen die Personen im anderen Raum, die fragende Person auszutricksen, indem sie so antworten, dass sie in die Irre geführt oder verwirrt wird, während sie zugleich den Anschein erwecken, ehrlich zu antworten.

### Eliza entwickeln

In den 1960er-Jahren entwickelte ein MIT-Wissenschaftler namens *Joseph Weizenbaum* das Programm [*Eliza*](https://wikipedia.org/wiki/ELIZA), einen Computer-„Therapeuten“, der der menschlichen Person Fragen stellte und den Eindruck erweckte, ihre Antworten zu verstehen. Eliza konnte zwar Sätze parsen, bestimmte grammatische Strukturen und Schlüsselwörter erkennen und so angemessene Antworten geben, aber man konnte nicht sagen, dass sie den Satz *verstand* . Wenn Eliza einen Satz im Muster "**Ich bin** <u>traurig</u>vorgelegt bekam, konnte sie beispielsweise Wörter im Satz umstellen und ersetzen, um die Antwort „Wie lange bist **du schon** <u>traurig</u>". 

?“ zu bilden. Dadurch entstand der Eindruck, Eliza hätte die Aussage verstanden und würde eine passende Folgefrage stellen. Tatsächlich änderte sie jedoch lediglich die Zeitform und fügte einige Wörter hinzu. Wenn Eliza kein Schlüsselwort erkannte, auf das sie eine Antwort parat hatte, gab sie stattdessen eine zufällige Antwort, die zu vielen verschiedenen Aussagen passen konnte. Eliza ließ sich leicht täuschen: Wenn jemand beispielsweise schrieb: "**Du bist** ein <u>Fahrrad</u>“, könnte sie mit „Wie lange bin **ich schon** ein <u>Fahrrad</u>?“ antworten, statt eine durchdachtere Antwort zu geben.

[![Ein Gespräch mit Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Klicke auf das Bild oben, um ein Video über das ursprüngliche ELIZA-Programm anzusehen

> Hinweis: Wenn du ein ACM-Konto hast, kannst du die ursprüngliche Beschreibung von [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) lesen, die 1966 veröffentlicht wurde. Alternativ kannst du auf [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Übung – einen einfachen Gesprächs-Bot programmieren

Ein Gesprächs-Bot wie Eliza ist ein Programm, das Eingaben von Nutzenden abfragt und scheinbar intelligent versteht und darauf reagiert. Anders als Eliza wird unser Bot nicht über mehrere Regeln verfügen, die den Eindruck eines intelligenten Gesprächs erwecken. Stattdessen wird unser Bot nur eine einzige Fähigkeit haben: das Gespräch mit zufälligen Antworten am Laufen zu halten, die in fast jedem einfachen Gespräch funktionieren könnten.

### Der Plan

Die Schritte zum Erstellen eines Gesprächs-Bots:

1. Gib Anweisungen aus, die erklären, wie man mit dem Bot interagiert
2. Starte eine Schleife
   1. Nimm eine Eingabe der nutzenden Person entgegen
   2. Wenn die nutzende Person das Beenden verlangt, beende das Programm
   3. Verarbeite die Eingabe und ermittle eine Antwort (In diesem Fall ist die Antwort eine zufällige Auswahl aus einer Liste allgemeiner möglicher Antworten)
   4. Gib die Antwort aus
3. Kehre zu Schritt 2 zurück

### Den Bot erstellen

Erstellen wir jetzt den Bot. Wir beginnen mit der Definition einiger Ausdrücke.

1. Erstelle diesen Bot selbst in Python mit den folgenden zufälligen Antworten:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Hier siehst du eine Beispielausgabe als Orientierung (Die Eingaben der nutzenden Person stehen in den Zeilen, die mit `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Eine mögliche Lösung für die Aufgabe ist [hier](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Herausforderung

Wähle eines der obigen Elemente „Anhalten und nachdenken“ aus und versuche entweder, es in Code umzusetzen, oder schreibe eine Lösung in Pseudocode auf Papier.

In der nächsten Lektion lernst du einige weitere Ansätze zum Parsen natürlicher Sprache und zum maschinellen Lernen kennen.

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Wiederholung und Selbststudium

Sieh dir die folgenden Quellen als weiterführende Lektüre an.

### Quellen

1. Schubert, Lenhart, „Computerlinguistik“, *The Stanford Encyclopedia of Philosophy* (Ausgabe Frühjahr 2020), Edward N. Zalta (Hrsg.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University: „Über WordNet.“ [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Aufgabe 

[Suche nach einem Bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->