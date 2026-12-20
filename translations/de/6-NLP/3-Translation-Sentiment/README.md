# Übersetzung und Sentimentanalyse mit ML

In den vorherigen Lektionen haben Sie gelernt, wie man einen einfachen Bot mit `TextBlob`, einer Bibliothek, die ML im Hintergrund einbettet, um grundlegende NLP-Aufgaben wie die Extraktion von Nominalphrasen auszuführen. Eine weitere wichtige Herausforderung der Computerlinguistik ist die präzise _Übersetzung_ eines Satzes aus einer gesprochenen oder geschriebenen Sprache in eine andere.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Übersetzen ist ein sehr schwieriges Problem, was dadurch erschwert wird, dass es Tausende von Sprachen gibt, deren Grammatikregeln sich stark voneinander unterscheiden können. Ein Ansatz besteht darin, die formalen Grammatikregeln einer Sprache, beispielsweise des Englischen, in eine sprachunabhängige Struktur umzuwandeln und diese anschließend in eine andere Sprache zurückzuübersetzen. Bei diesem Ansatz würden Sie folgende Schritte ausführen:

1. **Identifikation**. Wörter in der Ausgangssprache identifizieren oder als Substantive, Verben usw. kennzeichnen.
2. **Übersetzung erstellen**. Eine direkte Übersetzung jedes Wortes im Format der Zielsprache erzeugen.

### Beispielsatz: vom Englischen ins Irische

Im „Englischen“ besteht der Satz _Ich fühle mich glücklich_ aus drei Wörtern in folgender Reihenfolge:

- **Subjekt** (Ich)
- **Verb** (fühle)
- **Adjektiv** (glücklich)

Im Irischen hat derselbe Satz jedoch eine ganz andere grammatische Struktur – Gefühle wie "*glücklich*" oder "*traurig*" werden so ausgedrückt, als seien sie *auf* dir.

Der englische Ausdruck `I feel happy` würde auf Irisch lauten `Tá athas orm`. Eine *wörtliche* Übersetzung wäre `Happy is upon me`.

Ein irischsprachiger Mensch würde bei einer Übersetzung ins Englische sagen `I feel happy`, nicht `Happy is upon me`, denn er versteht die Bedeutung des Satzes, auch wenn die Wörter und die Satzstruktur anders sind.

Die formale Satzstellung im Irischen lautet:

- **Verb** (Tá, also „ist“)
- **Adjektiv** (áthas, also „glücklich“)
- **Subjekt** (orm, also „auf mir“)

## Übersetzung

Ein naives Übersetzungsprogramm könnte nur einzelne Wörter übersetzen und dabei die Satzstruktur ignorieren.

✅ Wenn Sie als Erwachsene oder Erwachsener eine zweite (oder dritte oder weitere) Sprache gelernt haben, haben Sie vielleicht damit begonnen, in Ihrer Muttersprache zu denken, einen Begriff im Kopf Wort für Wort in die zweite Sprache zu übersetzen und dann Ihre Übersetzung auszusprechen. Ähnlich funktionieren naive Computerübersetzungsprogramme. Um fließend zu sprechen, ist es wichtig, diese Phase zu überwinden!

Naive Übersetzungen führen zu schlechten (und manchmal urkomischen) Fehlübersetzungen: `I feel happy` wird wörtlich übersetzt zu `Mise bhraitheann athas` auf Irisch. Das bedeutet (wörtlich) `me feel happy` und ist kein gültiger irischer Satz. Obwohl Englisch und Irisch auf zwei benachbarten Inseln gesprochen werden, sind es sehr unterschiedliche Sprachen mit unterschiedlichen grammatischen Strukturen.

> Sie können sich Videos über irische Sprachtraditionen ansehen, zum Beispiel [dieses hier](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Ansätze des maschinellen Lernens

Bisher haben Sie den Ansatz der Verarbeitung natürlicher Sprache kennengelernt, der auf formalen Regeln beruht. Ein anderer Ansatz besteht darin, die Bedeutung der Wörter zu ignorieren und _stattdessen mithilfe von maschinellem Lernen Muster zu erkennen_. Das kann bei der Übersetzung funktionieren, wenn Sie über große Mengen an Text verfügen (einen *Textkorpus*) oder Texte (*Textkorpora*) sowohl in der Ausgangs- als auch in der Zielsprache.

Betrachten wir zum Beispiel *Stolz und Vorurteil*, einen bekannten englischen Roman, den Jane Austen 1813 verfasst hat. Wenn Sie das Buch auf Englisch und eine menschliche Übersetzung des Buches ins *Französische*, heranziehen, können Sie Wendungen erkennen, die in einer Sprache _idiomatisch_ in die andere übersetzt werden. Das probieren Sie gleich aus.

Wenn beispielsweise ein englischer Ausdruck wie `I have no money` wörtlich ins Französische übersetzt wird, könnte daraus `Je n'ai pas de monnaie`werden. „Monnaie“ ist ein kniffliger französischer „falscher Freund“, denn „money“ und „monnaie“ sind keine Synonyme. Eine bessere Übersetzung, die ein Mensch wählen könnte, wäre `Je n'ai pas d'argent`, denn sie vermittelt besser, dass Sie kein Geld haben, (anstatt „Kleingeld“, was „monnaie“ bedeutet).

![monnaie](../../../../translated_images/de/monnaie.606c5fa8369d5c3b.webp)

> Bild von [Jen Looper](https://twitter.com/jenlooper)

Wenn ein ML-Modell genügend menschliche Übersetzungen als Trainingsmaterial hat, kann es die Übersetzungsgenauigkeit verbessern, indem es häufige Muster in Texten erkennt, die zuvor von kompetenten Muttersprachlern beider Sprachen übersetzt wurden.

### Optionale Übung – maschinelle Übersetzung

`TextBlob.translate()` wurde in TextBlob 0.18.0 entfernt. Die folgenden Übungen zur lokalen Sentimentanalyse verwenden `TextBlob` und benötigen keinen Übersetzungsdienst. Wenn Sie maschinelle Übersetzung ausprobieren möchten, können Sie optional `GoogleTranslator` aus der Bibliothek `deep-translator` verwenden.

Eine Live-Übersetzung ist optional. Wenn Sie Internetzugang haben und Google Übersetzer verfügbar ist, installieren Sie die Bibliotheken in Ihrer aktiven Python-Umgebung:

```bash
python -m pip install deep-translator textblob
```

Probieren Sie die berühmte erste Zeile von **Stolz und Vorurteil**. Wenn Sie dieses Beispiel ausführen, wird der Satz an den externen Übersetzungsdienst von Google gesendet. Verwenden Sie daher nur diesen veröffentlichten Text von Jane Austen, niemals persönliche, private oder vertrauliche Texte:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Übersetzer kann eine Übersetzung wie diese liefern: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!“. Dies ist ein anschauliches Beispiel und nicht die Ausgabe Ihres aktuellen Durchlaufs; die genaue Ausgabe kann sich ändern, wenn der Dienst aktualisiert wird.

Vergleichen Sie dies mit der französischen Übersetzung des Buches von V. Leconte und Ch. Pressoir aus dem Jahr 1932:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.“

Die Fassung von 1932 enthält Einzelheiten, die im ursprünglichen Satz nicht vorkommen. Überlegen Sie anhand der Beispiele, wie sich Übersetzungsentscheidungen auf Bedeutung und Kontext auswirken können. Weder maschinelle noch menschliche Übersetzungen sind immer besser.

> Was passiert hier? Im Hintergrund `GoogleTranslator` wird Google Übersetzer verwendet, eine hochentwickelte KI, die Millionen von Wendungen analysieren kann, um die für die jeweilige Aufgabe am besten geeigneten Formulierungen vorherzusagen. Für dieses Beispiel ist eine Internetverbindung erforderlich, aber kein API-Schlüssel. Der Text wird an einen externen Dienst gesendet. Verwenden Sie daher keine vertraulichen oder privaten Texte. Die Verfügbarkeit des Dienstes und Ratenbegrenzungen können sich auf die Übung auswirken.

Wenn Sie nicht auf Google Übersetzer zugreifen können oder der Dienst nicht verfügbar ist beziehungsweise eine Ratenbegrenzung erreicht hat, überspringen Sie das Live-Beispiel und verwenden Sie die beiden Beispiele oben. Sie müssen weder Französisch können noch eine Bibliothek installieren: Der englische Satz besagt, dass von einem wohlhabenden, unverheirateten Mann erwartet wird, dass er eine Ehefrau möchte. Im Text von 1932 wird anschließend beschrieben, wie die Nachbarn ihn als möglichen Ehemann für ihre Töchter betrachten. Dieser Kontext hilft Ihnen, die Bedeutung zu erörtern, aber allein die Länge sagt nichts über Genauigkeit oder Tonfall aus. Überlegen Sie dann:

- Welche Gedanken aus dem englischen Satz kommen in den beiden Beispielen vor? Welcher zusätzliche Gedanke findet sich im Text von 1932?
- Wie wirkt sich dieser zusätzliche Kontext auf Bedeutung und Genauigkeit aus?
- Was fällt Ihnen bei Länge und Formulierung auf? Welche Beurteilungen der genauen Bedeutung oder des Tonfalls würden Französischkenntnisse voraussetzen?
- Wird eine Übersetzung automatisch besser, wenn sie zusätzliche Einzelheiten enthält? Warum oder warum nicht?

✅ Wenn eine Live-Übersetzung verfügbar ist, probieren Sie weitere Sätze aus. Vergleichen Sie die Ergebnisse mit den Beispielen und diskutieren Sie, wann unterschiedliche Übersetzungsentscheidungen sinnvoll sein könnten.

## Sentimentanalyse

Ein weiterer Bereich, in dem maschinelles Lernen sehr gut funktionieren kann, ist die Sentimentanalyse. Bei einem Ansatz ohne ML werden Wörter und Wendungen als „positiv“ oder „negativ“ eingestuft. Anschließend wird bei einem neuen Text die Gesamtzahl der positiven, negativen und neutralen Wörter berechnet, um die allgemeine Stimmung zu bestimmen. 

Dieser Ansatz lässt sich leicht täuschen, wie Sie vielleicht bei der Marvin-Aufgabe gesehen haben – der Satz `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` drückt sarkastisch eine negative Stimmung aus, doch der einfache Algorithmus stuft „great“, „wonderful“ und „glad“ als positiv sowie „waste“, „lost“ und „dark“ als negativ ein. Die Gesamtstimmung wird durch diese widersprüchlichen Wörter beeinflusst.

✅ Halten Sie kurz inne und überlegen Sie, wie wir Menschen Sarkasmus vermitteln. Die Betonung spielt dabei eine große Rolle. Sagen Sie den Satz „Na ja, der Film war großartig“ auf verschiedene Arten, um herauszufinden, wie Ihre Stimme Bedeutung vermittelt.

### ML-Ansätze

Beim ML-Ansatz würde man manuell negative und positive Textsammlungen zusammentragen – Tweets, Filmkritiken oder andere Texte, zu denen Menschen eine Bewertung abgegeben haben *und* eine schriftliche Meinung verfasst haben. Anschließend können NLP-Techniken auf Meinungen und Bewertungen angewendet werden, sodass Muster sichtbar werden (z. B. enthalten positive Filmkritiken häufiger die Wendung „Oscar-würdig“ als negative, oder in positiven Restaurantkritiken steht viel öfter „Gourmet“ als „ekelhaft“).

> ⚖️ **Beispiel**: Wenn Sie im Büro eines Politikers arbeiten und über ein neues Gesetz beraten wird, könnten Bürger dem Büro E-Mails schreiben, in denen sie das betreffende Gesetz unterstützen oder sich dagegen aussprechen. Nehmen wir an, Sie sollen die E-Mails lesen und in zwei Stapel sortieren: *dafür* und *dagegen*. Bei sehr vielen E-Mails könnte es Sie überfordern, sie alle zu lesen. Wäre es nicht praktisch, wenn ein Bot alle E-Mails für Sie lesen, verstehen und Ihnen sagen könnte, in welchen Stapel jede einzelne gehört? 
> 
> Eine Möglichkeit, das zu erreichen, besteht darin, maschinelles Lernen einzusetzen. Sie würden das Modell mit einem Teil der *dagegen gerichteten* E-Mails und einem Teil der *dafür gerichteten* E-Mails trainieren. Das Modell würde Wendungen und Wörter mit der Ablehnung beziehungsweise der Zustimmung in Verbindung bringen, *aber den Inhalt nicht verstehen,*, sondern nur erkennen, dass bestimmte Wörter und Muster mit höherer Wahrscheinlichkeit in einer *gegen* oder einer *für* sprechenden E-Mail vorkommen. Sie könnten das Modell mit E-Mails testen, die Sie nicht zum Trainieren verwendet haben, und prüfen, ob es zum selben Schluss kommt wie Sie. Sobald Sie mit der Genauigkeit des Modells zufrieden sind, könnten Sie künftige E-Mails verarbeiten lassen, ohne jede einzelne lesen zu müssen.

✅ Erinnert Sie dieser Vorgang an Abläufe, die Sie in früheren Lektionen kennengelernt haben?

## Übung – Sätze mit bestimmter Stimmung

Die Stimmung wird mit einem Wert für die *Polarität* zwischen -1 und 1 gemessen. Dabei steht -1 für die negativste und 1 für die positivste Stimmung. Außerdem wird mit einem Wert zwischen 0 und 1 die Objektivität (0) und Subjektivität (1).

Werfen Sie noch einmal einen Blick auf Jane Austens *Stolz und Vorurteil*. Der Text ist hier verfügbar: [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Das folgende Beispiel zeigt ein kurzes Programm, das die Stimmung im ersten und letzten Satz des Buches analysiert und die Polarität sowie die Subjektivität der Stimmung ausgibt/sowie den Objektivitätswert.

Diese Übung wird lokal mit TextBlob ausgeführt, das in den [Kursanforderungen](../../../../requirements.txt)enthalten ist. Wenn Sie nur diese Übung bearbeiten, installieren Sie es mit `python -m pip install textblob` in Ihrer aktiven Umgebung. Sie benötigen weder den Buchdownload noch `deep-translator` müssen Sie die Stimmung dieser beiden Sätze bewerten.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Lesen Sie die `polarity` und `subjectivity` Werte neben den einzelnen Sätzen. Welchen Satz bewertet TextBlob als positiver? Vergleichen Sie diese Einschätzung mit Ihrer eigenen Beurteilung der Wörter *Glück* und *größte Dankbarkeit*.

## Herausforderung – Polarität der Stimmung prüfen

Ihre Aufgabe ist es, mithilfe der Polarität der Stimmung festzustellen, ob *Stolz und Vorurteil* mehr durch und durch positive als durch und durch negative Sätze enthält. Für diese Aufgabe können Sie annehmen, dass ein Polaritätswert von 1 beziehungsweise -1 für eine durch und durch positive beziehungsweise negative Stimmung steht.

**Schritte:**

1. Wählen Sie **Plain Text UTF-8** auf der Seite des Buches bei [Project Gutenberg](https://www.gutenberg.org/ebooks/1342)aus. Speichern Sie die Datei als `pride.txt` im selben Ordner wie das Notebook, das Sie ausführen werden. Entfernen Sie die Metadaten am Anfang und Ende, sodass nur der Buchtext übrig bleibt. Für diese Aufgabe mit dem gesamten Buch benötigt TextBlob außerdem den englischen Satz-Tokenizer von NLTK. Führen Sie dazu `python -m nltk.downloader punkt_tab` einmal in Ihrer aktiven Umgebung aus.
2. Öffnen Sie die Datei in Python und extrahieren Sie den Inhalt als Zeichenfolge
3. Erstellen Sie ein TextBlob-Objekt aus der Buchzeichenfolge
4. Analysieren Sie jeden Satz im Buch in einer Schleife
   1. Speichern Sie Sätze mit einer Polarität von 1 oder -1 in einem Array oder einer Liste positiver beziehungsweise negativer Nachrichten
5. Geben Sie am Ende alle positiven und negativen Sätze aus (getrennt) und jeweils mit ihrer Anzahl.

Hier finden Sie eine Beispiel- [lösung](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Wissensüberprüfung

1. Die Stimmung wird anhand der im Satz verwendeten Wörter bestimmt, aber *versteht* der Code die Wörter?
2. Halten Sie die Polarität der Stimmung für zutreffend, oder anders gesagt: *stimmen* Sie den Bewertungen zu?
   1. Stimmen Sie insbesondere der durchweg **positiven** Polarität der folgenden Sätze zu oder nicht?
      * „Was für einen vortrefflichen Vater ihr habt, Mädchen!“, sagte sie, als die Tür geschlossen war.
      * „Ihre Prüfung von Mr. Darcy ist wohl abgeschlossen, nehme ich an“, sagte Miss Bingley; „und bitte, was ist das Ergebnis?“ „Ich bin völlig davon überzeugt, dass Mr. Darcy keinen Makel hat.
      * Wie wunderbar solche Dinge doch geschehen!
      * Ich verabscheue solche Dinge mehr als alles andere auf der Welt.
      * Charlotte ist, das wage ich zu behaupten, eine ausgezeichnete Verwalterin.
      * „Das ist wirklich entzückend“!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Die nächsten drei Sätze wurden mit einer absolut positiven Stimmung bewertet, doch bei genauerem Lesen sind sie nicht positiv. Warum hielt die Stimmungsanalyse sie für positive Sätze?
      * Wie glücklich werde ich sein, wenn sein Aufenthalt in Netherfield vorbei ist!” „Ich wünschte, ich könnte irgendetwas sagen, um dich zu trösten“, erwiderte Elizabeth; „aber das liegt völlig außerhalb meiner Macht.
      * Wenn ich dich doch nur so glücklich sehen könnte!
      * Unser Kummer, liebe Lizzy, ist sehr groß.
   3. Stimmst du der absoluten **negativen** Polarität der folgenden Sätze zu oder nicht?
      - Alle sind von seinem Stolz angewidert.
      - „Ich würde gern wissen, wie er sich unter Fremden verhält.“ „Das wirst du erfahren – aber mach dich auf etwas sehr Schreckliches gefasst.“
      - Die Pause war für Elizabeths Gefühle schrecklich.
      - Es wäre schrecklich!

✅ Jeder Jane-Austen-Fan wird verstehen, dass sie ihre Bücher oft dazu nutzt, die lächerlicheren Aspekte der englischen Gesellschaft in der Regency-Zeit zu kritisieren. Elizabeth Bennet, die Hauptfigur in *Stolz und Vorurteil*, ist eine scharfsinnige Beobachterin der Gesellschaft (wie die Autorin) und ihre Sprache ist oft stark nuanciert. Sogar Mr. Darcy (der romantische Gegenpart in der Geschichte) bemerkt Elizabeths spielerischen und neckischen Sprachgebrauch: „Ich kenne dich schon lange genug, um zu wissen, dass du großen Spaß daran hast, gelegentlich Ansichten zu vertreten, die in Wirklichkeit nicht deine eigenen sind.“

---

## 🚀 Herausforderung

Kannst du Marvin noch besser machen, indem du weitere Merkmale aus der Benutzereingabe extrahierst?

## [Quiz nach der Vorlesung](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Wiederholung & Selbststudium

Es gibt viele Möglichkeiten, die Stimmung eines Textes einzuschätzen. Überlege, welche geschäftlichen Anwendungen diese Technik nutzen könnten und wie sie fehlschlagen könnten. Kehre zu den *Stolz und Vorurteil* Beispielen oben zurück: Welchen Kontext oder welche Nuance übersieht eine wortbasierte Bewertung?

## Aufgabe 

[Dichterische Freiheit](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->