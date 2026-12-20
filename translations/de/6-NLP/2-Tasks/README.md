# Gängige Aufgaben und Verfahren der Verarbeitung natürlicher Sprache

Bei den meisten *Aufgaben der Verarbeitung natürlicher Sprache* muss der zu verarbeitende Text zerlegt und untersucht werden; die Ergebnisse werden gespeichert oder mit Regeln und Datensätzen abgeglichen. Diese Aufgaben ermöglichen es Programmierenden, die _Bedeutung_ oder _Absicht_ oder lediglich die _Häufigkeit_ von Begriffen und Wörtern in einem Text abzuleiten.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Entdecken wir gängige Verfahren zur Textverarbeitung. In Verbindung mit maschinellem Lernen helfen sie dir, große Textmengen effizient zu analysieren. Bevor wir ML auf diese Aufgaben anwenden, wollen wir jedoch zunächst die Herausforderungen verstehen, denen Fachleute für NLP begegnen.

## Gängige Aufgaben der NLP

Es gibt verschiedene Möglichkeiten, einen Text zu analysieren. Du kannst verschiedene Aufgaben ausführen, um den Text besser zu verstehen und Schlussfolgerungen zu ziehen. Üblicherweise führst du diese Aufgaben nacheinander aus.

### Tokenisierung

Wahrscheinlich müssen die meisten NLP-Algorithmen als Erstes den Text in Tokens oder Wörter aufteilen. Das klingt einfach, doch Satzzeichen sowie die Wort- und Satztrennzeichen verschiedener Sprachen müssen berücksichtigt werden, was die Aufgabe knifflig machen kann. Möglicherweise musst du verschiedene Methoden verwenden, um die Grenzen zu bestimmen.

![Tokenisierung](../../../../translated_images/de/tokenization.1641a160c66cd2d9.webp)
> Tokenisierung eines Satzes aus **Stolz und Vorurteil**. Infografik von [Jen Looper](https://twitter.com/jenlooper)

### Einbettungen

[Worteinbettungen](https://wikipedia.org/wiki/Word_embedding) sind eine Möglichkeit, deine Textdaten in Zahlen umzuwandeln. Dabei werden Wörter so eingebettet, dass Wörter mit ähnlicher Bedeutung oder Wörter, die häufig zusammen verwendet werden, nahe beieinander gruppiert werden.

![Worteinbettungen](../../../../translated_images/de/embedding.2cf8953c4b3101d1.webp)
> „Ich habe die größte Achtung vor Ihren Nerven, sie sind meine alten Freunde.“ – Worteinbettungen für einen Satz aus **Stolz und Vorurteil**. Infografik von [Jen Looper](https://twitter.com/jenlooper)

✅ Probiere [dieses interessante Tool](https://projector.tensorflow.org/) aus, um mit Worteinbettungen zu experimentieren. Wenn du auf ein Wort klickst, werden Gruppen ähnlicher Wörter angezeigt: „toy“ wird mit „disney“, „lego“, „playstation“ und „console“ gruppiert.

### Parsing und Wortarten-Tagging

Jedes tokenisierte Wort kann als Wortart gekennzeichnet werden – als Substantiv, Verb oder Adjektiv. Der Satz `the quick red fox jumped over the lazy brown dog` könnte mit fox = Substantiv und jumped = Verb als Wortarten markiert werden.

![Parsing](../../../../translated_images/de/parse.d0c5bbe1106eae8f.webp)

> Parsing eines Satzes aus **Stolz und Vorurteil**. Infografik von [Jen Looper](https://twitter.com/jenlooper)

Beim Parsing wird erkannt, welche Wörter in einem Satz miteinander verbunden sind – zum Beispiel `the quick red fox jumped` ist eine Adjektiv-Substantiv-Verb-Folge, die sich von der `lazy brown dog` Folge unterscheidet.  

### Wort- und Phrasenhäufigkeiten

Ein nützliches Verfahren zur Analyse eines großen Textbestands besteht darin, ein Wörterbuch mit allen interessierenden Wörtern oder Phrasen und ihrer jeweiligen Häufigkeit zu erstellen. Die Phrase `the quick red fox jumped over the lazy brown dog` hat eine Worthäufigkeit von 2 für den Artikel „the“.

Sehen wir uns einen Beispieltext an, in dem wir die Häufigkeit von Wörtern zählen. Rudyard Kiplings Gedicht „The Winners“ enthält die folgende Strophe:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Da bei Phrasenhäufigkeiten die Groß- und Kleinschreibung je nach Bedarf ignoriert oder berücksichtigt werden kann, hat die Phrase `a friend` eine Häufigkeit von 2 und `the` eine Häufigkeit von 6, und `travels` kommt 2-mal vor.

### N-Gramme

Ein Text kann in Wortfolgen einer festgelegten Länge unterteilt werden: ein einzelnes Wort (Unigramm), zwei Wörter (Bigramme), drei Wörter (Trigramme) oder eine beliebige Anzahl von Wörtern (N-Gramme).

Zum Beispiel erzeugt `the quick red fox jumped over the lazy brown dog` bei einer N-Gramm-Größe von 2 die folgenden N-Gramme:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Man kann sich das leichter als ein über den Satz gleitendes Fenster vorstellen. Hier sind N-Gramme aus jeweils 3 Wörtern dargestellt; in jedem Satz ist das N-Gramm fett hervorgehoben:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![Gleitfenster für N-Gramme](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N-Gramm-Wert 3: Infografik von [Jen Looper](https://twitter.com/jenlooper)

### Extraktion von Nominalphrasen

In den meisten Sätzen gibt es ein Substantiv, das Subjekt oder Objekt des Satzes ist. Im Englischen ist es oft daran zu erkennen, dass ihm „a“, „an“ oder „the“ vorangestellt ist. Das Subjekt oder Objekt eines Satzes durch „Extraktion der Nominalphrase“ zu bestimmen, ist eine gängige NLP-Aufgabe, wenn die Bedeutung eines Satzes ermittelt werden soll.

✅ Kannst du in dem Satz „Ich kann weder die Stunde noch den Ort, den Blick oder die Worte genau bestimmen, die den Grundstein legten. Das ist zu lange her. Ich war bereits mittendrin, bevor mir klar wurde, dass ich angefangen hatte.“ die Nominalphrasen erkennen?

Im Satz `the quick red fox jumped over the lazy brown dog` gibt es 2 Nominalphrasen: **quick red fox** und **lazy brown dog**.

### Sentimentanalyse

Ein Satz oder Text kann daraufhin analysiert werden, ob er *positiv* oder *negativ* ist. Das Sentiment wird anhand von *Polarität* und *Objektivität/Subjektivität*. Die Polarität wird auf einer Skala von -1,0 bis 1,0 gemessen (von negativ bis positiv) und auf einer Skala von 0,0 bis 1,0 (von am objektivsten bis am subjektivsten).

✅ Später lernst du verschiedene Möglichkeiten kennen, mithilfe von maschinellem Lernen das Sentiment zu bestimmen. Eine Möglichkeit besteht darin, eine Liste von Wörtern und Phrasen zu verwenden, die von Fachleuten als positiv oder negativ kategorisiert wurden, und dieses Modell auf Texte anzuwenden, um einen Polaritätswert zu berechnen. Kannst du erkennen, in welchen Situationen das funktionieren würde und in welchen weniger gut?

NLP-Tools lernen Muster aus den Texten, mit denen sie trainiert wurden. Daher können sie sich je nach Sprache, Dialekt und kulturellem Kontext unterschiedlich verhalten. Ein Sentimentwert erfasst möglicherweise weder Sarkasmus noch Redewendungen, Verneinungen oder den Gesprächskontext. Betrachte den Wert als Hinweis für weitere Untersuchungen, nicht als Urteil über eine Person.

### Flexion

Mithilfe der Flexion kannst du ein Wort nehmen und seine Singular- oder Pluralform bilden.

### Lemmatisierung

Ein *Lemma* ist die Grundform oder das Stichwort einer Wortgruppe, zum Beispiel haben *flew*, *flies*, *flying* das Verb *fly*.

Für die NLP-Forschung stehen außerdem nützliche Datenbanken zur Verfügung, insbesondere:

### WordNet

[WordNet](https://wordnet.princeton.edu/) ist eine Datenbank mit Wörtern, Synonymen, Antonymen und vielen weiteren Informationen zu Wörtern in zahlreichen Sprachen. Sie ist äußerst nützlich, wenn Übersetzungen, Rechtschreibprüfungen oder Sprachwerkzeuge jeglicher Art entwickelt werden sollen.

## NLP-Bibliotheken

Zum Glück musst du nicht alle diese Verfahren selbst entwickeln, denn es gibt hervorragende Python-Bibliotheken, die sie auch für Entwicklerinnen und Entwickler leicht zugänglich machen, die nicht auf die Verarbeitung natürlicher Sprache oder maschinelles Lernen spezialisiert sind. In den nächsten Lektionen findest du weitere Beispiele. Hier lernst du jedoch einige nützliche Beispiele kennen, die dir bei der nächsten Aufgabe helfen.

### Übung – Verwendung der `TextBlob` Bibliothek

Wir verwenden die Bibliothek TextBlob, da sie hilfreiche APIs für diese Aufgaben enthält. TextBlob „steht auf den Schultern von Riesen wie [NLTK](https://nltk.org) und [pattern](https://github.com/clips/pattern)und funktioniert mit beiden hervorragend“. Die API enthält eine beträchtliche Menge an integriertem ML.

> Hinweis: Ein hilfreicher [Schnellstart](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) Leitfaden für TextBlob ist verfügbar und wird erfahrenen Python-Entwicklern empfohlen 

Beim Versuch, *Nominalphrasen*, zu erkennen, bietet TextBlob mehrere Extraktoren zur Auswahl. 

1. Sieh dir `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Was passiert hier? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) an: „Ein Nominalphrasen-Extraktor, der Chunk-Parsing verwendet, das mit dem Trainingskorpus ConLL-2000 trainiert wurde.“ ConLL-2000 bezieht sich auf die Konferenz von 2000 zum computergestützten Lernen natürlicher Sprache. Die Konferenz veranstaltete jedes Jahr einen Workshop, um ein schwieriges NLP-Problem anzugehen. Im Jahr 2000 ging es um das Erkennen von Nominalphrasen. Ein Modell wurde anhand des Wall Street Journal trainiert, wobei „die Abschnitte 15–18 als Trainingsdaten (211727 Tokens) und Abschnitt 20 als Testdaten (47377 Tokens)verwendet wurden“. Den [Beitrag zur Shared Task](https://aclanthology.org/W00-0726/) und die [Ergebnisse](https://ifarm.nl/erikt/research/np-chunking.html).

### Herausforderung – verbessere deinen Bot mit NLP

In der vorherigen Lektion hast du einen sehr einfachen Frage-Antwort-Bot erstellt. Jetzt machst du Marvin etwas einfühlsamer, indem du die Stimmung deiner Eingabe analysierst und eine passende Antwort ausgibst. Außerdem musst du ein `noun_phrase` erkennen und danach fragen.

So gehst du vor, um einen besseren Konversationsbot zu erstellen:

1. Gib Anweisungen aus, die dem Benutzer erklären, wie er mit dem Bot interagiert
2. Starte eine Schleife 
   1. Nimm eine Benutzereingabe entgegen
   2. Wenn der Benutzer den Beenden-Befehl eingegeben hat, beende das Programm
   3. Verarbeite die Benutzereingabe und ermittle eine passende Antwort auf das Sentiment
   4. Wenn im Sentiment eine Nominalphrase erkannt wird, bilde den Plural und bitte um weitere Angaben zu diesem Thema
   5. Gib eine Antwort aus
3. Springe zurück zu Schritt 2

Hier ist ein Codeausschnitt, mit dem sich das Sentiment mithilfe von TextBlob bestimmen lässt. Beachte, dass es nur vier *Abstufungen* für Sentiment-Antworten gibt (du kannst aber gern weitere hinzufügen):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Hier findest du eine Beispielausgabe zur Orientierung (Die Benutzereingaben stehen in den Zeilen, die mit >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

beginnen. Eine mögliche Lösung für die Aufgabe ist [hier](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Wissensüberprüfung

1. Glaubst du, die einfühlsamen Antworten würden jemanden „täuschen“ und glauben lassen, der Bot habe ihn tatsächlich verstanden?
2. Wird der Bot durch das Erkennen der Nominalphrase „glaubwürdiger“?
3. Warum ist es sinnvoll, eine „Nominalphrase“ aus einem Satz zu extrahieren?

---

Implementiere den Bot aus der vorherigen Wissensüberprüfung und teste ihn an einem Freund oder einer Freundin. Kann er diese Person täuschen? Kannst du deinen Bot „glaubwürdiger“ machen?

## 🚀 Herausforderung

Wähle eine Aufgabe aus der vorherigen Wissensüberprüfung und versuche, sie zu implementieren. Teste den Bot an einem Freund oder einer Freundin. Kann er diese Person täuschen? Kannst du deinen Bot „glaubwürdiger“ machen?

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Wiederholung und Selbststudium

In den nächsten Lektionen erfährst du mehr über Sentimentanalyse. Informiere dich über dieses interessante Verfahren, zum Beispiel in Artikeln wie diesen auf [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Aufgabe 

[Lass einen Bot antworten](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->