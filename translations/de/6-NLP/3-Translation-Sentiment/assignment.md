# Poetische Freiheit

## Anleitung

Verwenden Sie [Gedichte von Emily Dickinson aus PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) um zu untersuchen, wie gut ein Stimmungswert den Ton eines Gedichts erfasst. Die Antwort enthält den Titel und die Zeilen jedes Gedichts. Speichern Sie die verknüpfte JSON-Datei unter `dickinson.json` neben Ihrem Notebook und laden Sie sie mit der Python-Standardbibliothek:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Nach diesem einmaligen Download können Sie die nummerierten Schritte unten offline ausführen. TextBlob, das mit den [Kursanforderungen](../../../../requirements.txt), bewertet die Gedichte lokal, ohne zusätzliche Daten herunterzuladen.

1. Wählen Sie drei Gedichte aus. Lesen Sie jedes Gedicht, bevor Sie es bewerten, und notieren Sie, ob Sie seinen Ton als positiv, negativ, gemischt oder neutral empfinden. Zitieren Sie eine Zeile, die Ihre Einschätzung stützt.
2. Fügen Sie die Zeilen jedes Gedichts zu einer Zeichenfolge zusammen und verwenden Sie die im Unterricht behandelte Methode `TextBlob(text).sentiment` , um Polarität und Subjektivität zu ermitteln. Notieren Sie die beiden Werte neben dem Titel und Ihrer Interpretation.
3. Vergleichen Sie Ihre Einschätzungen mit den Werten. Welche Wörter könnten einen Wert erklären? Wo hängt die Bedeutung des Gedichts von einem Kontext ab, den der Wert nicht erfasst?

Wenn Sie Zugriff auf die Azure-Sentimentanalyse haben, können Sie dieselben Gedichte auch übermitteln und deren vorhergesagte Labels mit Ihren Einschätzungen und der Polarität von TextBlob vergleichen. Bei diesem optionalen Schritt werden die Gedichte an einen externen Dienst gesendet. Übermitteln Sie daher nur diese veröffentlichten Gedichte, niemals persönliche, private oder sensible Texte.

## Bewertungskriterien

| Kriterien | Hervorragend                                                                  | Ausreichend                                                | Verbesserungsbedarf        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Ein Notebook wird mit einer fundierten Analyse der Beispielausgabe eines Autors präsentiert | Das Notebook ist unvollständig oder enthält keine Analyse | Es wird kein Notebook präsentiert |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->