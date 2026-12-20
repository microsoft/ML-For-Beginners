# Licenza poetica

## Istruzioni

Usa [le poesie di Emily Dickinson da PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) per esplorare quanto bene un punteggio del sentiment catturi il tono di una poesia. La risposta contiene il titolo e i versi di ciascuna poesia. Salva il JSON collegato come `dickinson.json` accanto al tuo notebook e caricalo con la libreria standard di Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Dopo questo download iniziale, puoi completare offline i passaggi numerati qui sotto. TextBlob, installato con i [requisiti del corso](../../../../requirements.txt), assegna un punteggio alle poesie localmente senza scaricare altri dati.

1. Scegli tre poesie. Prima di assegnare loro un punteggio, leggi ciascuna e annota se il tono ti sembra positivo, negativo, misto o neutro. Cita un verso che supporti la tua interpretazione.
2. Unisci i versi di ciascuna poesia in un'unica stringa e usa il metodo della lezione `TextBlob(text).sentiment` per ricavarne polarità e soggettività. Annota i due punteggi insieme al titolo e alla tua interpretazione.
3. Confronta le tue interpretazioni con i punteggi. Quali parole potrebbero spiegare un punteggio? In quali punti il significato della poesia dipende da un contesto che il punteggio non coglie?

Se hai accesso all'analisi del sentiment di Azure, puoi anche inviare le stesse poesie e confrontare le etichette previste con le tue interpretazioni e con la polarità di TextBlob. Questo passaggio facoltativo invia le poesie a un servizio esterno, quindi invia soltanto queste poesie pubblicate, mai testi personali, privati o sensibili.

## Rubrica di valutazione

| Criteri | Eccellente                                                                  | Adeguato                                                | Da migliorare        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Viene presentato un notebook con un'analisi approfondita dell'output di esempio di un autore | Il notebook è incompleto o non esegue un'analisi | Non viene presentato alcun notebook |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->