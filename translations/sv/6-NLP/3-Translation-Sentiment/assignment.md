# Poetisk frihet

## Instruktioner

Använd [Emily Dickinsons dikter från PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) för att undersöka hur väl ett sentimentmått fångar tonen i en dikt. Svaret innehåller titeln och raderna för varje dikt. Spara den länkade JSON-filen som `dickinson.json` bredvid din notebook och läs in den med Pythons standardbibliotek:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Efter den här engångsnedladdningen kan du slutföra de numrerade stegen nedan offline. TextBlob, som installeras med [kurskraven](../../../../requirements.txt), poängsätter dikterna lokalt utan ytterligare datahämtningar.

1. Välj tre dikter. Läs varje dikt innan du poängsätter den och anteckna om du uppfattar tonen som positiv, negativ, blandad eller neutral. Citera en rad som stöder din tolkning.
2. Slå ihop raderna i varje dikt till en sträng och använd lektionens `TextBlob(text).sentiment` för att hämta dess polaritet och subjektivitet. Anteckna de två poängen tillsammans med titeln och din tolkning.
3. Jämför dina tolkningar med poängen. Vilka ord kan förklara en poäng? Var beror diktens betydelse på ett sammanhang som poängen missar?

Om du har tillgång till Azure sentiment analysis kan du också skicka in samma dikter och jämföra tjänstens förutsagda etiketter med dina tolkningar och TextBlobs polaritet. Det här valfria steget skickar dikterna till en extern tjänst, så skicka bara in dessa publicerade dikter, aldrig personlig, privat eller känslig text.

## Bedömningsmatris

| Kriterier | Utmärkt                                                                  | Godtagbart                                                | Behöver förbättras        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | En notebook presenteras med en gedigen analys av en författares exempelutdata | Notebooken är ofullständig eller innehåller ingen analys | Ingen notebook presenteras |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->