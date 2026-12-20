# Poëtische vrijheid

## Instructies

Gebruik [de gedichten van Emily Dickinson uit PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) om te onderzoeken hoe goed een sentimentscore de toon van een gedicht weergeeft. Het antwoord bevat de titel en regels van elk gedicht. Sla de gekoppelde JSON op als `dickinson.json` in dezelfde map als je notebook en laad het met de standaardbibliotheek van Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Na deze eenmalige download kun je de genummerde stappen hieronder offline uitvoeren. TextBlob, geïnstalleerd met de [cursusvereisten](../../../../requirements.txt), scoort de gedichten lokaal zonder extra gegevens te downloaden.

1. Kies drie gedichten. Lees elk gedicht voordat je het scoort en noteer of je de toon positief, negatief, gemengd of neutraal vindt. Citeer een regel die je interpretatie ondersteunt.
2. Voeg de regels van elk gedicht samen tot één tekenreeks en gebruik de in de les genoemde `TextBlob(text).sentiment` om de polariteit en subjectiviteit ervan te bepalen. Noteer de twee scores naast de titel en je interpretatie.
3. Vergelijk je interpretaties met de scores. Welke woorden kunnen een score verklaren? Waar hangt de betekenis van het gedicht af van context die de score niet oppikt?

Als je toegang hebt tot Azure-sentimentanalyse, kun je dezelfde gedichten ook indienen en de voorspelde labels ervan vergelijken met je interpretaties en de polariteitsscore van TextBlob. Deze optionele stap stuurt de gedichten naar een externe dienst. Dien daarom alleen deze gepubliceerde gedichten in, en nooit persoonlijke, privé- of gevoelige tekst.

## Beoordelingsrubriek

| Criteria | Uitstekend                                                                  | Voldoende                                                | Verbetering nodig        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Er is een notebook ingeleverd met een degelijke analyse van de voorbeeldoutput van een auteur | De notebook is onvolledig of bevat geen analyse | Er is geen notebook ingeleverd |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->