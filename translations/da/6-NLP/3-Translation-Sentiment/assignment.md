# Poetisk frihed

## Instruktioner

Brug [Emily Dickinsons digte fra PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) til at undersøge, hvor godt en sentimentanalyse afspejler tonen i et digt. Svaret indeholder hvert digts titel og linjer. Gem den tilknyttede JSON-fil som `dickinson.json` ved siden af din notebook, og indlæs den med Pythons standardbibliotek:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Efter denne engangsdownload kan du udføre de nummererede trin nedenfor offline. TextBlob, som installeres med [kursuskravene](../../../../requirements.txt), scorer digtene lokalt uden yderligere dataoverførsler.

1. Vælg tre digte. Før du scorer dem, skal du læse hvert digt og notere, om du opfatter tonen som positiv, negativ, blandet eller neutral. Citér en linje, der understøtter din læsning.
2. Sammenkæd linjerne i hvert digt til en streng, og brug lektionens `TextBlob(text).sentiment` til at få digtets polaritet og subjektivitet. Notér de to scorer sammen med titlen og din fortolkning.
3. Sammenlign dine læsninger med scorerne. Hvilke ord kan forklare en score? Hvor afhænger digtets betydning af en kontekst, som scoren overser?

Hvis du har adgang til Azures sentimentanalyse, kan du også indsende de samme digte og sammenligne dens forudsagte etiketter med dine læsninger og TextBlobs polaritet. Dette valgfrie trin sender digtene til en ekstern tjeneste, så indsend kun disse offentliggjorte digte, aldrig personlig, privat eller følsom tekst.

## Bedømmelsesrubrik

| Kriterier | Fremragende                                                                  | Tilstrækkelig                                                | Skal forbedres        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Der afleveres en notebook med en grundig analyse af en forfatters eksempeloutput | Notebooken er ufuldstændig eller indeholder ingen analyse | Der afleveres ingen notebook |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->