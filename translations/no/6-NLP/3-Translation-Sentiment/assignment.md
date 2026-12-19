# Poetisk frihet

## Instruksjoner

Bruk [Emily Dickinsons dikt fra PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) for å undersøke hvor godt en sentimentpoengsum fanger tonen i et dikt. Svaret inneholder tittelen og verselinjene til hvert dikt. Lagre den tilknyttede JSON-filen som `dickinson.json` i samme mappe som notatboken, og last den inn med Pythons standardbibliotek:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Etter denne engangsnedlastingen kan du fullføre trinnene nedenfor uten nett. TextBlob, som installeres med [kurskravene](../../../../requirements.txt), beregner poengsummene for diktene lokalt uten flere datanedlastinger.

1. Velg tre dikt. Les hvert dikt før du beregner poengsummen, og noter om du oppfatter tonen som positiv, negativ, blandet eller nøytral. Siter en linje som støtter tolkningen din.
2. Slå sammen verselinjene i hvert dikt til én tekststreng, og bruk leksjonens `TextBlob(text).sentiment` for å hente polariteten og subjektiviteten. Noter de to poengsummene sammen med tittelen og tolkningen din.
3. Sammenlign tolkningene dine med poengsummene. Hvilke ord kan forklare en poengsum? Hvor avhenger diktets mening av en kontekst som poengsummen ikke fanger opp?

Hvis du har tilgang til Azure-sentimentanalyse, kan du også sende inn de samme diktene og sammenligne de predikerte etikettene med tolkningene dine og polaritetspoengsummen fra TextBlob. Dette valgfrie trinnet sender diktene til en ekstern tjeneste, så send bare inn disse publiserte diktene, aldri personlig, privat eller sensitiv tekst.

## Vurderingsrubrikk

| Kriterier | Fremragende                                                                  | Tilfredsstillende                                                | Trenger forbedring        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | En notatbok med en grundig analyse av en forfatters eksempelutdata er lagt fram | Notatboken er ufullstendig eller inneholder ingen analyse | Ingen notatbok er lagt fram |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->