# Poetinė licencija

## Instrukcijos

Naudokite [Emily Dickinson eilėraščius iš PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) ir patyrinėkite, kaip gerai sentimentų įvertis atspindi eilėraščio toną. Atsakyme pateikiamas kiekvieno eilėraščio pavadinimas ir eilutės. Išsaugokite susietą JSON failą kaip `dickinson.json` šalia savo užrašinės ir įkelkite jį naudodami standartinę Python biblioteką:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Po šio vienkartinio atsisiuntimo toliau pateiktus sunumeruotus veiksmus galėsite atlikti neprisijungę. TextBlob, įdiegtas kartu su [kurso reikalavimais](../../../../requirements.txt), eilėraščius įvertina vietoje, neatsisiųsdamas papildomų duomenų.

1. Pasirinkite tris eilėraščius. Prieš įvertindami kiekvieną, perskaitykite jį ir užrašykite, ar jo tonas jums atrodo teigiamas, neigiamas, mišrus ar neutralus. Pacituokite eilutę, pagrindžiančią jūsų interpretaciją.
2. Sujunkite kiekvieno eilėraščio eilutes į eilutę ir naudokite pamokoje pateiktą `TextBlob(text).sentiment` norėdami gauti jo poliariškumo ir subjektyvumo įverčius. Užrašykite abu balus kartu su pavadinimu ir savo interpretacija.
3. Palyginkite savo interpretacijas su įverčiais. Kokie žodžiai galėtų paaiškinti įvertį? Kur eilėraščio reikšmė priklauso nuo konteksto, kurio įvertis neaprėpia?

Jei turite prieigą prie Azure sentiment analysis, taip pat galite pateikti tuos pačius eilėraščius ir palyginti jos numatytas žymas su savo interpretacijomis ir TextBlob poliariškumo įverčiu. Šis pasirenkamas veiksmas siunčia eilėraščius išorinei paslaugai, todėl pateikite tik šiuos publikuotus eilėraščius, niekada – asmeninio, privataus ar jautraus teksto.

## Vertinimo kriterijai

| Kriterijai | Puikiai                                                                  | Patenkinamai                                                | Reikia tobulinti        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Pateikta užrašinė, kurioje išsamiai analizuojama autoriaus pavyzdinė išvestis | Užrašinė neužbaigta arba joje neatliekama analizė | Užrašinė nepateikta |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->