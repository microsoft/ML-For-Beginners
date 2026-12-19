# Poeetiline vabadus

## Juhised

Kasuta [Emily Dickinsoni luuletusi PoetryDB-st](https://poetrydb.org/author/Emily%20Dickinson) et uurida, kui hästi sentimentaalsuse skoor tabab luuletuse tooni. Vastus sisaldab iga luuletuse pealkirja ja värsiridu. Salvesta lingitud JSON-fail nimega `dickinson.json` oma märkmiku kõrvale ja laadi see Pythoni standardteegi abil:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Pärast seda ühekordset allalaadimist saad allolevad nummerdatud sammud teha võrguühenduseta. Kursuse nõuetega installitud TextBlob [kursuse nõuded](../../../../requirements.txt)hindab luuletusi kohapeal, ilma lisaandmeid alla laadimata.

1. Vali kolm luuletust. Enne nende hindamist loe igaüks läbi ja pane kirja, kas nende toon tundub sulle positiivne, negatiivne, segatud või neutraalne. Tsiteeri rida, mis sinu hinnangut toetab.
2. Liida iga luuletuse värsiread üheks stringiks ja kasuta õppetunnis näidatud `TextBlob(text).sentiment` meetodit, et saada luuletuse polaarsus ja subjektiivsus. Pane need kaks skoori kirja koos pealkirja ja oma tõlgendusega.
3. Võrdle oma hinnanguid skooridega. Millised sõnad võiksid skoori selgitada? Kus sõltub luuletuse tähendus kontekstist, mida skoor ei arvesta?

Kui sul on juurdepääs Azure'i sentimentanalüüsile, võid saata samad luuletused ka sinna ning võrrelda selle ennustatud silte oma hinnangute ja TextBlobi polaarsusskooriga. See valikuline samm saadab luuletused välisesse teenusesse, seega esita ainult neid avaldatud luuletusi, mitte kunagi isiklikku, privaatset ega tundlikku teksti.

## Hindamiskriteeriumid

| Kriteeriumid | Suurepärane                                                                  | Piisav                                                | Vajab parandamist        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Esitatud on märkmik, mis sisaldab autori näidisväljundi põhjalikku analüüsi | Märkmik on puudulik või selles ei tehta analüüsi | Märkmikku ei ole esitatud |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->