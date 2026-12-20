# Pesniška svoboda

## Navodila

Uporabite [pesmi Emily Dickinson iz PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) za raziskovanje, kako dobro ocena sentimenta zajame ton pesmi. Odgovor vsebuje naslov in verze vsake pesmi. Shranite povezani JSON kot `dickinson.json` poleg zvezka in ga naložite s standardno knjižnico Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Po tem enkratnem prenosu lahko spodnje oštevilčene korake opravite brez povezave. TextBlob, nameščen z [zahtevami za predmet](../../../../requirements.txt), lokalno oceni pesmi brez dodatnih prenosov podatkov.

1. Izberite tri pesmi. Preden jih ocenite, preberite vsako in zabeležite, ali se vam zdi njen ton pozitiven, negativen, mešan ali nevtralen. Navedite verz, ki podpira vaše mnenje.
2. Verze posamezne pesmi združite v niz in uporabite lekcijin `TextBlob(text).sentiment` za pridobitev polarnosti in subjektivnosti. Zabeležite obe oceni skupaj z naslovom in svojo interpretacijo.
3. Primerjajte svoja mnenja z ocenami. Katere besede bi lahko pojasnile oceno? Kje je pomen pesmi odvisen od konteksta, ki ga ocena ne upošteva?

Če imate dostop do Azurejeve analize sentimenta, lahko predložite iste pesmi in njene napovedane oznake primerjate s svojimi mnenji ter polarnostjo, ki jo je določil TextBlob. Ta neobvezni korak pošlje pesmi zunanji storitvi, zato predložite samo te objavljene pesmi, nikoli pa osebnega, zasebnega ali občutljivega besedila.

## Merila ocenjevanja

| Merila | Odlično                                                                  | Zadovoljivo                                                | Potrebne so izboljšave        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Zvezek je predstavljен z dobro analizo avtorjevega vzorčnega izhoda | Zvezek je nepopoln ali ne vsebuje analize | Zvezek ni predložen |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->