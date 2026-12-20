# Pjesnička sloboda

## Upute

Upotrijebite [pjesme Emily Dickinson iz zbirke PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) kako biste istražili koliko dobro ocjena sentimenta odražava ton pjesme. Odgovor sadržava naslov i stihove svake pjesme. Povezani JSON spremite kao `dickinson.json` uz svoju bilježnicu i učitajte ga pomoću Pythonove standardne biblioteke:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Nakon ovog jednokratnog preuzimanja numerirane korake u nastavku možete dovršiti izvan mreže. TextBlob, instaliran prema [zahtjevima kolegija](../../../../requirements.txt), lokalno ocjenjuje pjesme bez dodatnog preuzimanja podataka.

1. Odaberite tri pjesme. Prije nego što ih ocijenite, pročitajte svaku i zabilježite smatrate li njezin ton pozitivnim, negativnim, mješovitim ili neutralnim. Navedite stih koji potkrepljuje vaše tumačenje.
2. Spojite stihove svake pjesme u niz i upotrijebite `TextBlob(text).sentiment` iz lekcije kako biste dobili polaritet i subjektivnost. Zabilježite te dvije ocjene uz naslov i svoje tumačenje.
3. Usporedite svoja tumačenja s ocjenama. Koje bi riječi mogle objasniti neku ocjenu? Gdje značenje pjesme ovisi o kontekstu koji ocjena ne uzima u obzir?

Ako imate pristup analizi sentimenta u Azureu, možete poslati iste pjesme i usporediti predviđene oznake s vlastitim tumačenjima i polaritetom koji je utvrdio TextBlob. Ovaj neobavezni korak šalje pjesme vanjskoj usluzi, stoga pošaljite samo ove objavljene pjesme, a nikad osobni, privatni ili osjetljivi tekst.

## Kriteriji ocjenjivanja

| Kriteriji | Izvrsno                                                                  | Zadovoljavajuće                                                | Potrebno poboljšati        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Predana je bilježnica s kvalitetnom analizom oglednog izlaza autora | Bilježnica je nepotpuna ili ne sadrži analizu | Bilježnica nije predana |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->