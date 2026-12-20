# Költői szabadság

## Útmutató

Használd [Emily Dickinson verseit a PoetryDB-ből](https://poetrydb.org/author/Emily%20Dickinson) annak feltárására, hogy mennyire ragadja meg egy vers hangulatát az érzelmi pontszám. A válasz minden vers címét és sorait tartalmazza. Mentsd a hivatkozott JSON-fájlt `dickinson.json` a jegyzetfüzeted mellé, és töltsd be a Python standard könyvtárával:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Az egyszeri letöltés után az alábbi számozott lépéseket offline is elvégezheted. A TextBlob, amelyet a [kurzus követelményeivel együtt telepítettél](../../../../requirements.txt), helyben pontozza a verseket további adatletöltés nélkül.

1. Válassz ki három verset. Mielőtt pontoznád őket, olvasd el mindegyiket, és jegyezd fel, hogy pozitívnak, negatívnak, vegyesnek vagy semlegesnek találod-e a hangulatát. Idézz egy sort, amely alátámasztja az értelmezésedet.
2. Fűzd össze az egyes versek sorait egyetlen karakterlánccá, és használd a leckében bemutatott `TextBlob(text).sentiment` eljárást a polaritásuk és szubjektivitásuk meghatározásához. Jegyezd fel a két pontszámot a cím és az értelmezés mellé.
3. Hasonlítsd össze az értelmezéseidet a pontszámokkal. Mely szavak magyarázhatnak egy pontszámot? Hol függ a vers jelentése olyan kontextustól, amelyet a pontszám nem vesz figyelembe?

Ha hozzáférsz az Azure hangulatelemzéséhez, ugyanazokat a verseket is beküldheted, majd összehasonlíthatod az általa előre jelzett címkéket a saját értelmezéseiddel és a TextBlob polaritáspontszámával. Ez a választható lépés külső szolgáltatásnak küldi el a verseket, ezért csak ezeket a már közzétett verseket küldd be, személyes, privát vagy bizalmas szöveget soha.

## Értékelési szempontok

| Szempontok | Kiváló                                                                  | Megfelelő                                                | Fejlesztendő        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | A bemutatott jegyzetfüzet alapos elemzést tartalmaz egy szerző mintakimenetéről | A jegyzetfüzet hiányos, vagy nem végez elemzést | Nincs bemutatott jegyzetfüzet |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->