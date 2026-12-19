# Realisztikusabb világ

A mi helyzetünkben Peter szinte fáradtság vagy éhség nélkül tudott mozogni. Egy realisztikusabb világban időről időre le kell ülnünk pihenni, és ennie is kell. Tegyük realisztikusabbá a világunkat a következő szabályok bevezetésével:

1. Az egyik helyről a másikra való mozgással Peter **energiát** veszít, és valamennyi **fáradtságot**.
2. Peter almák evésével több energiához juthat.
3. Peter úgy szabadulhat meg a fáradtságtól, ha a fa alatt vagy a füvön pihen (azaz olyan táblamezőre lép, ahol fa vagy fű található – egy zöld mezőre)
4. Peternek meg kell találnia és meg kell ölnie a farkast
5. A farkas megöléséhez Peternek megfelelő energiaszinttel és fáradtságszinttel kell rendelkeznie, különben elveszíti a csatát.
## Utasítások

Megoldásod kiindulópontjaként használd az eredeti [notebook.ipynb](notebook.ipynb) notebookot.

Módosítsd a fenti jutalmazási függvényt a játék szabályainak megfelelően, futtasd a megerősítéses tanulási algoritmust a játék megnyeréséhez legjobb stratégia megtanulásához, majd hasonlítsd össze a véletlenszerű bolyongás és az algoritmusod eredményeit a megnyert és elveszített játékok száma alapján.

> **Megjegyzés**: Az új világban az állapot összetettebb, és az ember pozícióján kívül a fáradtság és az energiaszintet is tartalmazza. Az állapotot egy tuple-ként is ábrázolhatod (Board,energy,fatigue), vagy definiálhatsz egy osztályt az állapothoz (akár ebből is származtathatod `Board`), vagy akár módosíthatod az eredeti `Board` osztályt a [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

A megoldásodban tartsd meg a véletlenszerű bolyongás stratégiájáért felelős kódot, és a végén hasonlítsd össze az algoritmusod eredményeit a véletlenszerű bolyongáséval.

> **Megjegyzés**: Előfordulhat, hogy a működéshez módosítanod kell a hiperparamétereket, különösen az epochok számát. Mivel a játék sikeres teljesítése (a farkassal való küzdelem) ritka esemény, jóval hosszabb tanítási időre számíthatsz.
## Értékelési szempontok

| Kritériumok | Kiváló                                                                                                                                                                                             | Megfelelő                                                                                                                                                                                | Fejlesztendő                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | A notebook bemutatja az új világszabályok meghatározását, a Q-Learning algoritmust és néhány szöveges magyarázatot. A Q-Learning jelentősen javítja az eredményeket a véletlenszerű bolyongáshoz képest. | A notebook elkészült, a Q-Learning megvalósítása javítja az eredményeket a véletlenszerű bolyongáshoz képest, de nem jelentősen; vagy a notebook dokumentációja hiányos, a kód pedig nem megfelelően strukturált. | Történt kísérlet a világ szabályainak újradefiniálására, de a Q-Learning algoritmus nem működik, vagy a jutalmazási függvény nincs teljesen meghatározva. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->