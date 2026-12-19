# Bevezetés a megerősítéses tanulásba

A megerősítéses tanulást (RL) az alapvető gépi tanulási paradigmák egyikének tekintik, a felügyelt és a felügyelet nélküli tanulás mellett. Az RL lényege a döntéshozatal: a megfelelő döntések meghozatala, vagy legalábbis a belőlük való tanulás.

Képzelj el egy szimulált környezetet, például a tőzsdét. Mi történik, ha bevezetsz egy adott szabályozást? Pozitív vagy negatív hatása van? Ha valami negatív történik, ezt kell tenned _negatív megerősítés_, tanulj belőle, és változtass irányt. Ha az eredmény pozitív, arra kell építened _pozitív megerősítés_.

![Péter és a farkas](../../../translated_images/hu/peter.779730f9ba3a8a8d.webp)

> Péternek és barátainak el kell menekülniük az éhes farkas elől! Kép forrása: [Jen Looper](https://twitter.com/jenlooper)

## Regionális téma: Péter és a farkas (Oroszország)

[Péter és a farkas](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) egy orosz zeneszerző által írt zenés mese [Szergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Ez egy fiatal úttörőről, Péterről szól, aki bátran elindul otthonából az erdei tisztásra, hogy üldözőbe vegye a farkast. Ebben a részben olyan gépi tanulási algoritmusokat tanítunk be, amelyek segítenek Péternek:

- **Fedezze fel** a környéket, és készítsen optimális navigációs térképet
- **Tanulja meg** hogyan használja a gördeszkát és egyensúlyozzon rajta, hogy gyorsabban mozoghasson.

[![Péter és a farkas](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Kattints a fenti képre, és hallgasd meg Prokofjev Péter és a farkas című művét

## Megerősítéses tanulás

Az előző részekben két példát láttál a gépi tanulási problémákra:

- **Felügyelt tanulás**, ahol olyan adathalmazaink vannak, amelyek mintamegoldásokat kínálnak a megoldani kívánt problémához. [Osztályozás](../4-Classification/README.md) és [regresszió](../2-Regression/README.md) felügyelt tanulási feladatok.
- **Felügyelet nélküli tanulás**, amikor nincsenek címkézett tanítóadataink. A felügyelet nélküli tanulás fő példája a [Klaszterezés](../5-Clustering/README.md).

Ebben a részben egy új típusú tanulási problémát mutatunk be, amelyhez nincs szükség címkézett tanítóadatokra. Az ilyen problémáknak több típusa van:

- **[Félig felügyelt tanulás](https://wikipedia.org/wiki/Semi-supervised_learning)**, amikor sok címkézetlen adatunk van, amely felhasználható a modell előtanítására.
- **[Megerősítéses tanulás](https://wikipedia.org/wiki/Reinforcement_learning)**, amelyben egy ügynök kísérletek végrehajtásával tanulja meg, hogyan viselkedjen egy szimulált környezetben.

### Példa – számítógépes játék

Tegyük fel, hogy meg szeretnél tanítani egy számítógépet egy játékra, például sakkra vagy [Super Mario](https://wikipedia.org/wiki/Super_Mario). Ahhoz, hogy a számítógép játsszon egy játékot, előre kell jeleznie, melyik lépést kell megtennie a játék egyes állapotaiban. Bár ez osztályozási problémának tűnhet, valójában nem az – mivel nincs olyan adathalmazunk, amely állapotokat és a hozzájuk tartozó műveleteket tartalmazna. Lehet ugyan némi adatunk, például korábbi sakkjátszmák vagy Super Mario-játékosokról készült felvételek, de valószínű, hogy ezek az adatok nem fednek le elegendően nagy számú lehetséges állapotot.

Ahelyett, hogy meglévő játékadatokat keresnénk, **a megerősítéses tanulás** (RL) azon az elképzelésen alapul, hogy *a számítógép játsszon* sokszor, és megfigyeljük az eredményt. A megerősítéses tanulás alkalmazásához tehát két dologra van szükségünk:

- **Egy környezetre** és **egy szimulátorra** amelyek lehetővé teszik, hogy sokszor játsszunk egy játékot. Ez a szimulátor határozza meg a játék összes szabályát, valamint az összes lehetséges állapotot és műveletet.

- **Egy jutalmazási függvényre**, amely megmondja, milyen jól teljesítettünk az egyes lépések vagy a játék során.

A gépi tanulás más típusai és az RL közötti fő különbség az, hogy az RL-ben általában csak a játék befejeztével tudjuk meg, hogy nyertünk-e vagy vesztettünk. Ezért nem mondhatjuk meg egyetlen lépésről, hogy önmagában jó-e vagy sem – csak a játék végén kapunk jutalmat. A célunk pedig olyan algoritmusok tervezése, amelyek lehetővé teszik, hogy bizonytalan feltételek mellett tanítsunk be egy modellt. Megismerkedünk egy RL-algoritmussal, amelynek neve **Q-learning**.

## Leckék

1. [Bevezetés a megerősítéses tanulásba és a Q-Learningbe](1-QLearning/README.md)
2. [Gymnasium szimulációs környezet használata](2-Gym/README.md)

## Köszönetnyilvánítás

„A megerősítéses tanulás bemutatása” ♥️-val készült, írta: [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->