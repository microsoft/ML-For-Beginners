# A Mountain Car betanítása

[A Gymnasium](https://gymnasium.farama.org/) úgy lett kialakítva, hogy minden környezet ugyanazt az API-t biztosítsa – vagyis ugyanazokat a metódusokat `reset`, `step` és `render`, valamint ugyanazokat az absztrakciókat az **akciótér** és a **megfigyelési tér**. Pontosabban, `reset()` a `(observation, info)`, `step(action)` a `(observation, reward, terminated, truncated, info)`értéket ad vissza, a megjelenítés pedig a `render_mode` meghívásakor `gym.make(...)`segítségével állítható be. Így ugyanazok a megerősítéses tanulási algoritmusok minimális kódmódosítással különböző környezetekhez igazíthatók.

## Mountain Car környezet

[Mountain Car környezet](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) egy völgyben rekedt autót tartalmaz:

<img src="../../../../translated_images/hu/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

A cél a völgyből való kijutás és a zászló megszerzése; ehhez minden lépésben az alábbi műveletek egyikét kell végrehajtani:

| Érték | Jelentés |
|---|---|
| 0 | Gyorsítás balra |
| 1 | Nincs gyorsítás |
| 2 | Gyorsítás jobbra |

A feladat legfőbb nehézsége azonban az, hogy az autó motorja nem elég erős ahhoz, hogy egyetlen nekifutásból feljusson a hegyre. Ezért csak úgy lehet célba érni, ha az autó előre-hátra haladva lendületet vesz.

A megfigyelési tér mindössze két értékből áll:

| Sorszám | Megfigyelés  | Minimum | Maximum |
|-----|--------------|-----|-----|
|  0  | Az autó pozíciója | -1.2| 0.6 |
|  1  | Az autó sebessége | -0.07 | 0.07 |

A Mountain Car jutalmazási rendszere meglehetősen trükkös:

 * Az ügynök `-1` jutalmat kap minden időlépésben az epizód végéig, ami arra ösztönzi, hogy a lehető legkevesebb lépésben érje el a zászlót (a regisztrált jutalomküszöb `-110`).

Az epizód akkor ér véget, amikor az autó eléri a zászlót a következő pozícióban: `>= 0.5` (`terminated=True`), vagy amikor lejár a 200 lépéses időkorlát (`truncated=True`).
## Utasítások

Igazítsd a megerősítéses tanulási algoritmusunkat a Mountain Car feladat megoldásához. Indulj ki a meglévő [notebook.ipynb](notebook.ipynb) kódból, cseréld le a környezetet, módosítsd az állapotok diszkretizálására szolgáló függvényeket, és próbáld meg az algoritmust minimális kódmódosításokkal betanítani. Az eredmény optimalizálásához állítsd be a hiperparamétereket.

> **Megjegyzés**: Az algoritmus konvergálásához valószínűleg szükség lesz a hiperparaméterek beállítására. 
## Értékelési szempontok

| Kritériumok | Kiváló | Megfelelő | Fejlesztendő |
| -------- | --------- | -------- | ----------------- |
|          | A Q-Learning algoritmust sikeresen, minimális kódmódosításokkal adaptálták a CartPole-példából, és az algoritmus 200 lépésen belül képes megszerezni a zászlót. | Az internetről átvett új Q-Learning algoritmus dokumentációja megfelelő; vagy a meglévő algoritmust adaptálták, de az nem éri el a kívánt eredményt | A hallgató nem tudott sikeresen adaptálni egyetlen algoritmust sem, de jelentős lépéseket tett a megoldás felé (megvalósította az állapotok diszkretizálását, a Q-tábla adatszerkezetét stb.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->