# Regressziós modellek a gépi tanuláshoz
## Regionális téma: regressziós modellek az észak-amerikai tökárakhoz 🎃

Észak-Amerikában a tököket gyakran ijesztő arcokká faragják Halloweenkor. Fedezzünk fel többet ezekről a lenyűgöző zöldségekről!

![Halloweenre faragott töklámpások](../../../translated_images/hu/jack-o-lanterns.181c661a9212457d.webp)
> Fotó: <a href="https://unsplash.com/@teutschmann?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Beth Teutschmann</a> az <a href="https://unsplash.com/s/photos/jack-o-lanterns?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplashen</a>
  
## Amit tanulni fogsz

[![Bevezetés a regresszióba](https://img.youtube.com/vi/5QnJtDad4iQ/0.jpg)](https://youtu.be/5QnJtDad4iQ "Regression Introduction video - Click to Watch!")
> 🎥 Kattints a fenti képre a lecke rövid bemutató videójáért

Ebben a szakaszban a gépi tanulás keretében vizsgáljuk meg a regresszió különböző típusait. A regressziós modellek segíthetnek meghatározni a _kapcsolatot_ a változók között. Az ilyen típusú modellek olyan értékeket jelezhetnek előre, mint a hosszúság, a hőmérséklet vagy az életkor, így az adatpontok elemzése során feltárják a változók közötti összefüggéseket.

A leckesorozatban megismered a lineáris és a logisztikus regresszió közötti különbségeket, és azt, hogy mikor érdemes az egyiket választani a másik helyett.

[![Gépi tanulás kezdőknek – Bevezetés a gépi tanulási regressziós modellekbe](https://img.youtube.com/vi/XA3OaoW86R8/0.jpg)](https://youtu.be/XA3OaoW86R8 "ML for beginners - Introduction to Regression models for Machine Learning")

> 🎥 Kattints a fenti képre a regressziós modelleket bemutató rövid videóért.

Ebben a leckecsoportban felkészülhetsz a gépi tanulási feladatok elkezdésére: többek között beállíthatod a Visual Studio Code-ot a jegyzetfüzetek kezeléséhez, amelyek az adattudósok általánosan használt munkakörnyezetét jelentik. Megismerkedhetsz a Scikit-learnnel, egy gépi tanulási könyvtárral, és elkészítheted az első modelljeidet; ebben a fejezetben a regressziós modellekre összpontosítunk.

> Vannak hasznos, kevés kódolást igénylő eszközök, amelyek segíthetnek megismerni a regressziós modellek használatát. Próbáld ki a következőt: [Azure ML ehhez a feladathoz](https://docs.microsoft.com/learn/modules/create-regression-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

### Leckék

1. [Szükséges eszközök](1-Tools/README.md)
2. [Adatkezelés](2-Data/README.md)
3. [Lineáris és polinomiális regresszió](3-Linear/README.md)
4. [Logisztikus regresszió](4-Logistic/README.md)

---
### Köszönetnyilvánítás

A „Gépi tanulás regresszióval” című anyagot ♥️ készítette [Jen Looper](https://twitter.com/jenlooper)

♥️ A kvíz közreműködői: [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan) és [Ornella Altunyan](https://twitter.com/ornelladotcom)

A tökadatkészletet javasolta [ez a Kaggle-projekt](https://www.kaggle.com/usda/a-year-of-pumpkin-prices) az adatai pedig innen származnak: [a speciális növények terminálpiacainak szabványos jelentései](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) amelyeket az Egyesült Államok Mezőgazdasági Minisztériuma terjeszt. Az adateloszlás normalizálása érdekében a fajtáknak megfelelően néhány, a színhez kapcsolódó adatponttal egészítettük ki az adatokat. Ezek az adatok közkincsnek minősülnek.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->