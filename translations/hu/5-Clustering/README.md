# Klaszterezési modellek a gépi tanuláshoz

A klaszterezés a gépi tanulás egyik feladata, amelynek során hasonló objektumokat keresünk, majd klasztereknek nevezett csoportokba rendezzük őket. A klaszterezést az különbözteti meg a gépi tanulás más megközelítéseitől, hogy a folyamat automatikusan zajlik; tulajdonképpen azt is mondhatjuk, hogy a felügyelt tanulás ellentéte.

## Regionális téma: klaszterezési modellek egy nigériai közönség zenei ízléséhez 🎧

Nigéria sokszínű közönségének sokféle zenei ízlése van. A Spotifyról lekapart adatok felhasználásával (a [cikk](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421))által ihletve nézzünk meg néhány népszerű nigériai zeneszámot. Ez az adatkészlet különféle dalok „táncolhatósági” pontszámáról, akusztikusságáról, hangerejéről, „beszédszerűségéről”, népszerűségéről és energiájáról tartalmaz adatokat. Érdekes lesz mintázatokat felfedezni ezekben az adatokban!

![Lemezjátszó](../../../translated_images/hu/turntable.f2b86b13c53302dc.webp)

> A fénykép készítője: <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> a <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
Ebben a leckesorozatban új módszereket ismerhetsz meg az adatok klaszterezési technikákkal történő elemzésére. A klaszterezés különösen hasznos, ha az adatkészletedből hiányoznak a címkék. Ha vannak címkék, akkor a korábbi leckékben megismert osztályozási technikák hasznosabbak lehetnek. Ha azonban a címkézetlen adatok csoportosítása a cél, a klaszterezés nagyszerű módja a mintázatok felfedezésének.

> Vannak hasznos, kevés kódolást igénylő eszközök, amelyek segíthetnek megismerkedni a klaszterezési modellekkel. Próbáld ki a [Azure ML-t ehhez a feladathoz](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Leckék

1. [Bevezetés a klaszterezésbe](1-Visualize/README.md)
2. [K-Means klaszterezés](2-K-Means/README.md)

## Köszönetnyilvánítás

Ezeket a leckéket 🎶 kíséretében írta [Jen Looper](https://www.twitter.com/jenlooper) hasznos lektori közreműködésével [Rishit Dagli](https://twitter.com/rishit_dagli) és [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

A [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) adatkészletet a Kaggle-ről szereztük be; az adatok a Spotifyról származnak.

A lecke elkészítéséhez segítséget nyújtó hasznos K-Means-példák közé tartozik ez a [íriszadatok feltárása](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), ez a [bevezető notebook](https://www.kaggle.com/prashant111/k-means-clustering-with-python), valamint a Kaggle ankandash felhasználója által készített, már nem elérhető hipotetikus civil szervezeti példa.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->