# Bevezetés az idősor-előrejelzésbe

Mi az az idősor-előrejelzés? A múlt trendjeinek elemzésével a jövőbeli eseményeket próbáljuk megjósolni.

## Regionális téma: a világ villamosenergia-fogyasztása ✨

Ebben a két leckében megismerkedhetsz az idősor-előrejelzéssel, a gépi tanulás egy kevésbé ismert, de az ipari és üzleti alkalmazásokban – többek között – rendkívül értékes területével. Bár a neurális hálózatokkal továbbfejleszthetők ezek a modellek, mi a klasszikus gépi tanulás keretében tanulmányozzuk őket: a modellek a múltbeli adatok alapján segítenek a jövőbeli teljesítmény előrejelzésében.

Regionális fókuszunk a világ villamosenergia-fogyasztása. Ez egy érdekes adathalmaz, amelyből megtanulható, hogyan jelezhető előre a jövőbeli energiafogyasztás a korábbi terhelési minták alapján. Láthatod, hogy ez a fajta előrejelzés mennyire hasznos lehet üzleti környezetben.

![elektromos hálózat](../../../translated_images/hu/electric-grid.0c21d5214db09ffa.webp)

A fotó készítője: [Peddi Sai hrithik](https://unsplash.com/@shutter_log?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText) az indiai Rajasthan egyik útja mentén álló villanyoszlopokról, a következő oldalon: [Unsplash](https://unsplash.com/s/photos/electric-india?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText)

## Leckék

1. [Bevezetés az idősor-előrejelzésbe](1-Introduction/README.md)
2. [ARIMA-idősormodellek készítése](2-ARIMA/README.md)
3. [Support Vector Regressor készítése idősor-előrejelzéshez](3-SVR/README.md)

## Köszönetnyilvánítás

A „Bevezetés az idősor-előrejelzésbe” című leckét ⚡️ közreműködésével írta: [Francesca Lazzeri](https://twitter.com/frlazzeri) és [Jen Looper](https://twitter.com/jenlooper). A jegyzetfüzetek először az interneten, a következő helyen jelentek meg: [Azure „Deep Learning For Time Series” repó](https://github.com/Azure/DeepLearningForTimeSeriesForecasting) , amelynek eredeti szerzője Francesca Lazzeri. Az SVR-leckét [Anirban Mukherjee](https://github.com/AnirbanMukherjeeXD)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->