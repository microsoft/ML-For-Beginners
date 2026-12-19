# Klustringsmodeller för maskininlärning

Klustring är en maskininlärningsuppgift där man försöker hitta objekt som liknar varandra och gruppera dem i grupper som kallas kluster. Det som skiljer klustring från andra metoder inom maskininlärning är att saker sker automatiskt. Faktum är att man kan säga att det är motsatsen till övervakad inlärning.

## Regionalt tema: klustringsmodeller för en nigeriansk publiks musiksmak 🎧

Nigerias mångfaldiga publik har varierad musiksmak. Med hjälp av data som hämtats från Spotify (inspirerade av [den här artikeln](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), ska vi titta på musik som är populär i Nigeria. Den här datamängden innehåller information om olika låtars poäng för dansbarhet, akustiskhet, ljudstyrka, talinnehåll, popularitet och energi. Det blir intressant att upptäcka mönster i dessa data!

![En skivspelare](../../../translated_images/sv/turntable.f2b86b13c53302dc.webp)

> Foto av <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> på <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
I den här lektionsserien får du upptäcka nya sätt att analysera data med hjälp av klustringstekniker. Klustring är särskilt användbart när din datamängd saknar etiketter. Om den har etiketter kan klassificeringstekniker, som de du lärde dig i tidigare lektioner, vara mer användbara. Men när du vill gruppera data utan etiketter är klustring ett utmärkt sätt att upptäcka mönster.

> Det finns användbara verktyg med lite kodning som kan hjälpa dig att lära dig mer om hur man arbetar med klustringsmodeller. Prova [Azure ML för den här uppgiften](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Lektioner

1. [Introduktion till klustring](1-Visualize/README.md)
2. [K-Means-klustring](2-K-Means/README.md)

## Erkännanden

De här lektionerna har skrivits med 🎶 av [Jen Looper](https://www.twitter.com/jenlooper) med hjälpsamma granskningar av [Rishit Dagli](https://twitter.com/rishit_dagli) och [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Datauppsättningen [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) hämtades från Kaggle och består av data som skrapats från Spotify.

Bland de användbara K-Means-exemplen som bidrog till skapandet av den här lektionen finns den här [utforskningen av iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), den här [introduktionsanteckningsboken](https://www.kaggle.com/prashant111/k-means-clustering-with-python), och ett hypotetiskt exempel på en icke-statlig organisation av Kaggle-användaren ankandash, som inte längre finns tillgängligt.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->