# Modely zhlukovania pre strojové učenie

Zhlukovanie je úloha strojového učenia, ktorej cieľom je nájsť objekty, ktoré sa navzájom podobajú, a rozdeliť ich do skupín nazývaných zhluky. Zhlukovanie sa od ostatných prístupov v strojovom učení líši tým, že prebieha automaticky. V skutočnosti sa dá povedať, že je opakom učenia s učiteľom.

## Regionálna téma: modely zhlukovania pre hudobný vkus nigérijského publika 🎧

Nigérijské publikum má rozmanitý hudobný vkus. Pomocou údajov získaných zo Spotify (inšpirovaní [týmto článkom](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), pozrime sa na hudbu obľúbenú v Nigérii. Tento súbor údajov obsahuje informácie o rôznych skladbách vrátane ich skóre „tanečnosti“, „akustickosti“, hlasitosti, „hovorenosti“, popularity a energie. Bude zaujímavé objaviť v týchto údajoch vzory!

![Gramofón](../../../translated_images/sk/turntable.f2b86b13c53302dc.webp)

> Foto od <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> na <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
V tejto sérii lekcií objavíte nové spôsoby analýzy údajov pomocou techník zhlukovania. Zhlukovanie je obzvlášť užitočné, keď váš súbor údajov nemá označenia. Ak ich má, vhodnejšie môžu byť techniky klasifikácie, napríklad tie, ktoré ste sa naučili v predchádzajúcich lekciách. Ak však chcete zoskupiť neoznačené údaje, zhlukovanie je skvelým spôsobom, ako odhaliť vzory.

> Existujú užitočné nástroje s minimom kódu, ktoré vám môžu pomôcť naučiť sa pracovať so zhlukovacími modelmi. Vyskúšajte [Azure ML na túto úlohu](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Lekcie

1. [Úvod do zhlukovania](1-Visualize/README.md)
2. [Zhlukovanie K-Means](2-K-Means/README.md)

## Poďakovanie

Tieto lekcie napísali 🎶 [Jen Looper](https://www.twitter.com/jenlooper) a užitočnými recenziami prispeli [Rishit Dagli](https://twitter.com/rishit_dagli) a [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Súbor údajov [Nigerijské piesne](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) bol získaný z Kaggle a obsahuje údaje zozbierané zo Spotify.

Medzi užitočné príklady K-Means, ktoré pomohli pri tvorbe tejto lekcie, patria toto [preskúmanie datasetu Iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), tento [úvodný notebook](https://www.kaggle.com/prashant111/k-means-clustering-with-python)a hypotetický príklad mimovládnej organizácie od používateľa Kaggle ankandash, ktorý už nie je dostupný.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->