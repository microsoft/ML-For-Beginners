# Úvod do učenia posilňovaním

Učenie posilňovaním (RL) sa považuje za jeden zo základných prístupov strojového učenia, popri učení s učiteľom a učení bez učiteľa. Učenie posilňovaním je o rozhodovaní: o správnych rozhodnutiach alebo aspoň o poučení sa z nich.

Predstavte si simulované prostredie, napríklad akciový trh. Čo sa stane, ak zavediete určité pravidlo? Má pozitívny alebo negatívny účinok? Ak sa stane niečo negatívne, musíte túto _negatívnu spätnú väzbu_, spracovať, poučiť sa z nej a zmeniť smer. Ak je výsledok pozitívny, treba na tom stavať – ide o _pozitívnu spätnú väzbu_.

![Peter a vlk](../../../translated_images/sk/peter.779730f9ba3a8a8d.webp)

> Peter a jeho priatelia musia uniknúť hladnému vlkovi! Obrázok od [Jen Looper](https://twitter.com/jenlooper)

## Regionálna téma: Peter a vlk (Rusko)

[Peter a vlk](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) je hudobná rozprávka, ktorú napísal ruský skladateľ [Sergej Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Je to príbeh o mladom pionierovi Petrovi, ktorý odvážne vyjde z domu na lesnú čistinku, aby prenasledoval vlka. V tejto časti budeme trénovať algoritmy strojového učenia, ktoré Petrovi pomôžu:

- **Preskúmať** okolie a vytvoriť optimálnu navigačnú mapu
- **Naučiť sa** používať skateboard a udržať na ňom rovnováhu, aby sa mohol pohybovať rýchlejšie.

[![Peter a vlk](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Kliknutím na obrázok vyššie si vypočujete Prokofievovu skladbu Peter a vlk

## Učenie posilňovaním

V predchádzajúcich častiach ste videli dva príklady problémov strojového učenia:

- **Učenie s učiteľom**, pri ktorom máme súbory údajov s ukážkovými riešeniami problému, ktorý chceme vyriešiť. [Klasifikácia](../4-Classification/README.md) a [regresia](../2-Regression/README.md) sú úlohy učenia s učiteľom.
- **Učenie bez učiteľa**, pri ktorom nemáme označené trénovacie údaje. Hlavným príkladom učenia bez učiteľa je [zhlukovanie](../5-Clustering/README.md).

V tejto časti vám predstavíme nový typ úlohy učenia, ktorý nevyžaduje označené trénovacie údaje. Existuje niekoľko typov takýchto úloh:

- **[Polosupervidované učenie](https://wikipedia.org/wiki/Semi-supervised_learning)**, pri ktorom máme veľa neoznačených údajov, ktoré možno použiť na predtrénovanie modelu.
- **[Učenie posilňovaním](https://wikipedia.org/wiki/Reinforcement_learning)**, pri ktorom sa agent učí, ako sa správať, vykonávaním experimentov v nejakom simulovanom prostredí.

### Príklad – počítačová hra

Predstavte si, že chcete naučiť počítač hrať hru, napríklad šach alebo [Super Mario](https://wikipedia.org/wiki/Super_Mario). Aby počítač vedel hrať hru, musí predpovedať, ktorý ťah má vykonať v každom hernom stave. Hoci sa to môže zdať ako problém klasifikácie, nie je to tak – nemáme totiž súbor údajov so stavmi a zodpovedajúcimi akciami. Môžeme mať nejaké údaje, napríklad existujúce šachové partie alebo záznamy hráčov hrajúcich Super Mario, no je pravdepodobné, že tieto údaje nepokryjú dostatočne veľký počet možných stavov.

Namiesto hľadania existujúcich herných údajov **učenie posilňovaním** (RL) vychádza z myšlienky *nechať počítač hrať* mnohokrát a pozorovať výsledok. Na uplatnenie učenia posilňovaním teda potrebujeme dve veci:

- **Prostredie** a **simulátor** ktoré nám umožnia hrať hru mnohokrát. Tento simulátor určuje všetky pravidlá hry, ako aj možné stavy a akcie.

- **Funkciu odmeny**, ktorá nám povie, ako sa nám darilo pri každom ťahu alebo v každej hre.

Hlavný rozdiel medzi ostatnými typmi strojového učenia a učením posilňovaním spočíva v tom, že pri učení posilňovaním zvyčajne nevieme, či sme vyhrali alebo prehrali, kým sa hra neskončí. Preto nemôžeme povedať, či je určitý ťah sám osebe dobrý alebo nie – odmenu dostaneme až na konci hry. Naším cieľom je navrhnúť algoritmy, ktoré nám umožnia trénovať model v neistých podmienkach. Dozvieme sa o jednom algoritme učenia posilňovaním s názvom **Q-learning**.

## Lekcie

1. [Úvod do učenia posilňovaním a Q-Learning](1-QLearning/README.md)
2. [Používanie simulačného prostredia Gymnasium](2-Gym/README.md)

## Poďakovanie

Text „Úvod do učenia posilňovaním“ napísal s ♥️ [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->