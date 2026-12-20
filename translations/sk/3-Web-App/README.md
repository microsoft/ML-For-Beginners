# Vytvorte webovú aplikáciu na používanie svojho modelu ML

V tejto časti učebného plánu sa zoznámite s praktickou témou strojového učenia: ako uložiť model Scikit-learn do súboru, ktorý možno použiť na predpovedanie vo webovej aplikácii. Po uložení modelu sa naučíte, ako ho používať vo webovej aplikácii vytvorenej vo Flasku. Najprv vytvoríte model pomocou údajov o pozorovaniach UFO! Potom vytvoríte webovú aplikáciu, ktorá vám umožní zadať počet sekúnd, zemepisnú šírku a zemepisnú dĺžku a predpovedať, v ktorej krajine bolo nahlásené pozorovanie UFO.

![Parkovisko pre UFO](../../../translated_images/sk/ufo.9e787f5161da9d4d.webp)

Fotografia od <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michaela Herrena</a> na <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Lekcie

1. [Vytvorenie webovej aplikácie](1-Web-App/README.md)

## Poďakovanie

Text „Vytvorenie webovej aplikácie“ napísala s láskou [Jen Looper](https://twitter.com/jenlooper).

Kvízy napísal s láskou Rohan Raj.

Súbor údajov obsahuje pozorovania UFO nahlásené Národnému centru pre hlásenia o UFO (NUFORC). Pôvodne bol zverejnený na [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (archivovaná kópia), a toto úložisko ho obsahuje ako súbor [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Architektúra webovej aplikácie bola čiastočne navrhnutá podľa práce autora [Abhinava Sagara](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->