# Vytvořte webovou aplikaci, která využívá váš ML model

V této části kurzu se seznámíte s tématem aplikovaného strojového učení: jak uložit model Scikit-learn jako soubor, který lze použít k vytváření predikcí ve webové aplikaci. Po uložení modelu se naučíte, jak jej používat ve webové aplikaci vytvořené ve Flasku. Nejprve vytvoříte model pomocí dat o pozorováních UFO! Poté vytvoříte webovou aplikaci, která vám umožní zadat počet sekund, zeměpisnou šířku a délku a předpovědět, která země nahlásila pozorování UFO.

![Parkování UFO](../../../translated_images/cs/ufo.9e787f5161da9d4d.webp)

Foto od <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> na <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Lekce

1. [Vytvoření webové aplikace](1-Web-App/README.md)

## Poděkování

„Vytvoření webové aplikace“ napsala s ♥️ [Jen Looper](https://twitter.com/jenlooper).

♥️ Kvízy napsal Rohan Raj.

Datová sada obsahuje hlášení o pozorování UFO nahlášených Národním centrem pro hlášení UFO (NUFORC). Původně byla zveřejněna na [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (archivovaná kopie), a toto úložiště ji obsahuje jako [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Architektura webové aplikace byla částečně navržena podle [práce Abhinava Sagara](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->