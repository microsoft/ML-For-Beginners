# Techniky strojového učení

Proces vytváření, používání a údržby modelů strojového učení a dat, která využívají, se velmi liší od mnoha jiných vývojových postupů. V této lekci si tento proces objasníme a nastíníme hlavní techniky, které je třeba znát. Naučíte se:

- Obecně porozumět procesům, na nichž je strojové učení založeno.
- Prozkoumat základní pojmy, jako jsou „modely“, „predikce“ a „trénovací data“.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Strojové učení pro začátečníky – Techniky strojového učení](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Kliknutím na obrázek výše spustíte krátké video věnované této lekci.

## Úvod

Obecně se práce na vytváření procesů strojového učení (ML) skládá z několika kroků:

1. **Rozhodněte se, na jakou otázku chcete odpovědět**. Většina procesů strojového učení začíná otázkou, na kterou nelze odpovědět jednoduchým podmíněným programem ani nástrojem založeným na pravidlech. Tyto otázky se často týkají predikcí založených na souboru dat.
2. **Shromážděte a připravte data**. Abyste mohli odpovědět na svou otázku, potřebujete data. Kvalita a někdy i množství dat určí, jak dobře dokážete odpovědět na původní otázku. Vizualizace dat je důležitou součástí této fáze. Patří sem také rozdělení dat na trénovací a testovací část, z nichž se vytvoří model.
3. **Zvolte metodu trénování**. Podle své otázky a povahy dat musíte zvolit, jak budete model trénovat, aby co nejlépe vystihoval vaše data a umožňoval přesné predikce. Jde o část procesu strojového učení, která vyžaduje specifické odborné znalosti a často i značné množství experimentování.
4. **Natrénujte model**. Pomocí trénovacích dat a různých algoritmů naučíte model rozpoznávat vzory v datech. Model může využívat interní váhy, které lze upravovat tak, aby při vytváření lepšího modelu přikládal některým částem dat větší váhu než jiným.
5. **Vyhodnoťte model**. Použijte dosud neviděná data (svá testovací data) ze shromážděného souboru a zjistěte, jak si model vede.
6. **Ladění parametrů**. Na základě výsledků modelu můžete proces zopakovat s různými parametry neboli proměnnými, které řídí chování algoritmů použitých k trénování modelu.
7. **Proveďte predikci**. Pomocí nových vstupů otestujte přesnost modelu.

## Jakou otázku položit

Počítače jsou obzvlášť dobré v odhalování skrytých vzorů v datech. Tato schopnost je velmi užitečná pro výzkumníky, kteří řeší otázky z určité oblasti, na něž nelze snadno odpovědět vytvořením nástroje s podmíněnými pravidly. Například při pojistně-matematickém úkolu by datový vědec mohl vytvořit vlastní pravidla týkající se úmrtnosti kuřáků a nekuřáků.

Když se však do výpočtu zahrne mnoho dalších proměnných, může být model strojového učení při predikci budoucí úmrtnosti na základě dřívějšího zdravotního stavu efektivnější. Veselejším příkladem může být předpověď počasí na duben v určitém místě na základě dat, která zahrnují zeměpisnou šířku a délku, změnu klimatu, vzdálenost od oceánu, vzorce proudění tryskového proudění a další údaje.

✅ Tato [prezentace](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) o modelech počasí nabízí historický pohled na využití strojového učení při analýze počasí.  

## Úkoly před vytvořením modelu

Než začnete vytvářet model, musíte splnit několik úkolů. Abyste ověřili svou otázku a vytvořili hypotézu založenou na predikcích modelu, je potřeba určit a nastavit několik prvků.

### Data

Abyste na svou otázku mohli odpovědět s určitou mírou jistoty, potřebujete dostatek dat správného typu. V této fázi je třeba udělat dvě věci:

- **Shromáždění dat**. Při shromažďování dat postupujte obezřetně a mějte na paměti předchozí lekci o férovosti při analýze dat. Zvažte zdroje těchto dat, případné přirozené zkreslení a zdokumentujte jejich původ.
- **Příprava dat**. Příprava dat zahrnuje několik kroků. Pokud data pocházejí z různých zdrojů, možná je budete muset sloučit a normalizovat. Kvalitu i množství dat můžete zlepšit různými metodami, například převodem řetězců na čísla (jako to děláme v lekci [Shlukování](../../5-Clustering/1-Visualize/README.md)). Můžete také vytvořit nová data na základě původních, (jako to děláme v lekci [Klasifikace](../../4-Classification/1-Introduction/README.md)). Data můžete vyčistit a upravit, (jak to uděláme před lekcí [Webová aplikace](../../3-Web-App/README.md) lekce). Nakonec může být potřeba data také náhodně uspořádat a promíchat, podle toho, jaké techniky trénování používáte.

✅ Po shromáždění a zpracování dat se na chvíli zamyslete, zda jejich struktura umožní zodpovědět zamýšlenou otázku. Může se stát, že data pro daný úkol nebudou vhodná, jak zjistíme v našich lekcích o [shlukování](../../5-Clustering/1-Visualize/README.md) !!

### Vlastnosti a cílová proměnná

Vlastnost [příznak](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) je měřitelná charakteristika vašich dat. V mnoha datových souborech ji představuje název sloupce, například „datum“, „velikost“ nebo „barva“. Proměnná příznaku, obvykle označovaná jako `X` v kódu, představuje vstupní proměnnou, která se použije k trénování modelu.

Cílová proměnná je to, co se snažíte předpovědět. Cílová proměnná, obvykle označovaná jako `y` v kódu, představuje odpověď na otázku, kterou chcete svým datům položit: které **barvy** dýní budou v prosinci nejlevnější? Ve kterých čtvrtích San Francisca budou nejlepší ceny nemovitostí **?**? Cílová proměnná se někdy označuje také jako atribut štítku.

### Výběr proměnné příznaku

🎓 **Výběr a extrakce příznaků** Jak poznáte, kterou proměnnou zvolit při vytváření modelu? Pravděpodobně budete vybírat příznaky nebo je extrahovat, abyste pro co nejvýkonnější model zvolili správné proměnné. Nejde však o totéž: „Extrakce příznaků vytváří nové příznaky z funkcí původních příznaků, zatímco výběr příznaků vrací jejich podmnožinu.“ ([zdroj](https://wikipedia.org/wiki/Feature_selection))

### Vizualizujte svá data

Důležitou součástí výbavy datového vědce je možnost vizualizovat data pomocí několika skvělých knihoven, například Seaborn nebo MatPlotLib. Vizuální znázornění dat vám může pomoci odhalit skryté korelace, které lze využít. Vizualizace vám také mohou pomoci odhalit zkreslení nebo nevyvážená data, (jak zjistíme v lekci [Klasifikace](../../4-Classification/2-Classifiers-1/README.md)).

### Rozdělte datovou sadu

Před trénováním musíte datovou sadu rozdělit na dvě nebo více různě velkých částí, které přesto dobře reprezentují data.

- **Trénovací**. Tato část datové sady se použije k natrénování modelu. Tvoří většinu původní datové sady.
- **Testovací**. Testovací datová sada je nezávislá skupina dat, často získaná z původních dat, kterou použijete k ověření výkonnosti vytvořeného modelu.
- **Validační**. Validační sada je menší nezávislá skupina příkladů, kterou použijete k ladění hyperparametrů neboli architektury modelu a ke zlepšení jeho výsledků. Podle velikosti dat a otázky, kterou si kladete, možná tuto třetí sadu nebudete muset vytvářet, (jak uvádíme v lekci [Předpovídání časových řad](../../7-TimeSeries/1-Introduction/README.md)).

## Vytvoření modelu

Pomocí trénovacích dat je vaším cílem vytvořit model neboli statistické znázornění dat, a to s využitím různých algoritmů, které jej **natrénují** . Trénování modelu jej vystavuje datům a umožňuje mu vytvářet předpoklady o vzorcích, které rozpozná, ověří a přijme nebo odmítne.

### Rozhodněte se pro metodu trénování

Podle své otázky a povahy dat zvolíte metodu trénování. Při procházení [dokumentace knihovny Scikit-learn](https://scikit-learn.org/stable/user_guide.html) – kterou v tomto kurzu používáme – můžete prozkoumat řadu způsobů trénování modelu. V závislosti na svých zkušenostech možná budete muset vyzkoušet několik různých metod, abyste vytvořili co nejlepší model. Pravděpodobně projdete procesem, při kterém datoví vědci vyhodnocují výkonnost modelu tak, že mu předkládají dosud neviděná data, kontrolují přesnost, zkreslení a další problémy snižující kvalitu a vybírají nejvhodnější metodu trénování pro daný úkol.

### Natrénujte model

S připravenými trénovacími daty je můžete „napasovat“ a vytvořit model. Všimněte si, že v mnoha knihovnách pro strojové učení najdete kód „model.fit“ – v této chvíli předáváte proměnnou příznaku jako pole hodnot, (obvykle „X“,) a cílovou proměnnou, (obvykle „y“.).

### Vyhodnoťte model

Po dokončení trénování (může trénování velkého modelu vyžadovat mnoho iterací neboli „epoch“)budete moci vyhodnotit kvalitu modelu pomocí testovacích dat a posoudit jeho výkonnost. Tato data tvoří podmnožinu původních dat, kterou model dosud neanalyzoval. Můžete si zobrazit tabulku s metrikami kvality modelu.

🎓 **Nastavení modelu**

V kontextu strojového učení označuje nastavení modelu přesnost jeho základní funkce při analýze dat, se kterými se dosud nesetkal.

🎓 **Nedostatečné přizpůsobení** a **přeučení** jsou běžné problémy, které snižují kvalitu modelu: model se buď nepřizpůsobí dostatečně, nebo se přizpůsobí až příliš. V důsledku toho model vytváří predikce, které příliš těsně nebo naopak příliš volně odpovídají trénovacím datům. Přeučený model předpovídá trénovací data až příliš dobře, protože se naučil jejich detaily i šum. Nedostatečně přizpůsobený model není přesný, protože nedokáže přesně analyzovat ani trénovací data, ani data, která dosud „neviděl“.

![přeučený model](../../../../translated_images/cs/overfitting.1c132d92bfd93cb6.webp)
> Infografika od [Jen Looper](https://twitter.com/jenlooper)

## Ladění parametrů

Po dokončení počátečního trénování sledujte kvalitu modelu a zvažte její zlepšení úpravou jeho „hyperparametrů“. Další informace o tomto procesu najdete [v dokumentaci](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Predikce

V tuto chvíli můžete pomocí zcela nových dat otestovat přesnost modelu. V „aplikovaném“ prostředí strojového učení, kde vytváříte webové prostředky pro použití modelu v produkci, může tento proces zahrnovat shromažďování uživatelských vstupů (například stisknutí tlačítka) za účelem nastavení proměnné a jejího předání modelu k inferenci neboli vyhodnocení.

V těchto lekcích zjistíte, jak pomocí těchto kroků připravovat data, vytvářet a testovat modely, vyhodnocovat je a provádět predikce – tedy osvojíte si všechny postupy datového vědce i další dovednosti, které vám pomohou na cestě k roli „full-stack“ inženýra strojového učení.

---

## 🚀Výzva

Nakreslete vývojový diagram znázorňující kroky, které provádí odborník na strojové učení. Kde se v tomto procesu právě nacházíte? Které části podle vás budou obtížné? Co vám připadá snadné?

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Opakování a samostudium

Vyhledejte na internetu rozhovory s datovými vědci, kteří popisují svou každodenní práci. Zde je [jeden](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Úkol

[Udělejte rozhovor s datovým vědcem](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->