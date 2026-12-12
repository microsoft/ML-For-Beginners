# Techniky strojového učení

Proces vytváření, používání a údržby modelů strojového učení a dat, která využívají, se výrazně liší od mnoha jiných vývojových postupů. V této lekci si tento proces objasníme a představíme hlavní techniky, které byste měli znát. Naučíte se:

- Pochopit na obecné úrovni procesy, na nichž stojí strojové učení.
- Prozkoumat základní pojmy, jako jsou „modely“, „predikce“ a „trénovací data“.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Strojové učení pro začátečníky – Techniky strojového učení](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Kliknutím na obrázek výše spustíte krátké video, které vás provede touto lekcí.

## Úvod

Na obecné úrovni se postup tvorby procesů strojového učení (ML) skládá z několika kroků:

1. **Rozhodněte, jakou otázku chcete zodpovědět**. Většina procesů ML začíná otázkou, na kterou nelze odpovědět jednoduchým podmíněným programem nebo pravidlovým systémem. Tyto otázky se často týkají předpovědí založených na souboru dat.
2. **Shromážděte a připravte data**. Abyste mohli zodpovědět svou otázku, potřebujete data. Kvalita a někdy i množství dat určí, jak dobře dokážete odpovědět na svou původní otázku. Vizualizace dat je důležitou součástí této fáze. Zahrnuje také rozdělení dat na trénovací a testovací skupinu, z nichž vytvoříte model.
3. **Zvolte metodu trénování**. Podle své otázky a povahy dat musíte zvolit způsob trénování modelu, který co nejlépe vystihne vaše data a umožní na jejich základě vytvářet přesné predikce. Tato část procesu ML vyžaduje konkrétní odborné znalosti a často také značné množství experimentování.
4. **Natrénujte model**. Pomocí trénovacích dat a různých algoritmů natrénujete model, aby rozpoznával vzorce v datech. Model může využívat interní váhy, které lze upravit tak, aby při vytváření lepšího modelu upřednostňovaly určité části dat před jinými.
5. **Vyhodnoťte model**. Použijete dosud neviděná data (svá testovací data) z nasbíraného souboru a zjistíte, jak si model vede.
6. **Ladění parametrů**. Podle výkonu modelu můžete proces zopakovat s jinými parametry neboli proměnnými, které řídí chování algoritmů použitých k jeho trénování.
7. **Vytvářejte predikce**. Otestujte přesnost modelu pomocí nových vstupů.

## Jakou otázku položit

Počítače jsou obzvlášť dobré v odhalování skrytých vzorců v datech. Tato schopnost je velmi užitečná pro výzkumníky, kteří mají otázky týkající se určité oblasti, na něž nelze snadno odpovědět vytvořením pravidlového systému založeného na podmínkách. Datový vědec by například mohl v rámci pojistněmatematického úkolu vytvořit pravidla pro úmrtnost kuřáků oproti nekuřákům.

Když se však do rovnice zapojí mnoho dalších proměnných, může být model ML při předpovídání budoucí úmrtnosti na základě předchozího zdravotního stavu efektivnější. Veselejším příkladem může být předpovídání počasí na duben v určité lokalitě na základě dat zahrnujících zeměpisnou šířku, zeměpisnou délku, klimatické změny, vzdálenost od oceánu, vzorce proudění tryskového proudění a další údaje.

✅ Tato [prezentace](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) o modelech počasí nabízí historický pohled na využití ML při analýze počasí.  

## Úkoly před vytvářením modelu

Než začnete vytvářet model, musíte splnit několik úkolů. Abyste ověřili svou otázku a na základě predikcí modelu sestavili hypotézu, je třeba určit a nakonfigurovat několik prvků.

### Data

Abyste mohli svou otázku zodpovědět s určitou mírou jistoty, potřebujete dostatečné množství dat správného typu. V této fázi je třeba udělat dvě věci:

- **Shromáždění dat**. Mějte na paměti předchozí lekci o férovosti při analýze dat a shromažďujte data obezřetně. Zjistěte, odkud data pocházejí, uvědomte si případné inherentní předsudky a zaznamenejte jejich původ.
- **Příprava dat**. Příprava dat zahrnuje několik kroků. Pokud data pocházejí z různých zdrojů, možná je budete muset sloučit a normalizovat. Kvalitu a množství dat můžete zlepšit různými metodami, například převodem řetězců na čísla (jak to děláme v [shlukování](../../5-Clustering/1-Visualize/README.md)). Můžete také vytvořit nová data na základě původních (jak to děláme v [klasifikaci](../../4-Classification/1-Introduction/README.md)). Data můžete vyčistit a upravit (jak to uděláme před lekcí [webové aplikace](../../3-Web-App/README.md) lekce). Nakonec je možná budete muset také náhodně seřadit a promíchat, a to podle použitých technik trénování.

✅ Po shromáždění a zpracování dat se na chvíli zamyslete, zda jejich struktura umožňuje zodpovědět zamýšlenou otázku. Může se ukázat, že data nebudou pro daný úkol vhodná, jak zjistíme v lekcích o [shlukování](../../5-Clustering/1-Visualize/README.md) .!

### Příznaky a cílová proměnná

Jeden [příznak](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) je měřitelná vlastnost vašich dat. V mnoha datových sadách je vyjádřen jako záhlaví sloupce, například „datum“, „velikost“ nebo „barva“. Proměnná příznaku, obvykle označovaná jako `X` v kódu, představuje vstupní proměnnou, která se použije k natrénování modelu.

Cílová proměnná je údaj, který se snažíte předpovědět. Cílová proměnná, obvykle označovaná jako `y` v kódu, představuje odpověď na otázku, kterou chcete svým datům položit: jaká bude v prosinci **barva** dýní nejlevnější? Které čtvrti v San Franciscu budou mít nejlepší ceny nemovitostí **ceny**? Cílová proměnná se někdy označuje také jako atribut štítku.

### Výběr proměnné příznaku

🎓 **Výběr příznaků a extrakce příznaků** Jak poznáte, kterou proměnnou při vytváření modelu zvolit? Nejspíš budete vybírat příznaky nebo provádět jejich extrakci, abyste pro co nejvýkonnější model zvolili ty správné proměnné. Nejde však o totéž: „Extrakce příznaků vytváří nové příznaky pomocí funkcí původních příznaků, zatímco výběr příznaků vrací jejich podmnožinu.“ ([zdroj](https://wikipedia.org/wiki/Feature_selection))

### Vizualizace dat

Důležitou součástí výbavy datového vědce je možnost vizualizovat data pomocí několika skvělých knihoven, například Seaborn nebo MatPlotLib. Vizuální znázornění dat vám může pomoci odhalit skryté korelace, které lze využít. Vizualizace vám také může pomoci odhalit zkreslení nebo nevyvážená data (jak zjistíme v [klasifikaci](../../4-Classification/2-Classifiers-1/README.md)).

### Rozdělení datové sady

Před trénováním je třeba rozdělit datovou sadu na dvě či více částí různé velikosti, které přesto dobře reprezentují data.

- **Trénovací**. Tato část datové sady se použije k natrénování modelu. Tvoří většinu původní datové sady.
- **Testovací**. Testovací datová sada je nezávislá skupina dat, často získaná z původních dat, kterou použijete k ověření výkonu vytvořeného modelu.
- **Validační**. Validační sada je menší nezávislá skupina příkladů, kterou použijete k ladění hyperparametrů neboli architektury modelu a ke zlepšení jeho výkonu. Podle velikosti dat a otázky, kterou řešíte, možná tuto třetí sadu nebudete muset vytvářet (jak uvádíme v [předpovídání časových řad](../../7-TimeSeries/1-Introduction/README.md)).

## Vytvoření modelu

Pomocí trénovacích dat je vaším cílem vytvořit model neboli statistickou reprezentaci dat, a to s využitím různých algoritmů, které jej **natrénují** . Trénování modelu znamená, že jej vystavíte datům a umožníte mu vytvářet předpoklady o vnímaných vzorcích, které objeví, ověří a přijme, nebo odmítne.

### Rozhodněte se pro metodu trénování

Podle své otázky a povahy dat zvolíte metodu trénování. Procházením [dokumentace Scikit-learn](https://scikit-learn.org/stable/user_guide.html) – kterou v tomto kurzu používáme – můžete prozkoumat mnoho způsobů trénování modelu. Podle svých zkušeností možná budete muset vyzkoušet několik různých metod, abyste vytvořili co nejlepší model. Pravděpodobně projdete procesem, při kterém datoví vědci vyhodnocují výkon modelu tak, že mu předkládají dosud neviděná data, kontrolují přesnost, zkreslení a další problémy snižující kvalitu a vybírají nejvhodnější metodu trénování pro daný úkol.

### Natrénujte model

S připravenými trénovacími daty je můžete „napasovat“ a vytvořit model. Všimněte si, že v mnoha knihovnách ML najdete kód „model.fit“ – právě v této chvíli předáte proměnnou příznaku jako pole hodnot (obvykle „X“) a cílovou proměnnou (obvykle „y“).

### Vyhodnoťte model

Po dokončení trénování (trénování velkého modelu může vyžadovat mnoho iterací neboli „epoch“)můžete kvalitu modelu vyhodnotit pomocí testovacích dat a posoudit jeho výkon. Tato data jsou podmnožinou původních dat, která model dosud neanalyzoval. Můžete si vypsat tabulku metrik popisujících kvalitu modelu.

🎓 **Přizpůsobení modelu**

V kontextu strojového učení označuje přizpůsobení modelu přesnost jeho základní funkce při analýze dat, se kterými se dosud nesetkal.

🎓 **Nedostatečné přizpůsobení** a **přeučení** jsou běžné problémy, které snižují kvalitu modelu, protože model data vystihuje buď nedostatečně, nebo příliš dobře. Model pak vytváří predikce, které jsou s trénovacími daty buď příliš těsně, nebo příliš volně svázané. Přeučený model předpovídá trénovací data příliš dobře, protože se naučil až příliš mnoho jejich detailů a šumu. Nedostatečně natrénovaný model není přesný, protože nedokáže přesně analyzovat ani trénovací data, ani data, která dosud „neviděl“.

![model s přeučením](../../../../translated_images/cs/overfitting.1c132d92bfd93cb6.webp)
> Infografika od [Jen Looper](https://twitter.com/jenlooper)

## Ladění parametrů

Po dokončení úvodního trénování sledujte kvalitu modelu a zvažte její zlepšení úpravou jeho „hyperparametrů“. Více o tomto procesu se dočtete [v dokumentaci](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Predikce

V tomto okamžiku můžete použít zcela nová data a otestovat přesnost modelu. V prostředí „aplikovaného“ ML, kde vytváříte webové prostředky využívající model v produkci, může tento proces zahrnovat shromažďování vstupů od uživatelů (například stisknutí tlačítka) pro nastavení proměnné a předání modelu k odvození nebo vyhodnocení.

V těchto lekcích zjistíte, jak pomocí těchto kroků připravovat data, vytvářet a testovat modely, vyhodnocovat je a vytvářet predikce – osvojíte si všechny postupy datového vědce i další dovednosti, které využijete na své cestě k tomu, abyste se stali inženýrem ML „full stack“.

---

## 🚀Výzva

Nakreslete vývojový diagram znázorňující jednotlivé kroky práce odborníka na ML. Kde se podle vás v tomto procesu právě nacházíte? S čím podle vás budete mít potíže? Co vám připadá snadné?

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Opakování a samostudium

Vyhledejte na internetu rozhovory s datovými vědci, kteří hovoří o své každodenní práci. Tady je [jeden](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Úkol

[Udělejte rozhovor s datovým vědcem](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->