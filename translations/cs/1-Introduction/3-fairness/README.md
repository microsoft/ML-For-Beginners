# Vytváření řešení strojového učení s odpovědnou umělou inteligencí
 
![Shrnutí odpovědné umělé inteligence ve strojovém učení ve formě sketchnote](../../../../translated_images/cs/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote od [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Úvod

V tomto kurikulu začnete zjišťovat, jak strojové učení ovlivňuje a může ovlivňovat náš každodenní život. Systémy a modely se už nyní podílejí na každodenním rozhodování, například při stanovování diagnóz, schvalování půjček nebo odhalování podvodů. Je proto důležité, aby tyto modely fungovaly dobře a poskytovaly důvěryhodné výsledky. Stejně jako u jakékoli softwarové aplikace se i u systémů umělé inteligence může stát, že nesplní očekávání nebo povedou k nežádoucím výsledkům. Proto je nezbytné umět porozumět chování modelu umělé inteligence a vysvětlit ho. 

Představte si, co se může stát, když v datech, která používáte k vytváření těchto modelů, chybí určité demografické skupiny, například podle rasy, pohlaví, politického názoru či náboženství, nebo jsou naopak zastoupeny nepřiměřeně. Co když jsou výstupy modelu vykládány tak, aby upřednostňovaly určitou demografickou skupinu? Jaké to má důsledky pro danou aplikaci? A co když má model nepříznivé výsledky a lidem škodí? Kdo nese odpovědnost za chování systémů umělé inteligence? To jsou některé z otázek, kterými se v tomto kurikulu budeme zabývat. 

V této lekci: 

- Zvýšíte si povědomí o důležitosti spravedlnosti ve strojovém učení a o škodách souvisejících s nespravedlností.
- Seznámíte se s postupem, který spočívá v prozkoumávání odlehlých hodnot a neobvyklých scénářů s cílem zajistit spolehlivost a bezpečnost.
- Pochopíte, proč je třeba posílit postavení všech lidí navrhováním inkluzivních systémů.
- Zjistíte, jak zásadní je chránit soukromí a zabezpečení dat i lidí.
- Poznáte důležitost přístupu založeného na „skleněné skříňce“, který umožňuje vysvětlit chování modelů umělé inteligence.
- Uvědomíte si, že odpovědnost je zásadní pro budování důvěry v systémy umělé inteligence.

## Předpoklady

Jako přípravu si projděte vzdělávací cestu „Principy odpovědné umělé inteligence“ a podívejte se na níže uvedené video:

Další informace o odpovědné umělé inteligenci získáte na této [vzdělávací cestě](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Přístup společnosti Microsoft k odpovědné umělé inteligenci](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Kliknutím na obrázek výše spustíte video: Přístup společnosti Microsoft k odpovědné umělé inteligenci

## Spravedlnost

Systémy umělé inteligence by měly se všemi zacházet spravedlivě a neměly by podobné skupiny lidí ovlivňovat různými způsoby. Když například systémy umělé inteligence poskytují doporučení ohledně léčby, žádostí o půjčku nebo zaměstnání, měla by všem lidem s podobnými příznaky, finanční situací nebo odbornou kvalifikací doporučovat totéž. Každý z nás si nese zděděné předsudky, které ovlivňují naše rozhodnutí a jednání. Tyto předsudky se mohou projevit v datech, která používáme k trénování systémů umělé inteligence. K takovému zkreslení může někdy dojít neúmyslně. Často je obtížné vědomě rozpoznat, kdy do dat vnášíme předsudky. 

**“Nespravedlnost”** zahrnuje negativní dopady neboli „újmy“ pro určitou skupinu lidí, například skupinu vymezenou rasou, pohlavím, věkem nebo zdravotním postižením. Hlavní újmy související se spravedlností lze rozdělit do těchto kategorií: 

- **Rozdělování**, například když je upřednostňováno jedno pohlaví nebo etnikum před jiným.
- **Kvalita služeb**. Pokud trénujete model na datech pro jeden konkrétní scénář, ale skutečnost je mnohem složitější, služba bude fungovat špatně. Například dávkovač tekutého mýdla, který nedokázal rozpoznat lidi s tmavou pletí. [Odkaz](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Znevažování**. Nespravedlivě něco nebo někoho kritizovat a nálepkovat. Například technologie pro popisování obrázků nechvalně známým způsobem nesprávně označovala obrázky lidí s tmavou pletí jako gorily.
- **Nadměrné nebo nedostatečné zastoupení**. Jde o představu, že určitá skupina není v dané profesi zastoupena, a jakákoli služba nebo funkce, která tuto představu dál podporuje, přispívá ke vzniku újmy.
- **Stereotypizace**. Přiřazování předem daných vlastností určité skupině. Například systém pro překlad mezi angličtinou a turečtinou může chybovat kvůli slovům spojeným s genderovými stereotypy.

![překlad do turečtiny](../../../../translated_images/cs/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> překlad do turečtiny

![zpětný překlad do angličtiny](../../../../translated_images/cs/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> zpětný překlad do angličtiny

Při navrhování a testování systémů umělé inteligence musíme zajistit, aby byly spravedlivé a nebyly naprogramovány k zaujatému či diskriminačnímu rozhodování, které je zakázáno i lidem. Zajištění spravedlnosti v umělé inteligenci a strojovém učení zůstává složitou sociotechnickou výzvou. 

### Spolehlivost a bezpečnost

Abychom si získali důvěru, musí být systémy umělé inteligence spolehlivé, bezpečné a konzistentní za běžných i neočekávaných podmínek. Je důležité vědět, jak se budou systémy umělé inteligence chovat v různých situacích, zejména v těch neobvyklých. Při vytváření řešení umělé inteligence je třeba věnovat značnou pozornost tomu, jak zvládnout širokou škálu okolností, se kterými se tato řešení mohou setkat. Samořídicí automobil musí například klást bezpečnost lidí na první místo. Umělá inteligence, která automobil pohání, proto musí zohlednit všechny možné scénáře, se kterými se může setkat, například jízdu v noci, bouřky nebo sněhové vánice, děti vbíhající do ulice, domácí zvířata, opravy silnic a podobně. To, jak dobře systém umělé inteligence dokáže spolehlivě a bezpečně zvládat široké spektrum podmínek, odráží míru předvídavosti, kterou datový vědec nebo vývojář umělé inteligence uplatnil při návrhu či testování systému.  

> [🎥 Kliknutím sem spustíte video: Spolehlivost a bezpečnost umělé inteligence](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inkluzivita

Systémy umělé inteligence by měly být navrženy tak, aby zapojovaly a posilovaly všechny lidi. Datoví vědci a vývojáři umělé inteligence při navrhování a zavádění systémů rozpoznávají a řeší potenciální překážky, které by mohly lidi neúmyslně vyloučit. Na celém světě například žije 1 miliarda lidí se zdravotním postižením. Díky pokroku v oblasti umělé inteligence mohou v každodenním životě snadněji získat přístup k široké škále informací a příležitostí. Odstraňováním překážek vznikají příležitosti k inovacím a vývoji produktů umělé inteligence, které nabízejí lepší uživatelskou zkušenost a přinášejí prospěch všem. 

> [🎥 Kliknutím sem spustíte video: Inkluzivita v umělé inteligenci](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Zabezpečení a ochrana soukromí 

Systémy umělé inteligence by měly být bezpečné a respektovat soukromí lidí. Lidé méně důvěřují systémům, které ohrožují jejich soukromí, informace nebo životy. Při trénování modelů strojového učení se spoléháme na data, abychom dosáhli co nejlepších výsledků. Musíme přitom zohlednit původ a integritu dat. Pocházejí například data od uživatelů, nebo jsou veřejně dostupná? Při práci s daty je dále zásadní vytvářet systémy umělé inteligence, které dokážou chránit důvěrné informace a odolávat útokům. S tím, jak se umělá inteligence stále více rozšiřuje, nabývá ochrana soukromí a zabezpečení důležitých osobních i firemních informací na významu a zároveň je složitější. Otázkám soukromí a zabezpečení dat je v případě umělé inteligence třeba věnovat mimořádnou pozornost, protože přístup k datům je nezbytný k tomu, aby systémy umělé inteligence mohly vytvářet přesné a informované předpovědi a rozhodnutí o lidech. 

> [🎥 Kliknutím sem spustíte video: Zabezpečení v umělé inteligenci](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Jako odvětví jsme dosáhli významného pokroku v oblasti ochrany soukromí a zabezpečení, k němuž výrazně přispěly předpisy, jako je GDPR (Obecné nařízení o ochraně osobních údajů). 
- U systémů umělé inteligence si však musíme uvědomit napětí mezi potřebou většího množství osobních údajů pro zvýšení personalizace a efektivity systémů a ochranou soukromí. 
- Podobně jako při nástupu propojených počítačů a internetu jsme i nyní svědky výrazného nárůstu počtu bezpečnostních problémů souvisejících s umělou inteligencí. 
- Zároveň jsme zaznamenali, že se umělá inteligence využívá ke zlepšení zabezpečení. Většina moderních antivirových programů dnes například využívá heuristiku založenou na umělé inteligenci. 
- Musíme zajistit, aby naše procesy datové vědy byly v souladu s nejnovějšími postupy v oblasti ochrany soukromí a zabezpečení. 


### Transparentnost
Systémy umělé inteligence by měly být srozumitelné. Klíčovou součástí transparentnosti je vysvětlovat chování systémů umělé inteligence a jejich součástí. Lepší porozumění systémům umělé inteligence vyžaduje, aby zainteresované strany chápaly, jak a proč fungují, a mohly tak rozpoznat potenciální problémy s výkonem, obavy týkající se bezpečnosti a soukromí, předsudky, praktiky vedoucí k vyloučení nebo nezamýšlené výsledky. Také se domníváme, že uživatelé systémů umělé inteligence by měli otevřeně a upřímně informovat o tom, kdy, proč a jak se rozhodli tyto systémy nasadit, a také o omezeních používaných systémů. Pokud například banka používá systém umělé inteligence k podpoře rozhodování o půjčkách spotřebitelům, je důležité zkoumat výsledky a porozumět tomu, která data ovlivňují doporučení systému. Vlády začínají regulovat umělou inteligenci napříč různými odvětvími, a proto musí datoví vědci a organizace vysvětlit, zda systém umělé inteligence splňuje regulační požadavky, zejména pokud vede k nežádoucím výsledkům. 

> [🎥 Kliknutím sem spustíte video: Transparentnost v umělé inteligenci](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Systémy umělé inteligence jsou natolik složité, že je těžké porozumět jejich fungování a interpretovat jejich výsledky. 
- Nedostatečné porozumění ovlivňuje způsob, jakým se tyto systémy spravují, uvádějí do provozu a dokumentují. 
- Nedostatečné porozumění má ještě důležitější vliv na rozhodnutí přijímaná na základě výsledků těchto systémů. 

### Odpovědnost 
 
Lidé, kteří navrhují a nasazují systémy umělé inteligence, musí nést odpovědnost za jejich fungování. Odpovědnost je obzvláště důležitá u technologií používaných v citlivých oblastech, jako je rozpoznávání obličejů. V poslední době roste poptávka po technologii rozpoznávání obličejů, zejména ze strany bezpečnostních složek, které v ní vidí potenciál pro využití, například při hledání pohřešovaných dětí. Vláda by však mohla tyto technologie potenciálně využít k ohrožení základních svobod svých občanů, například umožněním nepřetržitého sledování konkrétních osob. Datoví vědci a organizace proto musí nést odpovědnost za to, jak jejich systémy umělé inteligence ovlivňují jednotlivce i společnost.

[![Přední výzkumník umělé inteligence varuje před masovým sledováním pomocí rozpoznávání obličejů](../../../../translated_images/cs/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Kliknutím na obrázek výše spustíte video: Varování před masovým sledováním pomocí rozpoznávání obličejů 

Jednou z největších otázek pro naši generaci, která jako první přináší umělou inteligenci do společnosti, nakonec je, jak zajistit, aby počítače zůstaly odpovědné lidem, a jak zajistit, aby lidé, kteří počítače navrhují, nesli odpovědnost vůči všem ostatním.

## Posouzení dopadů 

Před trénováním modelu strojového učení je důležité provést posouzení dopadů, abychom porozuměli účelu systému umělé inteligence, jeho zamýšlenému použití, místu nasazení a tomu, kdo s ním bude přicházet do styku. Tyto informace pomáhají(hodnotitelům) nebo testerům při vyhodnocování systému určit, jaké faktory mají vzít v úvahu při identifikaci potenciálních rizik a očekávaných důsledků.

Při posuzování dopadů se zaměřte na tyto oblasti:

* **Nepříznivý dopad na jednotlivce**.  Je nezbytné uvědomit si veškerá omezení či požadavky, nepodporované způsoby použití nebo známá omezení, která snižují výkon systému, a zajistit tak, aby systém nebyl použit způsobem, který by mohl jednotlivcům ublížit.
* **Požadavky na data**.  Porozumění tomu, jak a kde bude systém data používat, umožňuje posuzovatelům prozkoumat případné požadavky na data, které je třeba mít na paměti, (například předpisy pro data podle GDPR nebo HIPAA). Dále ověřte, zda jsou původ nebo množství dat dostatečné pro trénování.
* **Shrnutí dopadů**.  Sepište možné újmy, které by mohly vzniknout v důsledku používání systému. V průběhu životního cyklu strojového učení ověřujte, zda byly zjištěné problémy zmírněny nebo vyřešeny.
* **Příslušné cíle** pro každou ze šesti základních zásad. Posuďte, zda jsou cíle jednotlivých zásad splněny a zda existují nějaké nedostatky.


## Ladění s odpovědnou umělou inteligencí  

Stejně jako při ladění softwarové aplikace je i při ladění systému umělé inteligence nutné identifikovat a řešit jeho problémy. Existuje mnoho faktorů, které mohou způsobit, že model nefunguje podle očekávání nebo odpovědným způsobem. Většina tradičních metrik výkonu modelu představuje souhrnné kvantitativní ukazatele jeho výkonu, které nestačí k analýze toho, jak model porušuje principy odpovědné umělé inteligence. Model strojového učení je navíc černá skříňka, takže je obtížné pochopit, co ovlivňuje jeho výstupy, nebo vysvětlit, proč udělal chybu. Později v tomto kurzu se naučíme používat řídicí panel Responsible AI, který pomáhá ladit systémy umělé inteligence. Tento řídicí panel poskytuje datovým vědcům a vývojářům umělé inteligence ucelený nástroj pro provádění následujících činností:

* **Analýza chyb**.  Identifikace rozložení chyb modelu, které mohou ovlivnit spravedlnost nebo spolehlivost systému.
* **Přehled modelu**. Zjištění, kde se výkon modelu v jednotlivých skupinách dat liší.
* **Analýza dat**.  Porozumění rozložení dat a identifikace případných předsudků v datech, které by mohly vést k problémům se spravedlností, inkluzivitou a spolehlivostí.
* **Interpretovatelnost modelu**. Porozumění tomu, co ovlivňuje předpovědi modelu. To pomáhá vysvětlit chování modelu, což je důležité pro transparentnost a odpovědnost.


## 🚀 Výzva 
 
Abychom předešli vzniku škod hned od začátku, měli bychom: 

- zajistit rozmanitost zázemí a pohledů lidí, kteří na systémech pracují 
- investovat do datových sad, které odrážejí rozmanitost naší společnosti 
- v průběhu celého životního cyklu strojového učení vyvíjet lepší metody pro odhalování a nápravu případů, kdy se projeví nezodpovědná umělá inteligence 

Zamyslete se nad skutečnými situacemi, ve kterých je zřejmé, že model není důvěryhodný, ať už při jeho vytváření, nebo používání. Co dalšího bychom měli zvážit? 

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Opakování a samostudium 
 
V této lekci jste se seznámili se základy pojmů spravedlnosti a nespravedlnosti ve strojovém učení.  
 
Pro hlubší seznámení s těmito tématy se podívejte na tento workshop: 

- Ve snaze o odpovědnou umělou inteligenci: Od principů k praxi, autoři Besmira Nushi, Mehrnoosh Sameki a Amit Sharma

[![Sada nástrojů pro odpovědnou AI: open-source framework pro vývoj odpovědné AI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Kliknutím na obrázek výše spustíte video: Sada nástrojů pro odpovědnou AI: open-source framework pro vývoj odpovědné AI od Besmiry Nushi, Mehrnoosh Sameki a Amita Sharmy

Také si přečtěte: 

- Centrum zdrojů Microsoftu pro RAI: [Zdroje pro odpovědnou AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Výzkumná skupina FATE společnosti Microsoft: [FATE: spravedlnost, odpovědnost, transparentnost a etika v AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

Sada nástrojů RAI: 

- [Úložiště GitHubu Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Přečtěte si o nástrojích Azure Machine Learning pro zajištění spravedlnosti:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Zadání

[Prozkoumejte RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->