# Vytváření řešení strojového učení s odpovědnou AI
 
![Shrnutí odpovědné AI ve strojovém učení ve formě sketchnotu](../../../../translated_images/cs/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnot vytvořila [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Úvod

V tomto kurikulu začnete objevovat, jak strojové učení ovlivňuje a může ovlivňovat náš každodenní život. Systémy a modely se již nyní podílejí na každodenním rozhodování, například při stanovování diagnóz, schvalování půjček nebo odhalování podvodů. Proto je důležité, aby tyto modely fungovaly dobře a poskytovaly důvěryhodné výsledky. Stejně jako u každé softwarové aplikace nemusí systémy AI splnit očekávání nebo mohou přinést nežádoucí výsledek. Proto je nezbytné umět porozumět chování modelu AI a vysvětlit ho. 

Představte si, co se může stát, když v datech, která používáte k vytváření těchto modelů, chybí určité demografické skupiny, například skupiny vymezené rasou, genderem, politickým názorem či náboženstvím, nebo jsou v nich tyto skupiny nepoměrně zastoupené. Co když jsou výstupy modelu interpretovány tak, aby některé demografické skupině nadržovaly? Jaké to má důsledky pro aplikaci? A co se stane, když má model nepříznivý výsledek a lidem škodí? Kdo nese odpovědnost za chování systémů AI? To jsou některé z otázek, kterými se v tomto kurikulu budeme zabývat. 

V této lekci: 

- Uvědomíte si, jak důležitá je spravedlnost ve strojovém učení a jaká újma může souviset s její absencí.
- Seznámíte se s postupy zkoumání odlehlých hodnot a neobvyklých scénářů, které pomáhají zajistit spolehlivost a bezpečnost.
- Pochopíte, proč je třeba podporovat všechny tím, že budeme navrhovat inkluzivní systémy.
- Prozkoumáte, jak zásadní je chránit soukromí a zabezpečení dat i lidí.
- Uvidíte, jak důležitý je přístup „skleněné skříňky“, který umožňuje vysvětlit chování modelů AI.
- Uvědomíte si, že odpovědnost je nezbytná pro budování důvěry v systémy AI.

## Předpoklady

Jako předpoklad si prosím projděte výukovou cestu „Principy odpovědné AI“ a zhlédněte níže uvedené video na toto téma:

Více o odpovědné AI se dozvíte v této [výukové cestě](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Přístup společnosti Microsoft k odpovědné AI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Kliknutím na obrázek výše spustíte video: Přístup společnosti Microsoft k odpovědné AI

## Spravedlnost

Systémy AI by měly se všemi jednat spravedlivě a neměly by podobné skupiny lidí ovlivňovat různými způsoby. Když například systémy AI poskytují doporučení ohledně léčby, žádostí o půjčku nebo zaměstnání, měly by dávat stejná doporučení všem lidem s podobnými příznaky, finanční situací nebo odbornou kvalifikací. Každý z nás si nese zděděné předsudky, které ovlivňují naše rozhodnutí a jednání. Tyto předsudky se mohou projevit v datech, která používáme k trénování systémů AI. K takovému zkreslení může někdy docházet neúmyslně. Často je těžké si uvědomit, kdy do dat vnášíme zkreslení. 

**“Nespravedlnost”** zahrnuje negativní dopady neboli „újmu“ pro skupinu lidí, například skupinu vymezenou rasou, genderem, věkem nebo zdravotním postižením. Hlavní typy újmy související se spravedlností lze rozdělit takto: 

- **Rozdělování**, například když se upřednostňuje jedno genderové či etnické zastoupení před jiným.
- **Kvalita služeb**. Pokud data natrénujete pouze pro jeden konkrétní scénář, ale skutečnost je mnohem složitější, služba bude fungovat špatně. Například dávkovač tekutého mýdla, který nedokázal rozpoznat lidi s tmavou pletí. [Odkaz](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Znevažování**. Nespravedlivě kritizovat a označovat něco nebo někoho. Například technologie pro označování obrázků nechvalně proslula tím, že chybně označovala obrázky lidí s tmavou pletí jako gorily.
- **Nadměrné nebo nedostatečné zastoupení**. Jde o představu, že určitá skupina lidí v určité profesi není zastoupena. Každá služba nebo funkce, která takovou představu dál podporuje, přispívá k újmě.
- **Stereotypizace**. Přisuzování předem daných vlastností určité skupině. Například systém pro překlad mezi angličtinou a turečtinou může chybovat kvůli slovům spojeným s genderovými stereotypy.

![překlad do turečtiny](../../../../translated_images/cs/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> překlad do turečtiny

![zpětný překlad do angličtiny](../../../../translated_images/cs/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> zpětný překlad do angličtiny

Při navrhování a testování systémů AI musíme zajistit, aby byla AI spravedlivá a nebyla naprogramována k zaujatému či diskriminačnímu rozhodování, které je zakázáno i lidem. Zajištění spravedlnosti v AI a strojovém učení zůstává složitou sociotechnickou výzvou. 

### Spolehlivost a bezpečnost

Abychom si získali důvěru, musí být systémy AI spolehlivé, bezpečné a konzistentní v běžných i neočekávaných situacích. Je důležité vědět, jak se budou systémy AI chovat v různých situacích, zejména v těch neobvyklých. Při vytváření řešení AI je třeba věnovat značnou pozornost tomu, jak zvládat širokou škálu okolností, se kterými se tato řešení mohou setkat. Samořídicí automobil musí například klást bezpečnost lidí na první místo. AI, která vůz řídí, proto musí zohlednit všechny možné situace, se kterými se může setkat, například jízdu v noci, bouřky či sněhové vánice, děti vbíhající do vozovky, domácí zvířata, opravy silnic atd. To, jak dobře systém AI dokáže spolehlivě a bezpečně zvládat širokou škálu podmínek, odráží míru předvídání, kterou datový vědec nebo vývojář AI zohlednil při návrhu či testování systému.  

> [🎥 Kliknutím sem spustíte video: Spolehlivost a bezpečnost AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inkluzivita

Systémy AI by měly být navrhovány tak, aby zapojovaly a podporovaly všechny. Při navrhování a zavádění systémů AI datoví vědci a vývojáři AI určují a odstraňují možné překážky, které by mohly některé lidi neúmyslně vyloučit. Například na světě žije jedna miliarda lidí se zdravotním postižením. Díky rozvoji AI mají v každodenním životě snazší přístup k široké škále informací a příležitostí. Odstraňováním překážek vznikají příležitosti k inovacím a vývoji produktů AI, které všem přinášejí lepší zkušenosti. 

> [🎥 Kliknutím sem spustíte video: Inkluzivita v AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Zabezpečení a soukromí 

Systémy AI by měly být bezpečné a respektovat soukromí lidí. Lidé méně důvěřují systémům, které ohrožují jejich soukromí, informace nebo životy. Při trénování modelů strojového učení se spoléháme na data, abychom dosáhli co nejlepších výsledků. Přitom musíme zohlednit původ a integritu dat. Byla například data poskytnuta uživatelem, nebo byla veřejně dostupná? Při práci s daty je dále zásadní vyvíjet systémy AI, které dokážou chránit důvěrné informace a odolávat útokům. S tím, jak se AI rozšiřuje, je ochrana soukromí a zabezpečení důležitých osobních a obchodních informací stále důležitější a složitější. Otázky ochrany soukromí a zabezpečení dat vyžadují u AI obzvlášť pečlivou pozornost, protože přístup k datům je pro systémy AI nezbytný k tomu, aby mohly o lidech vytvářet přesné a informované předpovědi a rozhodnutí. 

> [🎥 Kliknutím sem spustíte video: Zabezpečení v AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Jako odvětví jsme dosáhli značného pokroku v oblasti ochrany soukromí a zabezpečení, k němuž významně přispěly předpisy, jako je GDPR (Obecné nařízení o ochraně osobních údajů). 
- U systémů AI si však musíme uvědomit napětí mezi potřebou většího množství osobních údajů, aby byly systémy osobnější a účinnější, a ochranou soukromí. 
- Podobně jako při nástupu propojených počítačů a internetu jsme také svědky prudkého nárůstu bezpečnostních problémů souvisejících s AI. 
- Zároveň jsme viděli, že se AI používá ke zlepšení zabezpečení. Většina moderních antivirových skenerů dnes například využívá heuristiku AI. 
- Musíme zajistit, aby naše procesy datové vědy harmonicky spojovaly nejnovější postupy v oblasti ochrany soukromí a zabezpečení. 


### Transparentnost
Systémům AI by mělo být možné porozumět. Zásadní součástí transparentnosti je vysvětlovat chování systémů AI a jejich součástí. Lepší porozumění systémům AI vyžaduje, aby zainteresované strany chápaly, jak a proč fungují, a mohly tak určit možné problémy s výkonem, obavy týkající se bezpečnosti a soukromí, zkreslení, postupy vedoucí k vyloučení nebo nezamýšlené výsledky. Věříme také, že uživatelé systémů AI by měli otevřeně a upřímně sdělovat, kdy, proč a jak se rozhodli tyto systémy nasadit, a také jaká mají omezení. Pokud například banka používá systém AI jako podporu při rozhodování o spotřebitelských půjčkách, je důležité zkoumat výsledky a pochopit, která data ovlivňují doporučení systému. Vlády začínají regulovat AI napříč odvětvími, a proto musí datoví vědci a organizace vysvětlovat, zda systém AI splňuje regulační požadavky, zejména pokud nastane nežádoucí výsledek. 

> [🎥 Kliknutím sem spustíte video: Transparentnost v AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Systémy AI jsou tak složité, že je obtížné pochopit, jak fungují, a interpretovat jejich výsledky. 
- Toto nedostatečné porozumění ovlivňuje způsob, jakým jsou tyto systémy spravovány, provozovány a dokumentovány. 
- Toto nedostatečné porozumění má ještě důležitější dopad na rozhodnutí, která se přijímají na základě výsledků těchto systémů. 

### Odpovědnost 
 
Lidé, kteří systémy AI navrhují a nasazují, musí nést odpovědnost za jejich fungování. Odpovědnost je obzvlášť důležitá u technologií používaných v citlivých oblastech, jako je rozpoznávání obličejů. V poslední době roste poptávka po technologii rozpoznávání obličejů, zejména ze strany policejních složek, které vidí její potenciál například při hledání pohřešovaných dětí. Vláda by však tyto technologie mohla potenciálně využívat k ohrožování základních svobod občanů, například nepřetržitým sledováním konkrétních osob. Datoví vědci a organizace proto musí nést odpovědnost za to, jak jejich systém AI ovlivňuje jednotlivce i společnost.

[![Přední výzkumník AI varuje před masovým sledováním pomocí rozpoznávání obličejů](../../../../translated_images/cs/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Kliknutím na obrázek výše spustíte video: Varování před masovým sledováním pomocí rozpoznávání obličejů 

Jednou z největších otázek pro naši generaci, která jako první přináší AI do společnosti, nakonec je, jak zajistit, aby počítače zůstaly odpovědné lidem, a jak zajistit, aby lidé, kteří počítače navrhují, nesli odpovědnost vůči všem ostatním.

## Posouzení dopadů 

Před trénováním modelu strojového učení je důležité provést posouzení dopadů, abychom porozuměli účelu systému AI, jeho zamýšlenému použití, místu nasazení a tomu, kdo s ním bude pracovat. To pomáhá posuzovatel(ům) nebo testerům při vyhodnocování systému určit, které faktory je třeba zohlednit při identifikaci možných rizik a očekávaných důsledků.

Při posuzování dopadů se zaměřte na tyto oblasti:

* **Nepříznivý dopad na jednotlivce**.  Je nezbytné znát veškerá omezení či požadavky, nepodporovaná použití nebo známé nedostatky, které brání fungování systému, a zajistit tak, aby se systém nepoužíval způsobem, který by mohl jednotlivcům uškodit.
* **Požadavky na data**.  Porozumění tomu, jak a kde bude systém data používat, umožňuje posuzovatelům zkoumat případné požadavky na data, na které je třeba myslet (například předpisy o datech GDPR nebo HIPAA). Kromě toho prověřte, zda je zdroj nebo množství dat dostatečné pro trénování.
* **Shrnutí dopadů**.  Sepište možné újmy, které by mohly vzniknout používáním systému. V průběhu životního cyklu ML kontrolujte, zda jsou zjištěné problémy zmírňovány nebo řešeny.
* **Použitelné cíle** pro každý ze šesti základních principů. Posuďte, zda jsou cíle jednotlivých principů splněny a zda existují nedostatky.


## Ladění s odpovědnou AI  

Stejně jako při ladění softwarové aplikace je i ladění systému AI nezbytným procesem, při kterém se v systému hledají a řeší problémy. Fungování modelu jinak, než se očekávalo, nebo jeho neodpovědné chování může ovlivnit mnoho faktorů. Většina tradičních metrik výkonu modelu představuje souhrnné kvantitativní údaje o jeho výkonu, které k analýze toho, jak model porušuje principy odpovědné AI, nestačí. Model strojového učení je navíc černá skříňka, takže je obtížné pochopit, co vede k jeho výsledkům, nebo vysvětlit, proč udělal chybu. Později v tomto kurzu se naučíme používat řídicí panel Responsible AI, který pomáhá ladit systémy AI. Tento panel poskytuje datovým vědcům a vývojářům AI komplexní nástroj pro provádění následujících činností:

* **Analýza chyb**.  Určení rozložení chyb modelu, které mohou ovlivnit spravedlnost nebo spolehlivost systému.
* **Přehled modelu**. Zjištění rozdílů ve výkonu modelu napříč skupinami dat.
* **Analýza dat**.  Porozumění rozložení dat a identifikace případného zkreslení v datech, které by mohlo vést k problémům se spravedlností, inkluzivitou a spolehlivostí.
* **Interpretovatelnost modelu**. Porozumění tomu, co ovlivňuje předpovědi modelu. Pomáhá to vysvětlit chování modelu, což je důležité pro transparentnost a odpovědnost.


## 🚀 Výzva 
 
Abychom především zabránili vzniku újmy, měli bychom: 

- zajistit, aby se na práci se systémy podíleli lidé s různým zázemím a různými pohledy 
- investovat do datových sad, které odrážejí rozmanitost naší společnosti 
- vyvíjet lepší metody pro odhalování a nápravu neodpovědné AI v průběhu celého životního cyklu strojového učení, kdykoli se objeví 

Zamyslete se nad situacemi z reálného života, v nichž je při vytváření a používání modelu zřejmá jeho nedůvěryhodnost. Co dalšího bychom měli zvážit? 

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Opakování a samostudium 
 
V této lekci jste se seznámili se základy pojmů spravedlnost a nespravedlnost ve strojovém učení.  
 
Prohlédněte si tento workshop a pronikněte do témat hlouběji: 

- Usilování o odpovědnou AI: Od principů k praxi od Besmiry Nushi, Mehrnoosh Sameki a Amita Sharmy

[![Sada nástrojů pro odpovědnou AI: open source framework pro budování odpovědné AI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Kliknutím na obrázek výše spustíte video: Sada nástrojů pro odpovědnou AI: open source framework pro budování odpovědné AI od Besmiry Nushi, Mehrnoosh Sameki a Amita Sharmy

Přečtěte si také: 

- Centrum zdrojů Microsoftu pro odpovědnou AI: [Zdroje pro odpovědnou AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Výzkumná skupina FATE společnosti Microsoft: [FATE: Férovost, odpovědnost, transparentnost a etika v AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

Sada nástrojů pro odpovědnou AI: 

- [Repozitář sady nástrojů pro odpovědnou AI na GitHubu](https://github.com/microsoft/responsible-ai-toolbox)

Přečtěte si o nástrojích Azure Machine Learning pro zajištění férovosti:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Zadání

[Prozkoumejte sadu nástrojů pro odpovědnou AI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->