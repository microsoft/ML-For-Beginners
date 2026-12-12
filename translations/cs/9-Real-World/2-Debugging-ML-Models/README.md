# Doslov: Ladění modelů ve strojovém učení pomocí komponent řídicího panelu Responsible AI
 

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/)
 
## Úvod

Strojové učení ovlivňuje náš každodenní život. AI si nachází cestu do některých z nejdůležitějších systémů, které mají dopad na nás jako jednotlivce i na naši společnost – od zdravotnictví přes finance a vzdělávání až po zaměstnanost. Systémy a modely se například podílejí na každodenním rozhodování, například při diagnostice zdravotních potíží nebo odhalování podvodů. Pokrok v AI spolu se zrychlujícím se zaváděním se proto setkává s vyvíjejícími se očekáváními společnosti a v reakci na ně také s rostoucí regulací. Neustále se setkáváme s oblastmi, v nichž systémy AI nadále nesplňují očekávání, přinášejí nové výzvy a vlády začínají regulovat řešení AI. Je proto důležité tyto modely analyzovat a zajistit, aby přinášely spravedlivé, spolehlivé, inkluzivní, transparentní a odpovědné výsledky pro všechny.

V tomto vzdělávacím programu se seznámíme s praktickými nástroji, pomocí kterých lze posoudit, zda má model problémy z hlediska odpovědné AI. Tradiční techniky ladění modelů strojového učení obvykle vycházejí z kvantitativních výpočtů, jako je souhrnná přesnost nebo průměrná chybová ztráta. Představte si, co se může stát, když v datech použitých k vytvoření modelů chybí určité demografické skupiny, například podle rasy, pohlaví, politického názoru či náboženství, nebo jsou tyto skupiny zastoupeny neúměrně. Co když jsou výstupy modelu interpretovány tak, že zvýhodňují některou demografickou skupinu? Může to vést k nadměrnému či nedostatečnému zastoupení těchto skupin citlivých atributů, a tím k problémům se spravedlností, inkluzivitou nebo spolehlivostí modelu. Dalším faktorem je, že modely strojového učení jsou považovány za černé skříňky, takže je obtížné pochopit a vysvětlit, co ovlivňuje jejich predikce. To vše jsou výzvy, kterým čelí datoví vědci a vývojáři AI, pokud nemají k dispozici vhodné nástroje pro ladění a posuzování spravedlivosti či důvěryhodnosti modelu.

V této lekci se naučíte ladit modely pomocí těchto nástrojů:

-	**Analýza chyb**: určete, ve kterých částech rozložení dat má model vysokou chybovost.
-	**Přehled modelu**: proveďte srovnávací analýzu různých datových kohort a odhalte rozdíly ve výkonnostních metrikách modelu.
-	**Analýza dat**: prozkoumejte, kde může být vaše data nadměrně nebo nedostatečně zastoupena a kde to může způsobit, že model bude zvýhodňovat jednu demografickou skupinu před jinou.
-	**Důležitost příznaků**: zjistěte, které příznaky ovlivňují predikce modelu na globální nebo lokální úrovni.

## Předpoklady

Než začnete, projděte si [Nástroje Responsible AI pro vývojáře](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF o nástrojích Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analýza chyb

Tradiční metriky výkonnosti modelu používané k měření přesnosti se většinou počítají na základě správných a nesprávných predikcí. Za dobrý výkon lze například považovat model s přesností 89 % a chybovou ztrátou 0,001. Chyby často nejsou v podkladovém datovém souboru rozloženy rovnoměrně. Model může mít přesnost 89 %, ale přesto můžete zjistit, že v různých oblastech dat chybuje v 42 % případů. Tyto vzorce chyb v určitých skupinách dat mohou vést k problémům se spravedlností nebo spolehlivostí. Je nezbytné vědět, ve kterých oblastech model funguje dobře a ve kterých ne. Oblasti dat, v nichž model často chybuje, mohou odpovídat důležité demografické skupině.  

![Analyzujte a laděte chyby modelu](../../../../translated_images/cs/ea-error-distribution.117452e1177c1dd8.webp)

Komponenta Analýza chyb na řídicím panelu RAI znázorňuje pomocí stromové vizualizace, jak jsou chyby modelu rozloženy mezi různé kohorty. To pomáhá odhalit příznaky nebo oblasti, v nichž je chybovost v datovém souboru vysoká. Když zjistíte, odkud pochází většina nepřesností modelu, můžete začít hledat jejich příčinu. Můžete také vytvářet kohorty dat a provádět nad nimi analýzy. Tyto datové kohorty pomáhají při ladění a umožňují zjistit, proč model v jedné kohortě funguje dobře, ale v jiné chybně.   

![Analýza chyb](../../../../translated_images/cs/ea-error-cohort.6886209ea5d438c4.webp)

Vizuální indikátory ve stromové mapě pomáhají rychleji najít problematická místa. Čím tmavší je například odstín červené u uzlu stromu, tím vyšší je jeho chybovost.  

Další vizualizační funkcí je teplotní mapa, pomocí které mohou uživatelé zkoumat chybovost na základě jednoho nebo dvou příznaků a hledat příčinu chyb modelu v celém datovém souboru nebo v jednotlivých kohortách.

![Teplotní mapa analýzy chyb](../../../../translated_images/cs/ea-heatmap.8d27185e28cee383.webp)

Analýzu chyb použijte, když potřebujete:

* Podrobně porozumět tomu, jak jsou chyby modelu rozloženy v datovém souboru i napříč několika dimenzemi vstupních dat a příznaků.
* Rozložit souhrnné metriky výkonnosti a automaticky odhalit chybové kohorty, podle nichž lze cíleně navrhnout zmírňující opatření.

## Přehled modelu

Vyhodnocení výkonnosti modelu strojového učení vyžaduje celkové porozumění jeho chování. Toho lze dosáhnout posouzením více než jedné metriky, například chybovosti, přesnosti, úplnosti, preciznosti nebo MAE (Střední absolutní chyba) a odhalením rozdílů mezi výkonnostními metrikami. Jedna metrika může vypadat skvěle, zatímco jiná odhalí nepřesnosti. Porovnání metrik napříč celým datovým souborem nebo jednotlivými kohortami navíc pomáhá zjistit, kde model funguje dobře a kde ne. To je obzvlášť důležité při hodnocení výkonu modelu u citlivých a necitlivých příznaků (např. rasa, pohlaví nebo věk pacienta) a při odhalování možné nespravedlivosti modelu. Zjištění, že model častěji chybuje v kohortě obsahující citlivé příznaky, může například odhalit možnou nespravedlivost modelu.

Komponenta Přehled modelu na řídicím panelu RAI pomáhá nejen analyzovat výkonnostní metriky reprezentace dat v kohortě, ale také uživatelům porovnávat chování modelu napříč různými kohortami.

![Kohorty dat – přehled modelu na řídicím panelu RAI](../../../../translated_images/cs/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Funkce analýzy založená na příznacích umožňuje uživatelům zúžit výběr na podskupiny dat v rámci konkrétního příznaku a odhalit anomálie na podrobné úrovni. Řídicí panel například obsahuje integrovanou funkci, která automaticky generuje kohorty pro uživatelem vybraný příznak (např. *"time_in_hospital < 3"* nebo *"time_in_hospital >= 7"*). Uživatel tak může z větší skupiny dat vyčlenit konkrétní příznak a zjistit, zda významně přispívá k chybným výsledkům modelu.

![Kohorty příznaků – přehled modelu na řídicím panelu RAI](../../../../translated_images/cs/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponenta Přehled modelu podporuje dva typy metrik rozdílů:

**Rozdíly ve výkonnosti modelu**: Tyto metriky počítají rozdíl (odchylku) hodnot vybrané výkonnostní metriky mezi podskupinami dat. Zde je několik příkladů:

* Rozdíl v míře přesnosti
* Rozdíl v chybovosti
* Rozdíl v preciznosti
* Rozdíl v úplnosti
* Rozdíl ve střední absolutní chybě (MAE)

**Rozdíl v míře výběru**: Tato metrika vyjadřuje rozdíl v míře výběru (příznivá predikce) mezi podskupinami. Příkladem je rozdíl v míře schválení půjček. Míra výběru znamená podíl datových bodů v každé třídě klasifikovaných jako 1 (u binární klasifikace) nebo rozložení hodnot predikce (u regrese).

## Analýza dat

> „Když budete data dost dlouho mučit, přiznají se ke všemu.“ – Ronald Coase

Toto tvrzení zní přehnaně, ale je pravda, že s daty lze manipulovat tak, aby podporovala jakýkoli závěr. K takové manipulaci může někdy dojít neúmyslně. Všichni máme jako lidé určité předsudky a často je těžké si uvědomit, kdy je do dat vnášíme. Zajištění spravedlnosti v AI a strojovém učení zůstává složitou výzvou. 

Tradiční metriky výkonnosti modelu mají v datech velké slepé místo. Můžete dosáhnout vysoké přesnosti, ale ta nemusí odrážet skryté zkreslení, které se ve vašem datovém souboru může vyskytovat. Pokud například mezi zaměstnanci firmy tvoří ženy 27 % osob na vedoucích pozicích a muži 73 %, model AI pro inzerci pracovních míst natrénovaný na těchto datech může cílit převážně na muže při obsazování vyšších pracovních pozic. Tato nerovnováha v datech zkreslila predikce modelu ve prospěch jednoho pohlaví. Jde o problém se spravedlností, který ukazuje na zkreslení podle pohlaví v modelu AI.  

Komponenta Analýza dat na řídicím panelu RAI pomáhá určit oblasti, v nichž jsou některé skupiny dat nadměrně nebo nedostatečně zastoupeny. Uživatelům pomáhá diagnostikovat hlavní příčinu chyb a problémů se spravedlností, které vznikají v důsledku nerovnováhy v datech nebo nedostatečného zastoupení určité skupiny. Uživatelé tak mohou vizualizovat datové soubory podle predikovaných a skutečných výsledků, skupin chyb a konkrétních příznaků. Odhalení nedostatečně zastoupené skupiny dat může někdy také ukázat, že se model nedokáže dobře učit, a proto často chybuje. Zkreslení dat v modelu není jen problémem spravedlnosti, ale také známkou toho, že model není inkluzivní ani spolehlivý.

![Komponenta Analýza dat na řídicím panelu RAI](../../../../translated_images/cs/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Analýzu dat použijte, když potřebujete:

* Prozkoumat statistiky datového souboru výběrem různých filtrů, které rozdělí data podle různých dimenzí (označovaných také jako kohorty).
* Porozumět rozložení datového souboru napříč různými kohortami a skupinami příznaků.
* Zjistit, zda vaše zjištění týkající se spravedlnosti, analýzy chyb a kauzality (odvozená z ostatních komponent řídicího panelu) vyplývají z rozložení dat ve vašem datovém souboru.
* Rozhodnout, ve kterých oblastech shromáždit více dat a zmírnit tak chyby způsobené problémy se zastoupením, šumem v označeních, šumem v příznacích, zkreslením označení a podobnými faktory.

## Interpretovatelnost modelu

Modely strojového učení bývají černými skříňkami. Pochopit, které klíčové příznaky dat ovlivňují predikci modelu, může být obtížné. Je důležité transparentně vysvětlit, proč model vytvořil určitou predikci. Pokud například systém AI předpoví, že diabetickému pacientovi hrozí opětovná hospitalizace do 30 dnů, měl by být schopen uvést podpůrná data, která k této predikci vedla. Takové údaje zvyšují transparentnost a pomáhají lékařům či nemocnicím přijímat informovaná rozhodnutí. Možnost vysvětlit, proč model vytvořil predikci pro konkrétního pacienta, navíc přispívá k odpovědnosti v oblasti zdravotnických předpisů. Pokud modely strojového učení používáte způsobem, který ovlivňuje životy lidí, je zásadní rozumět tomu, co ovlivňuje jejich chování, a umět to vysvětlit. Vysvětlitelnost a interpretovatelnost modelů pomáhají odpovědět na otázky v situacích, jako jsou:

* Ladění modelu: Proč můj model udělal tuto chybu? Jak ho mohu vylepšit?
* Spolupráce člověka a AI: Jak mohu porozumět rozhodnutím modelu a důvěřovat jim?
* Dodržování předpisů: Splňuje můj model právní požadavky?

Komponenta Důležitost příznaků na řídicím panelu RAI vám pomáhá ladit model a získat ucelenou představu o tom, jak vytváří predikce. Jde také o užitečný nástroj pro odborníky na strojové učení a osoby s rozhodovací pravomocí, které potřebují vysvětlit a doložit, jak příznaky ovlivňují chování modelu, například kvůli dodržování předpisů. Uživatelé mohou dále prozkoumat globální i lokální vysvětlení a ověřit, které příznaky ovlivňují predikce modelu. Globální vysvětlení uvádějí hlavní příznaky, které ovlivnily celkové predikce modelu. Lokální vysvětlení ukazují, které příznaky vedly k predikci modelu pro konkrétní případ. Možnost vyhodnocovat lokální vysvětlení je také užitečná při ladění nebo auditu konkrétního případu, protože pomáhá lépe pochopit a interpretovat, proč model vytvořil správnou či nesprávnou predikci. 

![Komponenta Důležitost příznaků na řídicím panelu RAI](../../../../translated_images/cs/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globální vysvětlení: Které příznaky například ovlivňují celkové chování modelu, který předpovídá opětovnou hospitalizaci pacientů s diabetem?
* Lokální vysvětlení: Proč bylo například předpovězeno, že se diabetický pacient starší 60 let s předchozími hospitalizacemi do 30 dnů vrátí do nemocnice, nebo že se nevrátí?

Při zkoumání výkonnosti modelu napříč různými kohortami v rámci ladění ukazuje Důležitost příznaků, jak velký vliv má daný příznak v jednotlivých kohortách. Pomáhá odhalovat anomálie při porovnávání vlivu příznaku na chybné predikce modelu. Komponenta Důležitost příznaků může ukázat, které hodnoty příznaku výsledek modelu pozitivně či negativně ovlivnily. Pokud například model vytvořil nesprávnou predikci, komponenta vám umožní podrobně prozkoumat, které příznaky nebo jejich hodnoty k ní vedly. Taková míra podrobnosti pomáhá nejen při ladění, ale zajišťuje také transparentnost a odpovědnost při auditech. Komponenta vám nakonec může pomoci odhalit problémy se spravedlností. Pokud má citlivý příznak, jako je etnický původ nebo pohlaví, významný vliv na predikci modelu, může to například signalizovat rasové či genderové zkreslení modelu.

![Důležitost příznaků](../../../../translated_images/cs/9-features-influence.3ead3d3f68a84029.webp)

Interpretovatelnost použijte, když potřebujete:

* Zjistit, nakolik jsou predikce systému AI důvěryhodné, a to porozuměním tomu, které příznaky jsou pro predikce nejdůležitější.
* Přistupovat k ladění modelu tak, že mu nejprve porozumíte a zjistíte, zda využívá smysluplné příznaky, nebo pouze falešné korelace.
* Odhalit možné zdroje nespravedlivosti tím, že zjistíte, zda model zakládá predikce na citlivých příznacích nebo na příznacích, které s nimi vysoce korelují.
* Posílit důvěru uživatelů v rozhodnutí modelu vytvářením lokálních vysvětlení, která objasňují jejich výsledky.
* Dokončit regulační audit systému AI a ověřit modely i sledovat dopad jejich rozhodnutí na lidi.

## Závěr

Všechny komponenty řídicího panelu RAI jsou praktickými nástroji, které vám pomáhají vytvářet modely strojového učení méně škodlivé a důvěryhodnější pro společnost. Přispívají k lepší prevenci ohrožení lidských práv, diskriminace či vyloučení určitých skupin z životních příležitostí a rizika fyzické nebo psychické újmy. Pomáhají také budovat důvěru v rozhodnutí modelu tím, že vytvářejí lokální vysvětlení jejich výsledků. Mezi možné druhy újmy patří:

- **Přidělování**, například zvýhodnění jednoho pohlaví nebo etnické skupiny před jinou.
- **Kvalita služeb**. Pokud model natrénujete pro jeden konkrétní scénář, přestože skutečnost je mnohem složitější, povede to k nekvalitní službě.
- **Stereotypizace**. Přisuzování předem určených vlastností určité skupině.
- **Očerňování**. Nespravedlivé kritizování a nálepkování něčeho nebo někoho.
- **Nadměrné či nedostatečné zastoupení**. Jde o to, že určitá skupina není zastoupena v určité profesi a každá služba či funkce, která k tomu nadále přispívá, působí škodu.

### Řídicí panel Azure RAI
 
[Řídicí panel Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) je postaven na open-source nástrojích vyvinutých předními akademickými institucemi a organizacemi včetně Microsoftu. Tyto nástroje pomáhají datovým vědcům a vývojářům AI lépe porozumět chování modelů a odhalovat a zmírňovat nežádoucí problémy způsobené modely AI.

- Zjistěte, jak používat jednotlivé komponenty řídicího panelu RAI, a prohlédněte si [dokumentaci.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Prohlédněte si některé [ukázkové notebooky](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) pro ladění dalších scénářů odpovědné AI v Azure Machine Learning. 
  
---
## 🚀 Výzva 
 
Abychom předešli zavádění statistického či datového zkreslení, měli bychom: 

- zajistit rozmanité zázemí a perspektivy lidí pracujících na systémech 
- investovat do datových sad, které odrážejí rozmanitost naší společnosti 
- vyvíjet lepší metody pro odhalování a nápravu zkreslení, když k němu dojde 

Zamyslete se nad situacemi z reálného života, v nichž je při vytváření a používání modelů zřejmá nespravedlnost. Co dalšího bychom měli zvážit? 

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/)
## Opakování a samostudium 
 
V této lekci jste se seznámili s některými praktickými nástroji pro začlenění odpovědné AI do strojového učení.  

Podívejte se na tento workshop a prohlubte si znalosti těchto témat: 

- Řídicí panel odpovědné AI: komplexní řešení pro zavádění odpovědné AI do praxe – Besmira Nushi a Mehrnoosh Sameki

[![Řídicí panel odpovědné AI: komplexní řešení pro zavádění odpovědné AI do praxe](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Kliknutím na obrázek výše spustíte video: Řídicí panel odpovědné AI: komplexní řešení pro zavádění odpovědné AI do praxe – Besmira Nushi a Mehrnoosh Sameki
 
Další informace o odpovědné AI a o tom, jak vytvářet důvěryhodnější modely, najdete v těchto materiálech: 

- Nástroje řídicího panelu RAI od Microsoftu pro ladění modelů ML: [Zdroje k nástrojům odpovědné AI](https://aka.ms/rai-dashboard)

- Prozkoumejte sadu nástrojů pro odpovědnou AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centrum zdrojů RAI společnosti Microsoft: [Zdroje k odpovědné AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Výzkumná skupina FATE společnosti Microsoft: [FATE: spravedlnost, odpovědnost, transparentnost a etika v AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Úkol

[Prozkoumejte řídicí panel RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->