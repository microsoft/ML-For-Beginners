# Dodatek: Ladění modelů ve strojovém učení pomocí komponent řídicího panelu Responsible AI
 

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/)
 
## Úvod

Strojové učení ovlivňuje náš každodenní život. Umělá inteligence si nachází cestu do některých z nejdůležitějších systémů, které ovlivňují nás jako jednotlivce i celou společnost, od zdravotnictví přes finance, vzdělávání a zaměstnanost. Systémy a modely se například podílejí na každodenních rozhodovacích procesech, jako je stanovování diagnóz nebo odhalování podvodů. Pokrok v oblasti umělé inteligence a její zrychlené zavádění se proto setkávají s měnícími se očekáváními společnosti a rostoucí regulací. Neustále se setkáváme s případy, kdy systémy umělé inteligence nenaplňují očekávání, odhalují nové problémy a vlády začínají regulovat řešení využívající umělou inteligenci. Je proto důležité tyto modely analyzovat, aby poskytovaly spravedlivé, spolehlivé, inkluzivní, transparentní a odpovědné výsledky pro všechny.

V tomto kurzu se seznámíme s praktickými nástroji, pomocí kterých lze posoudit, zda model vykazuje problémy z hlediska odpovědné umělé inteligence. Tradiční techniky ladění modelů strojového učení obvykle vycházejí z kvantitativních výpočtů, jako je souhrnná přesnost nebo průměrná chyba. Představte si, co se může stát, když v datech použitých k vytvoření modelů chybí určité demografické skupiny, například podle rasy, pohlaví, politických názorů či náboženství, nebo jsou tyto skupiny zastoupeny neúměrně. Co když se výstup modelu interpretuje tak, že zvýhodňuje některou demografickou skupinu? To může vést k nadměrnému či nedostatečnému zastoupení těchto citlivých skupin příznaků a následně k problémům se spravedlností, inkluzivitou nebo spolehlivostí modelu. Dalším faktorem je, že modely strojového učení jsou považovány za černé skříňky, a proto je obtížné pochopit a vysvětlit, co ovlivňuje jejich predikce. To vše jsou problémy, kterým čelí datoví vědci a vývojáři umělé inteligence, když nemají k dispozici dostatečné nástroje k ladění modelu a posuzování jeho spravedlnosti či důvěryhodnosti.

V této lekci se naučíte ladit své modely pomocí těchto nástrojů:

-	**Analýza chyb**: určit, ve kterých částech rozdělení dat má model vysokou chybovost.
-	**Přehled modelu**: provádět srovnávací analýzu různých datových kohort a odhalovat rozdíly v metrikách výkonnosti modelu.
-	**Analýza dat**: zkoumat, zda některá data nejsou zastoupena nadměrně či nedostatečně, což může způsobit, že model bude zvýhodňovat jednu demografickou skupinu oproti jiné.
-	**Důležitost příznaků**: porozumět tomu, které příznaky ovlivňují predikce modelu na globální nebo lokální úrovni.

## Předpoklady

Nejprve si prosím projděte kurz [Nástroje Responsible AI pro vývojáře](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF o nástrojích Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analýza chyb

Tradiční metriky výkonnosti modelu používané k měření přesnosti se většinou počítají na základě správných a nesprávných predikcí. Za dobrý výkon lze například považovat model s přesností 89 % a chybou 0,001. Chyby často nejsou v podkladovém datovém souboru rozloženy rovnoměrně. Model může dosahovat přesnosti 89 %, ale přesto zjistíte, že v různých oblastech dat selhává ve 42 % případů. Tyto vzorce selhávání u určitých skupin dat mohou vést k problémům se spravedlností nebo spolehlivostí. Je nezbytné vědět, ve kterých oblastech si model vede dobře a ve kterých ne. Oblasti dat, ve kterých model vykazuje vysoký počet nepřesností, se mohou ukázat jako důležitá demografická skupina.  

![Analýza a ladění chyb modelu](../../../../translated_images/cs/ea-error-distribution.117452e1177c1dd8.webp)

Komponenta Analýza chyb na řídicím panelu RAI znázorňuje pomocí stromové vizualizace, jak jsou selhání modelu rozložena napříč různými kohortami. Pomáhá určit příznaky nebo oblasti datového souboru s vysokou chybovostí. Když zjistíte, odkud pochází většina nepřesností modelu, můžete začít hledat jejich základní příčinu. Můžete také vytvářet datové kohorty pro účely analýzy. Tyto kohorty pomáhají při ladění a umožňují zjistit, proč model v jedné kohortě funguje dobře, zatímco v jiné chybně.   

![Analýza chyb](../../../../translated_images/cs/ea-error-cohort.6886209ea5d438c4.webp)

Vizuální ukazatele ve stromové mapě pomáhají rychleji najít problematické oblasti. Čím tmavší odstín červené má například uzel stromu, tím vyšší je jeho chybovost.  

Další funkcí vizualizace je teplotní mapa, pomocí které mohou uživatelé zkoumat chybovost na základě jednoho nebo dvou příznaků a zjistit, co přispívá k chybám modelu v celém datovém souboru nebo v jednotlivých kohortách.

![Teplotní mapa analýzy chyb](../../../../translated_images/cs/ea-heatmap.8d27185e28cee383.webp)

Analýzu chyb použijte, když potřebujete:

* Podrobně porozumět tomu, jak jsou selhání modelu rozložena v datovém souboru a napříč několika vstupními dimenzemi a dimenzemi příznaků.
* Rozčlenit souhrnné metriky výkonnosti a automaticky odhalit chybové kohorty, které pomohou zacílit opatření ke zmírnění problémů.

## Přehled modelu

Vyhodnocení výkonnosti modelu strojového učení vyžaduje komplexní porozumění jeho chování. Toho lze dosáhnout vyhodnocením více než jedné metriky, například chybovosti, přesnosti, úplnosti, preciznosti nebo MAE ((střední absolutní chyba)) a vyhledáním rozdílů mezi metrikami výkonnosti. Jedna metrika může vypadat skvěle, zatímco jiná odhalí nepřesnosti. Srovnání metrik napříč celým datovým souborem nebo jednotlivými kohortami navíc pomáhá zjistit, ve kterých oblastech si model vede dobře a ve kterých ne. To je obzvlášť důležité při porovnávání výkonnosti modelu u citlivých a necitlivých příznaků ((např. rasa, pohlaví nebo věk pacienta)) a při odhalování možné nespravedlnosti modelu. Pokud například zjistíte, že model častěji chybuje v kohortě s citlivými příznaky, může to odhalit jeho možnou nespravedlnost.

Komponenta Přehled modelu na řídicím panelu RAI pomáhá nejen analyzovat metriky výkonnosti pro zastoupení dat v kohortě, ale také umožňuje uživatelům porovnávat chování modelu napříč různými kohortami.

![Kohorty dat – přehled modelu na řídicím panelu RAI](../../../../translated_images/cs/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Funkce analýzy podle příznaků umožňuje uživatelům zúžit rozsah na podskupiny dat v rámci konkrétního příznaku a na podrobné úrovni odhalit anomálie. Řídicí panel například dokáže automaticky generovat kohorty na základě příznaku vybraného uživatelem, například (např., *"time_in_hospital < 3"* nebo *"time_in_hospital >= 7"*). Uživatel tak může izolovat konkrétní příznak z větší skupiny dat a zjistit, zda výrazně ovlivňuje chybné výsledky modelu.

![Kohorty příznaků – přehled modelu na řídicím panelu RAI](../../../../translated_images/cs/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponenta Přehled modelu podporuje dva typy metrik rozdílů:

**Rozdíly ve výkonnosti modelu**: Tyto metriky vypočítávají rozdíl ((odchylku)) v hodnotách vybrané metriky výkonnosti mezi podskupinami dat. Zde je několik příkladů:

* Rozdíl v míře přesnosti
* Rozdíl v chybovosti
* Rozdíl v preciznosti
* Rozdíl v úplnosti
* Rozdíl ve střední absolutní chybě (MAE)

**Rozdíl v míře výběru**: Tato metrika vyjadřuje rozdíl v míře výběru ((příznivé predikce)) mezi podskupinami. Příkladem je rozdíl v míře schvalování půjček. Míra výběru označuje podíl datových bodů v každé třídě klasifikovaných jako 1 ((v binární klasifikaci)) nebo rozdělení predikovaných hodnot ((v regresi).).

## Analýza dat

> „Když budete data dostatečně dlouho mučit, přiznají se k čemukoli.“ – Ronald Coase

Toto tvrzení zní přehnaně, ale je pravda, že s daty lze manipulovat tak, aby podporovala jakýkoli závěr. Někdy k takové manipulaci může dojít neúmyslně. Všichni máme jako lidé předsudky a často je obtížné si uvědomit, kdy do dat vnášíme zkreslení. Zajištění spravedlnosti v umělé inteligenci a strojovém učení zůstává složitou výzvou. 

Data představují velké slepé místo tradičních metrik výkonnosti modelu. Model může dosahovat vysoké přesnosti, ale to ne vždy odráží skryté zkreslení, které může být v datovém souboru přítomné. Pokud například mezi zaměstnanci firmy tvoří ženy 27 % a muži 73 % vedoucích pracovníků, může model umělé inteligence pro inzerci pracovních pozic natrénovaný na těchto datech cílit na vyšší pozice převážně na muže. Tato nerovnováha v datech zkreslila predikci modelu ve prospěch jednoho pohlaví. Jde o problém spravedlnosti, kdy je model umělé inteligence zatížen genderovým zkreslením.  

Komponenta Analýza dat na řídicím panelu RAI pomáhá určit oblasti, ve kterých jsou některé skupiny v datovém souboru zastoupeny nadměrně nebo nedostatečně. Uživatelům pomáhá diagnostikovat základní příčiny chyb a problémů se spravedlností, které vznikají kvůli nerovnováze v datech nebo nedostatečnému zastoupení určité datové skupiny. Uživatelé tak mohou vizualizovat datové soubory podle predikovaných a skutečných výsledků, chybových skupin a konkrétních příznaků. Někdy může odhalení nedostatečně zastoupené datové skupiny také ukázat, že se model neučí správně, což vede k vysokému počtu nepřesností. Zkreslení dat v modelu není jen problémem spravedlnosti, ale také ukazuje, že model není inkluzivní ani spolehlivý.

![Komponenta Analýza dat na řídicím panelu RAI](../../../../translated_images/cs/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Analýzu dat použijte, když potřebujete:

* Prozkoumat statistiky datového souboru výběrem různých filtrů a rozdělit data podle různých dimenzí ((tedy kohort)).
* Porozumět rozložení datového souboru napříč různými kohortami a skupinami příznaků.
* Zjistit, zda vaše poznatky týkající se spravedlnosti, analýzy chyb a kauzality ((odvozené z jiných komponent řídicího panelu)) vyplývají z rozložení datového souboru.
* Rozhodnout, ve kterých oblastech shromáždit více dat, aby se zmírnily chyby způsobené problémy se zastoupením, šumem ve štítcích, šumem v příznacích, zkreslením štítků a podobnými faktory.

## Interpretovatelnost modelu

Modely strojového učení bývají černými skříňkami. Pochopit, které klíčové datové příznaky ovlivňují predikci modelu, může být náročné. Je důležité transparentně vysvětlit, proč model vytvořil určitou predikci. Pokud například systém umělé inteligence předpoví, že diabetickému pacientovi hrozí opětovné přijetí do nemocnice za méně než 30 dní, měl by být schopen uvést podpůrná data, která k této predikci vedla. Ukazatele založené na podpůrných datech zvyšují transparentnost a pomáhají lékařům či nemocnicím činit informovaná rozhodnutí. Možnost vysvětlit, proč model vytvořil predikci pro konkrétního pacienta, navíc umožňuje zajistit odpovědnost v souladu se zdravotnickými předpisy. Pokud používáte modely strojového učení způsobem, který ovlivňuje životy lidí, je nezbytné pochopit a vysvětlit, co ovlivňuje chování modelu. Vysvětlitelnost a interpretovatelnost modelu pomáhají zodpovědět otázky v těchto situacích:

* Ladění modelu: Proč model udělal tuto chybu? Jak ho mohu vylepšit?
* Spolupráce člověka a umělé inteligence: Jak mohu rozhodnutím modelu porozumět a důvěřovat jim?
* Soulad s předpisy: Splňuje můj model právní požadavky?

Komponenta Důležitost příznaků na řídicím panelu RAI pomáhá ladit model a komplexně porozumět tomu, jak vytváří predikce. Je také užitečným nástrojem pro odborníky na strojové učení a osoby s rozhodovací pravomocí, kterým pomáhá vysvětlit a doložit, které příznaky ovlivňují chování modelu, a prokázat soulad s předpisy. Uživatelé pak mohou prozkoumat globální i lokální vysvětlení a ověřit, které příznaky ovlivňují predikci modelu. Globální vysvětlení uvádějí hlavní příznaky, které ovlivnily celkovou predikci modelu. Lokální vysvětlení ukazují, které příznaky vedly k predikci modelu v konkrétním případě. Možnost vyhodnocovat lokální vysvětlení je užitečná také při ladění nebo auditu konkrétního případu, protože pomáhá lépe pochopit a interpretovat, proč model vytvořil správnou či nesprávnou predikci. 

![Komponenta Důležitost příznaků na řídicím panelu RAI](../../../../translated_images/cs/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globální vysvětlení: Které příznaky například ovlivňují celkové chování modelu předpovídajícího opětovné přijetí diabetiků do nemocnice?
* Lokální vysvětlení: Proč byla například u diabetického pacienta staršího 60 let s předchozími hospitalizacemi predikována hospitalizace, nebo naopak nepřijetí do nemocnice během následujících 30 dní?

Při ladění, kdy zkoumáte výkonnost modelu napříč různými kohortami, komponenta Důležitost příznaků ukazuje, jak velký vliv má příznak v jednotlivých kohortách. Pomáhá odhalovat anomálie při porovnávání míry, do jaké příznak ovlivňuje chybné predikce modelu. Komponenta Důležitost příznaků může ukázat, které hodnoty příznaku ovlivnily výsledek modelu kladně nebo záporně. Pokud například model vytvořil nepřesnou predikci, můžete se podrobněji zaměřit na konkrétní příznaky nebo jejich hodnoty, které ji ovlivnily. Tato úroveň podrobnosti pomáhá nejen při ladění, ale zajišťuje také transparentnost a odpovědnost při auditu. Komponenta vám může nakonec pomoci odhalit problémy se spravedlností. Pokud například citlivý příznak, jako je etnický původ nebo pohlaví, výrazně ovlivňuje predikci modelu, může to znamenat rasové nebo genderové zkreslení modelu.

![Důležitost příznaků](../../../../translated_images/cs/9-features-influence.3ead3d3f68a84029.webp)

Interpretovatelnost použijte, když potřebujete:

* Zjistit, nakolik lze predikcím systému umělé inteligence důvěřovat, a to porozuměním tomu, které příznaky jsou pro predikce nejdůležitější.
* Přistoupit k ladění modelu tak, že mu nejprve porozumíte a zjistíte, zda využívá smysluplné příznaky, nebo pouze falešné korelace.
* Odhalit možné zdroje nespravedlnosti tím, že zjistíte, zda model zakládá predikce na citlivých příznacích nebo na příznacích, které s nimi úzce souvisejí.
* Posílit důvěru uživatelů v rozhodnutí modelu vytvářením lokálních vysvětlení, která objasňují jejich výsledky.
* Dokončit regulatorní audit systému umělé inteligence, ověřit modely a sledovat dopad rozhodnutí modelu na lidi.

## Závěr

Všechny komponenty řídicího panelu RAI jsou praktickými nástroji, které vám pomohou vytvářet modely strojového učení, jež jsou pro společnost méně škodlivé a důvěryhodnější. Pomáhají předcházet hrozbám pro lidská práva, diskriminaci či vylučování určitých skupin z příležitostí a riziku fyzické nebo psychické újmy. Pomáhají také budovat důvěru v rozhodnutí modelu vytvářením lokálních vysvětlení, která objasňují jejich výsledky. Některé z možných škod lze zařadit do těchto kategorií:

- **Rozdělování zdrojů**, například když je upřednostňováno jedno pohlaví nebo etnická skupina před jinou.
- **Kvalita služeb**. Pokud model natrénujete pro jeden konkrétní scénář, ale skutečnost je mnohem složitější, povede to k nekvalitně fungující službě.
- **Stereotypizace**. Přisuzování předem stanovených vlastností určité skupině.
- **Očerňování**. Nespravedlivá kritika a nálepkování něčeho nebo někoho.
- **Nadměrné či nedostatečné zastoupení**. Jde o situaci, kdy určitá skupina není zastoupena v určité profesi a jakákoli služba či funkce, která tento stav nadále podporuje, přispívá ke škodám.

### Řídicí panel Azure RAI
 
[Řídicí panel Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) je postaven na open-source nástrojích vyvinutých předními akademickými institucemi a organizacemi, včetně Microsoftu, a pomáhá datovým vědcům a vývojářům AI lépe porozumět chování modelů a odhalovat a zmírňovat nežádoucí problémy v modelech AI.

- Návod k používání jednotlivých komponent řídicího panelu RAI najdete v [dokumentaci.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Prohlédněte si některé [ukázkové zápisníky](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) pro ladění dalších scénářů odpovědné AI v Azure Machine Learning. 
  
---
## 🚀 Výzva 
 
Abychom předešli zavádění statistických zkreslení nebo zkreslení dat hned na začátku, měli bychom: 

- zajistit rozmanitost zázemí a perspektiv lidí, kteří pracují na systémech 
- investovat do datových sad, které odrážejí rozmanitost naší společnosti 
- vyvíjet lepší metody pro odhalování a nápravu zkreslení, když k němu dojde 

Zamyslete se nad situacemi z reálného života, kdy je při vytváření a používání modelů zřejmá nespravedlnost. Co dalšího bychom měli zvážit? 

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/)
## Opakování a samostudium 
 
V této lekci jste se seznámili s praktickými nástroji pro začlenění odpovědné AI do strojového učení.  

Prohlédněte si tento workshop a pronikněte hlouběji do témat: 

- Řídicí panel Responsible AI: jednotné místo pro zavádění RAI do praxe, autoři Besmira Nushi a Mehrnoosh Sameki

[![Řídicí panel Responsible AI: jednotné místo pro zavádění RAI do praxe](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Kliknutím na obrázek výše spustíte video: Řídicí panel Responsible AI: jednotné místo pro zavádění RAI do praxe, autoři Besmira Nushi a Mehrnoosh Sameki
 
Další informace o odpovědné AI a o tom, jak vytvářet důvěryhodnější modely, najdete v těchto materiálech: 

- Nástroje řídicího panelu RAI od Microsoftu pro ladění modelů ML: [Zdroje k nástrojům Responsible AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Prozkoumejte sadu nástrojů Responsible AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centrum zdrojů RAI od Microsoftu: [Zdroje k Responsible AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Výzkumná skupina FATE společnosti Microsoft: [FATE: spravedlnost, odpovědnost, transparentnost a etika v AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Úkol

[Prozkoumejte řídicí panel RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->