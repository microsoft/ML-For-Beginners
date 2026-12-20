# Tvorba riešení strojového učenia so zodpovednou AI
 
![Prehľad zodpovednej AI v strojovom učení vo forme sketchnotu](../../../../translated_images/sk/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnot vytvorila [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Úvod

V tomto učebnom pláne začnete objavovať, ako strojové učenie ovplyvňuje a môže ovplyvňovať náš každodenný život. Už dnes sa systémy a modely podieľajú na každodenných rozhodnutiach, napríklad pri diagnostike v zdravotníctve, schvaľovaní úverov alebo odhaľovaní podvodov. Preto je dôležité, aby tieto modely fungovali správne a prinášali dôveryhodné výsledky. Rovnako ako pri každej softvérovej aplikácii, aj systémy AI môžu nesplniť očakávania alebo priniesť neželaný výsledok. Preto je nevyhnutné vedieť porozumieť správaniu modelu AI a vysvetliť ho. 

Predstavte si, čo sa môže stať, keď údaje, ktoré používate na tvorbu týchto modelov, neobsahujú určité demografické skupiny, napríklad podľa rasy, pohlavia, politického názoru či náboženstva, alebo keď sú tieto skupiny neprimerane zastúpené. Čo ak sa výstup modelu interpretuje tak, že uprednostňuje niektorú demografickú skupinu? Aké dôsledky to bude mať pre danú aplikáciu? A čo sa stane, keď má model nepriaznivý výsledok a škodí ľuďom? Kto nesie zodpovednosť za správanie systémov AI? To sú niektoré z otázok, ktorým sa budeme v tomto učebnom pláne venovať. 

V tejto lekcii: 

- Uvedomíte si dôležitosť spravodlivosti v strojovom učení a škôd súvisiacich s nespravodlivosťou.
- Oboznámite sa s postupmi skúmania odľahlých hodnôt a nezvyčajných situácií s cieľom zaistiť spoľahlivosť a bezpečnosť.
- Pochopíte potrebu posilniť postavenie každého človeka navrhovaním inkluzívnych systémov.
- Preskúmate, aké dôležité je chrániť súkromie a bezpečnosť údajov aj ľudí.
- Uvidíte, aký význam má prístup sklenenej skrinky pri vysvetľovaní správania modelov AI.
- Uvedomíte si, že zodpovednosť je nevyhnutná na budovanie dôvery v systémy AI.

## Predpoklady

Ako prípravu si prejdite študijnú cestu „Princípy zodpovednej AI“ a pozrite si nasledujúce video na túto tému:

Viac informácií o zodpovednej AI nájdete v tejto [študijnej ceste](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Prístup spoločnosti Microsoft k zodpovednej AI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Kliknutím na obrázok vyššie si pozrite video: Prístup spoločnosti Microsoft k zodpovednej AI

## Spravodlivosť

Systémy AI by mali ku každému pristupovať spravodlivo a nemali by podobné skupiny ľudí ovplyvňovať rôznymi spôsobmi. Napríklad pri poskytovaní odporúčaní týkajúcich sa liečby, žiadostí o úver alebo zamestnania by systémy AI mali dávať rovnaké odporúčania všetkým ľuďom s podobnými príznakmi, finančnou situáciou alebo odbornou kvalifikáciou. Každý z nás si so sebou nesie zdedené predsudky, ktoré ovplyvňujú naše rozhodnutia a konanie. Tieto predsudky sa môžu prejaviť v údajoch, ktoré používame na trénovanie systémov AI. K takejto manipulácii niekedy dochádza neúmyselne. Často je ťažké uvedomiť si, kedy do údajov vnášame predsudky. 

**“Nespravodlivosť”** zahŕňa negatívne vplyvy alebo „škody“ na skupinu ľudí, napríklad na skupinu vymedzenú rasou, pohlavím, vekom alebo zdravotným postihnutím. Hlavné škody súvisiace so spravodlivosťou možno rozdeliť na: 

- **Rozdeľovanie zdrojov**, napríklad keď sa uprednostňuje jedno pohlavie alebo etnická skupina pred inou.
- **Kvalita služieb**. Ak natrénujete model na základe údajov pre jednu konkrétnu situáciu, no realita je oveľa zložitejšia, výsledkom bude nekvalitne fungujúca služba. Napríklad dávkovač tekutého mydla, ktorý zrejme nedokázal rozpoznať ľudí s tmavou pokožkou. [Zdroj](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Očierňovanie**. Nespravodlivo niečo alebo niekoho kritizovať a označovať. Napríklad technológia na označovanie obrázkov neslávne nesprávne označila obrázky ľudí s tmavou pokožkou ako gorily.
- **Nadmerné alebo nedostatočné zastúpenie**. Ide o to, že určitá skupina nie je zastúpená v určitom povolaní a každá služba či funkcia, ktorá toto zastúpenie naďalej podporuje, prispieva k vzniku škôd.
- **Stereotypizácia**. Priraďovanie vopred stanovených vlastností určitej skupine. Napríklad systém strojového prekladu medzi angličtinou a turečtinou môže byť nepresný pri slovách so stereotypnými rodovými asociáciami.

![preklad do turečtiny](../../../../translated_images/sk/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> preklad do turečtiny

![spätný preklad do angličtiny](../../../../translated_images/sk/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> spätný preklad do angličtiny

Pri navrhovaní a testovaní systémov AI musíme zaistiť, aby bola AI spravodlivá a nebola naprogramovaná na prijímanie zaujatých alebo diskriminačných rozhodnutí, ktoré majú zakázané prijímať aj ľudia. Zabezpečenie spravodlivosti v AI a strojovom učení zostáva zložitou sociotechnickou výzvou. 

### Spoľahlivosť a bezpečnosť

Ak chceme budovať dôveru, systémy AI musia byť spoľahlivé, bezpečné a konzistentné v bežných aj neočakávaných podmienkach. Je dôležité vedieť, ako sa budú systémy AI správať v rôznych situáciách, najmä v tých odľahlých. Pri tvorbe riešení AI je potrebné venovať veľkú pozornosť tomu, ako zvládnu širokú škálu situácií, s ktorými sa môžu stretnúť. Samoriadiace vozidlo musí napríklad klásť bezpečnosť ľudí na prvé miesto. AI, ktorá vozidlo poháňa, preto musí zohľadňovať všetky možné situácie, s ktorými sa vozidlo môže stretnúť, napríklad jazdu v noci, búrky či snehové víchrice, deti vbiehajúce na cestu, domáce zvieratá, práce na ceste a podobne. To, ako spoľahlivo a bezpečne systém AI zvláda širokú škálu podmienok, odráža mieru predvídavosti, ktorú dátový vedec alebo vývojár AI uplatnil pri navrhovaní a testovaní systému.  

> [🎥 Kliknutím sem si pozrite video: Spoľahlivosť a bezpečnosť v AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inkluzívnosť

Systémy AI by mali byť navrhnuté tak, aby zapájali a posilňovali postavenie každého človeka. Pri navrhovaní a zavádzaní systémov AI dátoví vedci a vývojári AI identifikujú a odstraňujú potenciálne prekážky, ktoré by mohli ľudí neúmyselne vylúčiť. Na celom svete žije napríklad miliarda ľudí so zdravotným postihnutím. Vďaka pokroku v oblasti AI majú v každodennom živote jednoduchší prístup k širokej škále informácií a príležitostí. Odstraňovaním prekážok vznikajú príležitosti na inovácie a vývoj produktov AI, ktoré prinášajú lepšie skúsenosti prospešné pre každého. 

> [🎥 Kliknutím sem si pozrite video: Inkluzívnosť v AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Bezpečnosť a súkromie 

Systémy AI by mali byť bezpečné a rešpektovať súkromie ľudí. Ľudia menej dôverujú systémom, ktoré ohrozujú ich súkromie, informácie alebo životy. Pri trénovaní modelov strojového učenia sa spoliehame na údaje, aby sme dosiahli čo najlepšie výsledky. Pritom treba zvážiť pôvod a integritu údajov. Poskytol ich napríklad používateľ, alebo boli verejne dostupné? Pri práci s údajmi je potom nevyhnutné vyvíjať systémy AI, ktoré dokážu chrániť dôverné informácie a odolávať útokom. S tým, ako sa AI rozširuje, je ochrana súkromia a zabezpečenie dôležitých osobných a firemných informácií čoraz dôležitejšie a zložitejšie. Otázkam ochrany súkromia a bezpečnosti údajov treba pri AI venovať mimoriadnu pozornosť, pretože prístup k údajom je nevyhnutný na to, aby systémy AI mohli o ľuďoch vytvárať presné a kvalifikované predpovede a rozhodnutia. 

> [🎥 Kliknutím sem si pozrite video: Bezpečnosť v AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Ako odvetvie sme dosiahli významný pokrok v oblasti ochrany súkromia a bezpečnosti, ku ktorému výrazne prispeli nariadenia, ako je GDPR (všeobecné nariadenie o ochrane údajov). 
- Pri systémoch AI si však musíme uvedomiť rozpor medzi potrebou väčšieho množstva osobných údajov na zvýšenie personalizácie a účinnosti systémov a ochranou súkromia. 
- Podobne ako pri nástupe prepojených počítačov a internetu aj teraz pozorujeme výrazný nárast počtu bezpečnostných problémov súvisiacich s AI. 
- Zároveň sme boli svedkami toho, ako sa AI používa na zlepšenie bezpečnosti. Väčšina moderných antivírusových skenerov dnes napríklad využíva heuristiku AI. 
- Musíme zaistiť, aby naše procesy dátovej vedy hladko spolupracovali s najnovšími postupmi ochrany súkromia a bezpečnosti. 


### Transparentnosť
Systémom AI by malo byť možné porozumieť. Kľúčovou súčasťou transparentnosti je vysvetľovanie správania systémov AI a ich súčastí. Lepšie porozumenie systémom AI si vyžaduje, aby zainteresované strany chápali, ako a prečo fungujú. Vďaka tomu môžu identifikovať potenciálne problémy s výkonom, obavy týkajúce sa bezpečnosti a súkromia, predsudky, postupy vedúce k vylúčeniu alebo neúmyselné výsledky. Zároveň sa domnievame, že používatelia systémov AI by mali otvorene a úprimne informovať o tom, kedy, prečo a ako sa rozhodli tieto systémy nasadiť, ako aj o obmedzeniach systémov, ktoré používajú. Ak napríklad banka používa systém AI na podporu rozhodnutí o spotrebiteľských úveroch, je dôležité preskúmať výsledky a porozumieť tomu, ktoré údaje ovplyvňujú odporúčania systému. Vlády začínajú regulovať AI v rôznych odvetviach, preto musia dátoví vedci a organizácie vysvetliť, či systém AI spĺňa regulačné požiadavky, najmä ak dôjde k neželanému výsledku. 

> [🎥 Kliknutím sem si pozrite video: Transparentnosť v AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Keďže systémy AI sú také zložité, je ťažké pochopiť, ako fungujú, a interpretovať ich výsledky. 
- Toto nedostatočné porozumenie ovplyvňuje spôsob, akým sa tieto systémy spravujú, prevádzkujú a dokumentujú. 
- Toto nedostatočné porozumenie má ešte väčší vplyv na rozhodnutia prijímané na základe výsledkov, ktoré tieto systémy vytvárajú. 

### Zodpovednosť 
 
Ľudia, ktorí navrhujú a zavádzajú systémy AI, musia niesť zodpovednosť za ich fungovanie. Zodpovednosť je mimoriadne dôležitá pri technológiách citlivého použitia, ako je rozpoznávanie tvárí. V poslednom čase rastie dopyt po technológii rozpoznávania tvárí, najmä zo strany orgánov činných v trestnom konaní, ktoré vidia jej potenciál pri úlohách, ako je hľadanie nezvestných detí. Vláda by však mohla tieto technológie potenciálne zneužiť na ohrozenie základných slobôd svojich občanov, napríklad zavedením nepretržitého sledovania konkrétnych osôb. Dátoví vedci a organizácie preto musia niesť zodpovednosť za vplyv svojich systémov AI na jednotlivcov aj spoločnosť.

[![Popredný výskumník AI varuje pred masovým sledovaním pomocou rozpoznávania tvárí](../../../../translated_images/sk/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Kliknutím na obrázok vyššie si pozrite video: Varovania pred masovým sledovaním pomocou rozpoznávania tvárí 

Jednou z najdôležitejších otázok pre našu generáciu, ktorá ako prvá prináša AI do spoločnosti, je, ako zabezpečiť, aby počítače naďalej podliehali zodpovednosti voči ľuďom a aby ľudia navrhujúci počítače niesli zodpovednosť voči všetkým ostatným.

## Posúdenie vplyvu 

Pred trénovaním modelu strojového učenia je dôležité vykonať posúdenie vplyvu, aby sme porozumeli účelu systému AI, jeho zamýšľanému použitiu, miestu nasadenia a tomu, kto s ním bude pracovať. Tieto informácie pomáhajú hodnotiteľ(om) alebo testerom systému určiť, ktoré faktory treba zohľadniť pri identifikácii potenciálnych rizík a očakávaných dôsledkov.

Pri posudzovaní vplyvu sa treba zamerať na tieto oblasti:

* **Nepriaznivý vplyv na jednotlivcov**.  Je nevyhnutné poznať všetky obmedzenia alebo požiadavky, nepodporované spôsoby použitia či známe nedostatky, ktoré znižujú výkonnosť systému. Zabezpečí sa tak, že sa systém nebude používať spôsobom, ktorý by mohol jednotlivcom uškodiť.
* **Požiadavky na údaje**.  Pochopenie toho, ako a kde bude systém používať údaje, umožňuje hodnotiteľom preskúmať požiadavky na údaje, ktoré treba zohľadniť (napríklad nariadenia o údajoch, ako sú GDPR alebo HIPAA). Okrem toho preskúmajte, či je zdroj alebo množstvo údajov dostatočné na trénovanie.
* **Zhrnutie vplyvu**.  Zostavte zoznam potenciálnych škôd, ktoré by mohli vzniknúť pri používaní systému. Počas celého životného cyklu strojového učenia kontrolujte, či boli zistené problémy zmiernené alebo vyriešené.
* **Ciele pre** každý zo šiestich základných princípov. Posúďte, či sú ciele jednotlivých princípov splnené a či existujú nejaké nedostatky.


## Ladenie s ohľadom na zodpovednú AI  

Podobne ako pri ladení softvérovej aplikácie je ladenie systému AI nevyhnutným procesom identifikácie a riešenia problémov v systéme. Existuje mnoho faktorov, ktoré môžu spôsobiť, že model nebude fungovať podľa očakávaní alebo zodpovedne. Väčšina tradičných metrík výkonnosti modelu predstavuje kvantitatívne súhrny jeho výkonu, ktoré na analýzu toho, ako model porušuje princípy zodpovednej AI, nestačia. Model strojového učenia je navyše čierna skrinka, preto je ťažké pochopiť, čo ovplyvňuje jeho výsledky, alebo vysvetliť, prečo urobí chybu. Neskôr v tomto kurze sa naučíme používať tablu Responsible AI na pomoc pri ladení systémov AI. Tabla poskytuje dátovým vedcom a vývojárom AI komplexný nástroj na vykonávanie týchto činností:

* **Analýza chýb**.  Identifikovanie rozloženia chýb modelu, ktoré môže ovplyvniť spravodlivosť alebo spoľahlivosť systému.
* **Prehľad modelu**. Zisťovanie rozdielov vo výkonnosti modelu naprieč skupinami údajov.
* **Analýza údajov**.  Pochopenie rozloženia údajov a identifikovanie potenciálnych predsudkov v údajoch, ktoré by mohli viesť k problémom so spravodlivosťou, inkluzívnosťou a spoľahlivosťou.
* **Interpretovateľnosť modelu**. Pochopenie toho, čo ovplyvňuje predpovede modelu. Pomáha to vysvetliť správanie modelu, čo je dôležité pre transparentnosť a zodpovednosť.


## 🚀 Výzva 
 
Aby sme v prvom rade zabránili vzniku škôd, mali by sme: 

- zabezpečiť rozmanitosť skúseností a pohľadov medzi ľuďmi pracujúcimi na systémoch 
- investovať do súborov údajov, ktoré odrážajú rozmanitosť našej spoločnosti 
- počas celého životného cyklu strojového učenia vyvíjať lepšie metódy na odhaľovanie a nápravu nezodpovednej AI, keď sa objaví 

Zamyslite sa nad skutočnými situáciami, v ktorých sa prejavuje nedôveryhodnosť modelu pri jeho tvorbe a používaní. Čo ďalšie by sme mali zvážiť? 

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Opakovanie a samostatné štúdium 
 
V tejto lekcii ste sa naučili základy pojmov spravodlivosti a nespravodlivosti v strojovom učení.  
 
Pozrite si tento workshop a prehĺbte si vedomosti o týchto témach: 

- V snahe o zodpovednú AI: Od princípov k praxi — Besmira Nushi, Mehrnoosh Sameki a Amit Sharma

[![Súprava nástrojov pre zodpovednú AI: open-source framework na vytváranie zodpovednej AI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Kliknutím na obrázok vyššie spustíte video: Súprava nástrojov pre zodpovednú AI: open-source framework na vytváranie zodpovednej AI od Besmira Nushiho, Mehrnoosh Sameki a Amita Sharmu

Prečítajte si tiež: 

- Centrum zdrojov spoločnosti Microsoft pre zodpovednú AI: [Zdroje zodpovednej AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Výskumná skupina FATE spoločnosti Microsoft: [FATE: Spravodlivosť, zodpovednosť, transparentnosť a etika v AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Úložisko GitHub projektu Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Prečítajte si o nástrojoch služby Azure Machine Learning na zabezpečenie férovosti:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Zadanie

[Preskúmajte RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->