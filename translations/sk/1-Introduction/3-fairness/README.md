# Vytváranie riešení strojového učenia so zodpovednou AI
 
![Zhrnutie zodpovednej AI v strojovom učení v podobe sketchnotu](../../../../translated_images/sk/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnot od [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Úvod

V tomto učebnom materiáli začnete objavovať, ako strojové učenie vplýva a môže vplývať na náš každodenný život. Už dnes sa systémy a modely podieľajú na každodenných rozhodnutiach, napríklad pri diagnostike zdravotného stavu, schvaľovaní úverov či odhaľovaní podvodov. Preto je dôležité, aby tieto modely fungovali dobre a prinášali dôveryhodné výsledky. Rovnako ako každá softvérová aplikácia, aj systémy AI môžu nesplniť očakávania alebo priniesť nežiaduci výsledok. Preto je nevyhnutné vedieť pochopiť a vysvetliť správanie modelu AI. 

Predstavte si, čo sa môže stať, keď v údajoch použitých na vytvorenie týchto modelov chýbajú určité demografické skupiny, napríklad podľa rasy, pohlavia, politického názoru či náboženstva, alebo sú v nich neúmerne zastúpené. Čo ak sa výstup modelu vyhodnotí ako uprednostňujúci určitú demografickú skupinu? Aké to bude mať dôsledky pre aplikáciu? A čo sa stane, keď má model nepriaznivý výsledok a ľuďom škodí? Kto nesie zodpovednosť za správanie systémov AI? Toto sú niektoré z otázok, ktorým sa budeme v tomto učebnom materiáli venovať. 

V tejto lekcii: 

- Uvedomíte si dôležitosť spravodlivosti v strojovom učení a škôd súvisiacich s nespravodlivosťou.
- Oboznámite sa s postupmi skúmania odľahlých hodnôt a neobvyklých situácií na zaistenie spoľahlivosti a bezpečnosti.
- Pochopíte potrebu posilňovať postavenie každého prostredníctvom navrhovania inkluzívnych systémov.
- Preskúmate, aké dôležité je chrániť súkromie a bezpečnosť údajov aj ľudí.
- Uvidíte, aký význam má prístup „sklenenej skrinky“ na vysvetlenie správania modelov AI.
- Uvedomíte si, že zodpovednosť je nevyhnutná na budovanie dôvery v systémy AI.

## Predpoklady

Ako prípravu si prejdite vzdelávaciu cestu „Princípy zodpovednej AI“ a pozrite si video na túto tému:

Viac sa o zodpovednej AI dozviete, keď si prejdete túto [vzdelávaciu cestu](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Prístup spoločnosti Microsoft k zodpovednej AI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Kliknutím na obrázok vyššie si pozriete video: Prístup spoločnosti Microsoft k zodpovednej AI

## Spravodlivosť

Systémy AI by mali zaobchádzať so všetkými spravodlivo a nemali by odlišne ovplyvňovať podobné skupiny ľudí. Napríklad pri odporúčaniach týkajúcich sa liečby, žiadostí o úver alebo zamestnania by mali systémy AI poskytovať rovnaké odporúčania všetkým ľuďom s podobnými príznakmi, finančnou situáciou alebo odbornou kvalifikáciou. Každý z nás si so sebou nesie zdedené predsudky, ktoré ovplyvňujú naše rozhodnutia a konanie. Tieto predsudky sa môžu prejaviť v údajoch, ktorými trénujeme systémy AI. Niekedy k takémuto skresleniu dochádza neúmyselne. Často je ťažké uvedomiť si, kedy do údajov vnášame skreslenie. 

**“Nespravodlivosť”** zahŕňa negatívne vplyvy alebo „škody“ spôsobené skupine ľudí, napríklad skupine definovanej rasou, pohlavím, vekom alebo zdravotným postihnutím. Hlavné škody súvisiace so spravodlivosťou možno rozdeliť na: 

- **Rozdeľovanie zdrojov**, ak sa napríklad uprednostňuje jedno pohlavie alebo etnická skupina pred inou.
- **Kvalita služieb**. Ak údaje trénujete len pre jeden konkrétny scenár, hoci skutočnosť je oveľa zložitejšia, výsledkom sú nekvalitné služby. Napríklad dávkovač mydla, ktorý nedokázal rozpoznať ľudí s tmavou pokožkou. [Odkaz](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Znevažovanie**. Nespravodlivo niečo alebo niekoho kritizovať a označovať. Napríklad technológia na označovanie obrázkov neslávne nesprávne označila obrázky ľudí s tmavou pokožkou ako gorily.
- **Nadmerné alebo nedostatočné zastúpenie**. Ide o situáciu, keď určitá skupina nie je zastúpená v určitom povolaní, a každá služba alebo funkcia, ktorá tento stav naďalej podporuje, prispieva k škodám.
- **Stereotypizácia**. Priraďovanie vopred stanovených vlastností určitej skupine. Napríklad systém prekladu medzi angličtinou a turečtinou môže obsahovať nepresnosti spôsobené slovami so stereotypnými rodovými asociáciami.

![preklad do turečtiny](../../../../translated_images/sk/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> preklad do turečtiny

![preklad späť do angličtiny](../../../../translated_images/sk/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> preklad späť do angličtiny

Pri navrhovaní a testovaní systémov AI musíme zaistiť, aby boli spravodlivé a neboli naprogramované na skreslené alebo diskriminačné rozhodnutia, ktoré je zakázané robiť aj ľuďom. Zaistenie spravodlivosti v AI a strojovom učení zostáva zložitou sociotechnickou výzvou. 

### Spoľahlivosť a bezpečnosť

Aby sme si získali dôveru, systémy AI musia byť spoľahlivé, bezpečné a konzistentné za bežných aj neočakávaných podmienok. Je dôležité vedieť, ako sa budú systémy AI správať v rôznych situáciách, najmä v tých nezvyčajných. Pri vytváraní riešení AI sa treba výrazne zamerať na to, ako zvládnu širokú škálu situácií, s ktorými sa môžu stretnúť. Napríklad autonómne vozidlo musí klásť bezpečnosť ľudí na prvé miesto. AI, ktorá vozidlo poháňa, preto musí zohľadniť všetky možné situácie, s ktorými sa môže stretnúť, ako je jazda v noci, búrka či fujavica, deti prebiehajúce cez cestu, domáce zvieratá, práce na ceste a podobne. To, ako spoľahlivo a bezpečne systém AI zvláda širokú škálu podmienok, odráža mieru predvídavosti, ktorú dátový vedec alebo vývojár AI zohľadnil pri návrhu a testovaní systému.  

> [🎥 Kliknutím sem si pozriete video: Spoľahlivosť a bezpečnosť AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inkluzívnosť

Systémy AI by mali byť navrhnuté tak, aby zapájali a posilňovali každého. Pri navrhovaní a implementácii systémov AI dátoví vedci a vývojári AI identifikujú a odstraňujú možné prekážky, ktoré by mohli ľudí neúmyselne vylúčiť. Na svete žije napríklad miliarda ľudí so zdravotným postihnutím. Vďaka pokroku v AI majú v každodennom živote jednoduchší prístup k širokej škále informácií a príležitostí. Odstraňovaním prekážok vznikajú príležitosti na inovácie a vývoj produktov AI, ktoré ponúkajú lepšie skúsenosti prospešné pre všetkých. 

> [🎥 Kliknutím sem si pozriete video: Inkluzívnosť v AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Bezpečnosť a súkromie 

Systémy AI by mali byť bezpečné a rešpektovať súkromie ľudí. Ľudia menej dôverujú systémom, ktoré ohrozujú ich súkromie, informácie alebo životy. Pri trénovaní modelov strojového učenia sa spoliehame na údaje, aby sme dosiahli čo najlepšie výsledky. Pritom treba zohľadniť pôvod a integritu údajov. Poskytol napríklad údaje používateľ alebo sú verejne dostupné? Pri práci s údajmi je potom nevyhnutné vytvárať systémy AI, ktoré dokážu chrániť dôverné informácie a odolávať útokom. S narastajúcim rozšírením AI je ochrana súkromia a zabezpečenie dôležitých osobných a obchodných informácií čoraz kritickejšie a zložitejšie. Otázkam ochrany súkromia a bezpečnosti údajov treba pri AI venovať mimoriadnu pozornosť, pretože prístup k údajom je nevyhnutný na to, aby systémy AI mohli prijímať presné a informované rozhodnutia a predpovede o ľuďoch. 

> [🎥 Kliknutím sem si pozriete video: Bezpečnosť v AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Ako odvetvie sme dosiahli výrazný pokrok v oblasti súkromia a bezpečnosti, ku ktorému významne prispeli predpisy, ako je GDPR (Všeobecné nariadenie o ochrane údajov). 
- Pri systémoch AI si však musíme uvedomiť rozpor medzi potrebou väčšieho množstva osobných údajov na vytváranie personalizovanejších a účinnejších systémov a ochranou súkromia. 
- Podobne ako pri vzniku prepojených počítačov a internetu aj teraz pozorujeme prudký nárast bezpečnostných problémov súvisiacich s AI. 
- Zároveň sme videli, že AI sa využíva na zlepšenie bezpečnosti. Väčšina moderných antivírusových skenerov dnes napríklad využíva heuristiku založenú na AI. 
- Musíme zabezpečiť, aby sa naše procesy dátovej vedy hladko prepájali s najnovšími postupmi v oblasti ochrany súkromia a bezpečnosti. 


### Transparentnosť
Systémy AI by mali byť zrozumiteľné. Kľúčovou súčasťou transparentnosti je vysvetlenie správania systémov AI a ich komponentov. Lepšie pochopenie systémov AI si vyžaduje, aby zainteresované strany rozumeli tomu, ako a prečo fungujú, a mohli tak identifikovať možné problémy s výkonom, obavy o bezpečnosť a súkromie, skreslenie, vylučujúce postupy či neúmyselné dôsledky. Zároveň sa domnievame, že používatelia systémov AI by mali otvorene a úprimne informovať o tom, kedy, prečo a ako sa rozhodli tieto systémy nasadiť, ako aj o ich obmedzeniach. Ak napríklad banka používa systém AI na podporu rozhodovania o spotrebiteľských úveroch, je dôležité preskúmať výsledky a pochopiť, ktoré údaje ovplyvňujú odporúčania systému. Vlády začínajú regulovať AI naprieč odvetviami, preto musia dátoví vedci a organizácie vysvetliť, či systém AI spĺňa regulačné požiadavky, najmä ak dôjde k nežiaducemu výsledku. 

> [🎥 Kliknutím sem si pozriete video: Transparentnosť v AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Keďže sú systémy AI veľmi zložité, je ťažké pochopiť, ako fungujú, a interpretovať ich výsledky. 
- Tento nedostatok porozumenia ovplyvňuje spôsob, akým sa tieto systémy spravujú, prevádzkujú a dokumentujú. 
- Tento nedostatok porozumenia má ešte dôležitejší vplyv na rozhodnutia prijímané na základe výsledkov týchto systémov. 

### Zodpovednosť 
 
Ľudia, ktorí navrhujú a nasadzujú systémy AI, musia niesť zodpovednosť za ich fungovanie. Zodpovednosť je mimoriadne dôležitá pri technológiách na citlivé účely, ako je rozpoznávanie tváre. V poslednom čase rastie dopyt po technológii rozpoznávania tváre, najmä zo strany orgánov činných v trestnom konaní, ktoré v nej vidia potenciál na účely, ako je hľadanie nezvestných detí. Vláda by však tieto technológie mohla zneužiť a ohroziť základné slobody občanov, napríklad umožnením nepretržitého sledovania konkrétnych osôb. Dátoví vedci a organizácie preto musia zodpovedať za to, ako ich systém AI vplýva na jednotlivcov alebo spoločnosť.

[![Popredný výskumník v oblasti AI varuje pred masovým sledovaním pomocou rozpoznávania tváre](../../../../translated_images/sk/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Kliknutím na obrázok vyššie si pozriete video: Varovanie pred masovým sledovaním pomocou rozpoznávania tváre 

Jednou z najväčších otázok pre našu generáciu, ktorá ako prvá prináša AI do spoločnosti, je napokon to, ako zabezpečiť, aby počítače naďalej podliehali zodpovednosti voči ľuďom, a aby ľudia, ktorí počítače navrhujú, zodpovedali všetkým ostatným.

## Posúdenie vplyvu 

Pred trénovaním modelu strojového učenia je dôležité vykonať posúdenie vplyvu a porozumieť účelu systému AI, jeho zamýšľanému použitiu, miestu nasadenia a tomu, kto s ním bude pracovať. Tieto informácie sú užitočné pre hodnotiteľ(om) alebo testerov, ktorí pri vyhodnocovaní systému potrebujú vedieť, aké faktory zohľadniť pri identifikácii možných rizík a očakávaných dôsledkov.

Pri posudzovaní vplyvu sa zamerajte na tieto oblasti:

* **Nepriaznivý vplyv na jednotlivcov**.  Je nevyhnutné poznať všetky obmedzenia či požiadavky, nepodporované spôsoby použitia a známe nedostatky, ktoré bránia výkonu systému, aby sa zaistilo, že sa systém nebude používať spôsobom, ktorý by mohol jednotlivcom uškodiť.
* **Požiadavky na údaje**.  Pochopenie toho, ako a kde bude systém používať údaje, umožňuje posudzovateľom preskúmať požiadavky na údaje, na ktoré treba myslieť (napr. predpisy o údajoch podľa GDPR alebo HIPAA). Okrem toho preskúmajte, či je zdroj alebo množstvo údajov dostatočné na trénovanie.
* **Zhrnutie vplyvu**.  Zostavte zoznam možných škôd, ktoré by mohli vzniknúť pri používaní systému. Počas celého životného cyklu strojového učenia posudzujte, či sa identifikované problémy zmiernili alebo vyriešili.
* **Príslušné ciele** pre každý zo šiestich základných princípov. Posúďte, či sa ciele jednotlivých princípov plnia a či existujú nejaké nedostatky.


## Ladenie chýb so zodpovednou AI  

Podobne ako pri ladení softvérovej aplikácie je ladenie systému AI nevyhnutným procesom identifikácie a riešenia problémov v systéme. Výkon modelu, ktorý nezodpovedá očakávaniam alebo zásadám zodpovednosti, môže ovplyvniť mnoho faktorov. Väčšina tradičných metrík výkonu modelu predstavuje súhrnné číselné ukazovatele, ktoré nestačia na analýzu toho, ako model porušuje princípy zodpovednej AI. Model strojového učenia je navyše čierna skrinka, preto je ťažké pochopiť, čo ovplyvnilo jeho výsledok, alebo vysvetliť, prečo urobil chybu. Neskôr v kurze sa naučíme používať panel Responsible AI na pomoc pri ladení systémov AI. Panel poskytuje dátovým vedcom a vývojárom AI komplexný nástroj na vykonávanie týchto úloh:

* **Analýza chýb**.  Identifikácia rozloženia chýb modelu, ktoré môže ovplyvniť spravodlivosť alebo spoľahlivosť systému.
* **Prehľad modelu**. Zisťovanie rozdielov vo výkone modelu medzi skupinami údajov.
* **Analýza údajov**.  Pochopenie rozloženia údajov a identifikácia možného skreslenia v údajoch, ktoré by mohlo viesť k problémom so spravodlivosťou, inkluzívnosťou a spoľahlivosťou.
* **Interpretovateľnosť modelu**. Pochopenie toho, čo ovplyvňuje predpovede modelu. Pomáha to vysvetliť správanie modelu, čo je dôležité pre transparentnosť a zodpovednosť.


## 🚀 Výzva 
 
Aby sme hneď od začiatku predchádzali škodám, mali by sme: 

- zabezpečiť, aby sa na práci so systémami podieľali ľudia s rôznorodým zázemím a názormi 
- investovať do súborov údajov, ktoré odrážajú rozmanitosť našej spoločnosti 
- v priebehu celého životného cyklu strojového učenia vyvíjať lepšie metódy na odhaľovanie a nápravu nezodpovednej AI, keď sa objaví 

Zamyslite sa nad skutočnými situáciami, v ktorých sa pri vytváraní a používaní modelu prejaví jeho nedôveryhodnosť. Čo ďalšie by sme mali zvážiť? 

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Opakovanie a samostatné štúdium 
 
V tejto lekcii ste sa naučili základy pojmov spravodlivosti a nespravodlivosti v strojovom učení.  
 
Pozrite si tento workshop a podrobnejšie sa oboznámte s témami: 

- V záujme zodpovednej AI: Od princípov k praxi, autori Besmira Nushi, Mehrnoosh Sameki a Amit Sharma

[![Súprava nástrojov Responsible AI: open-source framework na tvorbu zodpovednej umelej inteligencie](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Kliknutím na obrázok vyššie si pozrite video: Súprava nástrojov Responsible AI: open-source framework na tvorbu zodpovednej umelej inteligencie od Besmiry Nushi, Mehrnoosh Sameki a Amita Sharmu

Pozrite si aj: 

- Centrum zdrojov Microsoftu pre zodpovednú umelú inteligenciu: [Zdroje o zodpovednej umelej inteligencii – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Výskumná skupina FATE spoločnosti Microsoft: [FATE: Férovosť, zodpovednosť, transparentnosť a etika v umelej inteligencii – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

Súprava nástrojov Responsible AI: 

- [Úložisko GitHub súpravy nástrojov Responsible AI](https://github.com/microsoft/responsible-ai-toolbox)

Prečítajte si o nástrojoch Azure Machine Learning na zabezpečenie férovosti:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Zadanie

[Preskúmajte súpravu nástrojov Responsible AI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->