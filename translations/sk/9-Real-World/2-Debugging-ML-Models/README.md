# Doslov: Ladenie modelov strojového učenia pomocou komponentov panela Responsible AI
 

## [Kvíz pred prednáškou](https://ff-quizzes.netlify.app/en/ml/)
 
## Úvod

Strojové učenie ovplyvňuje náš každodenný život. Umelá inteligencia si nachádza cestu do niektorých najdôležitejších systémov, ktoré ovplyvňujú nás ako jednotlivcov aj celú spoločnosť, od zdravotníctva, financií, vzdelávania až po zamestnanosť. Systémy a modely sa napríklad podieľajú na každodenných rozhodovacích úlohách, ako je diagnostika zdravotného stavu alebo odhaľovanie podvodov. Pokrok v oblasti umelej inteligencie spolu so zrýchľujúcim sa zavádzaním týchto technológií sa preto stretáva s meniacimi sa očakávaniami spoločnosti a rastúcou reguláciou. Neustále vidíme oblasti, v ktorých systémy umelej inteligencie naďalej nenapĺňajú očakávania; prinášajú nové výzvy a vlády začínajú regulovať riešenia umelej inteligencie. Preto je dôležité tieto modely analyzovať, aby prinášali spravodlivé, spoľahlivé, inkluzívne a transparentné výsledky, za ktoré možno niesť zodpovednosť.

V tomto učebnom programe sa pozrieme na praktické nástroje, pomocou ktorých možno posúdiť, či má model problémy z hľadiska zodpovednej umelej inteligencie. Tradičné techniky ladenia modelov strojového učenia zvyčajne vychádzajú z kvantitatívnych výpočtov, ako je súhrnná presnosť alebo priemerná chyba. Predstavte si, čo sa môže stať, ak v údajoch, ktoré používate na vytvorenie modelov, chýbajú určité demografické skupiny, napríklad podľa rasy, pohlavia, politických názorov či náboženstva, alebo sú tieto skupiny neprimerane zastúpené. Čo ak sa výstup modelu interpretuje tak, že uprednostňuje určitú demografickú skupinu? Môže to viesť k nadmernému alebo nedostatočnému zastúpeniu skupín s citlivými atribútmi a následne k problémom so spravodlivosťou, inkluzívnosťou alebo spoľahlivosťou modelu. Ďalším faktorom je, že modely strojového učenia sa považujú za čierne skrinky, čo sťažuje pochopenie a vysvetlenie toho, čo ovplyvňuje predikciu modelu. So všetkými týmito výzvami sa stretávajú dátoví vedci a vývojári umelej inteligencie, keď nemajú k dispozícii primerané nástroje na ladenie a posudzovanie spravodlivosti či dôveryhodnosti modelu.

V tejto lekcii sa naučíte ladiť modely pomocou:

-	**Analýza chýb**: identifikovať, v ktorých častiach rozdelenia údajov má model vysokú mieru chýb.
-	**Prehľad modelu**: vykonávať porovnávaciu analýzu rôznych skupín údajov a odhaľovať rozdiely v metrikách výkonnosti modelu.
-	**Analýza údajov**: zisťovať, kde môže byť vaše zastúpenie údajov nadmerné alebo nedostatočné a kde to môže viesť k tomu, že model uprednostní jednu demografickú skupinu pred inou.
-	**Dôležitosť príznakov**: pochopiť, ktoré príznaky ovplyvňujú predikcie modelu na globálnej alebo lokálnej úrovni.

## Predpoklady

V rámci prípravy si, prosím, pozrite materiál [Nástroje zodpovednej umelej inteligencie pre vývojárov](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF o nástrojoch zodpovednej umelej inteligencie](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analýza chýb

Tradičné metriky výkonnosti modelu používané na meranie presnosti sú väčšinou výpočty založené na správnych a nesprávnych predikciách. Za dobrý výkon možno napríklad považovať model s presnosťou 89 % a chybou 0,001. Chyby často nie sú v základnom súbore údajov rozdelené rovnomerne. Model môže dosiahnuť presnosť 89 %, no pritom sa ukáže, že v rôznych oblastiach údajov zlyháva v 42 % prípadov. Takéto vzorce zlyhaní pri určitých skupinách údajov môžu viesť k problémom so spravodlivosťou alebo spoľahlivosťou. Je nevyhnutné porozumieť oblastiam, v ktorých model funguje dobre alebo zle. Oblasti údajov, v ktorých má model veľa nepresností, sa môžu ukázať ako dôležitá demografická skupina.  

![Analýza a ladenie chýb modelu](../../../../translated_images/sk/ea-error-distribution.117452e1177c1dd8.webp)

Komponent Analýza chýb na paneli RAI pomocou stromovej vizualizácie znázorňuje rozloženie zlyhaní modelu v rôznych skupinách údajov. Pomáha identifikovať príznaky alebo oblasti, v ktorých sa v súbore údajov vyskytuje vysoká miera chýb. Keď zistíte, odkiaľ pochádza väčšina nepresností modelu, môžete začať skúmať ich hlavnú príčinu. Môžete tiež vytvárať skupiny údajov a analyzovať ich. Tieto skupiny pomáhajú pri ladení a umožňujú zistiť, prečo model funguje dobre v jednej skupine, no v inej vykazuje chyby.   

![Analýza chýb](../../../../translated_images/sk/ea-error-cohort.6886209ea5d438c4.webp)

Vizuálne indikátory na stromovej mape pomáhajú rýchlejšie nájsť problematické oblasti. Čím tmavší odtieň červenej má napríklad uzol stromu, tým vyššia je miera chýb.  

Tepelná mapa je ďalšou vizualizačnou funkciou, ktorú možno použiť na skúmanie miery chýb pomocou jedného alebo dvoch príznakov a na hľadanie príčin chýb modelu v celom súbore údajov alebo v jednotlivých skupinách.

![Tepelná mapa analýzy chýb](../../../../translated_images/sk/ea-heatmap.8d27185e28cee383.webp)

Analýzu chýb použite, keď potrebujete:

* Podrobne pochopiť, ako sú zlyhania modelu rozdelené v súbore údajov a naprieč viacerými vstupnými dimenziami a dimenziami príznakov.
* Rozložiť súhrnné metriky výkonnosti a automaticky odhaliť skupiny s chybami, aby ste mohli zvoliť cielené opatrenia na ich zmiernenie.

## Prehľad modelu

Hodnotenie výkonnosti modelu strojového učenia si vyžaduje celostné pochopenie jeho správania. To možno dosiahnuť preskúmaním viacerých metrík, napríklad miery chýb, presnosti, úplnosti, precíznosti alebo MAE (stredná absolútna chyba) a zistením rozdielov medzi metrikami výkonnosti. Jedna metrika môže vyzerať výborne, no nepresnosti sa môžu prejaviť v inej metrike. Porovnávanie metrík z hľadiska rozdielov v celom súbore údajov alebo v jednotlivých skupinách navyše pomáha objasniť, kde model funguje dobre a kde nie. Je to obzvlášť dôležité pri sledovaní výkonnosti modelu pri citlivých a necitlivých príznakoch (napr. rasa, pohlavie alebo vek pacienta) a pri odhaľovaní možnej nespravodlivosti modelu. Ak napríklad zistíme, že model má viac chýb v skupine s citlivými príznakmi, môže to poukazovať na jeho možnú nespravodlivosť.

Komponent Prehľad modelu na paneli RAI pomáha nielen analyzovať metriky výkonnosti zastúpenia údajov v skupine, ale používateľom umožňuje aj porovnávať správanie modelu v rôznych skupinách.

![Skupiny údajov – prehľad modelu na paneli RAI](../../../../translated_images/sk/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Funkcia analýzy podľa príznakov umožňuje používateľom zúžiť výber na podskupiny údajov v rámci konkrétneho príznaku a podrobne identifikovať anomálie. Panel má napríklad zabudovanú funkciu, ktorá automaticky vytvára skupiny podľa príznaku vybraného používateľom (napr. *"time_in_hospital < 3"* alebo *"time_in_hospital >= 7"*). Používateľ tak môže oddeliť konkrétny príznak od väčšej skupiny údajov a zistiť, či významne prispieva k chybným výsledkom modelu.

![Skupiny podľa príznakov – prehľad modelu na paneli RAI](../../../../translated_images/sk/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponent Prehľad modelu podporuje dve triedy metrík rozdielov:

**Rozdiely vo výkonnosti modelu**: Tieto skupiny metrík vypočítavajú rozdiel (odchýlku) hodnôt vybranej metriky výkonnosti medzi podskupinami údajov. Tu je niekoľko príkladov:

* Rozdiel v miere presnosti
* Rozdiel v miere chýb
* Rozdiel v precíznosti
* Rozdiel v úplnosti
* Rozdiel v strednej absolútnej chybe (MAE)

**Rozdiel v miere výberu**: Táto metrika vyjadruje rozdiel v miere výberu (priaznivá predikcia) medzi podskupinami. Príkladom je rozdiel v miere schvaľovania pôžičiek. Miera výberu označuje podiel dátových bodov v každej triede klasifikovaných ako 1 (pri binárnej klasifikácii) alebo rozdelenie hodnôt predikcií (pri regresii).

## Analýza údajov

> „Ak budete údaje dostatočne dlho mučiť, priznajú sa k čomukoľvek.“ – Ronald Coase

Toto tvrdenie znie radikálne, no je pravda, že s údajmi možno manipulovať tak, aby podporovali akýkoľvek záver. Niekedy k takejto manipulácii môže dôjsť neúmyselne. Všetci máme predsudky a často je ťažké uvedomiť si, že ich do údajov vnášame. Zabezpečiť spravodlivosť v umelej inteligencii a strojovom učení je naďalej zložitá výzva. 

Údaje predstavujú veľké slepé miesto tradičných metrík výkonnosti modelu. Model môže dosahovať vysokú presnosť, no tá nemusí odrážať skryté skreslenie v súbore údajov. Ak napríklad 27 % zamestnancov na vedúcich pozíciách v spoločnosti tvoria ženy a 73 % muži, model umelej inteligencie na zobrazovanie pracovných ponúk natrénovaný na týchto údajoch môže ponuky na vyššie pozície cieliť najmä na mužov. Táto nerovnováha v údajoch skreslila predikcie modelu v prospech jedného pohlavia. Ide o problém spravodlivosti, keďže model umelej inteligencie vykazuje rodové skreslenie.  

Komponent Analýza údajov na paneli RAI pomáha identifikovať oblasti, v ktorých sú skupiny v súbore údajov zastúpené nadmerne alebo nedostatočne. Používateľom pomáha diagnostikovať hlavnú príčinu chýb a problémov so spravodlivosťou spôsobených nerovnováhou údajov alebo nedostatočným zastúpením určitej skupiny. Používatelia tak môžu vizualizovať súbory údajov podľa predikovaných a skutočných výsledkov, skupín chýb a konkrétnnych príznakov. Zistenie, že určitá skupina údajov je nedostatočne zastúpená, môže odhaliť aj to, že sa model nenaučil správne, čo vedie k vysokej miere nepresností. Skreslenie údajov v modeli nie je iba problémom spravodlivosti, ale znamená aj to, že model nie je inkluzívny ani spoľahlivý.

![Komponent Analýza údajov na paneli RAI](../../../../translated_images/sk/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Analýzu údajov použite, keď potrebujete:

* Preskúmať štatistiky súboru údajov pomocou rôznych filtrov a rozdeliť údaje podľa rôznych dimenzií (známych aj ako skupiny).
* Pochopiť rozdelenie súboru údajov medzi rôznymi skupinami a skupinami príznakov.
* Zistiť, či vaše zistenia týkajúce sa spravodlivosti, analýzy chýb a kauzality (odvodené z ostatných komponentov panela) vyplývajú z rozdelenia údajov vo vašom súbore.
* Rozhodnúť, v ktorých oblastiach zhromaždiť viac údajov na zmiernenie chýb spôsobených problémami so zastúpením, šumom v označeniach, šumom v príznakoch, skreslením označení a podobnými faktormi.

## Interpretovateľnosť modelu

Modely strojového učenia bývajú čiernymi skrinkami. Môže byť náročné pochopiť, ktoré kľúčové príznaky údajov ovplyvňujú predikciu modelu. Je dôležité transparentne vysvetliť, prečo model vytvoril konkrétnu predikciu. Ak napríklad systém umelej inteligencie predpovie, že pacient s cukrovkou je vystavený riziku opätovného prijatia do nemocnice do 30 dní, mal by uviesť podporné údaje, ktoré k tejto predikcii viedli. Ukazovatele podložené údajmi zvyšujú transparentnosť a pomáhajú lekárom či nemocniciam prijímať informované rozhodnutia. Schopnosť vysvetliť, prečo model vytvoril predikciu pre konkrétneho pacienta, navyše umožňuje niesť zodpovednosť v súlade so zdravotníckymi predpismi. Keď používate modely strojového učenia spôsobom, ktorý ovplyvňuje životy ľudí, je nevyhnutné pochopiť a vysvetliť, čo ovplyvňuje správanie modelu. Vysvetliteľnosť a interpretovateľnosť modelu pomáhajú odpovedať na otázky v situáciách, ako sú:

* Ladenie modelu: Prečo model urobil túto chybu? Ako ho môžem zlepšiť?
* Spolupráca človeka s umelou inteligenciou: Ako môžem porozumieť rozhodnutiam modelu a dôverovať im?
* Súlad s predpismi: Spĺňa môj model zákonné požiadavky?

Komponent Dôležitosť príznakov na paneli RAI vám pomáha ladiť model a komplexne pochopiť, ako vytvára predikcie. Je to tiež užitočný nástroj pre odborníkov na strojové učenie a osoby s rozhodovacou právomocou, ktoré potrebujú vysvetliť a doložiť, ktoré príznaky ovplyvňujú správanie modelu, aby zabezpečili súlad s predpismi. Používatelia môžu následne skúmať globálne aj lokálne vysvetlenia a overiť si, ktoré príznaky ovplyvňujú predikcie modelu. Globálne vysvetlenia uvádzajú hlavné príznaky, ktoré ovplyvnili celkové predikcie modelu. Lokálne vysvetlenia zobrazujú príznaky, ktoré viedli k predikcii modelu v konkrétnom prípade. Možnosť vyhodnocovať lokálne vysvetlenia je užitočná aj pri ladení alebo audite konkrétneho prípadu, keď potrebujete lepšie pochopiť a interpretovať, prečo model vytvoril správnu alebo nesprávnu predikciu. 

![Komponent Dôležitosť príznakov na paneli RAI](../../../../translated_images/sk/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globálne vysvetlenia: Ktoré príznaky napríklad ovplyvňujú celkové správanie modelu predpovedajúceho opätovné prijatie pacientov s cukrovkou do nemocnice?
* Lokálne vysvetlenia: Prečo sa napríklad predpovedalo alebo nepredpovedalo, že pacient s cukrovkou starší ako 60 rokov a s predchádzajúcimi hospitalizáciami bude do 30 dní opätovne prijatý do nemocnice?

Pri skúmaní výkonnosti modelu v rôznych skupinách počas ladenia Dôležitosť príznakov ukazuje, aký veľký vplyv má príznak v jednotlivých skupinách. Pomáha odhaliť anomálie porovnaním miery vplyvu, ktorú má príznak na chybné predikcie modelu. Komponent Dôležitosť príznakov môže ukázať, ktoré hodnoty príznaku ovplyvnili výsledok modelu pozitívne alebo negatívne. Ak napríklad model vytvoril nesprávnu predikciu, komponent vám umožní podrobne preskúmať, ktoré príznaky alebo ich hodnoty k nej viedli. Takáto úroveň podrobností pomáha nielen pri ladení, ale zabezpečuje aj transparentnosť a zodpovednosť pri auditoch. Komponent vám napokon môže pomôcť identifikovať problémy so spravodlivosťou. Ak má napríklad citlivý príznak, ako je etnická príslušnosť alebo pohlavie, veľký vplyv na predikciu modelu, môže to poukazovať na rasové alebo rodové skreslenie modelu.

![Dôležitosť príznakov](../../../../translated_images/sk/9-features-influence.3ead3d3f68a84029.webp)

Interpretovateľnosť použite, keď potrebujete:

* Určiť dôveryhodnosť predikcií systému umelej inteligencie tým, že zistíte, ktoré príznaky sú pre predikcie najdôležitejšie.
* Ladiť model tak, že mu najprv porozumiete a zistíte, či využíva zmysluplné príznaky, alebo iba falošné korelácie.
* Odhaľovať možné zdroje nespravodlivosti a zisťovať, či model zakladá predikcie na citlivých príznakoch alebo na príznakoch, ktoré s nimi úzko súvisia.
* Budovať dôveru používateľov v rozhodnutia modelu vytváraním lokálnych vysvetlení, ktoré objasňujú ich výsledky.
* Dokončiť regulačný audit systému umelej inteligencie, overiť modely a monitorovať vplyv rozhodnutí modelu na ľudí.

## Záver

Všetky komponenty panela RAI sú praktické nástroje, ktoré vám pomáhajú vytvárať modely strojového učenia menej škodlivé a dôveryhodnejšie pre spoločnosť. Pomáhajú predchádzať ohrozeniu ľudských práv, diskriminácii či vylúčeniu určitých skupín z príležitostí a riziku fyzickej alebo psychickej ujmy. Pomáhajú tiež budovať dôveru v rozhodnutia modelu vytváraním lokálnych vysvetlení, ktoré objasňujú ich výsledky. Medzi možné druhy ujmy patria:

- **Pridelenie**, napríklad uprednostňovanie jedného pohlavia alebo etnickej skupiny pred inou.
- **Kvalita služieb**. Ak model natrénujete na jednom konkrétnom scenári, hoci skutočnosť je oveľa zložitejšia, výsledkom bude nekvalitne fungujúca služba.
- **Stereotypizácia**. Pripisovanie vopred určených vlastností určitej skupine.
- **Očierňovanie**. Nespravodlivé kritizovanie a nálepkovanie niečoho alebo niekoho.
- **Nadmerné alebo nedostatočné zastúpenie**. Ide o to, že určitá skupina nie je zastúpená v určitom povolaní a každá služba či funkcia, ktorá to naďalej podporuje, prispieva k škodám.

### Panel Azure RAI
 
[Panel Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) je založený na nástrojoch s otvoreným zdrojovým kódom, ktoré vyvinuli popredné akademické inštitúcie a organizácie. Nástroje vrátane tých od Microsoftu pomáhajú dátovým vedcom a vývojárom umelej inteligencie lepšie porozumieť správaniu modelov a odhaliť a zmierniť nežiaduce problémy v modeloch umelej inteligencie.

- Zistite, ako používať jednotlivé komponenty, v [dokumentácii](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Pozrite si niektoré [ukážkové notebooky panela RAI](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) na ladenie ďalších scenárov zodpovednej umelej inteligencie v Azure Machine Learning. 
  
---
## 🚀 Výzva 
 
Aby sme hneď na začiatku zabránili vzniku štatistických skreslení alebo skreslení v údajoch, mali by sme: 

- zabezpečiť rozmanitosť pôvodu a pohľadov ľudí, ktorí pracujú na systémoch 
- investovať do súborov údajov, ktoré odrážajú rozmanitosť našej spoločnosti 
- vyvíjať lepšie metódy na odhaľovanie a nápravu skreslení, keď sa vyskytnú 

Zamyslite sa nad situáciami zo skutočného života, v ktorých je pri vytváraní a používaní modelov zjavná nespravodlivosť. Čo ďalšie by sme mali zvážiť? 

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/)
## Opakovanie a samoštúdium 
 
V tejto lekcii ste sa oboznámili s niektorými praktickými nástrojmi na začlenenie zodpovednej umelej inteligencie do strojového učenia.  

Pozrite si tento workshop a podrobnejšie sa oboznámte s témami: 

- Panel Responsible AI: komplexné riešenie na zavedenie zodpovednej umelej inteligencie do praxe od Besmiry Nushi a Mehrnoosh Sameki

[![Panel Responsible AI: komplexné riešenie na zavedenie zodpovednej umelej inteligencie do praxe](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Kliknutím na obrázok vyššie si pozrite video: Panel Responsible AI: komplexné riešenie na zavedenie zodpovednej umelej inteligencie do praxe od Besmiry Nushi a Mehrnoosh Sameki
 
Ďalšie informácie o zodpovednej umelej inteligencii a o tom, ako vytvárať dôveryhodnejšie modely, nájdete v týchto materiáloch: 

- Nástroje panela RAI od Microsoftu na ladenie modelov ML: [Zdroje o nástrojoch Responsible AI](https://aka.ms/rai-dashboard)

- Preskúmajte súpravu nástrojov Responsible AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centrum zdrojov RAI od Microsoftu: [Zdroje o Responsible AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Výskumná skupina FATE spoločnosti Microsoft: [FATE: spravodlivosť, zodpovednosť, transparentnosť a etika v umelej inteligencii – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Zadanie

[Preskúmajte panel RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->