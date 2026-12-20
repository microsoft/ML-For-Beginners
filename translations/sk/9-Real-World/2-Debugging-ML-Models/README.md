# Doslov: Ladenie modelov v strojovom učení pomocou komponentov ovládacieho panela Responsible AI
 

## [Kvíz pred prednáškou](https://ff-quizzes.netlify.app/en/ml/)
 
## Úvod

Strojové učenie ovplyvňuje náš každodenný život. Umelá inteligencia si nachádza cestu do niektorých z najdôležitejších systémov, ktoré vplývajú na nás ako jednotlivcov aj na našu spoločnosť, od zdravotníctva, financií, vzdelávania až po zamestnanosť. Systémy a modely sa napríklad podieľajú na každodenných rozhodovacích úlohách, ako je diagnostika ochorení alebo odhaľovanie podvodov. Pokrok v oblasti umelej inteligencie a jej zrýchľujúce sa zavádzanie sa preto stretávajú s meniacimi sa spoločenskými očakávaniami a rastúcou reguláciou. Neustále vidíme oblasti, v ktorých systémy umelej inteligencie naďalej nesplňujú očakávania; prinášajú nové výzvy a vlády začínajú regulovať riešenia umelej inteligencie. Preto je dôležité tieto modely analyzovať, aby poskytovali spravodlivé, spoľahlivé, inkluzívne a transparentné výsledky, za ktoré možno niesť zodpovednosť.

V tomto učebnom programe sa pozrieme na praktické nástroje, pomocou ktorých možno posúdiť, či má model problémy z hľadiska zodpovednej umelej inteligencie. Tradičné techniky ladenia modelov strojového učenia sa zvyčajne opierajú o kvantitatívne výpočty, ako sú súhrnná presnosť alebo priemerná chyba. Predstavte si, čo sa môže stať, keď v údajoch použitých na vytvorenie modelov chýbajú určité demografické skupiny, napríklad podľa rasy, pohlavia, politického názoru či náboženstva, alebo sú v nich tieto skupiny neprimerane zastúpené. Čo ak sa výstup modelu interpretuje tak, že uprednostňuje niektorú demografickú skupinu? To môže viesť k nadmernému alebo nedostatočnému zastúpeniu skupín citlivých atribútov, čo spôsobuje problémy so spravodlivosťou, inkluzívnosťou alebo spoľahlivosťou modelu. Ďalším faktorom je, že modely strojového učenia sa považujú za čierne skrinky, čo sťažuje pochopenie a vysvetlenie toho, čo ovplyvňuje predikciu modelu. S takýmito výzvami sa stretávajú dátoví vedci a vývojári umelej inteligencie, keď nemajú k dispozícii dostatočné nástroje na ladenie a posudzovanie spravodlivosti či dôveryhodnosti modelu.

V tejto lekcii sa naučíte ladiť modely pomocou:

-	**Analýza chýb**: určiť, v ktorých častiach rozdelenia údajov má model vysokú mieru chýb.
-	**Prehľad modelu**: vykonať porovnávaciu analýzu rôznych skupín údajov a odhaliť rozdiely v metrikách výkonnosti modelu.
-	**Analýza údajov**: preskúmať, či nie sú niektoré časti údajov nadmerne alebo nedostatočne zastúpené, čo môže viesť k tomu, že model uprednostní jednu demografickú skupinu pred inou.
-	**Dôležitosť príznakov**: pochopiť, ktoré príznaky ovplyvňujú predikcie modelu na globálnej alebo lokálnej úrovni.

## Požiadavka

Ako prípravu si, prosím, preštudujte materiál [Nástroje Responsible AI pre vývojárov](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF o nástrojoch Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analýza chýb

Tradičné metriky výkonnosti modelu používané na meranie presnosti sa väčšinou počítajú na základe správnych a nesprávnych predikcií. Napríklad model s presnosťou 89 % a chybou 0,001 možno považovať za výkonný. Chyby často nie sú v podkladovom súbore údajov rozložené rovnomerne. Model môže dosahovať presnosť 89 %, no napriek tomu môžete zistiť, že v rôznych oblastiach údajov zlyháva v 42 % prípadov. Takéto vzorce zlyhaní v určitých skupinách údajov môžu viesť k problémom so spravodlivosťou alebo spoľahlivosťou. Je nevyhnutné porozumieť oblastiam, v ktorých model funguje dobre alebo zle. Oblasti údajov, v ktorých sa model často mýli, sa môžu ukázať ako dôležitá demografická skupina.  

![Analyzujte a ladte chyby modelu](../../../../translated_images/sk/ea-error-distribution.117452e1177c1dd8.webp)

Komponent Analýza chýb na ovládacom paneli RAI zobrazuje pomocou stromovej vizualizácie, ako sú zlyhania modelu rozložené v rôznych skupinách údajov. Pomáha identifikovať príznaky alebo oblasti, v ktorých je v súbore údajov vysoká miera chýb. Keď zistíte, odkiaľ pochádza väčšina nepresností modelu, môžete začať skúmať ich hlavnú príčinu. Môžete tiež vytvárať skupiny údajov, ktoré chcete analyzovať. Tieto skupiny pomáhajú pri ladení a určovaní, prečo model v jednej skupine funguje dobre, no v inej robí chyby.   

![Analýza chýb](../../../../translated_images/sk/ea-error-cohort.6886209ea5d438c4.webp)

Vizuálne indikátory v stromovej mape pomáhajú rýchlejšie nájsť problémové oblasti. Napríklad čím tmavší odtieň červenej má uzol stromu, tým vyššia je miera chýb.  

Ďalšou vizualizačnou funkciou je tepelná mapa. Používatelia pomocou nej môžu skúmať mieru chýb podľa jedného alebo dvoch príznakov a hľadať príčiny chýb modelu v celom súbore údajov alebo v jednotlivých skupinách.

![Tepelná mapa analýzy chýb](../../../../translated_images/sk/ea-heatmap.8d27185e28cee383.webp)

Analýzu chýb použite, keď potrebujete:

* Dôkladne porozumieť tomu, ako sú zlyhania modelu rozložené v súbore údajov a naprieč viacerými vstupnými a príznakovými dimenziami.
* Rozložiť súhrnné metriky výkonnosti a automaticky odhaliť skupiny s chybami, aby ste mohli cielene naplánovať ich zmiernenie.

## Prehľad modelu

Vyhodnotenie výkonnosti modelu strojového učenia si vyžaduje celostné pochopenie jeho správania. To možno dosiahnuť posúdením viacerých metrík, napríklad miery chýb, presnosti, úplnosti, precíznosti alebo MAE (stredná absolútna chyba) a odhalením rozdielov medzi metrikami výkonnosti. Jedna metrika môže vyzerať výborne, no nepresnosti sa môžu prejaviť v inej metrike. Porovnávanie metrík naprieč celým súborom údajov alebo jednotlivými skupinami navyše pomáha objasniť, kde model funguje dobre a kde nie. Je to dôležité najmä pri hodnotení výkonnosti modelu v skupinách s citlivými a bez citlivých príznakov (napr. rasa, pohlavie alebo vek pacienta) a pri odhaľovaní možnej nespravodlivosti modelu. Napríklad zistenie, že model robí viac chýb v skupine s citlivými príznakmi, môže poukazovať na možnú nespravodlivosť modelu.

Komponent Prehľad modelu na ovládacom paneli RAI pomáha analyzovať nielen metriky výkonnosti zastúpenia údajov v skupine, ale používateľom umožňuje aj porovnávať správanie modelu v rôznych skupinách.

![Skupiny údajov – prehľad modelu na ovládacom paneli RAI](../../../../translated_images/sk/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Funkcia analýzy podľa príznakov umožňuje používateľom zúžiť výber na podskupiny údajov v rámci konkrétneho príznaku a identifikovať anomálie na podrobnej úrovni. Ovládací panel napríklad dokáže automaticky vytvárať skupiny podľa príznaku vybraného používateľom (napr. *"time_in_hospital < 3"* alebo *"time_in_hospital >= 7"*). Používateľ tak môže oddeliť konkrétny príznak od väčšej skupiny údajov a zistiť, či významne prispieva k chybným výsledkom modelu.

![Skupiny podľa príznakov – prehľad modelu na ovládacom paneli RAI](../../../../translated_images/sk/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponent Prehľad modelu podporuje dva typy metrík rozdielov:

**Rozdiely vo výkonnosti modelu**: Tieto metriky počítajú rozdiel (odchýlku) hodnôt vybranej metriky výkonnosti medzi podskupinami údajov. Tu je niekoľko príkladov:

* Rozdiel v miere presnosti
* Rozdiel v miere chýb
* Rozdiel v precíznosti
* Rozdiel v úplnosti
* Rozdiel v strednej absolútnej chybe (MAE)

**Rozdiel v miere výberu**: Táto metrika vyjadruje rozdiel v miere výberu (priaznivej predikcie) medzi podskupinami. Príkladom je rozdiel v miere schválenia úverov. Miera výberu označuje podiel dátových bodov v každej triede klasifikovaných ako 1 (pri binárnej klasifikácii) alebo rozdelenie hodnôt predikcie (pri regresii).

## Analýza údajov

> „Ak budete údaje dostatočne dlho mučiť, priznajú sa k čomukoľvek.“ – Ronald Coase

Toto tvrdenie znie prehnane, no je pravda, že s údajmi možno manipulovať tak, aby podporovali akýkoľvek záver. Niekedy môže k takejto manipulácii dôjsť neúmyselne. Všetci máme svoje predsudky a často je ťažké uvedomiť si, kedy ich do údajov vnášame. Zabezpečenie spravodlivosti v umelej inteligencii a strojovom učení zostáva zložitou výzvou. 

Údaje predstavujú veľké slepé miesto tradičných metrík výkonnosti modelu. Model môže dosahovať vysokú presnosť, no tá nemusí vždy odrážať skryté skreslenie údajov v súbore. Ak napríklad v súbore údajov o zamestnancoch zastáva výkonné pozície vo firme 27 % žien a 73 % mužov, model umelej inteligencie na cielenie pracovnej reklamy trénovaný na týchto údajoch môže reklamu na vyššie pracovné pozície zobrazovať prevažne mužskému publiku. Táto nerovnováha v údajoch skreslila predikciu modelu v prospech jedného pohlavia. Ide o problém spravodlivosti, keďže model umelej inteligencie vykazuje rodové skreslenie.  

Komponent Analýza údajov na ovládacom paneli RAI pomáha identifikovať oblasti, v ktorých sú niektoré skupiny v súbore údajov nadmerne alebo nedostatočne zastúpené. Používateľom pomáha určiť hlavnú príčinu chýb a problémov so spravodlivosťou spôsobených nerovnováhou údajov alebo nedostatočným zastúpením určitej skupiny. Používatelia tak môžu vizualizovať súbory údajov podľa predikovaných a skutočných výsledkov, skupín chýb a konkrétnnych príznakov. Niekedy môže odhalenie nedostatočne zastúpenej skupiny ukázať aj to, že sa model nedokáže dobre učiť, čo vedie k vysokej miere nepresností. Skreslené údaje v modeli nepredstavujú len problém spravodlivosti, ale poukazujú aj na to, že model nie je inkluzívny ani spoľahlivý.

![Komponent Analýza údajov na ovládacom paneli RAI](../../../../translated_images/sk/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Analýzu údajov použite, keď potrebujete:

* Preskúmať štatistiky súboru údajov pomocou rôznych filtrov, ktoré rozdelia údaje podľa rozličných dimenzií (známych aj ako skupiny).
* Pochopiť rozloženie súboru údajov v rôznych skupinách a skupinách príznakov.
* Zistiť, či vaše zistenia týkajúce sa spravodlivosti, analýzy chýb a príčinnej súvislosti (odvodené z iných komponentov ovládacieho panela) vyplývajú z rozloženia údajov v súbore.
* Rozhodnúť, v ktorých oblastiach zhromaždiť viac údajov na zmiernenie chýb spôsobených problémami so zastúpením, šumom v označeniach, šumom v príznakoch, skreslením označení a podobnými faktormi.

## Interpretovateľnosť modelu

Modely strojového učenia bývajú čiernymi skrinkami. Pochopiť, ktoré kľúčové príznaky údajov ovplyvňujú predikciu modelu, môže byť náročné. Je dôležité transparentne vysvetliť, prečo model vytvára určitú predikciu. Ak napríklad systém umelej inteligencie predpovedá, že diabetickému pacientovi hrozí opätovná hospitalizácia do 30 dní, mal by vedieť poskytnúť podklady, ktoré k predikcii viedli. Takéto ukazovatele založené na podkladoch zvyšujú transparentnosť a pomáhajú lekárom či nemocniciam prijímať informované rozhodnutia. Možnosť vysvetliť, prečo model vytvoril predikciu pre konkrétneho pacienta, navyše umožňuje niesť zodpovednosť v súlade so zdravotníckymi predpismi. Pri používaní modelov strojového učenia spôsobom, ktorý ovplyvňuje životy ľudí, je zásadné pochopiť a vysvetliť, čo ovplyvňuje správanie modelu. Vysvetliteľnosť a interpretovateľnosť modelu pomáhajú odpovedať na otázky v situáciách, ako sú:

* Ladenie modelu: Prečo môj model urobil túto chybu? Ako môžem model zlepšiť?
* Spolupráca človeka a umelej inteligencie: Ako môžem pochopiť rozhodnutia modelu a dôverovať im?
* Súlad s predpismi: Spĺňa môj model zákonné požiadavky?

Komponent Dôležitosť príznakov na ovládacom paneli RAI vám pomáha ladiť model a komplexne pochopiť, ako vytvára predikcie. Je tiež užitočným nástrojom pre odborníkov na strojové učenie a osoby s rozhodovacou právomocou, ktoré potrebujú vysvetliť a doložiť, ako príznaky ovplyvňujú správanie modelu, aby sa zabezpečil súlad s predpismi. Používatelia potom môžu preskúmať globálne aj lokálne vysvetlenia a overiť, ktoré príznaky ovplyvňujú predikciu modelu. Globálne vysvetlenia uvádzajú hlavné príznaky, ktoré ovplyvnili celkovú predikciu modelu. Lokálne vysvetlenia zobrazujú príznaky, ktoré viedli k predikcii modelu v konkrétnom prípade. Možnosť vyhodnocovať lokálne vysvetlenia je užitočná aj pri ladení alebo audite konkrétneho prípadu, aby bolo možné lepšie pochopiť a interpretovať, prečo model vytvoril správnu alebo nesprávnu predikciu. 

![Komponent Dôležitosť príznakov na ovládacom paneli RAI](../../../../translated_images/sk/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globálne vysvetlenia: Ktoré príznaky napríklad ovplyvňujú celkové správanie modelu predpovedajúceho opätovnú hospitalizáciu pacientov s cukrovkou?
* Lokálne vysvetlenia: Prečo sa napríklad predpokladalo, že pacient s cukrovkou starší ako 60 rokov, ktorý bol už predtým hospitalizovaný, bude alebo nebude do 30 dní opätovne hospitalizovaný?

Pri ladení a skúmaní výkonnosti modelu v rôznych skupinách ukazuje Dôležitosť príznakov, do akej miery príznak ovplyvňuje jednotlivé skupiny. Pomáha odhaľovať anomálie pri porovnávaní toho, ako silno príznak prispieva k chybným predikciám modelu. Komponent Dôležitosť príznakov dokáže ukázať, ktoré hodnoty príznaku pozitívne alebo negatívne ovplyvnili výsledok modelu. Ak napríklad model vytvoril nesprávnu predikciu, komponent umožňuje podrobne preskúmať a určiť, ktoré príznaky alebo ich hodnoty k nej viedli. Táto úroveň podrobností pomáha nielen pri ladení, ale zabezpečuje aj transparentnosť a zodpovednosť pri auditoch. Komponent napokon môže pomôcť identifikovať problémy so spravodlivosťou. Ak napríklad citlivý príznak, ako je etnický pôvod alebo pohlavie, výrazne ovplyvňuje predikciu modelu, môže to signalizovať rasové alebo rodové skreslenie modelu.

![Dôležitosť príznakov](../../../../translated_images/sk/9-features-influence.3ead3d3f68a84029.webp)

Interpretovateľnosť použite, keď potrebujete:

* Zistiť, nakoľko sú predikcie systému umelej inteligencie dôveryhodné, a to pochopením toho, ktoré príznaky sú pri ich tvorbe najdôležitejšie.
* Ladiť model tak, že ho najprv pochopíte a overíte, či používa zmysluplné príznaky, alebo sa spolieha iba na falošné korelácie.
* Odhaľovať možné zdroje nespravodlivosti a zistiť, či model zakladá predikcie na citlivých príznakoch alebo na príznakoch, ktoré s nimi úzko súvisia.
* Budovať dôveru používateľov v rozhodnutia modelu vytváraním lokálnych vysvetlení, ktoré objasňujú ich výsledky.
* Dokončiť regulačný audit systému umelej inteligencie a overiť modely aj monitorovať vplyv rozhodnutí modelu na ľudí.

## Záver

Všetky komponenty ovládacieho panela RAI sú praktické nástroje, ktoré vám pomáhajú vytvárať modely strojového učenia, ktoré sú pre spoločnosť menej škodlivé a dôveryhodnejšie. Prispievajú k predchádzaniu ohrozeniu ľudských práv, diskriminácii alebo vylučovaniu určitých skupín z príležitostí a riziku fyzickej či psychickej ujmy. Pomáhajú tiež budovať dôveru v rozhodnutia modelu vytváraním lokálnych vysvetlení, ktoré objasňujú ich výsledky. Medzi možné druhy ujmy patria:

- **Pridelenie**, ak sa napríklad uprednostňuje jedno pohlavie alebo etnická skupina pred inou.
- **Kvalita služieb**. Ak model trénujete na jednom konkrétnom scenári, no skutočnosť je oveľa zložitejšia, výsledkom sú nekvalitné služby.
- **Stereotypizácia**. Pripisovanie vopred stanovených vlastností určitej skupine.
- **Znevažovanie**. Nespravodlivé kritizovanie a označovanie niečoho alebo niekoho.
- **Nadmerné alebo nedostatočné zastúpenie**. Ide o to, že určitá skupina nie je zastúpená v určitom povolaní a každá služba či funkcia, ktorá to naďalej podporuje, prispieva k škodám.

### Azure RAI dashboard
 
[Azure RAI dashboard](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) je založený na open-source nástrojoch vyvinutých poprednými akademickými inštitúciami a organizáciami vrátane Microsoftu, ktoré pomáhajú dátovým vedcom a vývojárom AI lepšie porozumieť správaniu modelov a odhaľovať a zmierňovať nežiaduce problémy v modeloch AI.

- Zistite, ako používať jednotlivé komponenty v [dokumentácii k panelu RAI.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Pozrite si niekoľko [ukážkových zápisníkov panela RAI](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) na ladenie ďalších scenárov zodpovednej AI v Azure Machine Learning. 
  
---
## 🚀 Výzva 
 
Aby sme hneď na začiatku zabránili vzniku štatistických alebo dátových skreslení, mali by sme: 

- zabezpečiť rozmanité zázemie a názory ľudí pracujúcich na systémoch 
- investovať do súborov údajov, ktoré odrážajú rozmanitosť našej spoločnosti 
- vyvíjať lepšie metódy na zisťovanie a nápravu skreslení, keď sa vyskytnú 

Zamyslite sa nad skutočnými situáciami, v ktorých sa pri vytváraní a používaní modelov prejavuje nespravodlivosť. Čo ďalšie by sme mali zvážiť? 

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/)
## Opakovanie a samoštúdium 
 
V tejto lekcii ste sa oboznámili s niektorými praktickými nástrojmi na začlenenie zodpovednej AI do strojového učenia.  

Pozrite si tento workshop a podrobnejšie sa oboznámte s témami: 

- Panel zodpovednej AI: komplexné riešenie na zavádzanie zodpovednej AI do praxe od Besmiry Nushi a Mehrnoosh Sameki

[![Panel zodpovednej AI: komplexné riešenie na zavádzanie zodpovednej AI do praxe](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Kliknutím na obrázok vyššie si pozrite video: Panel zodpovednej AI: komplexné riešenie na zavádzanie zodpovednej AI do praxe od Besmiry Nushi a Mehrnoosh Sameki
 
Viac informácií o zodpovednej AI a o tom, ako vytvárať dôveryhodnejšie modely, nájdete v týchto materiáloch: 

- Nástroje panela RAI od Microsoftu na ladenie modelov ML: [Zdroje o nástrojoch zodpovednej AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Preskúmajte súpravu nástrojov zodpovednej AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centrum zdrojov RAI od Microsoftu: [Zdroje o zodpovednej AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Výskumná skupina FATE spoločnosti Microsoft: [FATE: Spravodlivosť, zodpovednosť, transparentnosť a etika v AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Zadanie

[Preskúmajte panel RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->