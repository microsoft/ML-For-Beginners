# Techniky strojového učenia

Proces vytvárania, používania a údržby modelov strojového učenia a údajov, ktoré využívajú, sa veľmi líši od mnohých iných pracovných postupov pri vývoji. V tejto lekcii si tento proces objasníme a načrtneme hlavné techniky, ktoré by ste mali poznať. Budete:

- Rozumieť procesom, ktoré sú základom strojového učenia, na vysokej úrovni.
- Spoznávať základné koncepty, ako sú „modely“, „predikcie“ a „trénovacie údaje“.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![ML pre začiatočníkov – Techniky strojového učenia](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátke video, ktoré vás prevedie touto lekciou.

## Úvod

Na vysokej úrovni sa proces vytvárania modelov strojového učenia (ML) skladá z viacerých krokov:

1. **Rozhodnite sa, akú otázku položíte**. Väčšina procesov ML sa začína otázkou, na ktorú nemožno odpovedať jednoduchým podmieneným programom ani systémom založeným na pravidlách. Tieto otázky sa často týkajú predikcií založených na súbore údajov.
2. **Zhromaždite a pripravte údaje**. Na zodpovedanie otázky potrebujete údaje. Kvalita a niekedy aj množstvo vašich údajov určí, ako dobre dokážete odpovedať na pôvodnú otázku. Dôležitou súčasťou tejto fázy je vizualizácia údajov. Zahŕňa aj rozdelenie údajov na trénovaciu a testovaciu množinu, pomocou ktorých vytvoríte model.
3. **Vyberte metódu trénovania**. V závislosti od vašej otázky a povahy údajov si musíte vybrať, ako budete model trénovať, aby čo najlepšie zodpovedal vašim údajom a vytváral presné predikcie. Táto časť procesu ML si vyžaduje osobitné odborné znalosti a často aj značné množstvo experimentovania.
4. **Natrénujte model**. Pomocou trénovacích údajov natrénujete model rôznymi algoritmami, aby rozpoznával vzory v údajoch. Model môže využívať interné váhy, ktoré možno upravovať tak, aby pri vytváraní kvalitnejšieho modelu uprednostňoval niektoré časti údajov pred inými.
5. **Vyhodnoťte model**. Použijete údaje, ktoré model ešte nikdy nevidel (svoje testovacie údaje) zo zhromaždeného súboru, aby ste zistili, ako sa modelu darí.
6. **Ladenie parametrov**. Podľa výkonnosti modelu môžete proces zopakovať s rôznymi parametrami či premennými, ktoré riadia správanie algoritmov použitých na trénovanie modelu.
7. **Vykonajte predikciu**. Pomocou nových vstupov otestujte presnosť modelu.

## Akú otázku položiť

Počítače sú mimoriadne dobré v odhaľovaní skrytých vzorov v údajoch. Táto schopnosť je veľmi užitočná pre výskumníkov, ktorí majú otázky týkajúce sa určitej oblasti, na ktoré nemožno ľahko odpovedať vytvorením systému pravidiel založeného na podmienkach. Napríklad pri poistno-matematickej úlohe by vedec pracujúci s údajmi mohol vytvoriť vlastné pravidlá týkajúce sa úmrtnosti fajčiarov v porovnaní s nefajčiarmi.

Keď sa však do rovnice zahrnie mnoho ďalších premenných, model ML sa môže ukázať ako efektívnejší pri predikcii budúcej úmrtnosti na základe predchádzajúcej zdravotnej anamnézy. Veselším príkladom môže byť predpovedanie počasia na apríl v konkrétnej lokalite na základe údajov zahŕňajúcich zemepisnú šírku, zemepisnú dĺžku, klimatické zmeny, blízkosť oceánu, vzorce prúdenia v tryskovom prúdení a ďalšie údaje.

✅ Táto [prezentácia](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) o modeloch počasia ponúka historický pohľad na využívanie ML pri analýze počasia.  

## Úlohy pred vytvorením modelu

Pred začatím vytvárania modelu musíte dokončiť niekoľko úloh. Ak chcete otestovať svoju otázku a vytvoriť hypotézu založenú na predikciách modelu, musíte určiť a nastaviť niekoľko prvkov.

### Údaje

Aby ste dokázali na svoju otázku odpovedať s určitou mierou istoty, potrebujete dostatočné množstvo správneho typu údajov. V tejto fáze musíte urobiť dve veci:

- **Zhromažďovanie údajov**. Pri zhromažďovaní údajov postupujte opatrne a majte na pamäti predchádzajúcu lekciu o spravodlivosti pri analýze údajov. Berte do úvahy zdroje týchto údajov, ich prípadné vlastné skreslenia a zaznamenajte ich pôvod.
- **Príprava údajov**. Príprava údajov zahŕňa niekoľko krokov. Ak údaje pochádzajú z rôznych zdrojov, možno ich budete musieť zlúčiť a normalizovať. Kvalitu aj množstvo údajov môžete zlepšiť rôznymi metódami, napríklad prevodom reťazcov na čísla (ako to robíme v lekcii [Klastrovanie](../../5-Clustering/1-Visualize/README.md)). Môžete tiež vytvoriť nové údaje na základe pôvodných, (ako to robíme v lekcii [Klasifikácia](../../4-Classification/1-Introduction/README.md)). Údaje môžete vyčistiť a upraviť, (ako to urobíme pred lekciou [Webová aplikácia](../../3-Web-App/README.md) Lekcia). Nakoniec ich možno bude potrebné náhodne zoradiť a premiešať, v závislosti od použitých techník trénovania.

✅ Po zhromaždení a spracovaní údajov sa na chvíľu zastavte a zistite, či ich štruktúra umožňuje odpovedať na zamýšľanú otázku. Údaje nemusia byť pre danú úlohu vhodné, ako zistíme v našich lekciách o [klastrovaní](../../5-Clustering/1-Visualize/README.md) !!

### Príznaky a cieľová premenná

Príznak [je merateľná vlastnosť vašich údajov. V mnohých súboroch údajov je vyjadrený názvom stĺpca, napríklad „dátum“, „veľkosť“ alebo „farba“. Premenná príznaku, zvyčajne označovaná ako](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) v kóde, predstavuje vstupnú premennú, ktorá sa použije na natrénovanie modelu. `X` Cieľová premenná je veličina, ktorú sa snažíte predpovedať. Cieľová premenná, zvyčajne označovaná ako

v kóde, predstavuje odpoveď na otázku, ktorú sa snažíte položiť svojim údajom: v decembri, aké `y` farebné **tekvice budú najlacnejšie? V San Franciscu, v ktorých štvrtiach budú nehnuteľnosti s najlepšou** cenou **? Cieľová premenná sa niekedy označuje aj ako atribút štítka.**? Výber premennej príznaku

### Výber príznakov a extrakcia príznakov

🎓 **Ako zistíte, ktorú premennú vybrať pri vytváraní modelu? Pravdepodobne prejdete procesom výberu príznakov alebo ich extrakcie, aby ste zvolili správne premenné pre čo najvýkonnejší model. Nejde však o to isté: „Extrakcia príznakov vytvára nové príznaky z funkcií pôvodných príznakov, zatiaľ čo výber príznakov vráti ich podmnožinu.“** zdroj ([Vizualizácia údajov](https://wikipedia.org/wiki/Feature_selection))

### Dôležitou súčasťou výbavy vedca pracujúceho s údajmi je schopnosť vizualizovať ich pomocou viacerých výborných knižníc, ako sú Seaborn alebo MatPlotLib. Vizuálne znázornenie údajov vám môže pomôcť odhaliť skryté korelácie, ktoré môžete využiť. Vizualizácie vám môžu tiež pomôcť odhaliť skreslenie alebo nevyvážené údaje,

ako zistíme v lekcii (Klasifikácia [Rozdeľte súbor údajov](../../4-Classification/2-Classifiers-1/README.md)).

### Pred trénovaním musíte rozdeliť súbor údajov na dve alebo viac častí rôznej veľkosti, ktoré však stále dobre reprezentujú údaje.

Trénovacia množina

- **Táto časť súboru údajov sa použije na natrénovanie modelu. Tvorí väčšinu pôvodného súboru údajov.**. Testovacia množina
- **Testovacia množina je nezávislá skupina údajov, často získaná z pôvodných údajov, ktorú použijete na overenie výkonnosti vytvoreného modelu.**. Validačná množina
- **Validačná množina je menšia nezávislá skupina príkladov, ktorú použijete na ladenie hyperparametrov alebo architektúry modelu a na jeho zlepšenie. V závislosti od veľkosti vašich údajov a otázky, ktorú si kladiete, možno nebudete musieť vytvárať túto tretiu množinu,**. ako uvádzame v lekcii (Predpovedanie časových radov [Vytvorenie modelu](../../7-TimeSeries/1-Introduction/README.md)).

## Pomocou trénovacích údajov je vaším cieľom vytvoriť model alebo štatistickú reprezentáciu vašich údajov pomocou rôznych algoritmov a

natrénovať **ho. Pri trénovaní model pracuje s údajmi a vytvára si predpoklady o vnímaných vzoroch, ktoré objavuje, overuje a prijíma alebo odmieta.** Rozhodnite sa pre metódu trénovania

### V závislosti od vašej otázky a povahy údajov si vyberiete metódu trénovania. Prechádzaním

dokumentácie Scikit-learn [— ktorú používame v tomto kurze — môžete preskúmať mnoho spôsobov trénovania modelu. V závislosti od svojich skúseností možno budete musieť vyskúšať niekoľko rôznych metód, aby ste vytvorili čo najlepší model. Pravdepodobne prejdete procesom, v ktorom vedci pracujúci s údajmi vyhodnocujú výkonnosť modelu tak, že mu predkladajú neznáme údaje, kontrolujú presnosť, skreslenie a ďalšie problémy znižujúce kvalitu a vyberajú najvhodnejšiu metódu trénovania pre danú úlohu.](https://scikit-learn.org/stable/user_guide.html) Natrénujte model

### Keď máte k dispozícii trénovacie údaje, môžete ich „prispôsobiť“ a vytvoriť model. Všimnete si, že v mnohých knižniciach ML sa používa kód „model.fit“ – v tejto chvíli zadáte premennú príznaku ako pole hodnôt,

zvyčajne „X“, (a cieľovú premennú,) zvyčajne „y“. (Vyhodnoťte model).

### Po dokončení procesu trénovania

model môže vyžadovať mnoho iterácií, čiže „epoch“, (môžete pomocou testovacích údajov posúdiť jeho výkonnosť a vyhodnotiť kvalitu. Ide o podmnožinu pôvodných údajov, ktorú model predtým neanalyzoval. Môžete zobraziť tabuľku metrík týkajúcich sa kvality modelu.)Prispôsobenie modelu

🎓 **V kontexte strojového učenia sa prispôsobením modelu označuje presnosť jeho základnej funkcie pri analýze údajov, s ktorými sa predtým nestretol.**

Nedostatočné prispôsobenie

🎓 **a** nadmerné prispôsobenie **sú časté problémy, ktoré znižujú kvalitu modelu, pretože model sa prispôsobí buď nedostatočne, alebo príliš dobre. Model potom vytvára predikcie, ktoré sú buď príliš tesne, alebo príliš voľne naviazané na trénovacie údaje. Nadmerne prispôsobený model predikuje trénovacie údaje príliš dobre, pretože sa naučil až priveľa ich detailov a šumu. Nedostatočne prispôsobený model nie je presný, pretože nedokáže správne analyzovať ani trénovacie údaje, ani údaje, ktoré ešte „nevidel“.** model s nadmerným prispôsobením

![Infografika od](../../../../translated_images/sk/overfitting.1c132d92bfd93cb6.webp)
> Jen Looper [Ladenie parametrov](https://twitter.com/jenlooper)

## Po dokončení úvodného trénovania skontrolujte kvalitu modelu a zvážte jej zlepšenie úpravou jeho „hyperparametrov“. Viac informácií o tomto procese nájdete

v dokumentácii [Predikcia](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## V tejto chvíli môžete na otestovanie presnosti modelu použiť úplne nové údaje. V prostredí „aplikovaného“ ML, kde vytvárate webové prostriedky na používanie modelu v produkcii, môže tento proces zahŕňať získavanie vstupu od používateľa,

napríklad stlačenie tlačidla, (ktorým sa nastaví premenná a odošle modelu na odvodzovanie alebo vyhodnotenie.) V týchto lekciách zistíte, ako pomocou týchto krokov pripraviť údaje, vytvoriť a otestovať model, vyhodnotiť ho a vytvárať predikcie – a spoznáte aj ďalšie činnosti vedca pracujúceho s údajmi na svojej ceste k tomu, aby ste sa stali ML inžinierom so znalosťami celého technologického zásobníka.

🚀Výzva

---

## Nakreslite vývojový diagram znázorňujúci kroky, ktoré vykonáva odborník na ML. Kde sa podľa vás v tomto procese práve nachádzate? S čím podľa vás budete mať ťažkosti? Čo sa vám zdá jednoduché?

Kvíz po lekcii

## [Opakovanie a samostatné štúdium](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Vyhľadajte na internete rozhovory s vedcami pracujúcimi s údajmi, ktorí hovoria o svojej každodennej práci. Tu je

jeden [Zadanie](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Urobte rozhovor s vedcom pracujúcim s údajmi

[Interview a data scientist](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->