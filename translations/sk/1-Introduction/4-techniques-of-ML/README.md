# Techniky strojového učenia

Proces vytvárania, používania a údržby modelov strojového učenia a údajov, ktoré využívajú, sa výrazne líši od mnohých iných pracovných postupov pri vývoji. V tejto lekcii si tento proces objasníme a predstavíme hlavné techniky, ktoré by ste mali poznať. Budete:

- Rozumieť procesom, ktoré sú základom strojového učenia, na vysokej úrovni.
- Skúmať základné pojmy, ako sú „modely“, „predikcie“ a „trénovacie údaje“.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Strojové učenie pre začiatočníkov – techniky strojového učenia](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátke video, ktoré vás prevedie touto lekciou.

## Úvod

Na vysokej úrovni sa proces tvorby (ML) modelov skladá z viacerých krokov:

1. **Rozhodnite sa, akú otázku položiť**. Väčšina procesov ML sa začína otázkou, na ktorú nemožno odpovedať jednoduchým podmieneným programom ani systémom založeným na pravidlách. Tieto otázky sa často týkajú predikcií založených na súbore údajov.
2. **Zhromaždite a pripravte údaje**. Aby ste mohli odpovedať na svoju otázku, potrebujete údaje. Od kvality a niekedy aj množstva údajov bude závisieť, ako dobre dokážete odpovedať na pôvodnú otázku. Dôležitou súčasťou tejto fázy je vizualizácia údajov. Patrí sem aj rozdelenie údajov na trénovaciu a testovaciu množinu, z ktorých vytvoríte model.
3. **Vyberte metódu trénovania**. V závislosti od otázky a povahy údajov si musíte vybrať, ako chcete model trénovať, aby čo najlepšie vystihoval vaše údaje a umožňoval na ich základe presné predikcie. Táto časť procesu ML si vyžaduje špecifické odborné znalosti a často aj značné množstvo experimentovania.
4. **Natrénujte model**. Pomocou trénovacích údajov budete rôznymi algoritmami trénovať model, aby rozpoznával vzory v údajoch. Model môže využívať interné váhy, ktoré možno upravovať tak, aby pri vytváraní lepšieho modelu uprednostňoval niektoré časti údajov pred inými.
5. **Vyhodnoťte model**. Použite údaje, ktoré model ešte nikdy nevidel (svoje testovacie údaje) zo zhromaždeného súboru a zistite, ako sa modelu darí.
6. **Ladenie parametrov**. Na základe výkonnosti modelu môžete proces zopakovať s použitím iných parametrov alebo premenných, ktoré riadia správanie algoritmov použitých na jeho trénovanie.
7. **Vykonajte predikciu**. Pomocou nových vstupov otestujte presnosť modelu.

## Akú otázku položiť

Počítače sú obzvlášť dobré v odhaľovaní skrytých vzorov v údajoch. Táto schopnosť je veľmi užitočná pre výskumníkov, ktorí skúmajú určitú oblasť a majú otázky, na ktoré nemožno ľahko odpovedať vytvorením systému pravidiel založeného na podmienkach. Dátový vedec by napríklad pri poistno-matematickej úlohe mohol vytvoriť vlastné pravidlá týkajúce sa úmrtnosti fajčiarov v porovnaní s nefajčiarmi.

Ak však do výpočtu zahrnieme mnoho ďalších premenných, model ML môže efektívnejšie predpovedať budúcu mieru úmrtnosti na základe predchádzajúcej zdravotnej anamnézy. Veselším príkladom môže byť predpovedanie počasia na apríl na konkrétnom mieste na základe údajov, ako sú zemepisná šírka a dĺžka, klimatické zmeny, vzdialenosť od oceánu, vzorce prúdenia tryskového prúdu a ďalšie.

✅ Tento [súbor snímok](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) o modeloch počasia ponúka historický pohľad na využívanie ML pri analýze počasia.  

## Úlohy pred vytvorením modelu

Pred vytvorením modelu musíte splniť niekoľko úloh. Ak chcete overiť svoju otázku a vytvoriť hypotézu založenú na predikciách modelu, musíte určiť a nakonfigurovať niekoľko prvkov.

### Údaje

Aby ste mohli s istotou odpovedať na svoju otázku, potrebujete dostatok údajov správneho typu. V tejto fáze musíte urobiť dve veci:

- **Zhromažďovanie údajov**. Pri zhromažďovaní údajov postupujte obozretne a majte na pamäti predchádzajúcu lekciu o spravodlivosti pri analýze údajov. Zistite, odkiaľ údaje pochádzajú, uvedomte si prípadné skreslenia a zaznamenajte ich pôvod.
- **Príprava údajov**. Príprava údajov pozostáva z viacerých krokov. Ak pochádzajú z rôznych zdrojov, možno ich budete musieť zlúčiť a normalizovať. Kvalitu a množstvo údajov môžete zlepšiť rôznymi metódami, napríklad prevodom reťazcov na čísla (ako to robíme v lekcii [Zhlukovanie](../../5-Clustering/1-Visualize/README.md)). Môžete tiež vytvoriť nové údaje na základe pôvodných údajov (ako to robíme v lekcii [Klasifikácia](../../4-Classification/1-Introduction/README.md)). Údaje môžete vyčistiť a upraviť (ako to urobíme pred lekciou [Webová aplikácia](../../3-Web-App/README.md) lekcia). V závislosti od použitých techník trénovania ich napokon možno budete musieť aj náhodne zoradiť a premiešať.

✅ Po zhromaždení a spracovaní údajov sa na chvíľu zastavte a zvážte, či ich štruktúra umožňuje riešiť zamýšľanú otázku. Možno zistíte, že sa údaje na danú úlohu nehodia, ako uvidíme v našich lekciách o [zhlukovaní](../../5-Clustering/1-Visualize/README.md) .!

### Príznaky a cieľ

Príznak [príznak](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) je merateľná vlastnosť vašich údajov. V mnohých súboroch údajov je vyjadrený názvom stĺpca, napríklad „dátum“, „veľkosť“ alebo „farba“. Premenná príznaku, zvyčajne označovaná ako `X` v kóde, predstavuje vstupnú premennú, ktorá sa použije na trénovanie modelu.

Cieľ je to, čo sa snažíte predpovedať. Cieľová premenná, zvyčajne označovaná ako `y` v kóde, predstavuje odpoveď na otázku, ktorú chcete položiť svojim údajom: aká **farba** tekvíc bude v decembri najlacnejšia? V San Franciscu, v ktorých štvrtiach budú najlepšie nehnuteľnosti z hľadiska **ceny**? Cieľ sa niekedy označuje aj ako atribút štítku.

### Výber premennej príznaku

🎓 **Výber príznakov a extrakcia príznakov** Ako zistíte, ktorú premennú si pri vytváraní modelu vybrať? Pravdepodobne budete vyberať príznaky alebo ich extrahovať, aby ste pre čo najvýkonnejší model zvolili správne premenné. Nie je to však to isté: „Extrakcia príznakov vytvára nové príznaky z funkcií pôvodných príznakov, zatiaľ čo výber príznakov vracia podmnožinu príznakov.“ ([zdroj](https://wikipedia.org/wiki/Feature_selection))

### Vizualizujte svoje údaje

Dôležitou súčasťou výbavy dátového vedca je schopnosť vizualizovať údaje pomocou výborných knižníc, ako sú Seaborn alebo MatPlotLib. Vizuálne znázornenie údajov vám môže pomôcť odhaliť skryté korelácie, ktoré môžete využiť. Vizualizácie vám tiež môžu pomôcť odhaliť skreslenie alebo nevyváženosť údajov (ako zistíme v lekcii [Klasifikácia](../../4-Classification/2-Classifiers-1/README.md)).

### Rozdeľte súbor údajov

Pred trénovaním musíte súbor údajov rozdeliť na dve alebo viac častí rôznej veľkosti, ktoré napriek tomu dobre reprezentujú údaje.

- **Trénovacia množina**. Táto časť súboru údajov sa použije na natrénovanie modelu. Tvorí väčšinu pôvodného súboru údajov.
- **Testovacia množina**. Testovacia množina je nezávislá skupina údajov, často získaná z pôvodných údajov, ktorú použijete na overenie výkonnosti vytvoreného modelu.
- **Validačná množina**. Validačná množina je menšia nezávislá skupina príkladov, ktorú použijete na ladenie hyperparametrov alebo architektúry modelu a na zlepšenie jeho kvality. V závislosti od veľkosti údajov a otázky, ktorú kladiete, možno nebudete musieť vytvárať túto tretiu množinu (ako uvádzame v lekcii [Predpovedanie časových radov](../../7-TimeSeries/1-Introduction/README.md)).

## Vytvorenie modelu

Pomocou trénovacích údajov je vaším cieľom vytvoriť model, teda štatistické znázornenie údajov, s použitím rôznych algoritmov a **natrénovať** ho. Trénovanie modelu znamená vystaviť ho údajom a umožniť mu vytvárať predpoklady o vzoroch, ktoré rozpozná, overí a prijme alebo odmietne.

### Vyberte metódu trénovania

V závislosti od otázky a povahy údajov si vyberiete spôsob trénovania modelu. Pri prechádzaní [dokumentáciou Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — ktorú v tomto kurze používame — môžete preskúmať mnoho spôsobov trénovania modelu. V závislosti od svojich skúseností možno budete musieť vyskúšať niekoľko rôznych metód, aby ste vytvorili čo najlepší model. Pravdepodobne budete postupovať tak, že dátoví vedci budú hodnotiť výkonnosť modelu pomocou údajov, ktoré ešte nevidel, kontrolovať presnosť, skreslenie a ďalšie problémy znižujúce kvalitu a vyberať najvhodnejšiu metódu trénovania pre danú úlohu.

### Natrénujte model

Keď máte pripravené trénovacie údaje, môžete ich „prispôsobiť“ a vytvoriť model. Všimnete si, že v mnohých knižniciach ML nájdete kód „model.fit“ – práve v tomto kroku zadáte premennú príznaku ako pole hodnôt (zvyčajne „X“) a cieľovú premennú (zvyčajne „y“).

### Vyhodnoťte model

Po dokončení procesu trénovania ((trénovanie veľkého modelu môže vyžadovať mnoho iterácií alebo „epoch“))budete môcť pomocou testovacích údajov vyhodnotiť kvalitu modelu a posúdiť jeho výkonnosť. Ide o podmnožinu pôvodných údajov, ktorú model predtým neanalyzoval. Môžete si zobraziť tabuľku s metrikami kvality modelu.

🎓 **Prispôsobenie modelu**

V kontexte strojového učenia sa prispôsobenie modelu vzťahuje na presnosť jeho základnej funkcie pri analýze neznámych údajov.

🎓 **Nedostatočné prispôsobenie** a **nadmerné prispôsobenie** sú bežné problémy, ktoré znižujú kvalitu modelu, pretože model sa údajom prispôsobí buď nedostatočne, alebo príliš dobre. V dôsledku toho sú jeho predikcie buď príliš tesne, alebo príliš voľne naviazané na trénovacie údaje. Model s nadmerným prispôsobením predpovedá trénovacie údaje až príliš dobre, pretože sa naučil aj ich detaily a šum. Model s nedostatočným prispôsobením nie je presný, pretože nedokáže správne analyzovať ani trénovacie údaje, ani údaje, ktoré ešte „nevidel“.

![model s nadmerným prispôsobením](../../../../translated_images/sk/overfitting.1c132d92bfd93cb6.webp)
> Infografiku vytvorila [Jen Looper](https://twitter.com/jenlooper)

## Ladenie parametrov

Po dokončení úvodného trénovania sledujte kvalitu modelu a zvážte jej zlepšenie úpravou jeho „hyperparametrov“. Viac informácií o tomto procese nájdete [v dokumentácii](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Predikcia

V tejto chvíli môžete použiť úplne nové údaje a otestovať presnosť modelu. V prostredí „aplikovaného“ ML, kde vytvárate webové aplikácie využívajúce model v produkcii, môže tento proces zahŕňať získavanie vstupov od používateľov (napríklad stlačenie tlačidla) na nastavenie premennej a jej odoslanie modelu na inferenciu alebo vyhodnotenie.

V týchto lekciách zistíte, ako pomocou týchto krokov pripravovať údaje, vytvárať a testovať modely, vyhodnocovať ich a vytvárať predikcie – a osvojíte si aj ďalšie zručnosti dátového vedca, keď budete pokračovať na ceste k tomu, aby ste sa stali ML inžinierom so znalosťami celého technologického zásobníka.

---

## 🚀Výzva

Nakreslite vývojový diagram znázorňujúci jednotlivé kroky práce odborníka na ML. Kde sa podľa vás práve nachádzate v tomto procese? S čím podľa vás budete mať ťažkosti? Čo sa vám zdá jednoduché?

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Opakovanie a samoštúdium

Vyhľadajte na internete rozhovory s dátovými vedcami, v ktorých hovoria o svojej každodennej práci. Tu je [jeden](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Zadanie

[Urobte rozhovor s dátovým vedcom](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->