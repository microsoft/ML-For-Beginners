# Kontrola stavu repozitára

Dátum kontroly: **9. decembra 2026**. Pôvodný základný stav: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Neskoršie opravy a overenia kandidátskych zmien sa vykonali vo vetvách identifikovaných nižšie; toto **nie je** jednotná čistá certifikácia všetkých kurzov po opravách.

Kontrola sa riadila `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`a `TROUBLESHOOTING.md`. Riedky checkout nezahŕňal vygenerované súbory `translations/` a `translated_images/`. Opravy sa týkajú iba anglických zdrojov; vygenerované preklady učebných materiálov sa musia znova synchronizovať cez Co-op Translator. Existujúci autori, poďakovania, licencie a zástupné symboly cvičení pre študentov zostali zachované.

## 1. Zhrnutie

**Celkový stav: 5/10, predbežne.** Ide o úsudok správcu, nie o štatistické skóre kvality. Spúšťanie, technická presnosť, odkazy, bezpečnostné overenie a automatizácia údržby dostávajú hodnotenie 1/2: boli overené podstatné zlepšenia, ale žiadna z týchto oblastí nie je úplne vyriešená. Skóre sa nesmie chápať ako schválenie vydania.

Počiatočný záznam spúšťania obsahuje **51 notebookov: 20 prešlo, 22 zlyhalo a 9 bolo zablokovaných, pretože nebolo k dispozícii R**. Z 42 notebookov Python sa 20 spočiatku dokončilo; prázdne cvičenia sú zahrnuté v týchto hrubých počtoch. Následné cielené opakované spustenia overili opravené riešenia, obnovenú štruktúru štartovacích súborov, skutočné predikcie Flask, inferenciu ONNX, kvízovú aplikáciu a navigáciu Docsify. Úspešný prázdny štartovací súbor je iba kontrolou syntaktického analyzátora/pri spustení, nie dokončením jeho lekcie.

Bolo otvorených deväť cielených PR s opravami. GitHub následne oznámil, že všetkých deväť bolo zlúčených; k zlúčeniam došlo mimo príkazov na zlúčenie v tejto relácii. Všetkých 25 predtým otvorených PR dostalo kontroly s ochranou proti zmene hlavnej vetvy; dve kontroly spúšťania boli aktualizované po dokončení ich dlhých behov. Sedem pôvodných issues zostáva otvorených a nižšie sú uvedené ich stavy a návrhy komentárov.

### 10 hlavných zostávajúcich rizík a rozhodnutí

1. **Únik údajov pri vyhodnocovaní:** údaje na klasifikáciu sa prevzorkujú pred rozdelením na tréningovú/a testovaciu množinu v pôvodnom zdroji. #1069 obsahuje podstatnú opravu; kombinované overenie v Pythone s #1070 prešlo, ale stále vyžaduje kontrolu správcu.
2. **Nedostatočná kvalifikácia naprieč jazykmi:** deväť notebookov R a deväť zdrojových súborov Rmd nebolo spustených ani/vykreslených. Kompatibilitu balíkov R a HTML vygenerované pomocou R nemožno certifikovať na základe behov v Pythone.
3. **Zastaralé rozhrania API posilňovacieho učenia:** #Riešenie v 1087 s Gymnasium sa spustí, ale migrácia zostáva existujúcim funkčným PR, ktoré vyžaduje kontrolu. Jeden stochastický beh dosiahol priemerne odmenu 190.17; nepreukázal, že úloha CartPole-v1 bola vyriešená.
4. **Nevyriešený bezpečnostný backlog:** v základnom stave bolo 26 upozornení Dependabot a 60 upozornení skenovania kódu. Čisté lokálne audity vybraných prostredí tieto upozornenia neuzatvárajú ani nepotvrdzujú bezpečnosť celého repozitára.
5. **Vygenerované HTML R:** 57 upozornení skenovania kódu sa týka vygenerovaného HTML R/a obsahu dodávateľa. Znova ho vygenerujte s podporovaným nástrojovým reťazcom R a zopakujte skenovanie; neupravujte ručne pribalené/minifikované knižnice.
6. **Požiadavky na externé údaje:** riešenia recenzií hotelov vyžadujú samostatne získanú množinu údajov Kaggle a odvodené súbory. Neboli obídené žiadne požiadavky na autentifikáciu, licencovanie ani sťahovanie množiny údajov.
7. **Sémantika ARIMA:** hodinová/kompatibilita tenzorov je opravená, ale horizont v README/a opravy osí v #1072 zostávajú samostatným rozhodnutím pri kontrole. Nezlučujte tabuľku s dodatočným cieľom v #1065.
8. **Zostávajúci dlh v odkazoch:** 29 jedinečných externých cieľov spočiatku vrátilo stav 404/alebo 410 a 32 sa nepodarilo overiť. Jedenásť zrušených koncových bodov kvízov R bolo nahradených, ale úplné preverenie odkazov sa na jednej konečnej kombinovanej revízii nezopakovalo.
9. **Neúplné automatizované kontroly:** aktuálne pracovné postupy zostavovania nekvalifikujú pri každom PR všetky riešenia v Pythone/a R, požiadavky na množiny údajov ani odkazy. Automatické zlučovanie repozitára je vypnuté; nebolo obídené.
10. **Pôvod vydania stále používa šablónové artefakty:** prepojenie výstupu SLSA je opravené, ale pracovný postup stále vytvára zástupné artefakty. Správca musí vybrať skutočné artefakty vydania alebo nepoužívanú šablónu odstrániť.

### Prostredie a pokrytie

| Oblasť | Nameraný výsledok |
|---|---|
| Python | Izolované prostredie Python 3.11.14; zdrojový kód spúšťaný v dočasných kópiách |
| Testované základné technológie | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Ďalšie testované behové prostredia | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| Kontajner / R | `Rscript` nie je k dispozícii; linuxový modul Dockeru nie je dostupný. Netvrdíme, že zostavenie s R 4.x alebo devcontainerom bolo overené |
| Integrita kvízov | 52 anglických ID kvízov, 156 otázok, presne jeden kľúč odpovedí na každú otázku |
| Súpis odkazov | 1 409 výskytov extrahovaných odkazov; 570 jedinečných externých URL: 509 úspešných, 29 HTTP 404/410, 32 zablokovaných/neoverené; štyri skutočne chýbajúce interné ciele |
| Docsify | Vykreslená verzia 4.13.1; bočný panel koreňovej stránky mal 19 odkazov; navigácia lekcie nástrojov regresie sa vykreslila s 15 odkazmi v bočnom paneli a ID kvízov 9/10 |
| Kontrola obsahu | Cielená technická kontrola zlyhaní, rozhraní API, poradia vyhodnocovania, sémantiky prognóz a kvízov; nejde o úplné nezávislé overenie každého tvrdenia v texte, grafu ani uvedenia autorstva |

Závislosti/inventár importov zahŕňa pomocné nástroje a bunky notebookov Python, súbor manifestu požiadaviek Python, oba manifesty npm/a uzamykacie súbory, ako aj deklarácie knižníc R. Nižšie uvedené počty a zastarané rozhrania API sú spoľahlivejšie než predpoklad, že každá deklarovaná závislosť je samostatne pripnutá na verziu alebo otestovaná.

## 2. Výsledky podľa jednotlivých lekcií

Tabuľka rozlišuje spustené riešenie od štartovacieho súboru obsahujúceho cvičenia. **R zablokované** znamená, že nebol kvalifikovaný ani notebook R, ani príslušný súbor Rmd. **N/A** znamená, že v danej lekcii nie je príslušný notebook, nie že jej text bol nezávisle certifikovaný.

Stĺpec nefunkčných odkazov počíta jedinečné externé ciele, ktoré v pôvodnom stave vrátili stav 404/alebo 410, v rámci stromu danej lekcie. Nula nevylučuje zablokované požiadavky, obsah typu soft 404, všeobecné odkazy na domovskú stránku kvízu ani chýbajúce interné ciele. Všetkých 26 posudzovaných dvojíc anglických súborov README a kvízov bolo opravených a skontrolovaných podľa aktuálnych názvov v #1097.

| Lekcia | Spustenia (Python/R) | Problémy s presnosťou / Obmedzenia | Zastarané rozhrania API | Nefunkčné odkazy, základný stav | Akcia |
|---|---|---|---|---:|---|
| 1. Úvod do ML | N/A / N/A | Tri kvízové koncepty si vyžadovali presnejšie formulácie; netvrdí sa, že celé ML napodobňuje mozog | Pri cielenej kontrole textu sa nezistili žiadne | 0 | #1104 mení štyri anglické reťazce kvízu |
| 2. História ML | N/A / N/A | Pri cielenej kontrole sa nezistila technická chyba; historické tvrdenia sa neoverili vyčerpávajúcim spôsobom podľa pôvodných zdrojov | N/A | 0 | Odkazy kvízov opravené; ponechať následnú kontrolu obsahu |
| 3. Férovosť | N/A / N/A | Náhrady zdrojov o zodpovednej AI boli nezávisle vyriešené | Ciele zrušených zdrojov | 0 | #1046 skontrolované; automatické zlučovanie zamietnuté podľa pravidiel repozitára |
| 4. Techniky ML | N/A / N/A | Cielená kontrola nezistila chybu; nejde o úplnú certifikáciu presnosti | N/A | 0 | Odkazy kvízov opravené |
| 5. Nástroje regresie | Riešenie prešlo; obnovená kontrola štartovacieho súboru prešla / R zablokované | Prázdny štartovací súbor musí zostať cvičením, nie skopírovaným riešením | Žiadne problémy blokujúce riešenie v Pythone | 1 | #1096 zlúčené; overenie v R je stále potrebné |
| 6. Regresné údaje | Štartovací súbor Python/riešenie prešlo / R zablokované | Nezistila sa žiadna nová chyba pri spúšťaní | Nenašlo sa žiadne blokujúce rozhranie API Python | 0 | Zachovať rozdiel medzi výstupom riešenia a cvičením pre začiatočníkov |
| 7. Lineárna / polynomiálna regresia | Python prešiel / R zablokované | Navrhovaná náhrada v #1057 odkazuje na časť o logaritmickej transformácii | Odkaz na zdroj, nie na rozhranie API modelu | 3 | Návrh na vloženie odkazu na polynomiálnu kotvu do textu; #1048 sa týka viacerých odkazov R/a obrázkov |
| 8. Logistická regresia | Python prešiel / R zablokované | Nezistila sa žiadna nová chyba pri spúšťaní | Odstránený cieľ dokumentácie pandas treba nahradiť vhodne zodpovedajúcim odkazom | 1 | Zachovať sémantiku modelu; dokončiť overenie odkazov/v R |
| 9. Webová aplikácia UFO | Riešenie prešlo; kontrola štartovacieho súboru prešla / N/A | Skutočná predikcia/testy poradia prvkov boli úspešné po opravách/overenia; bez tvrdenia o presnosti | V nezmenenom tréningovom notebooku zostávajú upozornenia | 0 | #1096 a #1100 zlúčené |
| 10. Úvod do klasifikácie | Riešenie prešlo; opätovne spustené aj s kandidátskymi opravami / R zablokované | SMOTE sa musí použiť až po rozdelení pôvodných údajov; starý vyvážený súbor CSV treba znova vygenerovať | Oprava poradia vyhodnocovania, nielen syntaxe | 2 | #1069 skontrolované; štyri kombinované spustenia riešenia v Pythone prešli |
| 11. Prvé klasifikátory | Základný stav zlyhal; kandidátske riešenie prešlo / R zablokované | Zachovať výslovný zámer OvR a odstrániť zastaraný argument | Odstránené `multi_class` | 3 | #1070 + #Kombinovaný beh 1069 prešiel; nejde o nezávislé CI hlavičky PR |
| 12. Ďalšie klasifikátory | Riešenie prešlo; opätovný beh kandidátskej verzie prešiel / R zablokované | Preberá problém s poradím vyhodnocovania/údajov klasifikácie | Nezistilo sa žiadne samostatné blokujúce rozhranie API | 2 | #1069; R a zdrojové odkazy ešte treba kvalifikovať |
| 13. Aplikovaná klasifikácia | Riešenie prešlo; natívna inferencia ONNX aj inferencia v prehliadači prešli / N/A | Rovnaký problém s únikom údajov; kontrolné spustenie inferencie neoveruje presnosť | Existujúci modul CDN prehliadača tiež načítal model | 0 | #1069 skontrolované; vektor so sójovou omáčkou vytvoril výstup `japanese` v oboch behových prostrediach |
| 14. Vizualizácia zhlukovania | Základný stav zlyhal; úplné opravené riešenie prešlo / R zablokované | Výpočet korelácie obmedziť na číselné príznaky | `corr` zmiešané typy; seaborn `FacetGrid(size=...)` | 3 | #1098 zlúčené; číselné/invarianty grafu prešli |
| 15. K-means | Základný stav zlyhal; úplné opravené riešenie prešlo / R zablokované | Testovací notebook nesprávne klasifikuje spojitý cieľ; zámerne nebol prepracovaný | Pozičné argumenty seaborn `lineplot`; bunka s textom označená ako Python | 2 | #1098 zlúčené; kontroly metódy lakťa/a zhlukov prešli; pri testovacom notebooku treba rozhodnúť o modelovaní |
| 16. Úvod do NLP | N/A / N/A | Okrem balíkov Python treba nainštalovať aj zdroje NLTK | Korpusové/požiadavky na zdroje | 0 | Inštaláciu balíka nepovažujte za inštaláciu korpusu |
| 17. Úlohy NLP | N/A / N/A | Pri príkladoch obsahujúcich iba text sa netvrdí, že boli spustené | Zrušený externý cieľ/zdroja korpusu | 1 | Vybrať vhodnú náhradu zdroja |
| 18. Preklad / sentimentu | V základnom stave chýbal lokálny text; všetkých šesť buniek riešenia neskôr prešlo po splnení požiadaviek / N/A | Kniha vo verejnej doméne + `punkt_tab` bolo potrebné; náhradná prekladateľská služba vrátila obmedzenie počtu požiadaviek | Odstránené `TextBlob.translate()` z textu | 0 | #1071/#1062 skontrolované; schválenie závislosti sa súkromne nevyriešilo |
| 19. Recenzie hotelov 1 | Kontrola štartovacieho súboru prešla; riešenie zablokovala požiadavka na údaje / N/A | Vyžaduje sa množina údajov Kaggle; úplné riešenie nebolo kvalifikované | Okrem blokovania údajmi nemožno vyvodiť záver o rozhraní API | 0 | #1096 zlúčené; získať povolenú množinu údajov a zopakovať spustenie |
| 20. Recenzie hotelov 2 | Kontrola štartovacieho súboru prešla; tri riešenia zablokovali požiadavky na údaje / N/A | Zdrojové/sú potrebné filtrované údaje hotelov; presnosť výstupu nebola overená | Okrem blokovania údajmi nemožno vyvodiť záver o rozhraní API | 0 | #1096 zlúčené; po povolenej príprave údajov spustite všetky fázy |
| 21. Úvod do časových radov | Základný stav zlyhal; úplné opravené riešenie prešlo za 46.25 s / N/A | Overilo sa zachovanie presne 26 304 riadkov vstupu | Veľké písmeno v označení hodinovej frekvencie | 0 | #1101 zlúčené; pokryté sú všetky kópie pomocného nástroja |
| 22. ARIMA | Základný stav zlyhal; úplné riešenie kompatibility prešlo za 581.67 s / N/A | Horizont/v texte/problém s osami zostáva samostatný; nahlásená hodnota MAPE závisí od konkrétneho behu | `H` frekvencia, odstránená `as_matrix` | 0 | #1101 zlúčené; #1072 skontrolované, #1065 vyžadovalo zmeny |
| 23. SVR | Základný stav zlyhal; riešenie prešlo za 45.81 s / N/A | Pracovný notebook sa zámerne končí pri `x_train, y_train = None`; nejde o chybu dokončeného riešenia | Odstránené `as_matrix`, predvolené hodinové nastavenia | 0 | #1101 zlúčené; upozornenie na názvy príznakov zostáva |
| 24. Q-learning | Základný stav zlyhal; obe kandidátske riešenia prešli / N/A | Hlavný beh 78.5 s, zadanie 156.9 s; stochastické časy a výstupy nie sú deterministickými zárukami | Odstránené `np.float`; odsadenie v README | 0 | #1088 skontrolované na základe konečných dôkazov úplného spustenia |
| 25. Gym | Základný stav zlyhal; úplné kandidátske riešenie prešlo za 1 207.9 s / N/A | 100 000 tréningových epizód; priemerná odmena pri vyhodnocovaní 190.17/100 epizód, nejde o tvrdenie, že úloha bola vyriešená | Gym na Gymnasium; API reset/step/a render | 1 | #1087 skontrolované; zlúčiť #1082; používateľské rozhranie pracovnej plochy nebolo skontrolované |
| 26. Aplikácie z reálneho sveta | N/A / N/A | Nezistila sa žiadna cielená technická chyba | Zrušené zdroje/nasadenia a segmentácie | 2 | Odkazy kvízov opravené; výber zdrojov zostáva otvorený |
| Dodatočná poznámka k ladeniu | N/A / N/A | Nie je definovaný anglický pár kvízov; nevymýšľajte ani opätovne nepoužívajte nesúvisiace ID hodnotenia | N/A | 0 | Vlastník učebných materiálov musí rozhodnúť, či ide o hodnotenú lekciu alebo nehodnotený dodatok |
| Doplnok: základy PyTorch | Celý notebook prešiel za 18,6 s / N/A | Vykonanie nie je úplným pedagogickým/overením obsahu | V testovanom PyTorch sa nevyskytlo blokujúce API | Pozrite si hlavný inventár | Ponechať oddelene od 26 klasických hodnotení ML |

Všetkých 27 súborov README/k dodatkovým lekciám obsahovalo zadanie/úlohy/kontroly alebo vedomostí. Táto štrukturálna kontrola nedokazuje kvalitu ani úplnosť každého cvičenia. Hlavná navigácia uvádza 25 očíslovaných lekcií a dva dodatky, zatiaľ čo repozitár opisuje 26 hodnotených lekcií; tento rozdiel treba objasniť bez zmeny autorských kreditov či vymýšľania hodnotení.

### Kontroly aplikácií

Oprava Flasku má desať cielených testov, ktoré používajú model natrénovaný zo skutočného riešenia v notebooku v dočasnom dátovom adresári. Testy pokrývajú platné/preusporiadané/desatinné príznaky, presnú kardinalitu, chýbajúce/nadbytočné/duplicitné/nečíselné/ne konečné/a hodnoty mimo rozsahu, vrátane hraníc, umiestnenie modelu pri spustení z iného pracovného adresára, pokyny pri chýbajúcom modeli a priame spustenie bez režimu ladenia. Starý sledovaný súbor pickle nebol nahradený ani prezentovaný ako prenosný model.

Model ONNX klasifikácie aplikovanej úlohy sa načítal v ONNX Runtime 1.32.0 a vrátil `thai` pri testovaní s nulovým vektorom typu float32 a tvarom `(1, 380)`. Skutočná webová aplikácia načítala aj svoj runtime z CDN/model: výberom sójovej omáčky sa získalo `japanese`, čo zodpovedá natívnej inferencii s nastaveným príznakom 327. Prázdny výber zobrazil očakávanú validačnú správu a nezachytili sa žiadne chyby inferencie. Ide o základné kontroly načítania/vstupu/výstupu a používateľského rozhrania, nie o overenie presnosti ani všetkých kombinácií vstupov.

## 3. Triedenie problémov

Všetkých sedem otvorených problémov bolo načítaných pomocou `gh issue list --state open --limit 500` a štruktúrovaných polí. Všetkých sedem je platných vzhľadom na príslušný pôvodný základ; žiadny nebol potichu uzavretý ako zastaraný ani označený za opravený len preto, že existuje kandidátsky PR.

Nasledujúce komentáre sú návrhy, nie zverejnené komentáre k problémom. Štítky sú odporúčaniami, nie tvrdením, že boli použité. Do týchto verejných komentárov k problémom nepatria žiadne informácie o zraniteľnostiach.

| # | Názov | Kategória | Reprodukcia / stav | Odporúčaná akcia |
|---|---|---|---|---|
| #1084 | Odkaz na dátovú súpravu zadania nefunguje (Poetická licencia / Emily Dickinson) | Nefunkčný odkaz / predpoklad pre dáta | Platné; náhradný koncový bod PoetryDB vrátil 446 básnických záznamov a miestny test sentimentu prešiel | Odkaz #1085; kontrola správcom a po zlúčení uzavrieť/potvrdené |
| #1081 | 8-Posilňovacie učenie/2-Gym je zastaraný | Chyba / závislosť | Platná chyba starého API; #kandidát 1087 sa vykoná celý | Zlúčiť #1087/#1082; migráciu nezlučovať automaticky |
| #1063 | 7-Časové rady/2-Chyby ARIMA | Obsah / správnosť prognózy | Platný problém s horizontom/a grafom, nezávislý od opravenej kompatibility s pandas | Skontrolovať #1072; uprednostniť pred #1065; ponechať otvorené, kým sa neoverí sémantická oprava |
| #1061 | funkcia translate sa v textblob nenašla | Chyba / odstránené API | Platné pri aktuálnom TextBlob; navrhovaná náhrada narazila na obmedzenie požiadaviek | Zlúčiť #1071/#1062; rozhodnutie o závislosti zostáva súkromné |
| #1059 | multi_class použité v návode, zastarané v sklearn 1.5 | Chyba / odstránené API | Aktuálne riešenie zlyhalo; kandidát s explicitným OvR prešiel | Skontrolovať #1070 s #1069; uprednostniť pred #1060 |
| #1056 | Odkaz na príklad polynomiálnej regresie je zastaraný | Nefunkčný odkaz | Platné; navrhovaná nová stránka problém rieši, no jej podsekcia je nesprávna | Použiť vložený návrh na #1057; vhodná malá dokumentačná úloha, už má aktívny PR |
| #1055 | SMOTE pred train_test_split skresľuje vyhodnotenie | Obsah / správnosť vyhodnotenia | Platné; syntetické vzorky sa nesmú dostať do testovacieho rozdelenia | Skontrolovať #1069, znovu vygenerovať dáta a skontrolovať metriky; nejde o modelovaciu zmenu vhodnú pre začiatočníkov |

**Návrh pre #1084:** „Ďakujeme za nahlásenie. Odkaz na korpus zadania treba nahradiť. Skontroloval som koncový bod PoetryDB navrhnutý v #1085: JSON obsahuje názvy a riadky básní a príklad analýzy sentimentu pomocou/TextBlobu funguje so súborom uloženým na disk. Skontrolujte túto cielenú náhradu; problém treba ponechať otvorený, kým sa aktualizácia zadania nezlúči a nepotvrdí.“

**Návrh pre #1081:** „Potvrdené pri aktuálnych závislostiach. Celé riešenie #1087 teraz funguje s Gymnasium vrátane 100 000 tréningových epizód a výstupu GIF v prostredí bez grafického rozhrania. Tým sa potvrdzuje vykonanie, nie dosiahnuté skóre úlohy ani vykreslenie na pracovnej ploche. Zlúčte prekrývajúce sa zmeny #1082 a túto položku uzavrite až po kontrole a zlúčení migrácie.“

**Návrh pre #1063:** „Potvrdené. Opravy kompatibility v #1101 samy osebe neriešia sémantiku cieľovej premennej prognózy a grafov v súbore README. #1072 sa týka týchto problémov; #1065 namiesto toho pridáva pre trojkrokový horizont ďalšiu cieľovú premennú. Pred uzavretím overte horizonty 1 a 3 a zabezpečte súlad súboru README s riešením.“

**Návrh pre #1061:** „Potvrdené: aktuálny TextBlob už neposkytuje translate(). #1071 ponúka samostatnú závislosť na preklad, zatiaľ čo #1062 spôsobuje, že staré volanie nemožno vykonať. Požiadavka na živú náhradu bola počas kontroly obmedzená, preto sa neuvádza ako plne kvalifikovaná. Pred uzavretím sa, prosím, rozhodnite pre podporovaný prístup k voliteľnej službe.“

**Návrh pre #1059:** „Potvrdené v aktuálnom prostredí scikit-learn. Po spoločnom použití #1070 a samostatnej opravy poradia vyhodnotenia v #1069 sa vykonajú všetky štyri klasifikačné riešenia v Pythone. Ide o dôkaz z kombinovanej opravy, nie o CI nezávislých hláv PR. Skontrolujte explicitnú zmenu OneVsRestClassifier namiesto ponechania zastaraného hlavného volania.“

**Návrh pre #1056:** „Potvrdené. Navrhovaná náhradná stránka v #1057 existuje, ale jej fragment odkazuje na logaritmickú transformáciu namiesto príkladov polynomiálnych funkcií. Vložený návrh teraz odkazuje na aktuálnu sekciu príkladov polynomiálnej regresie. Použite túto cielenú opravu a nechajte generované preklady znovu zosynchronizovať z angličtiny.“

**Návrh pre #1055:** „Rozdelenie po prevzorkovaní narúša rozdelenie na vyhodnotenie. #1069 presúva prevzorkovanie do tréningových dát; všetky štyri notebooky s riešeniami v Pythone sa vykonajú spolu s #1070. Znovu vygenerujte pôvodný nevyvážený vyčistený CSV súbor namiesto opätovného použitia už vyváženého artefaktu a pred uzavretím skontrolujte výsledné metriky na vyhradenej testovacej množine.“

## 4. Kontrola požiadaviek na zlúčenie

Pôvodný inventár používal `gh pr list --state open --limit 200`. Všetkých 25 existujúcich PR bolo skontrolovaných z hľadiska rozsahu, revízie hlavy, kontrol, CLA, konfliktov,/stavu zlúčenia, generovaných prekladov a veku. Kontroly boli zverejnené až po potvrdení, že PR bol pri skúmanej revízii stále otvorený; pri nesprávnej kotve polynomiálneho príkladu bol v GitHube skutočne odoslaný vložený návrh.

Stĺpec CI nižšie obsahuje kontroly, ktoré GitHub uviedol v zachytenom snímku. Úspešná kontrola CLA alebo CodeQL neznamená vykonanie notebooku. Pôvodné metadáta zlúčenia uvádzali, že zlúčenie je možné, ale blokuje ho požiadavka na kontrolu; neskoršie odpovede so zoznamom niekedy vracali/, čo nedokazuje, že konflikt alebo požiadavka na kontrolu zmizli. `UNKNOWN`a nejde o dôkaz, že konflikt alebo požiadavka na kontrolu zmizli.

Vek a neaktivita sú rozdiely v kalendárnych dňoch UTC do 9. decembra 2026, vypočítané podľa časov vytvorenia/a aktualizácie zachytených pred zverejnením týchto kontrol. Nejde o meranie uplynutých hodín ani o dôvod na automatické uzavretie inak platnej opravy.

<!-- PR_TABLE -->

| # | Názov | Vek / dni neaktivity | Snímka CI | Riziko | Rozhodnutie / skutočná kontrola |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Oprava odstráneného np.float a chyby odsadenia v 1-QLearning | 8 / 8 | licencia/cla: ÚSPEŠNÉ | Funkčná zmena lekcie | Celý kandidát prešiel; kontrola človekom; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrácia lekcie 2-Gym zo starého Gym na Gymnasium | 8 / 8 | licencia/cla: ÚSPEŠNÉ | Funkčná migrácia; učenie je nedeterministické | Celý kandidát prešiel; zlúčiť #1082; kontrola človekom; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Oprava načítavania hodinových dát v pandas 3 | 8 / 8 | licencia/cla: ÚSPEŠNÉ | Čiastočné pokrytie kompatibility | Odporúčame uzavrieť; nahradené zlúčeným #1101; [KOMENTÁROM](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Obnovenie možnosti stiahnuť korpus poézie pre zadanie o analýze sentimentu v NLP | 13 / 13 | licencia/cla: ÚSPEŠNÉ | Malá zmena dokumentácie dátového zdroja | Koncový bod/miestny test sentimentu skontrolovaný; rozhodnutie správcu; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Aktualizácia kódu v README ku klastrovaní | 19 / 19 | licencia/cla: ÚSPEŠNÉ | Zmiešaný rozsah pracovného postupu; neplatný notebook | Požadované zmeny; rozdeliť/odstrániť nahradené zmeny; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrácia príkladov Gym na Gymnasium | 31 / 18 | licencia/cla: ČAKÁ | Prekrývajúca sa funkčná migrácia | Zlúčiť s #1087; odlišná hlava sa nevykonala; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | údržba(internacionalizácia): synchronizácia prekladov s najnovšími zmenami zdroja | 33 / 32 | Analýza (akcií): ÚSPEŠNÉ; Analýza (javascript-typescript): ÚSPEŠNÉ; Analýza (python): ÚSPEŠNÉ; licencia/cla: ČAKÁ; CodeQL: ÚSPEŠNÉ | Generované preklady; mimo rozsahu úprav | Kontrola správcom prekladov; nezlučovať automaticky; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Oprava cieľových hodnôt prognózy ARIMA a osí grafov | 33 / 0 | Analýza (akcií): ÚSPEŠNÉ; Analýza (javascript-typescript): ÚSPEŠNÉ; Analýza (python): ÚSPEŠNÉ; CodeQL: ÚSPEŠNÉ; licencia/cla: ÚSPEŠNÉ | Správnosť prognózy | Navrhnutý horizont/overenie grafu; kontrola človekom; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Náhrada odstráneného API prekladov TextBlob | 33 / 0 | Analýza (akcií): ÚSPEŠNÉ; Analýza (javascript-typescript): ÚSPEŠNÉ; Analýza (python): ÚSPEŠNÉ; CodeQL: ÚSPEŠNÉ; licencia/cla: ÚSPEŠNÉ | Nová služba/závislosť; limit požiadaviek za behu | Navrhované zmeny; čaká sa na súkromné rozhodnutie o závislosti; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Náhrada zastaraného parametra LogisticRegression multi_class parametra | 33 / 0 | Analýza (akcií): ÚSPEŠNÉ; Analýza (javascript-typescript): ÚSPEŠNÉ; Analýza (python): ÚSPEŠNÉ; CodeQL: ÚSPEŠNÉ; licencia/cla: ÚSPEŠNÉ | Odstránené API; zachovať sémantiku OvR | Kombinované spustenia v Pythone prešli; kontrola človekom; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Použitie SMOTE až po rozdelení tréningových a testovacích dát | 33 / 0 | Analýza (akcií): ÚSPEŠNÉ; Analýza (javascript-typescript): ÚSPEŠNÉ; Analýza (python): ÚSPEŠNÉ; CodeQL: ÚSPEŠNÉ; licencia/cla: ÚSPEŠNÉ | Únik údajov pri vyhodnocovaní / metriky | Kombinované spustenia v Pythone prešli; kontrola/kódu R človekom; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Oprava výstupnej tabuľky a grafov lekcie ARIMA | 33 / 33 | licencia/cla: ÚSPEŠNÉ | Nesprávna štvrtá cieľová hodnota | Požadované zmeny; uprednostniť #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Oprava príkladu TextBlob translate v 3-Translation-Sentiment | 35 / 33 | licencia/cla: ÚSPEŠNÉ | Cvičenie sa stále nedá vykonať | Zlúčiť podporovaný prístup s #1071; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Oprava: multi_class chyba zastaraného parametra | 38 / 32 | licencia/cla: ÚSPEŠNÉ | Zastarané hlavné volanie ponechané | Požadované zmeny; uprednostniť #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Oprava nefunkčného odkazu na príklady polynomiálnej regresie (#1056) | 41 / 33 | licencia/cla: ÚSPEŠNÉ | Nesprávny cieľ podsekcie | Požadované zmeny; vložená náhrada; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBOVÁ APLIKÁCIA | 57 / 33 | licencia/cla: ČAKÁ | Neintegrovaný, nesúvisiaci hlavný projekt | Odporúčame uzavrieť alebo predložiť samostatný návrh s jasne vymedzeným rozsahom; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Oprava prázdneho notebooku obnovením platnej štruktúry JSON (#1010) | 62 / 33 | licencia/cla: ČAKÁ | Hotové riešenie nahrádza cvičenie pre študenta | Odporúčame uzavrieť; nahradené #1096; [KOMENTÁROM](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Oprava nefunkčných ciest k obrázkom a odkazov v notebookoch s riešeniami v R | 63 / 33 | licencia/cla: ÚSPEŠNÉ | Dokumentačné odkazy v zdrojoch R | Navrhnúť rebase; vykreslenie R nie je dostupné; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Nasmerovanie odkazu STAT 501 Polynomial Regression Examples na aktuálnu stránku | 72 / 33 | licencia/cla: ÚSPEŠNÉ | Generované preklady; nesprávna podsekcia | Požadované zmeny; zlúčiť opravu v angličtine; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Náhrada nefunkčného odkazu Microsoft Responsible AI | 72 / 26 | licencia/cla: ÚSPEŠNÉ | Jednoduchá zmena odkazu na zdroj | Odmietnuté bezpečné automatické zlúčenie; rozhodnutie správcu; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | oprava zastaraného pandas as_matrix použitia | 88 / 33 | licencia/cla: ÚSPEŠNÉ | Čiastočná/duplicitná zmena pomocnej funkcie | Odporúčame uzavrieť; nahradené #1101; [KOMENTÁROM](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Pridať do README stručný úvod k GitHub Codespaces a plán učebných osnov | 88 / 33 | licencia/CLA: ÚSPEŠNÁ | Rozsiahle doplnenie nastavenia/doplnenie plánu | Navrhované rozdelenie/spresnenie požiadaviek; kontrola vlastníkom; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | opraviť(dokumentáciu): aktualizovať formátovanie textu v zápisníku 2-Regression tools | 90 / 33 | licencia/CLA: ZARADENÉ DO PORADIA | Úvodný príklad nahrádza začiatočný | Odporúčam zavrieť; nahradené požiadavkou #1096; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Nahradiť as_matrix() za to_numpy() pre polia | 121 / 33 | licencia/CLA: ÚSPEŠNÁ | Duplicitná zmena centrálneho pomocníka | Odporúčam zavrieť; nahradené požiadavkou #1101; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Nahradiť as_matrix() za to_numpy() kvôli kompatibilite | 121 / 33 | licencia/CLA: ÚSPEŠNÁ | Iba jeden lokálny pomocník | Odporúčam zavrieť; nahradené požiadavkou #1101; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Akcie zlúčenia

Jediný pokus o zlúčenie bol podmienený `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, po kontrole jeho úzko vymedzeného rozsahu a cieľov náhrad. GitHub ho odmietol, pretože pre toto úložisko nie je povolené automatické zlúčenie. Nenasledovalo okamžité zlúčenie, použitie alternatívneho rozhrania API na zlúčenie, nútené odoslanie ani obídenie ochrany.

Táto relácia automaticky nezlúčila žiadnu migráciu hlavnej verzie, zmenu pracovného postupu, vygenerovanú PR s prekladom ani podstatnú zmenu modelovania. GitHub neskôr oznámil zlúčenie novootvorených opravných PR; ich aktuálne stavy sú uvedené nižšie bez toho, aby sa tieto externé akcie zlúčenia pripisovali tejto kontrole.

## 5. Bezpečnostné zistenia a obmedzenia

Citlivé záznamy skenerov a prieskum použiteľnosti sa uchovávali v súkromných artefaktoch relácie. Vo verejných úlohách neboli zverejnené žiadne podrobnosti o zraniteľnostiach. Súkromný návrh triedenia orientovaný na MSRC **nie je** odoslaným bezpečnostným upozornením a netvrdí, že zistenia skenerov boli potvrdené ako zneužiteľné zraniteľnosti.

Východiskový stav mal **26 otvorených upozornení Dependabot** (3 kritické, 8 vysokých, 13 stredných, 2 nízke), **60 otvorených upozornení skenovania kódu** (43 vysokých, 17 stredných), pričom zachytená odpoveď API neobsahovala žiadne záznamy upozornení skenovania tajomstiev. Počty z rôznych skenerov sa prekrývajú a nesmú sa sčítať ako počet jedinečných zneužiteľných zraniteľností. Prázdna odpoveď skenovania tajomstiev nedokazuje, že sa v histórii nenachádza žiadne tajomstvo.

| Závažnosť | Oblasť | Zistenie / stav dôkazov | Oprava alebo ďalší krok | PR |
|---|---|---|---|---|
| KRITICKÁ / VYSOKÁ / STREDNÁ / NÍZKA, priradená skenerom | Upozornenia závislostí | 26 upozornení vo východiskovom stave; vplyv na celé úložisko a uzavretie neboli stanovené | Znova skontrolovať zlúčené grafy; zostávajúce upozornenia špecifické pre manifesty posúdiť súkromne | #1102 nahrádza graf závislostí kvízu, nie všetky závislosti úložiska |
| VYSOKÁ / STREDNÁ, priradená skenerom | Skenovanie kódu | 60 upozornení vo východiskovom stave; 57 sa týka vygenerovaného HTML R/obsah dodávateľa | Znova vygenerovať pomocou podporovanej nástrojovej súpravy R a opätovne skenovať; zostávajúce záznamy prvej strany posúdiť súkromne | Žiadne plošné zamietnutie ani ručná oprava minifikovanej knižnice |
| Zistenie auditu závislostí, nie tvrdenie o zneužití | Graf npm kvízu | Pôvodný audit: 41 zistení; nový uzamknutý graf: nula nahlásených | Čistá inštalácia, zostavenie, lint, cielené testy a úplná kontrola v prehliadači boli úspešné | #1102 |
| NÍZKA úroveň spevnenia zabezpečenia | Rozsahy tokenov existujúceho pracovného postupu | Uzamknutie/V zostavení SLSA chýbali výslovné minimálne rozsahy | Úloha uzamykania issues obmedzená na zápis do issues; predvolené oprávnenia zostavenia nastavené len na čítanie; existujúce rozsahy proveniencie zachované | #1103 |
| NÍZKA správnosť / integrity | Výstup pracovného postupu proveniencie | Krok výpočtu hash vygeneroval iný kľúč, než používa konzument výstupu úlohy | Prepojiť vygenerovaný `digests` kľúč a overiť skutočné hashy súborov | #1103; o skutočných predmetoch vydania sa ešte treba rozhodnúť |
| Spevnenie zabezpečenia; vzdialené zneužitie nebolo preukázané | Lokálny návod Flask | Vstup/nastavenie/správanie ladenia bolo krehké; pozorovalo sa iba načítanie dôveryhodného lokálneho modelu | Pomenované, konečné/funkcie s kontrolou rozsahu, výslovné chyby, deterministická cesta k modelu a spustenie bez režimu ladenia | #1100 |
| Nepotvrdená použiteľnosť | Voliteľná závislosť určená len na validáciu | Otvorený rozsah historického bezpečnostného upozornenia vyvolal dodatočné označenie; škodlivosť neskoršej verzie nebola preukázaná | Doplnenie odstránené bez potlačenia upozornenia; obnovený audit prostredia hlási nulu; súkromné následné preverenie zachované | Táto kontrola nepridala žiadnu novú závislosť z tohto experimentu |
| Neoverené | Nástroje PDF v koreňovom adresári | Audit npm v koreňovom adresári zlyhal s chybou „must provide string spec“ pri pokusoch cez nakonfigurovaný aj priamy register | Opraviť/samostatne reprodukovať audit/grafu nástrojov; nejde o čistý výsledok | Následné preverenie správcom |

Všetkých päť skúmaných aktuálnych pracovných postupov už používalo odkazy na akcie založené na SHA commitu. Pri obmedzenej kontrole zdrojového kódu sa nezistilo žiadne `pull_request_target` použitie ani priame vloženie nedôveryhodného výrazu udalosti do shellových príkazov. Nejde o komplexné zaručenie bezpečnosti budúcich zmien pracovných postupov ani interných častí akcií tretích strán.

Záverečné prostredie s izoláciou `pip-audit` hlási nula známych zraniteľností **po odstránení voliteľnej závislosti určenej len na validáciu**. Nedokazuje to, že predchádzajúce spustenie bolo bezpečné, nepotvrdzuje provenienciu artefaktov, neaudituje všetky možné inštalácie študentov ani nenahrádza triedenie upozornení GitHubu. Pred ďalšou prácou s nedôveryhodnými závislosťami vytvorte nové jednorazové validačné prostredia.

### Formát súhrnu bezpečnostnej kontroly

Nižšie uvedené potvrdené zistenie o spevnení zabezpečenia má nízku závažnosť; nejde o novozistenú zneužiteľnú zraniteľnosť. Záznamy, ktoré pochádzajú len zo skenerov, sú oddelené od tohto zistenia na úrovni zdrojového kódu.

| # | Závažnosť | Súbor | Riadky | Zraniteľnosť | Istota |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ NÍZKA | `.github/workflows/lock.yml` | 10 – 11, rozsah opravený | Chýbal výslovný minimálny rozsah tokenu; opravené | 10/10 pre pozorovanie konfigurácie |

Správca počas kontroly vybral možnosť „Opraviť všetky problémy“. Vyššie uvedené opravy s obmedzeným rozsahom boli vykonané; nevyriešená použiteľnosť upozornení skenerov, opätovné generovanie R a kvalifikácia prostredia zostávajú výslovne otvorené a nie sú prezentované ako opravené zraniteľnosti.

## 6. Otvorené opravné PR

Každá oprava používa samostatnú vetvu/témy a zachováva úplnú šablónu PR úložiska pre preklady vrátane/kontextu. Anglický zdroj kvízu pod `quiz-app/src/assets/translations/en.json` nie je vygenerovaný preklad v koreňovom adresári. Zdrojové súbory kvízov v iných než anglických jazykoch neboli upravované.

Nižšie uvedené stavy sú aktuálne snímky, nie prísľuby budúceho stavu. Úplné dôkazy a zostávajúce obmedzenia sú uvedené v texte jednotlivých PR; správu treba aktualizovať, nie potichu považovať každú neskoršiu zmenu úložiska za súčasť tejto kontroly.

<!-- FIX_PR_TABLE -->

| PR | Téma | Aktuálny stav | Validácia |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Obnoviť štyri platné prázdne úvodné zápisníky | ZLÚČENÉ | Štyri kontroly nbformat/link/nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Prepojiť 26 anglických dvojíc kvízov v README | ZLÚČENÉ | 52 aktívnych názvov/ID; presný zoznam povoleného obsahu |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kompatibilita pandas/a seaborn pri zhlukovaní | ZLÚČENÉ | Dve úplné riešenia a graf/invarianty zhlukov |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Opraviť zastarané odkazy na kvízy v anglických zdrojových súboroch R | ZLÚČENÉ | 14 súborov / 22 náhrad; 11 aktuálnych názvov cieľových stránok |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Vstupy predikcie Flask a lokálne nastavenie | ZLÚČENÉ | 10 regresných testov so skutočným modelom |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Pomocník časových radov/kompatibilita načítavača | ZLÚČENÉ | Päť pomocných funkcií, tri cielené testy, tri úplné riešenia |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Kvíz Vue/runtime/zosúladenie zostavenia | ZLÚČENÉ | Čistá inštalácia, audit, testy/lint/zostavenie a úplná kontrola DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Rozsahy pracovných postupov a výstup proveniencie | ZLÚČENÉ | Skutočný Bash postup výpočtu hashov a invarianty/pripnutia YAML |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Presnosť úvodného kvízu v angličtine | ZLÚČENÉ | Iba štyri reťazce; integrita kvízu/lint/zostavenie |

Kľúčové kontroly výsledkov:

- Štyri prázdne súbory sa zmenili na platné, prázdne zápisníky formátu 4. Všetky štyri prešli kontrolami nbformat a nbconvert; do cvičení sa neskopírovali žiadne dokončené riešenia ani externé súbory údajov.
- Všetkých 52 kontrolovaných cieľových stránok anglických kvízov v README vrátilo HTTP 200 **a očakávaný nadpis H1 kvízu**, namiesto obyčajnej náhradnej stránky SPA. Následná oprava zdrojov R upravila 22 odkazov v 14 súboroch a skontrolovala všetkých 11 jedinečných názvov cieľových stránok; netvrdí sa, že bol spustený R.
- Obe riešenia zhlukovania sa spustili po opravách numerickej korelácie, modernej verzie seaborn a typov buniek. Skontrolovalo sa desať neklesajúcich hodnôt metódy lakťa a úplné priradenie troch zhlukov.
- Všetkých päť načítavačov časových radov/zachovalo presné hodinové hodnoty a invarianty tenzorov vrátane viacerých horizontov. Tri úplné riešenia prešli; obmedzenia existujúceho filtrovania upozornení na názvy prvkov/kovariancie/sú zaznamenané v #1101.
- Záverečná kontrola produkčného DOM kvízov dokončila všetkých 52 anglických kvízov, 156 kliknutí na správne odpovede, 52 kontrol spätnej väzby pri nesprávnych odpovediach, po jednom kvíze v každom zo siedmich jazykov, obnovenie trás, priame inicializovanie francúzskeho jazyka, náhradné použitie zdedených jazykových kľúčov a vykreslenie neznámych trás. Nasadenie do podadresára tiež vykreslilo francúzsky obsah so správnou základnou cestou smerovača/k aktívam.
- Neskoršia oprava presnosti kvízu so štyrmi reťazcami prešla testami integrity, lintom a zostavením. Nesmie sa nesprávne tvrdiť, že predchádzajúca kontrola 52 kvízov v prehliadači prebehla až po týchto následných úpravách znenia.

## 7. Rozhodnutia a následné kroky pre ľudských správcov

Táto kontrola potichu nezatvorila žiadne issues, neodstránila vetvy iných prispievateľov ani nemenila autorstvo/či licencovanie, ani ručne neupravovala vygenerované preklady. Zostávajúce položky sú skutočnými obmedzeniami validácie/a vlastníctva, nie tvrdeniami, že chýbajúca požiadavka je nevyhnutne chybou kódu.

Ďalšia kvalifikácia by mala použiť jednu spoločnú revíziu po začlenení skontrolovaných opráv. Nevypočítavajte nový celkový výsledok „všetko zelené“ sčítaním behov z rôznych vetiev, prostredí, súborov údajov a zásad vykonávania.

| Rozhodnutie / práca | Požadovaný výsledok |
|---|---|
| Modelovanie klasifikácie | Skontrolovať #1069/#spoločne s 1070, znovu vygenerovať nevyvážený zdrojový CSV súbor, znova spustiť Python a R a vyhodnotiť metriky na vyhradených testovacích dátach |
| Sémantika ARIMA | Skontrolovať #1072 po #1101; otestovať horizonty 1/a 3 aj grafy; nesprávnu alternatívu s dodatočným cieľom zavrieť až po dohode |
| Migrácia posilňovacieho učenia | Zlúčiť #1087/#1082, skontrolovať vykreslenie na počítači, zdokumentovať nedeterministickú výkonnosť učenia; zvážiť #1088 samostatne |
| Cvičenie na preklad | Vybrať podporovanú voliteľnú službu/závislosť po súkromnej kontrole závislostí a spracovaní obmedzenia rýchlosti; zlúčiť #1071/#1062 |
| Nástrojová súprava R | Poskytnúť R 4.x, balíky CRAN a jadro Jupyter pre R; spustiť deväť zápisníkov R a vykresliť všetkých deväť zdrojov Rmd |
| Vygenerované HTML R | Znova vygenerovať a skenovať; dôkazy o použiteľnosti upozornení skenerov uchovávať súkromne |
| Súbory údajov hotelov | Získať údaje v súlade s ich podmienkami, vygenerovať potrebné filtrované súbory a potom spustiť všetky fázy hodnotenia hotelov |
| Chýbajúce interné/odkazy na zdroje | Skontrolovať #1048, uplatniť #vloženú opravu 1057 a pripraviť zostávajúce externé zdroje uvedené v dodatku |
| Štruktúra hodnotenia | Rozhodnúť, či sa hodnotí ladenie; zosúladiť 25 očíslovaných lekcií + dodatky s prezentáciou 26 hodnotení; zámerne zosynchronizovať lokalizovaný zdroj kvízov |
| Vydanie/Nástroje PDF | Nahradiť zástupné predmety SLSA skutočnými artefaktmi alebo odstrániť nepoužívanú šablónu; reprodukovať zostavenie PDF v koreňovom adresári/a auditovať ho pred tvrdením, že je podporované |
| Zásady zlúčenia | Ponechať súčasný zákaz alebo výslovne povoliť automatické zlúčenie prostredníctvom bežných zásad úložiska; nikdy ho neobchádzať |
| Úplnosť obsahu | Dokončiť nezávislú kontrolu/grafov/textov/dostupnosti Pythonu a R; kontroly štrukturálnych značiek a vykonávanie nepotvrdzujú správnosť každého vysvetlenia |

### Navrhované CI, ktoré nebolo implementované ani zlúčené

Navrhnúť samostatnú PR/pre týždenný kvalifikačný pracovný postup na `pull_request` a týždenný plánovač, s predvolenými oprávneniami iba na čítanie, akciami pripnutými podľa SHA a obmedzenou súbežnosťou/časovými limitmi a nahrávaním dôkazov o zlyhaní. Mal by spúšťať čistú inštaláciu kvízu/testy/lint/zostavenie a kontroly vygenerovaných aktív, kontroly odkazov, dokončené riešenia Pythonu cez nbconvert a zápisníky R/a Rmd v nakonfigurovanej úlohe R 4.x.

Zástupné prvky v úvodných zápisníkoch klasifikovať oddelene od dokončených riešení. Výslovne uvádzať požiadavky na externé súbory údajov a používať povolené uložené testovacie súbory alebo vyhradené úlohy s prístupom k údajom; nikdy nevytvárať zelený výsledok preskakovaním neúspešných buniek kódu, globálnym potláčaním upozornení alebo tichým použitím iného súboru údajov. Vykonávanie PR z forkov nesmie mať prístup k povereniam ani obmedzeným súborom údajov. Tento zastrešujúci pracovný postup je iba návrhom; #1103 upravuje dva existujúce pracovné postupy, nie túto navrhovanú kontrolnú bránu.

## Dodatok k dôkazom a závislostiam

Strojovo čitateľné dôkazy sa uchovávajú v súkromných artefaktoch relácie: inventár východiskového stavu, výsledky všetkých 51 zápisníkov/časy vykonávania/protokoly, extrahované výsledky odkazov, záverečné výsledky prehliadača, behy kandidátskych PR, kontroly hashov pracovných postupov, verzie závislostí/zastarané výsledky a ID zverejnených kontrol. Nespracované JSON údaje bezpečnostných upozornení, súkromné poznámky k odporúčaniu a stiahnuté údaje korpusu sa **ne** ukladajú do repozitára spolu s touto správou.

Vygenerované časti nižšie uvádzajú iba nevýznamné dôkazy o vykonávaní/závislostiach/a odkazoch. Zablokovaná alebo neúspešná kontrola sa zámerne zachováva, namiesto toho, aby sa nahradila súhrnom navodzujúcim dojem úspechu.

<!-- GENERATED_EVIDENCE -->

### A. Inventár závislostí a rozhodnutia o verziách

Importy Pythonu nižšie sú podľa potreby priradené k distribúciám. Moduly štandardnej knižnice a lokálne moduly repozitára sú oddelené; lexikálny inventár importov nedokáže odhaliť všetky potenciálne dynamicky načítavané závislosti. Nainštalované verzie opisujú izolované prostredie kontroly, nie univerzálny uzamykací súbor uložený v repozitári.

Strojovo čitateľný [inventár závislostí](../../REVIEW_DEPENDENCIES.json) obsahuje mapovania importov podľa zdrojových súborov/a balíkov R, každú položku v oboch uzamykacích súboroch npm (bez prihlasovacích údajov do registra/adresy URL), priame manifesty, súbory požiadaviek a izolované validačné prostredie. Hodnoty SHA-256 uzamykacích súborov spájajú tento inventár s kontrolovanými súbormi.

| Importovaný modul najvyššej úrovne | Distribúcia / nainštalovaná verzia | Zdrojové súbory |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | štandardná knižnica Pythonu | 1 |
| `collections` | štandardná knižnica Pythonu | 5 |
| `common` | modul lokálny pre repozitár | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | štandardná knižnica Pythonu | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | štandardná knižnica Pythonu | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | štandardná knižnica Pythonu | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | štandardná knižnica Pythonu | 2 |
| `random` | štandardná knižnica Pythonu | 8 |
| `rlboard` | modul lokálny pre repozitár | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | štandardná knižnica Pythonu | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | štandardná knižnica Pythonu | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | štandardná knižnica Pythonu | 4 |
| `zipfile` | štandardná knižnica Pythonu | 4 |

Jediný sledovaný súbor požiadaviek Pythonu nájdený v rozsahu je `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, pričom žiadna z verzií nie je pripnutá. Ostatné lekcie sa spoliehajú na pokyny/na importy namiesto úplného spoločného súboru uzamknutých závislostí.

**Priamy inventár balíkov R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Verzie/a stav zastarania neboli overené bez R; závislosti nainštalované týmito meta-balikmi tu nie sú samostatne pripnuté.

| manifest npm | Priama závislosť | Deklarovaný rozsah |
|---|---|---|
| `package.json` (závislosti pre vývoj) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (závislosti) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (závislosti) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (závislosti) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (závislosti pre vývoj) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (závislosti pre vývoj) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (závislosti pre vývoj) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (závislosti pre vývoj) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (závislosti pre vývoj) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (závislosti pre vývoj) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (závislosti pre vývoj) | `vue-eslint-parser` | `^10.0.0` |

Zmapovali sa súbory uzamknutých závislostí v koreňovom adresári aj v adresári kvízu. Koreňový manifest PDF deklaruje docsify-to-pdf 0.0.5; register tiež uviedol 0.0.5 ako najnovšiu verziu, čo však nedokazuje, že jeho tranzitívny graf závislostí ani generovanie PDF sú bezpečné. Zlyhanie auditu zostáva nevyriešené.

| Závislosť kvízu označená príkazom npm outdated | Aktuálna | Požadovaná | Najnovšia v registri |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Kompilátor 3.6 RC a Vue I18n 12 alpha neboli prijaté. Router 5 a ESLint 10 sú ďalšími kandidátmi na prechod na hlavnú verziu; neboli potichu inovované ani označené ako otestované spolu s Routerom 4 / a overením ESLint 9. Všetky existujúce deklarované rozsahy boli splnené. Jediným nainštalovaným balíkom Pythonu označeným ako zastaraný bol mpmath 1.3.0 oproti verzii 1.4.1; nainštalovaný SymPy vyžaduje `mpmath>=1.1.0,<1.4`, takže neuvážená aktualizácia by porušila toto obmedzenie.

**Zastarané/rozhrania, ktorých odstránenie sa prejavilo:** sklearn `multi_class`; hodinová frekvencia pandas `H` a `as_matrix`; NumPy `np.float`; typy so zmiešanými hodnotami `corr`; seaborn `FacetGrid(size=...)` a pozičné `lineplot`; TextBlob `translate`; staré kontrakty Gym pre reset/a krok/a vykreslenie. V kontrolovaných zdrojových súboroch časových radov v angličtine sa nenašlo žiadne `mean_squared_error(squared=...)` volanie, preto sa neuskutočnila žiadna špekulatívna náhrada.

**Závislosti/CDN prehliadača:** Počas behu sa zaznamenal Docsify 4.13.1. HTML stránky kuchyne odkazuje na ONNX Runtime Web 1.9.0. Skutočná aplikácia v prehliadači načítala tento modul/model, odmietla prázdny výber a vrátila hodnotu japanese pre sójovú omáčku, čo zodpovedá natívnej inferencii ONNX. Tieto dymové testy nedokazujú funkčnosť všetkých kombinácií, presnosť, integritu CDN ani podporu budúcich verzií prehliadača.

### B. Záznam vykonania pôvodných notebookov

Ide o výsledky pôvodného základného behu, nie o aktualizované súčty po nezávislých opravách. Trvania sú merania jednotlivých procesov notebookov a nesčítavajú sa na celkový čas.

| Notebook | Výsledok základného behu | Sekundy |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | zlyhalo | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blokované – R nie je dostupné | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | úspešne dokončené | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | úspešne dokončené | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blokované – R nie je dostupné | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | úspešne dokončené | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | úspešne dokončené | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blokované – R nie je dostupné | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | úspešne dokončené | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | úspešne dokončené | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blokované – R nie je dostupné | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | úspešne dokončené | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | zlyhalo | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | úspešne dokončené | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | úspešne dokončené | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blokované – R nie je dostupné | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | úspešne dokončené | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | úspešne dokončené | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blokované – R nie je dostupné | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | zlyhalo | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | úspešne dokončené | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blokované – R nie je dostupné | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | úspešne dokončené | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | úspešne dokončené | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | úspešne dokončené | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | úspešne dokončené | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blokované – R nie je dostupné | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | zlyhalo | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | úspešne dokončené | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blokované – R nie je dostupné | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | zlyhalo | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | zlyhalo | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | zlyhalo | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | zlyhalo | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | zlyhalo | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | zlyhalo | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | zlyhalo | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | zlyhalo | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | zlyhalo | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | zlyhalo | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | úspešne dokončené | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | zlyhalo | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | úspešne dokončené | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | zlyhalo | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | zlyhalo | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | zlyhalo | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | zlyhalo | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | zlyhalo | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | zlyhalo | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | zlyhalo | 41.7 |
| `PyTorch_Fundamentals.ipynb` | úspešne dokončené | 18.6 |

Zmapovalo sa aj deväť zdrojových súborov Rmd, ale nevykresľovali sa. Nespracované chyby, upozornenia a vykonané kópie zostávajú súkromné. Niektoré pôvodné notebooky potláčajú upozornenia interne, preto záznam upozornení nie je úplný. Upozornenia/slučky udalostí Jupyteru vo Windowse a nekritické upozornenia modelov neboli nesprávne označené ako úspešná náprava zastaraných rozhraní.

### C. Externé ciele vracajúce stav 404/410 v základnom behu

Stav HTTP je momentálna snímka, nie dôkaz trvalého vyradenia. Adresy URL sú uvedené ako kód, aby táto príloha s dôkazmi neprezentovala známe nefunkčné ciele ako odporúčané vzdelávacie odkazy. Jedenásť vyradených cieľov kvízov R bolo nahradených v #1099; zostávajúce cieľové adresy zo základného behu ešte treba upraviť/a opätovne overiť.

| Stav | Pôvodný cieľ |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Štyri chýbajúce interné odkazy tvorili dve regresné cesty k obrázkom v R notebooku (`../images/slope.png`, `../images/calculation.png`) a chýbajúci atribút `https://` v odkaze janitor v R notebooku a súbore Rmd. #1048 sa týka týchto ciest a súvisiacich ciest z predchádzajúcich lekcií; nepovažoval sa za už zlúčený.

### D. Reprodukovateľné skupiny príkazov a obmedzenia

Zachované skripty relácie zaznamenávajú presné argumenty a prípravu jednorazových kópií. Nasledujúce položky predstavujú skupiny príkazov, nie tvrdenie, že každé voliteľné spustenie prebehlo úspešne.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Vyššie uvedené príkazy kvízu prešli na novom grafe; test produkčných súborov prešiel dvakrát. Zdokumentované `/ml-test/` zostavenie so základnou cestou a trasa v prehliadači tiež prešli. Starý zmrazený proxy testovací skript PR-1089 nie je všeobecným testom Vite a neuvádza sa, že by prešiel v novej aplikácii.

Klasifikácia kandidátov/spustenia posilňovania používali jednorazové kópie. Inštalačné príkazy boli vynechané, aby sa predišlo úpravám zdieľaného validačného prostredia; zmiešané inštalačné/a importovacie bunky si zachovali svoje importy. Tréningové cykly sa neskracovali. Počiatočné zlyhanie Gymu spôsobené vynechaným importom a časový limit Q-learningu pri krátkom limite boli opravené problémy testovacieho prostredia/a rozpočtu; konečné výsledky úplných behov sú zaznamenané osobitne, nie vymazané.

Riešenie analýzy sentimentu neskôr prešlo všetkými šiestimi bunkami po príprave miestnej knihy 1342 z verejnej domény na Project Gutenberg a inštalácii zdroja NLTK `punkt_tab` . Táto miestna testovacia vzorka nebola odovzdaná do repozitára a je odlišná od úspešnej požiadavky na externú prekladateľskú službu, ktorej požiadavky boli obmedzené kvôli prekročeniu limitu.

Audit npm v koreňovom adresári zlyhal; vykreslenie R/a spustenia jadra, zostavenie kontajnera, úplné riešenia recenzií hotelov a jediné zjednotené opätovné spustenie všetkého obsahu po opravách zostávajú nedokončené. Tieto medzery bránia všeobecnému tvrdeniu, že všetko je v poriadku alebo že boli vyriešené všetky bezpečnostné problémy.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->