# Kontrola stavu repozitára

Dátum kontroly: **9. decembra 2026**. Pôvodný východiskový stav: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Neskoršie opravy a overenia kandidátskych zmien využívali jednotlivo identifikované vetvy opísané nižšie; ide o **nie** jednotnú čistú certifikáciu všetkých návodov po opravách.

Kontrola vychádzala z `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, a z `TROUBLESHOOTING.md`. Riedke načítanie repozitára vynechalo vygenerované súbory `translations/` a `translated_images/`. Opravy sa týkajú iba anglických zdrojov; vygenerované preklady učebných materiálov sa musia znova synchronizovať cez Co-op Translator. Existujúcich autorov, poďakovania, licencie a zástupné texty cvičení pre študentov sme zachovali.

## 1. Zhrnutie

**Celkový stav: 5/10, predbežné hodnotenie.** Ide o úsudok správcu, nie o štatistické skóre kvality. Vykonateľnosť, technická presnosť, odkazy, bezpečnostné overenie a automatizácia údržby dostali po 1/2: podstatné zlepšenia sú overené, ale žiadna z týchto oblastí nie je úplne vyriešená. Skóre sa nesmie považovať za schválenie vydania.

Počiatočný záznam vykonávania obsahuje **51 notebookov: 20 úspešne prešlo, 22 zlyhalo a 9 bolo zablokovaných, pretože R nebol k dispozícii**. Z 42 notebookov Python sa pri prvom spustení úspešne dokončilo 20; prázdne cvičenia sú zahrnuté v týchto surových počtoch. Následné cielené opakované spustenia overili opravené riešenia, obnovenú štruktúru úvodných súborov, skutočné predikcie Flask, inferenciu ONNX, kvízovú aplikáciu a navigáciu Docsify. Úspešné spracovanie prázdneho úvodného súboru je iba kontrola parsovania a/spustenia, nie dokončenie lekcie.

Bolo otvorených deväť PR s cielenými opravami. GitHub následne oznámil, že všetkých deväť bolo zlúčených; k zlúčeniam došlo mimo príkazov na zlúčenie v tejto relácii. Všetkých 25 už otvorených PR bolo skontrolovaných s ochranou proti zmene hlavy vetvy; dve kontroly behu aktualizovali po dokončení ich dlhých spustení. Sedem pôvodných problémov zostáva otvorených; nižšie sú uvedené ich stanoviská a návrhy komentárov.

### Zostávajúcich 10 hlavných rizík a rozhodnutí

1. **Únik údajov pri vyhodnocovaní:** v pôvodnom zdroji sa klasifikačné údaje prevzorkujú pred rozdelením na tréningovú/a testovaciu množinu. #1069 obsahuje podstatnú opravu; spoločné overenie v Pythone spolu s #1070 prešlo, no stále vyžaduje kontrolu správcu.
2. **Nedostatočná kvalifikácia naprieč jazykmi:** deväť notebookov R a deväť zdrojov Rmd nebolo spustených ani/vykreslených. Kompatibilitu balíkov R a HTML vytvorené v R nemožno potvrdiť spustením Pythonu.
3. **Zastaralé API posilňovacieho učenia:** #Riešenie v 1087 pre Gymnasium sa spúšťa, ale migrácia zostáva existujúcim funkčným PR, ktoré treba skontrolovať. Pri jednom stochastickom spustení bola priemerná odmena 190.17; to nedokazuje, že úloha CartPole-v1 bola vyriešená.
4. **Nevyriešený bezpečnostný backlog:** východiskový stav obsahoval 26 upozornení Dependabot a 60 upozornení skenovania kódu. Čisté lokálne audity vybraných prostredí tieto upozornenia neuzatvárajú ani nepotvrdzujú bezpečnosť celého repozitára.
5. **Vygenerované HTML R:** 57 upozornení skenovania kódu sa týka vygenerovaného HTML R/a obsahu dodávateľov. Znova ho vygenerujte pomocou podporovanej sady nástrojov R a zopakujte skenovanie; neupravujte ručne pribalené/minifikované knižnice.
6. **Predpoklady externých údajov:** Riešenia recenzií hotelov vyžadujú samostatne získanú množinu údajov Kaggle a odvodené súbory. Neobchádzali sa žiadne predpoklady týkajúce sa autentifikácie, licencie ani sťahovania množiny údajov.
7. **Sémantika ARIMA:** Kompatibilita hodinových/tenzorov je opravená, ale opravy horizontu/a osí v README v #1072 predstavujú samostatné rozhodnutie pri kontrole. Nezlúčte tabuľku ďalších cieľov v #1065.
8. **Zostávajúce nedostatky odkazov:** 29 jedinečných externých cieľov spočiatku vracalo stav 404/alebo 410 a 32 sa nepodarilo overiť. Jedenásť nefunkčných koncových bodov kvízov R bolo nahradených, no úplná kontrola odkazov sa nezopakovala na jednej konečnej kombinovanej revízii.
9. **Neúplné automatizované kontroly:** aktuálne pracovné postupy zostavovania nekvalifikujú pri každom PR všetky riešenia v Pythone a/R, predpoklady množín údajov ani odkazy. Automatické zlúčenie v repozitári je vypnuté; nebolo obídené.
10. **Pôvod artefaktov vydania stále využíva šablónové artefakty:** prepojenie výstupu SLSA je opravené, ale pracovný postup stále vytvára zástupné artefakty. Správca musí vybrať skutočné objekty vydania alebo nepoužívanú šablónu vyradiť.

### Prostredie a pokrytie

| Oblasť | Nameraný výsledok |
|---|---|
| Python | Izolované prostredie Python 3.11.14; spúšťanie zdrojového kódu v dočasných kópiách |
| Testované základné balíky | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Ďalšie testované prostredia | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / kontajner | `Rscript` nie je k dispozícii; linuxové jadro Dockeru nie je dostupné. Netvrdíme, že bolo zostavené prostredie R 4.x alebo devcontainer |
| Integrita kvízov | 52 anglických ID kvízov, 156 otázok, presne jeden kľúč odpovedí na otázku |
| Inventár odkazov | 1 409 výskytov extrahovaných odkazov; 570 jedinečných externých URL: 509 úspešných, 29 s HTTP 404/410 a 32 zablokovaných/neoverené; štyri skutočne chýbajúce interné ciele |
| Docsify | Vykreslená verzia 4.13.1; bočný panel koreňovej stránky mal 19 odkazov; navigácia lekcie regresných nástrojov sa vykreslila s 15 odkazmi v bočnom paneli a ID kvízov 9/10 |
| Kontrola obsahu | Cielená technická kontrola zlyhaní, API, poradia vyhodnocovania, sémantiky predpovedí a kvízov; nejde o úplné nezávislé overenie každého tvrdenia v texte, grafu ani uvedenia autorstva |

Závislosti/inventár importov zahŕňa pomocné nástroje Pythonu a bunky notebookov, manifest požiadaviek Pythonu, oba manifesty npm/a uzamykacie súbory, ako aj deklarácie knižníc R. Nižšie uvedené počty a zastarané API sú spoľahlivejšie, než predpoklad, že každá deklarovaná závislosť je samostatne pripnutá alebo otestovaná.

## 2. Výsledky jednotlivých lekcií

Tabuľka rozlišuje spustené riešenie od úvodného súboru obsahujúceho cvičenia. **R zablokované** znamená, že nebol kvalifikovaný notebook R ani zodpovedajúci súbor Rmd. **N/A** znamená, že lekcia nemá zodpovedajúci notebook, nie že jej text bol nezávisle overený.

Stĺpec nefunkčných odkazov počíta jedinečné externé ciele vracajúce stav 404/alebo 410 v pôvodnej snímke v rámci stromu danej lekcie. Nula nevylučuje zablokované požiadavky, obsah s falošným stavom 404, všeobecné odkazy na domovskú stránku kvízov ani chýbajúce interné ciele. Všetkých 26 posudzovaných dvojíc README anglickej lekcie a kvízu bolo opravených a skontrolovaných podľa aktuálnych názvov v #1097.

| Lekcia | Spustenia (Python/R) | Problémy s presnosťou / obmedzenia | Zastaralé API | Nefunkčné odkazy, východiskový stav | Akcia |
|---|---|---|---|---:|---|
| 1. Úvod do ML | N/A / N/A | Tri pojmy v kvíze si vyžadovali presnejšie formulácie; netvrdí sa, že všetko ML simuluje mozog | Pri cielenej kontrole textu sa nepotvrdilo nič | 0 | #1104 mení štyri anglické texty kvízu |
| 2. História ML | N/A / N/A | Pri cielenej kontrole sa nezistila technická chyba; historické tvrdenia neboli dôkladne overené podľa zdrojov | N/A | 0 | Odkazy na kvízy opravené; ponechať následnú kontrolu obsahu |
| 3. Férovosť | N/A / N/A | Náhrady zdrojov o zodpovednej AI boli nezávisle vyriešené | Zrušené cieľové adresy zdrojov | 0 | #1046 skontrolované; automatické zlúčenie zamietnuté podľa pravidiel repozitára |
| 4. Techniky ML | N/A / N/A | Nezistila sa cielená chyba; nejde o úplnú certifikáciu presnosti | N/A | 0 | Odkazy na kvízy opravené |
| 5. Nástroje regresie | Riešenie prešlo; kontrola prázdneho úvodného súboru prešla / R zablokované | Prázdny úvodný súbor musí zostať cvičením, nie skopírovaným riešením | Nič, čo by blokovalo riešenie v Pythone | 1 | #1096 zlúčené; overenie R stále potrebné |
| 6. Regresné údaje | Úvodný súbor Pythonu/riešenie prešlo / R zablokované | Nezistila sa žiadna nová chyba pri spúšťaní | Nenašlo sa žiadne blokujúce API Pythonu | 0 | Zachovať rozdiel medzi výstupom riešenia a cvičením pre začiatočníkov |
| 7. Lineárna / polynomiálna regresia | Python prešiel / R zablokované | Navrhovaná náhrada v #1057 odkazuje na časť o logaritmickej transformácii | Odkaz na zdroj, nie API modelu | 3 | Návrh vloženého odkazu na polynomiálnu časť bol zverejnený; #1048 sa týka viacerých odkazov R/a obrázkov |
| 8. Logistická regresia | Python prešiel / R zablokované | Nezistila sa žiadna nová chyba pri spúšťaní | Odstránený cieľ dokumentácie pandas potrebuje správne zodpovedajúcu náhradu | 1 | Zachovať sémantiku modelu; dokončiť kvalifikáciu R a/odkazov |
| 9. Webová aplikácia UFO | Riešenie prešlo; kontrola úvodného súboru prešla / N/A | Skutočná predikcia/testy poradia príznakov prešli po opravách/overenia; bez tvrdení o presnosti | V nezmenenom notebooku na trénovanie zostávajú upozornenia | 0 | #1096 a #1100 zlúčené |
| 10. Úvod do klasifikácie | Riešenie prešlo; zopakovalo sa aj s kandidátskymi opravami / R zablokované | SMOTE sa musí použiť až po rozdelení pôvodných údajov; starý vyvážený CSV súbor treba znovu vytvoriť | Oprava poradia vyhodnocovania, nielen syntaxe | 2 | #1069 skontrolované; štyri spoločné spustenia riešenia v Pythone prešli |
| 11. Prvé klasifikátory | Východiskový stav zlyhal; kandidátske riešenie prešlo / R zablokované | Zachovať výslovný zámer OvR a zároveň odstrániť zastaraný argument | Odstránené `multi_class` | 3 | #1070 + #Spoločné spustenie 1069 prešlo; nejde o nezávislú CI kontrolu hlavy PR |
| 12. Ďalšie klasifikátory | Riešenie prešlo; kandidátske opakované spustenie prešlo / R zablokované | Preberá problém poradia vyhodnocovania/klasifikačných údajov | Nezistilo sa samostatné blokujúce API | 2 | #1069; R a zdrojové odkazy stále vyžadujú kvalifikáciu |
| 13. Aplikovaná klasifikácia | Riešenie prešlo; natívna inferencia ONNX aj inferencia v prehliadači prešli / N/A | Rovnaké obavy z úniku údajov; kontrola inferencie neoveruje presnosť | Model načítal aj existujúci runtime CDN v prehliadači | 0 | #1069 skontrolované; vektor so sójovou omáčkou priniesol výsledok `japanese` v oboch runtime prostrediach |
| 14. Vizualizácia zhlukovania | Východiskový stav zlyhal; opravené úplné riešenie prešlo / R zablokované | Korelácie obmedziť na číselné príznaky | `corr` zmiešané typy; seaborn `FacetGrid(size=...)` | 3 | #1098 zlúčené; číselné/invarianty grafov prešli |
| 15. K-means | Východiskový stav zlyhal; opravené úplné riešenie prešlo / R zablokované | Notebook testera nesprávne klasifikuje spojitý cieľ; zámerne nebol prepracovaný | Pozičné argumenty seaborn `lineplot`; textová bunka označená ako Python | 2 | #1098 zlúčené; kontroly lakťovej metódy/a zhlukov prešli; pri testeri treba rozhodnúť o modelovaní |
| 16. Úvod do NLP | N/A / N/A | Okrem balíkov Pythonu treba nainštalovať aj zdroje NLTK | Korpusu/predpoklady týkajúce sa zdrojov | 0 | Inštaláciu balíka nepovažujte za inštaláciu korpusu |
| 17. Úlohy NLP | N/A / N/A | V prípade príkladov obsahujúcich iba text sa netvrdí, že boli spustené | Zrušený externý cieľ/zdroja korpusu | 1 | Vybrať náhradný zdroj |
| 18. Preklad / sentimentu | Vo východiskovom stave chýbal lokálny text; všetkých šesť buniek riešenia neskôr prešlo po splnení predpokladov / N/A | Kniha vo verejnej doméne + `punkt_tab` požadované; náhradná prekladateľská služba obmedzovala počet požiadaviek | Odstránené `TextBlob.translate()` v texte | 0 | #1071/#1062 skontrolované; schválenie závislosti zostáva nevyriešené v súkromnej komunikácii |
| 19. Recenzie hotelov 1 | Kontrola úvodného súboru prešla; riešenie zablokoval predpoklad / N/A | Vyžaduje sa množina údajov Kaggle; úplné riešenie nebolo kvalifikované | Záver o API nemožno vyvodiť nad rámec blokovania údajmi | 0 | #1096 zlúčené; získať povolenú množinu údajov a zopakovať spustenie |
| 20. Recenzie hotelov 2 | Kontrola úvodného súboru prešla; predpoklady zablokovali tri riešenia / N/A | Zdrojové/údaje hotelov po filtrovaní sú potrebné; presnosť výstupu neoverená | Záver o API nemožno vyvodiť nad rámec blokovania údajmi | 0 | #1096 zlúčené; po povolenej príprave údajov spustiť všetky fázy |
| 21. Úvod do časových radov | Východiskový stav zlyhal; úplné opravené riešenie prešlo za 46.25 s / N/A | Overilo sa presné zachovanie vstupu s 26 304 riadkami | Veľké písmeno v hodinovej frekvencii | 0 | #1101 zlúčené; zahrnuté všetky kópie pomocných nástrojov |
| 22. ARIMA | Východiskový stav zlyhal; úplné riešenie s opravou kompatibility prešlo za 581.67 s / N/A | Horizont/v texte/problém s osami zostáva samostatný; vykázaná MAPE závisí od konkrétneho spustenia | `H` frekvencia, odstránená `as_matrix` | 0 | #1101 zlúčené; #1072 skontrolované, #1065 požaduje zmeny |
| 23. SVR | Východiskový stav zlyhal; riešenie prešlo za 45.81 s / N/A | Pracovný notebook sa zámerne končí pri `x_train, y_train = None`; nejde o chybu dokončeného riešenia | Odstránené `as_matrix`, predvolené hodinové hodnoty | 0 | #1101 zlúčené; upozornenie na názvy príznakov zostáva |
| 24. Q-learning | Východiskový stav zlyhal; obe kandidátske riešenia prešli / N/A | Hlavné spustenie trvalo 78.5 s, zadanie 156.9 s; stochastické časy a výstupy nie sú zaručené ako deterministické | Odstránené `np.float`; odsadenie v README | 0 | #1088 skontrolované s dôkazmi z konečného úplného spustenia |
| 25. Gym | Východiskový stav zlyhal; úplné kandidátske riešenie prešlo za 1 207.9 s / N/A | 100 000 tréningových epizód; priemerná odmena pri vyhodnocovaní 190.17/100 epizód, nie tvrdenie o vyriešení úlohy | Gym na Gymnasium; API reset/step/a render | 1 | #1087 skontrolované; zlúčiť #1082; počítačové používateľské rozhranie neskontrolované |
| 26. Aplikácie v reálnom svete | N/A / N/A | Nezistila sa žiadna cielená technická chyba | Zrušené zdroje/nasadenia segmentácie | 2 | Odkazy na kvízy opravené; výber zdrojov stále treba dokončiť |
| Dodatok o ďalšom ladení | N/A / N/A | Nie je definovaná dvojica anglického kvízu; nevymýšľajte ani opätovne nepoužívajte nesúvisiace ID hodnotenia | N/A | 0 | Vlastník učebných materiálov musí rozhodnúť, či pôjde o hodnotenú lekciu alebo nehodnotený dodatok |
| Doplnok: základy PyTorch | Celý notebook prešiel za 18,6 s / N/A | Spustenie nepotvrdzuje úplnosť pedagogického/obsahu | V testovanom PyTorch sa nenachádza blokujúce API | Pozrite si inventár v koreňovom adresári | Ponechajte ich oddelené od 26 hodnotených úloh klasického strojového učenia |

Všetkých 27 súborov README k lekciám a/doplnkom malo zadania,/výzvy/na kontrolu alebo overenie znalostí. Táto štrukturálna kontrola nedokazuje kvalitu ani úplnosť jednotlivých cvičení. Navigácia v koreňovom adresári uvádza 25 očíslovaných lekcií a dva doplnky, zatiaľ čo repozitár opisuje 26 hodnotených lekcií; spresnite toto zobrazenie bez zmeny autorských zásluh a bez vymýšľania hodnotení.

### Kontroly aplikácie

Oprava Flasku má desať cielených testov, ktoré používajú model natrénovaný zo skutočného notebooku s riešením v dočasnom dátovom adresári. Testy pokrývajú platný/preusporiadaný/desatinné príznaky, presnú kardinalitu, chýbajúci/nadbytočný/duplicitný/nenumerický/nekonečný/vstup mimo rozsahu, vrátane hraníc, umiestnenie modelu pri inom pracovnom adresári, pokyny pri chýbajúcom modeli a priame spustenie bez ladenia. Starý sledovaný súbor pickle nebol nahradený ani prezentovaný ako prenosný model.

Model ONNX pre klasifikáciu aplikovaný na dáta sa načítal v ONNX Runtime 1.32.0 a vrátil `thai` pri dymovom teste s nulovým vektorom typu float32 a tvaru `(1, 380)`. Skutočná webová aplikácia tiež načítala svoj runtime z CDN/model: výber sójovej omáčky priniesol `japanese`, čo zodpovedá natívnej inferencii s nastaveným príznakom 327. Prázdny výber zobrazil očakávanú validačnú správu a nezachytili sa žiadne chyby inferencie. Ide o dymové kontroly načítania,/vstupu/výstupu a používateľského rozhrania, nie o overenie presnosti ani všetkých kombinácií vstupov.

## 3. Triedenie problémov

Všetkých sedem otvorených problémov bolo získaných pomocou `gh issue list --state open --limit 500` a štruktúrovaných polí. Všetkých sedem je platných vzhľadom na príslušný pôvodný stav; žiadny nebol potichu uzavretý ako neaktuálny ani označený ako opravený len preto, že existuje kandidátsky PR.

Nasledujúce komentáre sú návrhy, nie komentáre zverejnené k problémom. Štítky sú odporúčania, nie tvrdenia, že boli použité. Tieto verejné komentáre k problémom neobsahujú informácie o zraniteľnostiach.

| # | Názov | Kategória | Reprodukcia / stav | Odporúčaný postup |
|---|---|---|---|---|
| #1084 | Odkaz na súbor údajov k zadaniu nefunguje (Poetická licencia / Emily Dickinson) | Nefunkčný odkaz / predpoklad pre údaje | Platný problém; náhradný koncový bod PoetryDB vrátil 446 básnických záznamov a lokálny dymový test analýzy sentimentu prešiel | Odkaz #1085; kontrola správcom, potom uzavrieť po zlúčení/potvrdené |
| #1081 | 8-Posilňovacie učenie/2-Gym je zastaraný | Chyba / závislosť | Platné zlyhanie zastaraného API; kandidátska verzia #1087 sa spustí celá | Zlúčiť #1087/#1082; migráciu nezlučovať automaticky |
| #1063 | 7-Časové rady/2-Chyby ARIMA | Obsah / správnosť predikcie | Platný problém s horizontom/grafu, nezávislý od opravy kompatibility s pandas | Skontrolovať #1072; uprednostniť pred #1065; ponechať otvorené, kým sa neoverí sémantická oprava |
| #1061 | vo funkcii textblob sa nenašla translate | Chyba / odstránené API | Platné pri aktuálnej verzii TextBlob; navrhovaná náhrada narazila na obmedzenie požiadaviek | Zlúčiť #1071/#1062; rozhodnutie o závislosti zostáva súkromné |
| #1059 | multi_class používané v návode je v sklearn 1.5 zastarané | Chyba / odstránené API | Aktuálne riešenie zlyhalo; kandidátska verzia s explicitným OvR prešla | Skontrolovať #1070 spolu s #1069; uprednostniť pred #1060 |
| #1056 | Odkaz na príklad polynomiálnej regresie je zastaraný | Nefunkčný odkaz | Platné; navrhovaná nová stránka problém rieši, ale odkazuje na nesprávnu podsekciu | Použiť vložený návrh v #1057; vhodná malá dokumentačná úloha, už má aktívny PR |
| #1055 | SMOTE pred train_test_split skresľuje vyhodnotenie | Obsah / správnosť vyhodnotenia | Platné; syntetické vzorky sa nesmú dostať do testovacieho rozdelenia | Skontrolovať #1069, znovu vygenerovať údaje a skontrolovať metriky; nejde o vhodnú zmenu modelovania pre prvý dobrý problém |

**Návrh pre #1084:** „Ďakujeme za nahlásenie. Odkaz na korpus v zadaní treba nahradiť. Skontroloval som koncový bod PoetryDB navrhnutý v #1085: JSON obsahuje názvy a riadky básní a uložený príklad analýzy sentimentu pomocou/TextBlob sa spustí. Skontrolujte túto cielenú náhradu; tento problém ponechajte otvorený, kým sa aktualizácia zadania nezlúči a nepotvrdí.“

**Návrh pre #1081:** „Potvrdené pri aktuálnych závislostiach. Celé riešenie #1087 teraz funguje s Gymnasium vrátane 100 000 tréningových epizód a výstupu GIF v bezhlavom prostredí. Potvrdzuje to spustenie, nie skóre vyriešenej úlohy ani vykresľovanie na pracovnej ploche. Zlúčte prekrývajúce sa zmeny #1082 a zatvorte tento problém až po kontrole a zlúčení migrácie.“

**Návrh pre #1063:** „Potvrdené. Opravy kompatibility v #1101 samy osebe neriešia sémantiku cieľa predikcie a grafov v súbore README. #1072 rieši tieto otázky; #1065 namiesto toho pridáva pri trojkrokovom horizonte ďalší cieľ. Pred uzavretím overte horizonty 1 a 3 a zabezpečte súlad súboru README s riešením.“

**Návrh pre #1061:** „Potvrdené: aktuálny TextBlob už neposkytuje translate(). #1071 ponúka samostatnú závislosť na preklad, zatiaľ čo #1062 ponecháva staré volanie nefunkčné. Požiadavky na živú náhradu boli počas kontroly obmedzené, preto sa neuvádza, že bola plne kvalifikovaná. Pred uzavretím určite podporovaný prístup k voliteľnej službe.“

**Návrh pre #1059:** „Potvrdené v aktuálnom prostredí scikit-learn. Po použití #1070 a samostatnej opravy poradia vyhodnocovania v #1069 sa spustia všetky štyri klasifikačné riešenia v Pythone. Ide o dôkaz zo spoločnej opravy, nie o nezávislé CI vetvy PR. Skontrolujte explicitnú zmenu OneVsRestClassifier namiesto ponechania zastaraného hlavného volania.“

**Návrh pre #1056:** „Potvrdené. Navrhovaná náhradná stránka v #1057 existuje, ale jej fragment odkazuje na logaritmickú transformáciu, nie na príklady polynomiálnych modelov. Vložený návrh teraz odkazuje na aktuálnu sekciu polynomial-regression-examples. Použite túto cielenú opravu a nechajte vygenerované preklady znovu synchronizovať z angličtiny.“

**Návrh pre #1055:** „Rozdelenie po prevzorkovaní narúša rozdelenie na vyhodnotenie. #1069 presúva prevzorkovanie do tréningových údajov; všetky štyri notebooky s riešeniami v Pythone sa spustia spolu s #1070. Znovu vygenerujte pôvodný nevyvážený vyčistený súbor CSV namiesto opätovného použitia predtým vyváženého artefaktu a pred uzavretím skontrolujte výsledné metriky na odložených údajoch.“

## 4. Kontrola požiadaviek na stiahnutie

Pôvodný inventár používal `gh pr list --state open --limit 200`. Skontrolovalo sa všetkých 25 existujúcich PR z hľadiska rozsahu, revízie vetvy, kontrol, CLA, konfliktov,/stavu zlúčenia, vygenerovaných prekladov a veku. Kontroly boli zverejnené až po potvrdení, že PR bol pri skúmanej revízii stále otvorený; nesprávny odkaz na polynomiálny príklad dostal skutočný vložený návrh na GitHube.

Stĺpec CI nižšie obsahuje kontroly, ktoré GitHub uvádzal v zaznamenanom prehľade. Úspešná kontrola CLA alebo CodeQL neznamená spustenie notebooku. Pôvodné metadáta zlúčenia uvádzali, že zlúčenie je možné, ale blokuje ho povinná kontrola;/neskoršie odpovede zo zoznamu občas uvádzali `UNKNOWN`, čo nie je dôkazom, že konflikt alebo povinná kontrola pominuli.

Vek a neaktivita sú rozdiely v kalendárnych dňoch UTC k 9. decembru 2026, vypočítané podľa časov vytvorenia/a aktualizácie zaznamenaných pred zverejnením týchto kontrol. Nejde o meranie uplynutých hodín ani o dôvod na automatické uzavretie inak platnej opravy.

<!-- PR_TABLE -->

| # | Názov | Vek / dni nečinnosti | Prehľad CI | Riziko | Rozhodnutie / skutočná kontrola |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Oprava odstráneného np.float a chyby odsadenia v 1-QLearning | 8 / 8 | licencia/cla: SUCCESS | Funkčná zmena lekcie | Kandidátska verzia prešla celá; kontrola človekom; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrácia lekcie 2-Gym zo zastaraného Gym na Gymnasium | 8 / 8 | licencia/cla: SUCCESS | Funkčná migrácia; nedeterministické učenie | Kandidátska verzia prešla celá; zlúčiť s #1082; kontrola človеком; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Oprava načítania hodinových údajov v pandas 3 | 8 / 8 | licencia/cla: SUCCESS | Čiastočné pokrytie kompatibility | Odporúčame uzavrieť; nahradil ho zlúčený #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Obnovenie možnosti stiahnuť korpus básní pre zadanie o analýze sentimentu v NLP | 13 / 13 | licencia/cla: SUCCESS | Malá zmena dokumentácie zdroja údajov | Koncový bod/lokálna analýza sentimentu overená; rozhodnutie správcu; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Aktualizácia kódu v súbore README ku klastrovania | 19 / 19 | licencia/cla: SUCCESS | Zmiešaný rozsah práce; neplatný notebook | Požadované zmeny; rozdeliť/odstrániť nahradené zmeny; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrácia príkladov Gym na Gymnasium | 31 / 18 | licencia/cla: QUEUED | Prekrývajúca sa funkčná migrácia | Zlúčiť s #1087; samostatná vetva nebola spustená; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | údržba(i18n): synchronizácia prekladov s najnovšími zmenami zdroja | 33 / 32 | Analýza (actions): SUCCESS; analýza (javascript-typescript): SUCCESS; analýza (python): SUCCESS; licencia/cla: QUEUED; CodeQL: SUCCESS | Vygenerované preklady; mimo rozsahu úprav | Kontrola správcom prekladov; nezlučovať automaticky; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Oprava cieľových hodnôt predikcie ARIMA a osí grafu | 33 / 0 | Analýza (actions): SUCCESS; analýza (javascript-typescript): SUCCESS; analýza (python): SUCCESS; CodeQL: SUCCESS; licencia/cla: SUCCESS | Správnosť predikcie | Odporúčame overiť horizont/a graf; kontrola človekom; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Nahradenie odstráneného prekladateľského API TextBlob | 33 / 0 | Analýza (actions): SUCCESS; analýza (javascript-typescript): SUCCESS; analýza (python): SUCCESS; CodeQL: SUCCESS; licencia/cla: SUCCESS | Nová služba/závislosť; obmedzenie frekvencie požiadaviek počas spustenia | Navrhované zmeny; čaká sa na súkromné rozhodnutie o závislosti; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Nahradenie zastaraného parametra LogisticRegression multi_class parametrom | 33 / 0 | Analýza (actions): SUCCESS; analýza (javascript-typescript): SUCCESS; analýza (python): SUCCESS; CodeQL: SUCCESS; licencia/cla: SUCCESS | Odstránené API; zachovať sémantiku OvR | Kombinované spustenia Pythonu prešli; kontrola človekom; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Použitie SMOTE až po rozdelení tréningových a testovacích údajov | 33 / 0 | Analýza (actions): SUCCESS; analýza (javascript-typescript): SUCCESS; analýza (python): SUCCESS; CodeQL: SUCCESS; licencia/cla: SUCCESS | Únik údajov do vyhodnocovania / metriky | Kombinované spustenia Pythonu prešli; kontrola človekom/R; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Oprava výstupnej tabuľky a grafov lekcie ARIMA | 33 / 33 | licencia/cla: SUCCESS | Nesprávny štvrtý cieľ | Požadované zmeny; uprednostniť #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Oprava príkladu TextBlob translate v 3-Translation-Sentiment | 35 / 33 | licencia/cla: SUCCESS | Cvičenie sa stále nedá spustiť | Zlúčiť podporovaný prístup s #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Oprava: chyba zastaraného parametra multi_class parametra | 38 / 32 | licencia/cla: SUCCESS | Zastarané hlavné volanie zostalo zachované | Požadované zmeny; uprednostniť #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Oprava nefunkčného odkazu na príklady polynomiálnej regresie (#1056) | 41 / 33 | licencia/cla: SUCCESS | Cieľom odkazu je nesprávna podsekcia | Požadované zmeny; zverejnený vložený náhradný odkaz; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licencia/cla: QUEUED | Nesúvisiaci koreňový projekt, ktorý nie je integrovaný | Odporúčame uzavrieť alebo predložiť samostatný návrh s vymedzeným rozsahom; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Oprava prázdneho notebooku obnovením platnej štruktúry JSON (#1010) | 62 / 33 | licencia/cla: QUEUED | Funkčné riešenie nahrádza cvičenie pre študenta | Odporúčame uzavrieť; nahradil ho #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Oprava nefunkčných ciest k obrázkom a odkazov v notebookoch s riešeniami v R | 63 / 33 | licencia/cla: SUCCESS | Dokumentačné odkazy v zdrojových súboroch R | Odporúčame aktualizovať vetvu; vykreslenie v R nie je dostupné; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Presmerovanie odkazu STAT 501 Polynomial Regression Examples na aktuálnu stránku | 72 / 33 | licencia/cla: SUCCESS | Vygenerované preklady; nesprávna podsekcia | Požadované zmeny; zlúčiť opravu anglického textu; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Nahradenie nefunkčného odkazu Microsoft Responsible AI | 72 / 26 | licencia/cla: SUCCESS | Triviálna zmena odkazu na zdroj | Odmietnuté automatické zlúčenie s ochranou; rozhodnutie správcu; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | oprava zastaraného pandas as_matrix použitia | 88 / 33 | licencia/cla: SUCCESS | Čiastočná/duplicitná zmena pomocnej funkcie | Odporúčame uzavrieť; nahradil ho #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Pridať do README stručný úvod do GitHub Codespaces a plán študijných ciest | 88 / 33 | licencia/cla: ÚSPEŠNÁ | Výrazné doplnenie nastavenia/a plánu | Navrhované rozdelenie/objasnenie požiadaviek; kontrola vlastníkom; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | oprava(dokumentácie): aktualizácia formátovania textu v notebooku 2-Regression tools | 90 / 33 | licencia/cla: ZARADENÁ DO FRONTU | Úplný príklad nahrádza úvodný | Odporúčam uzavrieť; nahradené PR #1096; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Nahradiť as_matrix() za to_numpy() pri poliach | 121 / 33 | licencia/cla: ÚSPEŠNÁ | Duplicitná zmena centrálnej pomocnej funkcie | Odporúčam uzavrieť; nahradené PR #1101; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Nahradiť as_matrix() za to_numpy() kvôli kompatibilite | 121 / 33 | licencia/cla: ÚSPEŠNÁ | Iba jedna lokálna pomocná funkcia | Odporúčam uzavrieť; nahradené PR #1101; [KOMENTÁR](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Zlučovanie zmien

Jediný pokus o zlúčenie bol chránený `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, po kontrole jeho úzkeho rozsahu a cieľových náhrad. GitHub ho odmietol, pretože v tomto repozitári nie je povolené automatické zlúčenie. Nenasledovalo okamžité zlúčenie, použitie alternatívneho rozhrania na zlúčenie, vynútené odoslanie zmien ani obídenie ochrany.

Táto relácia automaticky nezlúčila žiadnu migráciu hlavnej verzie, zmenu workflow, vygenerovaný prekladový PR ani podstatnú zmenu modelovania. GitHub neskôr oznámil zlúčenia novo otvorených opravných PR; ich aktuálne stavy sú uvedené nižšie bez toho, aby sa tieto externé zlúčenia pripisovali tejto kontrole.

## 5. Bezpečnostné zistenia a obmedzenia

Citlivé záznamy skenerov a výskum použiteľnosti sa uchovávali v súkromných artefaktoch relácie. Vo verejných issues neboli zverejnené žiadne podrobnosti o zraniteľnostiach. Súkromný návrh triedenia zameraný na MSRC **nie je** odoslaným bezpečnostným upozornením a netvrdí, že zistenia skenerov boli potvrdené ako zneužiteľné zraniteľnosti.

Východiskový stav zahŕňal **26 otvorených upozornení Dependabotu** (3 kritické, 8 vysokých, 13 stredných, 2 nízke), **60 otvorených upozornení skenovania kódu** (43 vysokých, 17 stredných), pričom zachytená odpoveď API neobsahovala žiadne záznamy upozornení skenovania tajomstiev. Počty rôznych skenerov sa prekrývajú a nemožno ich sčítať ako počet samostatných zneužiteľných zraniteľností. Prázdna odpoveď skenovania tajomstiev nedokazuje, že v histórii žiadne tajomstvo nie je.

| Závažnosť | Oblasť | Zistenie / stav dôkazov | Oprava alebo ďalší krok | PR |
|---|---|---|---|---|
| KRITICKÉ / VYSOKÉ / STREDNÉ / NÍZKE, priradené skenerom | Upozornenia závislostí | 26 upozornení vo východiskovom stave; vplyv na celý repozitár a uzavretie sa nepotvrdili | Znova skenovať zlúčené grafy; zostávajúce upozornenia špecifické pre manifesty posúdiť súkromne | #1102 nahrádza graf kvízu, nie všetky závislosti repozitára |
| VYSOKÉ / STREDNÉ, priradené skenerom | Skenovanie kódu | 60 upozornení vo východiskovom stave; 57 sa týka vygenerovaného HTML pre R/obsahu dodávateľa | Znovu vygenerovať pomocou podporovaného nástrojového reťazca R a znova skenovať; zostávajúce záznamy z vlastného kódu posúdiť súkromne | Žiadne hromadné odmietnutie ani manuálna oprava minifikovanej knižnice |
| Zistenie auditu závislostí, nie tvrdenie o zneužití | Graf npm kvízu | Pôvodný audit: 41 zistení; nový uzamknutý graf: nahlásených nula | Prešli čistá inštalácia, zostavenie, lint, cielené testy aj úplná kontrola v prehliadači | #1102 |
| NÍZKE spevnenie zabezpečenia | Rozsahy tokenov existujúceho workflow | Uzamknúť/Zostaveniu SLSA chýbali výslovné minimálne rozsahy | Úloha uzamknutia issues obmedzená na zápis issues; predvolené oprávnenia zostavenia nastavené len na čítanie; existujúce rozsahy proveniencie zachované | #1103 |
| NÍZKA správnosť / integrita | Výstup workflow proveniencie | Krok hashovania vytváral iný kľúč, než aký používal konzument výstupu úlohy | Prepojiť vytvorený `digests` kľúč a overiť skutočné hash hodnoty súborov | #1103; o skutočných artefaktoch vydania treba ešte rozhodnúť |
| Spevnenie zabezpečenia, vzdialené zneužitie sa nepotvrdilo | Lokálny návod Flask | Vstup/nastavenie/správanie režimu debug bolo krehké; pozorovalo sa iba načítanie dôveryhodného lokálneho modelu | Pomenované konečné/funkcie s kontrolou rozsahu, výslovné chyby, deterministická cesta k modelu a spustenie bez režimu debug | #1100 |
| Nepotvrdená použiteľnosť | Voliteľná závislosť iba na overovanie | Neobmedzený rozsah v historickom bezpečnostnom upozornení vyvolal ďalšie označenie; škodlivosť neskoršej verzie sa nepotvrdila | Pridanie bolo odstránené bez potlačenia upozornenia; audit obnoveného prostredia hlási nulu; súkromné následné preverenie zostáva otvorené | Táto kontrola nepridala žiadnu novú závislosť z daného experimentu |
| Neoverené | Nástroje PDF v koreňovom adresári | Audit npm v koreňovom adresári zlyhal s chybou „must provide string spec“ pri pokusoch cez nakonfigurovaný aj priamy register | Opraviť/a zopakovať audit/grafu nástrojov osobitne; nejde o čistý výsledok | Následná kontrola správcom |

Všetkých päť kontrolovaných aktuálnych workflow už používalo odkazy na akcie s pripnutým SHA commitu. Pri obmedzenej kontrole zdrojového kódu sa nepotvrdilo `pull_request_target` použitie ani priame vkladanie nedôveryhodného výrazu udalosti do shellových príkazov. To však nie je komplexná záruka pre budúce zmeny workflow ani interné fungovanie akcií tretích strán.

Záverečné izolované prostredie `pip-audit` hlási nula známych zraniteľností **po odstránení voliteľnej závislosti používanej iba na overovanie**. Nedokazuje to, že skoršie spustenie bolo bezpečné, nepotvrdzuje provenienciu artefaktov, nekontroluje všetky možné inštalácie študentov a nenahrádza triedenie upozornení GitHubu. Pred ďalšou prácou s nedôveryhodnými závislosťami vytvorte nové jednorazové validačné prostredia.

### Formát súhrnu bezpečnostnej kontroly

Nižšie uvedené potvrdené pozorovanie spevnenia zabezpečenia má nízku závažnosť; nejde o novo preukázanú zneužiteľnú zraniteľnosť. Záznamy pochádzajúce iba zo skenerov zostávajú oddelené od tohto zistenia na úrovni zdrojového kódu.

| # | Závažnosť | Súbor | Riadky | Zraniteľnosť | Istota |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ NÍZKA | `.github/workflows/lock.yml` | 10–11, rozsah opravený | Chýbal výslovný minimálny rozsah tokenu; opravené | 10/10 v prípade zistenia týkajúceho sa konfigurácie |

Správca počas kontroly vybral možnosť „Opraviť všetky problémy“. Vyššie uvedené cielené opravy boli vykonané; nevyriešená použiteľnosť upozornení skenerov, opätovné generovanie R a kvalifikácia prostredia zostávajú výslovne otvorené a neprezentujú sa ako opravené zraniteľnosti.

## 6. Otvorené opravné PR

Každá oprava používa samostatnú vetvu/témy a zachováva úplnú šablónu prekladových PR repozitára s kontextom/A. Anglický zdroj kvízu v `quiz-app/src/assets/translations/en.json` nie je vygenerovaný preklad v koreňovom adresári. Zdrojové súbory kvízov v iných jazykoch sa neupravovali.

Nižšie uvedené stavy sú aktuálne snímky, nie prísľuby budúceho stavu. Úplné dôkazy a zostávajúce obmedzenia sú uvedené v tele každého PR; správu treba aktualizovať, nie potichu považovať každú neskoršiu zmenu repozitára za súčasť tejto kontroly.

<!-- FIX_PR_TABLE -->

| PR | Téma | Aktuálny stav | Overenie |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Obnovenie štyroch platných prázdnych úvodných notebookov | ZLÚČENÉ | Štyri kontroly formátu nbformat/odkaz/nbconvert smoke testy |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Prepojenie 26 dvojíc kvízov v anglickom README | ZLÚČENÉ | 52 aktuálnych názvov/ID; presný zoznam povolených obsahových zmien |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kompatibilita pandas/a seaborn pri zhlukovaní | ZLÚČENÉ | Dve úplné riešenia a graf/invarianty zhlukov |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Oprava starých odkazov na kvízy v anglických zdrojoch R | ZLÚČENÉ | 14 súborov / 22 náhrad; 11 aktuálnych názvov cieľových stránok |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Vstupy predikcie vo Flasku a lokálne nastavenie | ZLÚČENÉ | 10 regresných testov so skutočným modelom |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Pomocná funkcia časových radov/kompatibilita načítavača | ZLÚČENÉ | Päť pomocných funkcií, tri cielené testy, tri úplné riešenia |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Vue kvízu/runtime/zosúladenie zostavenia | ZLÚČENÉ | Čistá inštalácia, audit, testy/lint/zostavenie a úplná kontrola DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Rozsahy workflow a výstup proveniencie | ZLÚČENÉ | Skutočný Bash kanál hashovania a invarianty/pripnutia YAML |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Presnosť úvodného kvízu v angličtine | ZLÚČENÉ | Iba štyri reťazce; integrita kvízu/lint/zostavenie |

Kľúčové výsledky kontrol:

- Štyri prázdne súbory úvodných cvičení s nulovou veľkosťou sa zmenili na platné prázdne notebooky formátu 4. Všetky štyri prešli kontrolami nbformat a nbconvert; do cvičení sa neskopírovali žiadne dokončené riešenia ani externé súbory údajov.
- Všetkých 52 hodnotených anglických cieľových stránok kvízov z README vrátilo HTTP 200 **a očakávaný nadpis H1 kvízu**, nielen náhradnú stránku SPA. Následná oprava zdrojov R vykonala 22 náhrad v 14 súboroch a skontrolovala všetkých 11 jedinečných názvov cieľových stránok; netvrdí sa, že sa kód R spúšťal.
- Obe riešenia zhlukovania sa spustili po opravách numerických korelácií, modernej verzie seaborn a typov buniek. Overilo sa desať neklesajúcich hodnôt metódy elbow a úplné priradenie troch zhlukov.
- Všetkých päť načítavačov časových radov/pomocných funkcií zachovalo presné hodinové hodnoty a invarianty tenzorov vrátane viacerých horizontov. Tri úplné riešenia prešli; obmedzenia existujúcich filtrov upozornení na názvy prvkov/a kovarianciu/sú zaznamenané v #1101.
- Záverečná kontrola produkčného DOM kvízov dokončila všetkých 52 anglických kvízov, 156 kliknutí na správnu odpoveď, 52 kontrol spätnej väzby pri nesprávnej odpovedi, jeden kvíz v každom zo siedmich jazykov, resetovanie trás, priame spustenie vo francúzštine, záložný výber jazyka pri zdedenom kľúči a vykreslenie neznámej trasy. Nasadenie do podadresára tiež vykreslilo francúzsky obsah so správnou základnou cestou/k prostriedkom.
- Neskoršia oprava presnosti kvízu v štyroch reťazcoch prešla testami integrity, lintom aj zostavením. Nemožno nesprávne tvrdiť, že predchádzajúca kontrola 52 kvízov v prehliadači prebehla až po týchto následných úpravách textov.

## 7. Rozhodnutia a následné kroky pre ľudských správcov

Táto kontrola potichu neuzavrela issues, neodstránila vetvy iných prispievateľov ani nemenila autorstvo/či licencie a manuálne neupravovala vygenerované preklady. Zostávajúce položky predstavujú skutočné obmedzenia overovania/a zodpovednosti, nie tvrdenia, že chýbajúci predpoklad je nevyhnutne chybou kódu.

Ďalšie kvalifikačné overenie by sa malo vykonať na jednej spoločnej revízii po zlúčení skontrolovaných opráv. Nevypočítavajte nový súhrnný výsledok „všetko úspešné“ sčítaním behov z rôznych vetiev, prostredí, súborov údajov a zásad vykonávania.

| Rozhodnutie / úloha | Požadovaný výsledok |
|---|---|
| Modelovanie klasifikácie | Skontrolovať #1069/#1070 spolu, znovu vytvoriť nevyvážený zdrojový CSV, znova spustiť Python a R a posúdiť metriky na odloženej vzorke |
| Sémantika ARIMA | Skontrolovať #1072 po #1101; otestovať horizonty 1/a 3 a grafy; alternatívu s nesprávnym dodatočným cieľom uzavrieť až po dohode |
| Migrácia posilňovacieho učenia | Zlúčiť #1087/#1082, skontrolovať vykreslenie na počítači, zdokumentovať nedeterministický výkon učenia; zvážiť #samostatne 1088 |
| Cvičenie s prekladom | Vybrať podporovanú voliteľnú službu/závislosť po súkromnej kontrole závislostí a ošetrení obmedzenia frekvencie požiadaviek; zlúčiť #1071/#1062 |
| Nástrojový reťazec R | Zabezpečiť R 4.x, balíky CRAN a jadro R pre Jupyter; spustiť deväť notebookov R a vykresliť všetkých deväť zdrojov Rmd |
| Vygenerované HTML pre R | Znova vygenerovať a skenovať; dôkazy o použiteľnosti skenera uchovávať súkromne |
| Hotelové súbory údajov | Získať údaje v súlade s ich podmienkami, vytvoriť požadované filtrované súbory a následne spustiť všetky fázy analýzy hotelových recenzií |
| Chýbajúce interné/odkazy na zdroje | Skontrolovať #1048, použiť #vloženú opravu 1057 a zostaviť zoznam zostávajúcich externých zdrojov uvedených v prílohe |
| Štruktúra hodnotenia | Rozhodnúť, či sa hodnotí ladenie; zosúladiť 25 očíslovaných lekcií + dodatky s prezentáciou 26 hodnotení; zámerne synchronizovať lokalizované zdroje kvízov |
| Vydanie/Nástroje PDF | Nahradiť zástupné predmety SLSA skutočnými artefaktmi alebo odstrániť nepoužívanú šablónu; zopakovať zostavenie PDF v koreňovom adresári/audit pred tvrdením, že je podporované |
| Zásady zlúčenia | Ponechať súčasný zákaz alebo výslovne povoliť automatické zlúčenie podľa bežných zásad repozitára; nikdy ho neobchádzať |
| Úplnosť obsahu | Dokončiť nezávislú kontrolu grafov/a textu/autora/a dostupnosti Pythonu a R; štrukturálne kontroly značiek a spustenie nepotvrdzujú správnosť každého vysvetlenia |

### Navrhované CI, nie je implementované ani zlúčené

Navrhnúť samostatný PR/týždenného kvalifikačného workflow na `pull_request` a týždenného plánu, s predvolenými oprávneniami iba na čítanie, akciami pripnutými podľa SHA, obmedzenou súbežnosťou/časovými limitmi a nahrávaním dôkazov o zlyhaní. Mal by spúšťať čistú inštaláciu kvízu/testy/lint/zostavenie a kontroly vygenerovaných súborov, kontroly odkazov, dokončené riešenia v Pythone cez nbconvert a notebooky R/a súbory Rmd v nakonfigurovanej úlohe R 4.x.

Zástupné prvky úvodných cvičení klasifikovať oddelene od dokončených riešení. Požiadavky na externé súbory údajov výslovne uviesť a používať povolené údaje vo vyrovnávacej pamäti alebo vyhradené úlohy s prístupom k údajom; zelený výsledok nikdy nevytvárať preskočením zlyhaných buniek kódu, globálnym potláčaním upozornení ani tichým použitím iného súboru údajov. Pri vykonávaní PR z forkov neodhaľovať prihlasovacie údaje ani obmedzené súbory údajov. Tento súhrnný workflow je iba návrh; #1103 upravuje dva existujúce workflow, nie tento navrhovaný nový kontrolný mechanizmus.

## Dôkazy a príloha o závislostiach

Strojovo čitateľné dôkazy sa uchovávajú v súkromných artefaktoch relácie: inventár východiskového stavu, výsledky všetkých 51 notebookov/časy/protokoly, extrahované výsledky odkazov, záverečné výsledky prehliadača, behy kandidátskych PR, kontroly hashov workflow, verzie závislostí/zastarané výsledky a ID zverejnených kontrol. Nespracované JSON údaje bezpečnostných upozornení, súkromné poznámky k upozorneniam a stiahnuté údaje korpusu **nie sú** súčasťou odovzdania tejto správy.

Vygenerované časti nižšie zverejňujú iba necitlivé dôkazy o vykonávaní,/závislostiach a/odkazoch. Zablokovaná alebo neúspešná kontrola sa zámerne ponecháva, namiesto toho, aby sa nahradila súhrnom, ktorý predstiera úspech.

<!-- GENERATED_EVIDENCE -->

### A. Inventár závislostí a rozhodnutia o verziách

Nižšie uvedené importy Pythonu sú podľa možnosti priradené k distribúciám. Moduly štandardnej knižnice a moduly lokálne v repozitári sú oddelené; lexikálny inventár importov nemusí odhaliť všetky dynamicky načítavané závislosti. Nainštalované verzie opisujú izolované prostredie kontroly, nie univerzálny uzamknutý súbor v repozitári.

Strojovo čitateľný [inventár závislostí](../../REVIEW_DEPENDENCIES.json) obsahuje mapovania importov podľa zdrojového súboru,/mapovania balíkov R a všetky položky v oboch súboroch npm lock (bez prihlasovacích údajov k registru/URL), priame manifesty, súbory requirements a izolované validačné prostredie. Hodnoty SHA-256 súborov lock viažu tento inventár na kontrolované súbory.

| Importovaný koreňový modul | Distribúcia / nainštalovaná verzia | Zdrojové súbory |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Štandardná knižnica Pythonu | 1 |
| `collections` | Štandardná knižnica Pythonu | 5 |
| `common` | modul v lokálnom repozitári | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Štandardná knižnica Pythonu | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Štandardná knižnica Pythonu | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Štandardná knižnica Pythonu | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Štandardná knižnica Pythonu | 2 |
| `random` | Štandardná knižnica Pythonu | 8 |
| `rlboard` | modul v lokálnom repozitári | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Štandardná knižnica Pythonu | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Štandardná knižnica Pythonu | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Štandardná knižnica Pythonu | 4 |
| `zipfile` | Štandardná knižnica Pythonu | 4 |

Jediný sledovaný súbor požiadaviek Pythonu nájdený v tomto rozsahu je `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, všetky bez pevne určenej verzie. Ostatné lekcie sa spoliehajú na pokyny/na importy namiesto úplného spoločného súboru uzamknutých verzií.

**Zoznam priamych závislostí R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Verzie/a stav zastaranosti sa bez R neoverovali; prechodné balíky nainštalované týmito metabalíkmi tu nemajú samostatne uzamknuté verzie.

| manifest npm | Priama závislosť | Deklarovaný rozsah |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Inventarizovali sa súbory uzamknutých závislostí v koreňovom adresári aj v adresári kvízu. Koreňový manifest PDF deklaruje docsify-to-pdf 0.0.5; register tiež uviedol 0.0.5 ako najnovšiu verziu, čo však nedokazuje, že jeho prechodné závislosti alebo vykonávanie PDF sú bezpečné. Zlyhanie auditu zostáva nevyriešené.

| Závislosť kvízu nahlásená príkazom npm outdated | Aktuálna | Požadovaná | Najnovšia v registri |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/kompilátor 3.6 RC a Vue I18n 12 alpha neboli prijaté. Router 5 a ESLint 10 sú ďalšími kandidátmi na prechod na hlavnú verziu; neboli potichu aktualizované ani prezentované ako otestované s Routerom 4 / overenie ESLint 9. Všetky existujúce deklarované rozsahy boli splnené. Jediný nainštalovaný zastaraný balík Pythonu bol mpmath 1.3.0 oproti verzii 1.4.1; nainštalovaný SymPy vyžaduje `mpmath>=1.1.0,<1.4`, takže bezhlavá aktualizácia by toto obmedzenie porušila.

**Zastarané/rozhrania, ktorých výskyt sa potvrdil:** sklearn `multi_class`hodinové údaje pandas `H` a `as_matrix`NumPy `np.float`zmiešané typy `corr`seaborn `FacetGrid(size=...)` a pozičné `lineplot`TextBlob `translate`reset/a/vykresľovacie zmluvy starého Gymu. V kontrolovaných anglických zdrojoch časových radov sa nenašlo žiadne `mean_squared_error(squared=...)` volanie, preto sa nevykonala žiadna špekulatívna náhrada.

**Závislosti/CDN prehliadača:** Počas behu bola zaznamenaná verzia Docsify 4.13.1. HTML stránky s kuchárskou tematikou odkazuje na ONNX Runtime Web 1.9.0. Skutočná aplikácia v prehliadači načítala tento runtime/a model, odmietla prázdny výber a pre sójovú omáčku vrátila japanese, čo zodpovedá natívnej inferencii ONNX. Tieto dymové testy nedokazujú funkčnosť všetkých kombinácií, presnosť, integritu CDN ani podporu budúcich verzií prehliadačov.

### B. Záznam vykonávania pôvodných zápisníkov

Ide o výsledky pôvodného základného behu, nie o aktualizované súčty po samostatných opravách. Trvania sú merania jednotlivých procesov zápisníkov, nie súčtom celkového času.

| Zápisník | Výsledok základného behu | Sekundy |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | zlyhalo | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blokované – R nie je dostupné | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | úspešné | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | úspešné | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blokované – R nie je dostupné | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | úspešné | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | úspešné | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blokované – R nie je dostupné | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | úspešné | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | úspešné | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blokované – R nie je dostupné | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | úspešné | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | zlyhalo | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | úspešné | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | úspešné | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blokované – R nie je dostupné | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | úspešné | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | úspešné | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blokované – R nie je dostupné | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | zlyhalo | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | úspešné | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blokované – R nie je dostupné | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | úspešné | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | úspešné | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | úspešné | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | úspešné | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blokované – R nie je dostupné | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | zlyhalo | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | úspešné | 15.7 |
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
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | úspešné | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | zlyhalo | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | úspešné | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | zlyhalo | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | zlyhalo | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | zlyhalo | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | zlyhalo | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | zlyhalo | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | zlyhalo | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | zlyhalo | 41.7 |
| `PyTorch_Fundamentals.ipynb` | úspešné | 18.6 |

Zdroje deviatich súborov Rmd sa tiež zmapovali, ale nevykresľovali. Nespracované chyby, upozornenia a vykonané kópie zostávajú súkromné. Niektoré pôvodné zápisníky upozornenia interne potláčajú, takže zachytenie upozornení nie je úplné. Oznámenia slučky udalostí Jupyter v systéme Windows/ani nefatálne upozornenia modelu sa spätne neoznačovali za úspešné odstránenie zastaraných prvkov.

### C. Externé ciele vracajúce stav 404/410 v základnom behu

Stav HTTP je momentkový údaj, nie dôkaz trvalého vyradenia. Adresy URL sú uvedené ako kód, aby táto príloha s dôkazmi neprezentovala známe nefunkčné cieľové stránky ako odporúčané vzdelávacie odkazy. Jedenásť vyradených cieľových stránok kvízov R bolo nahradených v #1099; zostávajúce cieľové stránky zo základného behu si stále vyžadujú redakčnú kontrolu a/opätovné overenie.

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

Štyri chýbajúce interné odkazy boli dve cesty k obrázkom v regresnom notebooku R (`../images/slope.png`, `../images/calculation.png`) a chýbajúci `https://` na adrese URL balíka janitor v notebooku R a súbore Rmd. #1048 pokrýva tieto aj súvisiace cesty k predchádzajúcim lekciám; nepovažuje sa za už zlúčený.

### D. Reprodukovateľné skupiny príkazov a obmedzenia

Zachované skripty relácií zaznamenávajú presné argumenty a prípravu jednorazových kópií. Nasledujúce položky sú skupiny príkazov, nejde o tvrdenie, že každé voliteľné spustenie prešlo.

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

Vyššie uvedené príkazy kvízu prešli v novom grafe; test produkčných aktív prešiel dvakrát. Zdokumentované `/ml-test/` zostavenie s cestou base-path a trasa v prehliadači tiež prešli. Starý zmrazený proxy testovací nástroj PR-1089 nie je všeobecným testom Vite a neuvádza sa, že by s ním nová aplikácia prešla.

Klasifikácia kandidátov/Spustenia s posilňovaním využívali jednorazové kópie. Inštalačné príkazy boli vynechané, aby sa nemenilo zdieľané validačné prostredie; bunky so zmiešanou inštaláciou/a importmi si zachovali svoje importy. Tréningové cykly sa neskracovali. Počiatočné zlyhanie Gymu pri preskočených importe a vypršanie časového limitu Q-learningu pri krátkom rozpočte boli opravené problémy testovacieho nástroja/s rozpočtom; konečné výsledky úplných spustení sú zaznamenané samostatne, nie vymazané.

Riešenie analýzy sentimentu neskôr úspešne prešlo všetkými šiestimi bunkami po príprave lokálnej knihy z verejnej domény Project Gutenberg č. 1342 a inštalácii zdroja `punkt_tab` NLTK. Táto lokálna testovacia vzorka nebola odovzdaná do repozitára a líši sa od úspešnej požiadavky na externú prekladateľskú službu, ktorá bola obmedzená kvótou.

Audit npm v koreňovom adresári zlyhal; vykreslenie v R/a spustenia jadra, zostavenie kontajnera, úplné riešenia recenzií hotelov a jediné zjednotené opakovanie všetkého obsahu po opravách zostávajú nedokončené. Tieto medzery neumožňujú tvrdiť, že všetko prešlo alebo že boli vyriešené všetky bezpečnostné problémy.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->