# Kontrola stavu repozitáře

Datum kontroly: **9. prosince 2026**. Původní výchozí stav: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Pozdější opravy a ověření kandidátních změn používaly jednotlivě označené větve popsané níže; toto **není** jediná čistá certifikace všech výukových materiálů po opravách.

Kontrola se řídila `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`a `TROUBLESHOOTING.md`. Řídký checkout nezahrnoval generované `translations/` ani `translated_images/`. Opravy se týkají pouze anglických zdrojů; generované překlady výukových materiálů je nutné znovu synchronizovat pomocí Co-op Translator. Stávající autorské údaje, poděkování, licenční informace a zástupné symboly cvičení pro studenty byly zachovány.

## 1. Shrnutí

**Celkové hodnocení stavu: 5/10, předběžné.** Jde o úsudek správce, nikoli o statistické skóre kvality. Provedení, technická přesnost, odkazy, bezpečnostní ověření a automatizace údržby získávají každá 1/2: byly ověřeny podstatné zlepšení, ale žádná z těchto oblastí není plně schválena. Skóre nelze vykládat jako schválení vydání.

Počáteční záznam provádění uvádí **51 notebooků: 20 úspěšně dokončeno, 22 selhalo a 9 bylo zablokováno, protože nebylo dostupné R**. Z 42 notebooků Python se jich zpočátku úspěšně dokončilo 20; prázdná cvičení jsou zahrnuta do těchto hrubých počtů. Následná cílená opakovaná spuštění ověřila opravená řešení, obnovenou strukturu úvodních materiálů, skutečné predikce Flask, inferenci ONNX, kvízovou aplikaci a navigaci Docsify. Úspěšné spuštění prázdného úvodního materiálu je pouze kontrolou syntaktického analyzátoru/a smoke testem spuštění, nikoli dokončením lekce.

Bylo otevřeno devět cílených PR s opravami. GitHub následně oznámil, že všech devět bylo sloučeno; ke sloučení došlo mimo příkazy ke sloučení použité v této relaci. Všechny stávající otevřené PR, celkem 25, obdržely kontroly s ověřením head revize; dvě kontroly běhu byly aktualizovány po dokončení jejich dlouhého spuštění. Původních sedm issue zůstává otevřených; níže jsou uvedeny jejich stavy a návrhy komentářů.

### 10 nejvýznamnějších zbývajících rizik a rozhodnutí

1. **Únik dat při vyhodnocení:** klasifikační data se převzorkují před rozdělením na trénovací/a testovací množinu v původním zdroji. #Podstatnou opravou je 1069; kombinované ověření Python s #1070 prošlo, ale stále vyžaduje kontrolu správce.
2. **Nedokončená kvalifikace napříč jazyky:** devět notebooků R a devět zdrojových souborů Rmd nebylo spuštěno/ani vykresleno. Kompatibilitu balíčků R a HTML generované pomocí R nelze certifikovat na základě spuštění Pythonu.
3. **Zastaralá API pro posilované učení:** #Řešení 1087 s Gymnasium se spouští, ale migrace zůstává existujícím funkčním PR, které vyžaduje kontrolu. Jeden stochastický běh dosáhl průměrné odměny 190.17; nedokazuje to, že byl úkol CartPole-v1 vyřešen.
4. **Nevyřešené bezpečnostní resty:** výchozí stav obsahoval 26 upozornění Dependabot a 60 upozornění kontroly kódu. Čisté lokální audity vybraných prostředí tato upozornění neuzavírají ani nepotvrzují bezpečnost celého repozitáře.
5. **Generované HTML R:** 57 upozornění kontroly kódu se týká generovaného HTML R/a dodavatelského obsahu. Znovu vygenerujte pomocí podporované toolchain R a proveďte novou kontrolu; ručně neupravujte zabalené/minifikované knihovny.
6. **Požadavky na externí data:** Řešení recenzí hotelů vyžadují samostatně získanou datovou sadu Kaggle a odvozené soubory. Nebyl obcházen žádný požadavek na ověření, licenci ani stažení datové sady.
7. **Sémantika ARIMA:** kompatibilita hodinových/tenzorů je opravena, ale oprava os horizontu v README/v #1072 zůstává samostatným rozhodnutím při kontrole. Neslučujte tabulku s dalšími cílovými hodnotami v #1065.
8. **Zbývající dluh v odkazech:** 29 jedinečných externích cílů zpočátku vracelo 404/410 a 32 se nepodařilo ověřit. Jedenáct nefunkčních koncových bodů kvízů R bylo nahrazeno, ale úplná kontrola odkazů nebyla znovu spuštěna na jediné konečné kombinované revizi.
9. **Neúplné automatizované brány:** současné pracovní postupy sestavení nekvalifikují při každém PR všechna řešení Python/a R, požadavky na datové sady a odkazy. Automatické slučování v repozitáři je vypnuté; nebylo obcházeno.
10. **Původ vydání stále využívá šablonové artefakty:** propojení výstupu SLSA je opraveno, ale pracovní postup stále vytváří zástupné artefakty. Správce musí vybrat skutečné artefakty vydání, nebo nepoužívanou šablonu odstranit.

### Prostředí a pokrytí

| Oblast | Naměřený výsledek |
|---|---|
| Python | Izolované prostředí Python 3.11.14; spuštění zdrojového kódu v dočasných kopiích |
| Testované základní zásobníky | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Další testované běhové prostředí | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / kontejner | `Rscript` nedostupný; linuxové jádro Dockeru nedostupné. Netvrdíme, že bylo sestaveno prostředí R 4.x ani devcontainer |
| Integrita kvízů | 52 anglických ID kvízů, 156 otázek, přesně jeden klíč odpovědí na každou otázku |
| Inventář odkazů | 1 409 výskytů extrahovaných odkazů; 570 jedinečných externích URL: 509 úspěšných, 29 HTTP 404/410, 32 blokovaných/neověřeno; čtyři skutečně chybějící interní cíle |
| Docsify | Vykreslena verze 4.13.1; kořenový postranní panel měl 19 odkazů; navigace lekce regression-tools se vykreslila s 15 odkazy v postranním panelu a ID kvízů 9/10 |
| Kontrola obsahu | Cílená technická kontrola selhání, API, pořadí vyhodnocení, sémantiky prognóz a kvízů; nejde o vyčerpávající nezávislé ověření každého tvrzení v próze, grafu či autorského údaje |

Závislosti/inventář importů zahrnuje pomocné nástroje Python a buňky notebooků, manifest požadavků Python, oba manifesty npm/a zamykací soubory i deklarace knihoven R. Níže uvedené počty a zastaralá API jsou spolehlivější než předpoklad, že každá deklarovaná závislost je samostatně uzamčena na verzi nebo otestována.

## 2. Výsledky podle jednotlivých lekcí

Tabulka rozlišuje spuštěné řešení od úvodního materiálu obsahujícího cvičení. **R blokováno** znamená, že nebyl kvalifikován ani notebook R, ani odpovídající soubor Rmd. **N/A** znamená, že v dané lekci není odpovídající notebook, nikoli že její text byl nezávisle ověřen.

Sloupec nefunkčních odkazů počítá jedinečné externí cíle vracející 404/410 v původním snímku v rámci stromu dané lekce. Nula nevylučuje blokované požadavky, obsah s chybou soft-404, obecné odkazy na hlavní stránku kvízu ani chybějící interní cíle. Všech 26 posuzovaných dvojic anglických README lekcí a kvízů bylo opraveno a zkontrolováno podle aktuálních názvů v #1097.

| Lekce | Spuštění (Python/R) | Problémy s přesností / Omezení | Zastaralá API | Nefunkční odkazy, výchozí stav | Opatření |
|---|---|---|---|---:|---|
| 1. Úvod do strojového učení | N/A / N/A | Tři koncepty v kvízu vyžadovaly přesnější formulaci; netvrdíme, že veškeré strojové učení napodobuje mozek | Při cílené kontrole textu nebyl zjištěn žádný | 0 | #1104 mění čtyři řetězce v anglickém kvízu |
| 2. Historie strojového učení | N/A / N/A | Při cílené kontrole nebyla zjištěna technická chyba; historická tvrzení nebyla vyčerpávajícím způsobem ověřena podle zdrojů | N/A | 0 | Odkazy na kvízy opraveny; ponechat následnou kontrolu obsahu |
| 3. Spravedlnost | N/A / N/A | Náhrady zdrojů o odpovědné AI byly nezávisle vyřešeny | Cíle vyřazených zdrojů | 0 | #1046 zkontrolováno; automatické sloučení zamítnuto zásadami repozitáře |
| 4. Techniky strojového učení | N/A / N/A | Nebyla zjištěna žádná cílená chyba; nejde o úplnou certifikaci přesnosti | N/A | 0 | Odkazy na kvízy opraveny |
| 5. Nástroje regresní analýzy | Řešení prošlo; smoke test obnoveného úvodního materiálu prošel / R blokováno | Prázdný úvodní materiál musí zůstat cvičením, nikoli zkopírovaným řešením | Žádný problém neblokuje řešení Python | 1 | #1096 sloučeno; ověření R je stále nutné |
| 6. Regresní data | Úvodní materiál Python/řešení prošlo / R blokováno | Nebyla zjištěna žádná nová chyba při spuštění | Nebylo nalezeno žádné blokující API Python | 0 | Zachovat rozdíl mezi výstupem řešení a cvičením pro začátečníky |
| 7. Lineární / polynomiální regrese | Python prošel / R blokováno | Navrhovaná náhrada v #1057 odkazuje na část o logaritmické transformaci | Odkaz na zdroj, nikoli API modelu | 3 | Návrh odkazu na polynomiální kotvu vložen přímo; #1048 pokrývá několik odkazů R/a obrázky |
| 8. Logistická regrese | Python prošel / R blokováno | Nebyla zjištěna žádná nová chyba při spuštění | Odstraněný cíl dokumentace pandas vyžaduje vhodně odpovídající náhradu | 1 | Zachovat sémantiku modelu; dokončit kvalifikaci R/a odkazů |
| 9. Webová aplikace UFO | Řešení prošlo; smoke test úvodního materiálu prošel / N/A | Testy skutečných predikcí/a pořadí příznaků prošly po ověření/oprav nastavení; žádné tvrzení o přesnosti | V nezměněném trénovacím notebooku zůstávají upozornění | 0 | #1096 a #1100 sloučeny |
| 10. Úvod do klasifikace | Řešení prošlo; znovu spuštěno také s kandidátními opravami / R blokováno | SMOTE musí následovat po rozdělení původních dat; starý vyvážený soubor CSV je nutné znovu vygenerovat | Oprava pořadí vyhodnocení, nejen syntaxe | 2 | #1069 zkontrolováno; čtyři kombinovaná spuštění řešení Python prošla |
| 11. První klasifikátory | Výchozí řešení selhalo; kandidátní řešení prošlo / R blokováno | Zachovat výslovný záměr OvR a zároveň odstranit zastaralý argument | Odstraněno `multi_class` | 3 | #1070 + #Kombinované spuštění 1069 prošlo; nejde o nezávislé CI na hlavě PR |
| 12. Další klasifikátory | Řešení prošlo; opakované kandidátní spuštění prošlo / R blokováno | Přebírá problém/pořadí vyhodnocení klasifikačních dat | Nebyl zjištěn žádný samostatný blokující problém API | 2 | #1069; R a zdrojové odkazy stále vyžadují kvalifikaci |
| 13. Aplikovaná klasifikace | Řešení prošlo; nativní inference ONNX i inference v prohlížeči prošly / N/A | Stejná obava z úniku dat; smoke test inference není ověřením přesnosti | Také stávající běhové prostředí CDN v prohlížeči načetlo model | 0 | #1069 zkontrolováno; vektor se sójovou omáčkou vytvořil výstup `japanese` v obou běhových prostředích |
| 14. Vizualizace shlukování | Výchozí řešení selhalo; celé opravené řešení prošlo / R blokováno | Výpočet korelace omezit na číselné příznaky | `corr` smíšené typy; seaborn `FacetGrid(size=...)` | 3 | #1098 sloučeno; číselné/invarianty grafu prošly |
| 15. K-means | Výchozí řešení selhalo; celé opravené řešení prošlo / R blokováno | Notebook testera nesprávně klasifikuje spojitou cílovou proměnnou; záměrně nebyl přepracován | Poziční API seaborn `lineplot`; buňka s textem označena jako Python | 2 | #1098 sloučeno; kontroly lokte/a shluků prošly; pro testovací notebook je třeba rozhodnout o modelování |
| 16. Úvod do NLP | N/A / N/A | Kromě balíčků Python je nutné nainstalovat i zdroje NLTK | Korpus/požadavky na zdroje | 0 | Nepovažovat instalaci balíčku za instalaci korpusu |
| 17. Úlohy NLP | N/A / N/A | U příkladů pouze s textem se netvrdí, že byly spuštěny | Zastaralý externí cíl/zdroje korpusu | 1 | Pečlivě vybrat náhradu zdroje |
| 18. Překlad / analýza sentimentu | Ve výchozím stavu chyběl místní text; všech šest buněk řešení později prošlo s požadovanými předpoklady / N/A | Kniha ve veřejném vlastnictví + `punkt_tab` byly vyžadovány; náhradní překladová služba vracela omezení rychlosti požadavků | Odstraněno `TextBlob.translate()` z prózy | 0 | #1071/#1062 zkontrolováno; soukromě stále čeká schválení závislosti |
| 19. Recenze hotelů 1 | Smoke test úvodního materiálu prošel; řešení zablokováno požadavkem na data / N/A | Je vyžadována datová sada Kaggle; úplné řešení nebylo kvalifikováno | Kromě blokujícího požadavku na data nelze vyvozovat závěry o API | 0 | #1096 sloučeno; získat povolenou datovou sadu a spustit znovu |
| 20. Recenze hotelů 2 | Smoke test úvodního materiálu prošel; tři řešení zablokována požadavkem na data / N/A | Zdrojová data/vyžadují filtrovaná data hotelů; přesnost výstupu nebyla ověřena | Kromě blokujícího požadavku na data nelze vyvozovat závěry o API | 0 | #1096 sloučeno; po povolené přípravě dat spustit všechny fáze |
| 21. Úvod do časových řad | Výchozí řešení selhalo; celé opravené řešení prošlo za 46.25 s / N/A | Ověřeno přesné zachování vstupu o 26 304 řádcích | Velká písmena v hodinové frekvenci | 0 | #1101 sloučeno; zahrnuty všechny kopie pomocných nástrojů |
| 22. ARIMA | Výchozí řešení selhalo; celé řešení s opravou kompatibility prošlo za 581.67 s / N/A | Horizont/text/problém s osami zůstává samostatný; vykázaná MAPE se týká konkrétního běhu | `H` frekvence, odstraněná `as_matrix` | 0 | #1101 sloučeno; #1072 zkontrolováno, #1065 požaduje změny |
| 23. SVR | Výchozí řešení selhalo; řešení prošlo za 45.81 s / N/A | Pracovní notebook záměrně končí u `x_train, y_train = None`; nejde o chybu dokončeného řešení | Odstraněno `as_matrix`, hodinová výchozí nastavení | 0 | #1101 sloučeno; upozornění na názvy příznaků zůstává |
| 24. Q-learning | Výchozí řešení selhalo; obě kandidátní řešení prošla / N/A | Hlavní běh 78.5 s, zadání 156.9 s; stochastické časy a výstupy nejsou deterministickými zárukami | Odstraněno `np.float`; odsazení README | 0 | #1088 zkontrolováno s konečnými důkazy z úplného spuštění |
| 25. Gym | Výchozí řešení selhalo; celé kandidátní řešení prošlo za 1,207.9 s / N/A | 100 000 trénovacích epizod; průměrná odměna při vyhodnocení 190.17/100 epizod, netvrdíme, že úloha byla vyřešena | Gym na Gymnasium; API reset/step/a render | 1 | #1087 zkontrolováno; sloučit #1082; desktopové uživatelské rozhraní neověřeno |
| 26. Aplikace v reálném světě | N/A / N/A | Nebyla zjištěna žádná cílená technická chyba | Vyřazené zdroje/pro nasazení segmentace | 2 | Odkazy na kvízy opraveny; výběr zdrojů zůstává nedořešen |
| Dodatek k ladění | N/A / N/A | Není definována žádná anglická dvojice kvízů; nevymýšlejte ani znovu nepoužívejte nesouvisející ID hodnocení | N/A | 0 | Vlastník výukového programu musí rozhodnout, zda jde o hodnocenou lekci, nebo nehodnocený dodatek |
| Doplněk: základy PyTorch | Celý notebook prošel za 18,6 s / N/A | Spuštění neznamená úplné pedagogické/ověření obsahu | V testovaném PyTorch nebyla nalezena blokující chyba API | Viz inventář v kořenové složce | Ponechat odděleně od 26 klasických hodnocení strojového učení |

Všech 27 souborů README k lekcím/v dodatcích obsahovalo zadání/výzvu/značky pro kontrolu nebo ověření znalostí. Tato strukturální kontrola nedokazuje kvalitu ani úplnost jednotlivých cvičení. Navigace v kořenové složce uvádí 25 očíslovaných lekcí a dva dodatky, zatímco repozitář popisuje 26 hodnocených lekcí; tento rozpor v prezentaci je třeba vyjasnit, aniž by se měnilo autorství nebo vymýšlela hodnocení.

### Kontroly aplikací

Oprava Flasku má deset cílených testů, které používají model natrénovaný ze skutečného řešitelského notebooku v dočasném datovém adresáři. Testy pokrývají platné/přeuspořádané/desetinné příznaky, přesnou kardinalitu, chybějící/nadbytečné/duplicitní/nečíselné/ne konečné/vstupy mimo rozsah, včetně hranic, umístění modelu při spuštění z jiného pracovního adresáře, pokyny při chybějícím modelu a přímé spuštění bez ladicího režimu. Starý sledovaný soubor pickle nebyl nahrazen ani vydáván za přenositelný model.

Model ONNX pro klasifikaci aplikovaných případů se načetl v ONNX Runtime 1.32.0 a vrátil `thai` při zkušebním vstupu s nulovým vektorem typu float32 a tvarem `(1, 380)`. Skutečná webová aplikace také načetla běhové prostředí CDN/model: výběr sójové omáčky vrátil `japanese`, což odpovídá nativní inferenci s nastaveným příznakem 327. Prázdný výběr zobrazil očekávanou validační zprávu a nebyly zaznamenány žádné chyby inference. Jde o základní kontroly načtení/vstupu/výstupu a uživatelského rozhraní, nikoli o ověření přesnosti nebo všech kombinací vstupů.

## 3. Třídění problémů

Bylo načteno všech sedm otevřených problémů pomocí `gh issue list --state open --limit 500` a také strukturovaných polí. Všech sedm je podle příslušného původního stavu platných; žádný nebyl potichu uzavřen jako zastaralý ani označen za vyřešený jen proto, že existuje kandidátní PR.

Následující komentáře jsou návrhy, nikoli zveřejněné komentáře k problémům. Štítky jsou doporučení, nikoli tvrzení, že byly použity. Veřejné komentáře k problémům nesmí obsahovat informace o zranitelnostech.

| # | Název | Kategorie | Reprodukce / stav | Doporučená akce |
|---|---|---|---|---|
| #1084 | Odkaz na datovou sadu zadání je nefunkční (Licence Poetry / Emily Dickinson) | Nefunkční odkaz / datová podmínka | Platné; náhradní koncový bod PoetryDB vrátil 446 básnických záznamů a místní test sentimentu prošel | Odkaz #1085; kontrola správcem, poté po sloučení uzavřít/potvrzeno |
| #1081 | 8-Posílení/2-Gym je zastaralý | Chyba / závislost | Platné selhání staršího API; kandidát #1087 se spustí celý | Sloučit #1087/#1082; migraci neslučovat automaticky |
| #1063 | 7-Časové řady/2-Chyby ARIMA | Obsah / správnost prognózy | Platný problém s horizontem/a grafem, nezávislý na opravené kompatibilitě pandas | Zkontrolovat #1072; upřednostnit před #1065; ponechat otevřené, dokud nebude ověřena sémantická oprava |
| #1061 | funkce translate nebyla nalezena v textblob | Chyba / odstraněné API | Platné v aktuální verzi TextBlob; navržená náhrada narazila na omezení počtu požadavků | Sloučit #1071/#1062; rozhodnutí o závislosti zůstává neveřejné |
| #1059 | multi_class použité v tutoriálu je v sklearn 1.5 zastaralé | Chyba / odstraněné API | Aktuální řešení selhalo; kandidát s explicitním OvR prošel | Zkontrolovat #1070 s #1069; upřednostnit před #1060 |
| #1056 | Odkaz v příkladu polynomiální regrese je zastaralý | Nefunkční odkaz | Platné; navržená nová stránka problém řeší, ale odkazuje na nesprávnou podsekci | Použít vložený návrh v #1057; vhodný menší úkol k dokumentaci, už má aktivní PR |
| #1055 | SMOTE před train_test_split zkresluje vyhodnocení | Obsah / správnost vyhodnocení | Platné; syntetické vzorky se nesmějí dostat do testovacího rozdělení | Zkontrolovat #1069, znovu vygenerovat data a zkontrolovat metriky; změna modelování není vhodná jako první úkol |

**Návrh komentáře k #1084:** „Děkujeme za nahlášení. Odkaz na korpus v zadání je třeba nahradit. Zkontroloval jsem koncový bod PoetryDB navržený v #1085: JSON obsahuje názvy a verše básní a příklad sentimentu TextBlob se souborem uloženým na disku/funguje. Zvažte tuto cílenou náhradu; tento problém ponechte otevřený, dokud nebude aktualizace zadání sloučena a potvrzena.“

**Návrh komentáře k #1081:** „Potvrzeno v aktuálních závislostech. Celé řešení #1087 nyní funguje s Gymnasium, včetně 100 000 trénovacích epizod a výstupu GIF v bezhlavém prostředí. Ověřuje se tím spuštění, nikoli úspěšné vyřešení úlohy ani vykreslení v desktopovém prostředí. Sloučte související změny #1082 a uzavřete tento problém až po kontrole a sloučení migrace.“

**Návrh komentáře k #1063:** „Potvrzeno. Opravy kompatibility v #1101 samy o sobě neřeší sémantiku cílové hodnoty prognózy a grafů v souboru README. #1072 řeší tyto problémy; #1065 místo toho přidává další cílovou hodnotu pro tříkrokový horizont. Před uzavřením ověřte horizonty 1 a 3 a zajistěte soulad souboru README s řešením.“

**Návrh komentáře k #1061:** „Potvrzeno: aktuální verze TextBlob už neposkytuje translate(). #1071 nabízí samostatnou závislost pro překlad, zatímco #1062 činí původní volání nefunkčním. Náhradní živý požadavek byl během kontroly omezen, proto se neuvádí, že je plně kvalifikovaný. Před uzavřením se dohodněte na podporovaném přístupu k volitelné službě.“

**Návrh komentáře k #1059:** „Potvrzeno v aktuálním prostředí scikit-learn. Po použití #1070 a samostatné opravy pořadí vyhodnocení v #1069 se spustí všechna čtyři řešení klasifikace v Pythonu. Jde o důkaz z kombinované opravy, nikoli o CI spuštěné nezávisle pro hlavu PR. Zkontrolujte změnu na explicitní OneVsRestClassifier místo zachování zastaralého hlavního volání.“

**Návrh komentáře k #1056:** „Potvrzeno. Navržená náhradní stránka v #1057 existuje, ale její fragment odkazuje na logaritmickou transformaci, nikoli na příklady polynomiální regrese. Vložený návrh nyní odkazuje na aktuální část polynomial-regression-examples. Použijte tuto cílenou opravu a nechte znovu synchronizovat automaticky generované překlady z angličtiny.“

**Návrh komentáře k #1055:** „Potvrzeno. Rozdělení dat po převzorkování narušuje rozdělení pro vyhodnocení. #1069 přesouvá převzorkování do trénovacích dat; všechny čtyři řešitelské notebooky v Pythonu se s touto změnou a #1070 spustí. Vygenerujte znovu původní nevyvážený vyčištěný CSV soubor místo opětovného použití již vyváženého artefaktu a před uzavřením zkontrolujte výsledné metriky na vyhrazených testovacích datech.“

## 4. Kontrola pull requestů

Původní inventář používal `gh pr list --state open --limit 200`. Všech 25 existujících PR bylo zkontrolováno z hlediska rozsahu, revize hlavy, kontrol, CLA, konfliktů, stavu sloučení, generovaných překladů a stáří. Recenze byly odeslány až po potvrzení, že PR je v kontrolované revizi stále otevřený; nesprávný odkaz na polynomiální regresi dostal skutečný vložený návrh na GitHubu./Sloupec CI níže obsahuje kontroly, které GitHub uváděl v zachyceném snímku. Úspěšná kontrola CLA nebo CodeQL neznamená spuštění notebooku. Původní metadata sloučení uváděla, že lze sloučit, ale sloučení blokuje požadovaná kontrola

recenzí; pozdější odpovědi seznamu někdy vracely/, což nedokazuje, že konflikt nebo blokace kvůli recenzi zmizely. `UNKNOWN`Stáří a neaktivita jsou rozdíly kalendářních dní v UTC do 9. prosince 2026, počítané z časů vytvoření

a aktualizace zachycených před odesláním těchto recenzí. Nejde o měření uplynulých hodin ani o důvod automaticky uzavřít jinak platnou opravu./Název

<!-- PR_TABLE -->

| # | Stáří | dnů neaktivity / Snímek CI | Riziko | Rozhodnutí | skutečná recenze / Opravit odstraněné np.float a chybu odsazení v 1-QLearning |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] licence | 8 / 8 | cla: SUCCESS/Funkční změna lekce | Celý kandidát prošel; lidská kontrola; | COMMENT [Migrovat lekci 2-Gym ze starého Gym na Gymnasium](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] licence | 8 / 8 | cla: SUCCESS/Funkční migrace; učení není deterministické | Celý kandidát prošel; sloučit | 1082; lidská kontrola; #COMMENT [Opravit načítání hodinových dat v pandas 3](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] licence | 8 / 8 | cla: SUCCESS/Částečné pokrytí kompatibility | Doporučit uzavření; nahrazeno sloučeným | COMMENT #1101; [Obnovit možnost stažení korpusu básní pro zadání NLP se sentimentem](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | licence | 13 / 13 | cla: SUCCESS/Menší změna dokumentace datového zdroje | Koncový bod | a místní sentiment ověřeny; rozhodnutí správce;/COMMENT [Aktualizace kódu README ke shlukování](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] licence | 19 / 19 | cla: SUCCESS/Smíšený rozsah pracovního postupu; neplatný notebook | Požadovány změny; rozdělit | odstranit nahrazené změny;/Migrovat příklady Gym na Gymnasium [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | licence | 31 / 18 | cla: QUEUED/Překrývající se funkční migrace | Sloučit s | 1087; samostatná hlava nebyla spuštěna; #COMMENT [údržba](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | i18n(: synchronizovat překlady s nejnovějšími změnami zdroje)Analyze | 33 / 32 | actions (: SUCCESS; Analyze)javascript-typescript (: SUCCESS; Analyze)python (: SUCCESS; licence)cla: QUEUED; CodeQL: SUCCESS/Generované překlady; mimo rozsah úprav | Kontrola překladatelským správcem; neslučovat automaticky; | COMMENT [Opravit cílové hodnoty prognózy ARIMA a osy grafů](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Analyze | 33 / 0 | actions (: SUCCESS; Analyze)javascript-typescript (: SUCCESS; Analyze)python (: SUCCESS; CodeQL: SUCCESS; licence)cla: SUCCESS/Správnost prognózy | Navržené ověření horizontu | a grafu; lidská kontrola;/COMMENT [Nahradit odstraněné překladové API TextBlob](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Analyze | 33 / 0 | actions (: SUCCESS; Analyze)javascript-typescript (: SUCCESS; Analyze)python (: SUCCESS; CodeQL: SUCCESS; licence)cla: SUCCESS/Nová služba | závislost; omezení rychlosti běhu/Navržené změny; čeká se na neveřejné rozhodnutí o závislosti; | COMMENT [Nahradit zastaralý parametr LogisticRegression](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] parametr multi_class Analyze | 33 / 0 | actions (: SUCCESS; Analyze)javascript-typescript (: SUCCESS; Analyze)python (: SUCCESS; CodeQL: SUCCESS; licence)cla: SUCCESS/Odstraněné API; zachovat sémantiku OvR | Kombinovaná spuštění v Pythonu prošla; lidská kontrola; | COMMENT [Použít SMOTE až po rozdělení trénovacích a testovacích dat](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Analyze | 33 / 0 | actions (: SUCCESS; Analyze)javascript-typescript (: SUCCESS; Analyze)python (: SUCCESS; CodeQL: SUCCESS; licence)cla: SUCCESS/Únik informací při vyhodnocení | metriky / Kombinovaná spuštění v Pythonu prošla; lidská | kontrola R;/COMMENT [Opravit výstupní tabulku a grafy lekce ARIMA](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | licence | 33 / 33 | cla: SUCCESS/Nesprávná čtvrtá cílová hodnota | Požadovány změny; upřednostnit | Opravit příklad překladu TextBlob v 3-Translation-Sentiment #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] licence | 35 / 33 | cla: SUCCESS/Cvičení zůstává nefunkční | Sloučit přístup s podporovaným řešením v | COMMENT #1071; [Oprava:](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | zastaralý parametr multi_class licence | 38 / 32 | cla: SUCCESS/Zastaralé hlavní volání zůstalo zachováno | Požadovány změny; upřednostnit | Opravit nefunkční odkaz na příklady polynomiální regrese #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | licence (#1056) | 41 / 33 | cla: SUCCESS/Odkazuje na nesprávnou podsekci | Požadovány změny; vložená náhrada zveřejněna; | WEBAPP [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | licence | 57 / 33 | cla: QUEUED/Nesouvisející projekt v kořenové složce, který není integrován | Doporučit uzavření nebo samostatný návrh s omezeným rozsahem; | COMMENT [Opravit prázdný notebook obnovením platné struktury JSON](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | licence (#1010) | 62 / 33 | cla: QUEUED/Funkční řešení nahrazuje cvičení pro studenty | Doporučit uzavření; nahrazeno PR | COMMENT #1096; [Opravit nefunkční cesty k obrázkům a odkazy v řešitelských noteboocích R](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] licence | 63 / 33 | cla: SUCCESS/Odkazy v dokumentaci ke zdrojům R | Navrhnout rebase; vykreslení R není dostupné; | COMMENT [Odkázat odkaz STAT 501 Polynomial Regression Examples na aktuální stránku](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | licence | 72 / 33 | cla: SUCCESS/Generované překlady; nesprávná podsekce | Požadovány změny; sloučit opravu anglické verze; | Nahradit nefunkční odkaz na Microsoft Responsible AI [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] licence | 72 / 26 | cla: SUCCESS/Triviální změna odkazu na zdroj | Odmítnuto automatické sloučení s pojistkou; rozhodnutí správce; | COMMENT [opravit zastaralé pandas](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | použití as_matrix licence | 88 / 33 | cla: SUCCESS/Částečná | duplicitní změna pomocné funkce/Doporučit uzavření; nahrazeno PR | COMMENT #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Přidat do README rychlý úvod ke GitHub Codespaces a plán studijních tras | 88 / 33 | licence/CLA: ÚSPĚŠNĚ | Rozsáhlé nastavení/doplnění plánu | Navržené rozdělení/upřesnění požadavků; kontrola vlastníkem; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | opravit(dokumentaci): aktualizovat formátování textu v notebooku 2-Regression tools | 90 / 33 | licence/CLA: VE FRONTĚ | Pracovní příklad nahrazuje úvodní | Doporučení: zavřít; nahrazeno změnou #1096; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Nahradit as_matrix() za to_numpy() u polí | 121 / 33 | licence/CLA: ÚSPĚŠNĚ | Duplicitní změna společné pomocné funkce | Doporučení: zavřít; nahrazeno změnou #1101; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Nahradit as_matrix() za to_numpy() kvůli kompatibilitě | 121 / 33 | licence/CLA: ÚSPĚŠNĚ | Pouze jedna lokální pomocná funkce | Doporučení: zavřít; nahrazeno změnou #1101; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Sloučení změn

Jediný pokus o sloučení byl chráněn `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, po ověření jeho úzkého rozsahu a cílových náhrad. GitHub jej odmítl, protože v tomto repozitáři není povoleno automatické sloučení. Následovat se nepokusilo okamžité sloučení, alternativní API pro sloučení, vynucený push ani obcházení ochrany.

Tato relace automaticky nesloučila žádnou migraci hlavní verze, změnu pracovního postupu, PR s vygenerovaným překladem ani podstatnou změnu modelování. GitHub později oznámil sloučení nově otevřených opravných PR; jejich aktuální stavy jsou uvedeny níže, aniž by se tyto externí akce sloučení připisovaly této kontrole.

## 5. Bezpečnostní zjištění a omezení

Citlivé záznamy skenerů a průzkum použitelnosti byly uchovány v soukromých artefaktech relace. Ve veřejných issues nebyly zveřejněny žádné podrobnosti o zranitelnostech. Soukromý návrh třídění zaměřený na MSRC **není** odeslaným bezpečnostním upozorněním a netvrdí, že zjištění skenerů byla ověřena jako zneužitelné zranitelnosti.

Výchozí stav měl **26 otevřených upozornění Dependabotu** (3 kritická, 8 vysokých, 13 středních, 2 nízká), **60 otevřených upozornění skenování kódu** (43 vysokých, 17 středních), přičemž v zachycené odpovědi API nebyly vráceny žádné záznamy upozornění skenování tajných údajů. Počty různých skenerů se překrývají a nelze je sčítat jako počet jedinečných zneužitelných zranitelností. Prázdná odpověď skenování tajných údajů nedokazuje, že v historii žádný tajný údaj není.

| Závažnost | Oblast | Zjištění / stav důkazů | Oprava nebo další krok | PR |
|---|---|---|---|---|
| KRITICKÁ / VYSOKÁ / STŘEDNÍ / NÍZKÁ, přiřazeno skenerem | Upozornění na závislosti | 26 upozornění ve výchozím stavu; dopad na celý repozitář a uzavření nebyly potvrzeny | Znovu skenovat sloučené grafy závislostí; zbývající upozornění specifická pro manifesty posoudit soukromě | #1102 nahrazuje graf závislostí kvízu, nikoli všechny závislosti repozitáře |
| VYSOKÁ / STŘEDNÍ, přiřazeno skenerem | Skenování kódu | 60 upozornění ve výchozím stavu; 57 se týká vygenerovaného HTML R/obsahu dodavatele | Znovu vygenerovat pomocí podporované sady nástrojů R a znovu skenovat; zbývající záznamy vlastního kódu posoudit soukromě | Žádné plošné zamítnutí ani ruční oprava minifikované knihovny |
| Zjištění auditu závislostí, nikoli tvrzení o zneužití | Graf npm kvízu | Původní audit: 41 zjištění; nový uzamčený graf: žádné nahlášené zjištění | Úspěšně proběhly čistá instalace, sestavení, lint, cílené testy i úplná kontrola v prohlížeči | #1102 |
| NÍZKÁ, posílení zabezpečení | Rozsahy tokenu stávajícího pracovního postupu | Zámek/Sestavení SLSA postrádalo výslovně stanovené minimální rozsahy | Úloha uzamčení issue omezená na zápis do issues; výchozí oprávnění sestavení nastavena jen pro čtení; stávající rozsahy provenance zachovány | #1103 |
| NÍZKÁ, správnost / integrita | Výstup pracovního postupu provenance | Krok hashování vytvořil jiný klíč, než očekával příjemce výstupu úlohy | Propojit vytvořený `digests` klíč a ověřit skutečné hashovací hodnoty souborů | #1103; skutečné předměty vydání stále vyžadují rozhodnutí |
| Posílení zabezpečení, vzdálené zneužití nebylo prokázáno | Lokální výukový materiál Flask | Vstup/nastavení/chování při ladění bylo křehké; bylo pozorováno pouze načítání modelu z důvěryhodného místního zdroje | Pojmenované konečné/funkce s kontrolou rozsahu, výslovné chyby, deterministická cesta k modelu a spuštění bez ladicího režimu | #1100 |
| Nepotvrzená použitelnost | Volitelná závislost pouze pro ověřování | Neomezený rozsah v historickém bezpečnostním upozornění vyvolal další příznak; škodlivost novější verze nebyla prokázána | Přidání bylo odstraněno bez potlačení upozornění; audit obnoveného prostředí hlásí nulu; soukromé následné ověření zachováno | Kontrola v rámci tohoto přezkumu nepřidala žádnou novou závislost z tohoto experimentu |
| Neověřené | Nástroje PDF v kořenovém adresáři | Audit npm v kořenovém adresáři selhal s chybou „must provide string spec“ při pokusech přes nakonfigurovaný i přímý registr | Opravit/a reprodukovat audit/grafu nástrojů samostatně; nejde o čistý výsledek | Následné ověření správcem |

Všech pět prohlédnutých současných pracovních postupů již používalo odkazy na akce s připnutým hashem commitu. V omezené kontrole zdrojového kódu nebylo zjištěno žádné `pull_request_target` použití nedůvěryhodného výrazu události přímo interpolovaného do příkazů shellu. To nepředstavuje komplexní záruku pro budoucí změny pracovních postupů ani interní implementaci akcí třetích stran.

Závěrečné izolované prostředí `pip-audit` hlásí nula známých zranitelností **po odstranění volitelné závislosti používané pouze pro ověřování**. Nedokazuje to, že dřívější spuštění bylo bezpečné, nepotvrzuje původ artefaktů, neprověřuje všechny možné instalace studentů ani nenahrazuje třídění upozornění GitHubu. Před další prací s nedůvěryhodnými závislostmi znovu vytvořte jednorázová ověřovací prostředí.

### Formát shrnutí bezpečnostní kontroly

Níže uvedené potvrzené zjištění týkající se posílení zabezpečení má nízkou závažnost; nejde o nově prokázanou zneužitelnou zranitelnost. Záznamy pocházející pouze ze skenerů zůstávají oddělené od tohoto pozorování na úrovni zdrojového kódu.

| # | Závažnost | Soubor | Řádky | Zranitelnost | Míra jistoty |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ NÍZKÁ | `.github/workflows/lock.yml` | 10–11, opravené rozsahy | Chyběl výslovně stanovený minimální rozsah tokenu; opraveno | 10/10 u zjištění konfigurace |

Správce během kontroly vybral možnost „Opravit všechny problémy“. Výše uvedené vymezené opravy byly implementovány; nevyřešená použitelnost upozornění skenerů, opětovné generování R a kvalifikace prostředí zůstávají výslovně otevřené a nejsou prezentovány jako opravené zranitelnosti.

## 6. Otevřená opravná PR

Každá oprava používá samostatnou větev/tématu a zachovává úplnou šablonu PR repozitáře pro překlady s N/kontextem A. Anglický zdroj kvízu v `quiz-app/src/assets/translations/en.json` není vygenerovaný kořenový překlad. Zdrojové soubory kvízů v jiných jazycích nebyly upraveny.

Níže uvedené stavy jsou aktuální snímky, nikoli přísliby budoucího stavu. Úplné důkazy a zbývající omezení jsou uvedeny v těle každého PR; zprávu je třeba aktualizovat, nikoli mlčky považovat každou pozdější změnu repozitáře za součást této kontroly.

<!-- FIX_PR_TABLE -->

| PR | Téma | Aktuální stav | Ověření |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Obnovení čtyř platných prázdných úvodních notebooků | SLOUČENO | Čtyři kontroly nbformat/odkazu/a smoke testy nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Propojení 26 dvojic anglických kvízů v README | SLOUČENO | 52 živých názvů/ID; přesný seznam povoleného obsahu |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kompatibilita pandas/a seaborn pro clustering | SLOUČENO | Dvě úplná řešení a graf/invarianty clusterů |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Oprava zastaralých odkazů na kvízy ve zdrojových souborech R v angličtině | SLOUČENO | 14 souborů / 22 náhrad; 11 živých názvů koncových bodů |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Vstupy predikce Flask a místní nastavení | SLOUČENO | 10 regresních testů se skutečným modelem |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Pomocné funkce pro časové řady/kompatibilita načítání | SLOUČENO | Pět pomocných funkcí, tři cílené testy, tři úplná řešení |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Běhové prostředí Vue kvízu/provozu/sestavení | SLOUČENO | Čistá instalace, audit, testy/lint/sestavení a úplná kontrola DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Rozsahy pracovního postupu a výstup provenance | SLOUČENO | Skutečný Bash kanál hashování a invarianty YAML/připnutí |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Přesnost úvodního kvízu v angličtině | SLOUČENO | Pouze čtyři řetězce; integrita kvízu/lint/sestavení |

Klíčové výsledky kontrol:

- Čtyři prázdné soubory se změnily v platné prázdné notebooky formátu 4. Všechny čtyři prošly smoke testy nbformat a nbconvert; do cvičení nebyla zkopírována žádná hotová řešení ani externí datové sady.
- Všech 52 posuzovaných koncových bodů anglických kvízů v README vrátilo HTTP 200 **a očekávaný nadpis H1 kvízu**, nikoli pouze náhradní stránku SPA. Následná oprava zdrojů R zahrnovala 22 náhrad ve 14 souborech a kontrolu všech 11 jedinečných názvů koncových bodů; netvrdí, že byl spuštěn kód R.
- Obě řešení clusterizace se spustila po opravách korelací číselných hodnot, moderního seaborn a typů buněk. Bylo ověřeno deset neklesajících hodnot metody lokte a úplné přiřazení ke třem clusterům.
- Všech pět pomocných funkcí načítání časových řad/zachovalo přesné hodinové hodnoty a invarianty tensorů, včetně více horizontů. Tři úplná řešení prošla; limity existujících filtrů varování pro názvy příznaků/a kovarianci/jsou zaznamenány v #1101.
- Závěrečná kontrola produkčního DOM kvízů pokryla všech 52 anglických kvízů, 156 kliknutí na správné odpovědi, 52 kontrol zpětné vazby na nesprávnou odpověď, po jednom kvízu v každém ze sedmi jazyků, resetování tras, přímou inicializaci francouzštiny, návrat k nadřazeným klíčům jazyka a vykreslení neznámé trasy. Nasazení do podadresáře také vykreslilo francouzský obsah se správným základem cest/k prostředkům routeru.
- Pozdější oprava přesnosti kvízu zahrnující čtyři řetězce prošla testy integrity, lintem a sestavením. Nesmí se mylně tvrdit, že předchozí kontrola 52 kvízů v prohlížeči proběhla až po těchto pozdějších úpravách textu.

## 7. Rozhodnutí a následné kroky pro lidské správce

Tato kontrola mlčky neuzavírala issues, nema­zala větve jiných přispěvatelů, neměnila autorství/ani licencování a ručně neupravovala vygenerované překlady. Zbývající položky představují skutečná omezení ověřování/a odpovědnosti, nikoli tvrzení, že chybějící předpoklad je nutně vadou kódu.

Další kvalifikaci je třeba provést na jedné společné revizi po sloučení zkontrolovaných oprav. Nevytvářejte nový souhrnný výsledek, který by vypadal jako bezchybný, sčítáním běhů z různých větví, prostředí, datových sad a zásad spouštění.

| Rozhodnutí / práce | Požadovaný výsledek |
|---|---|
| Modelování klasifikace | Zkontrolovat #1069/#1070 společně, znovu vygenerovat nevyvážený zdrojový CSV soubor, znovu spustit Python a R a posoudit metriky na vyřazených datech |
| Sémantika ARIMA | Zkontrolovat #1072 po #1101; otestovat horizonty 1/a 3 a grafy; alternativu s nesprávným dodatečným cílem uzavřít až po dohodě |
| Migrace posilujícího učení | Sloučit #1087/#1082, zkontrolovat vykreslení na počítači, zdokumentovat nedeterministické výsledky učení; zvážit #1088 samostatně |
| Cvičení s překladem | Vybrat podporovanou volitelnou službu/závislost po soukromé kontrole závislostí a ošetření omezení počtu požadavků; sloučit #1071/#1062 |
| Sada nástrojů R | Zajistit R 4.x, balíčky CRAN a jádro Jupyter pro R; spustit devět notebooků R a vykreslit všech devět zdrojů Rmd |
| Vygenerované HTML R | Znovu vygenerovat a skenovat; důkazy o použitelnosti skenerů uchovávat soukromě |
| Hotelové datové sady | Získat data v souladu s jejich podmínkami, vygenerovat požadované filtrované soubory a poté spustit všechny fáze analýzy hotelových recenzí |
| Chybějící interní/odkazy na zdroje | Zkontrolovat #1048, použít #vloženo opravu z 1057 a připravit zbývající externí zdroje uvedené v dodatku |
| Struktura hodnocení | Rozhodnout, zda se hodnotí ladění; sjednotit 25 očíslovaných lekcí + dodatky s prezentací 26 hodnocení; záměrně synchronizovat lokalizované zdroje kvízů |
| Vydání/Nástroje PDF | Nahradit zástupné předměty SLSA skutečnými artefakty nebo odstranit nepoužívanou šablonu; reprodukovat audit sestavení PDF v kořenovém adresáři/před tvrzením, že je podporované |
| Zásady slučování | Zachovat současný zákaz, nebo výslovně povolit automatické slučování podle běžných zásad repozitáře; nikdy jej neobcházet |
| Úplnost obsahu | Dokončit nezávislou kontrolu grafů/textu/autorů/a dostupnosti Pythonu a R; strukturální kontroly značek a spuštění nepotvrzují správnost každého vysvětlení |

### Navrhované CI, dosud neimplementované ani nesloučené

Navrhnout samostatný PR/s týdenním kvalifikačním pracovním postupem na `pull_request` a týdenním plánem, s výchozími oprávněními jen pro čtení, akcemi připnutými na SHA a omezeným souběhem/časovými limity a nahráváním důkazů o selhání. Měl by spouštět čistou instalaci kvízu/testy/lint/sestavení a kontroly vygenerovaných prostředků, kontroly odkazů, dokončená řešení Pythonu přes nbconvert a notebooky R/a soubory Rmd v nakonfigurované úloze R 4.x.

Zástupné prvky úvodních materiálů klasifikujte odděleně od hotových řešení. Požadavky na externí datové sady výslovně uveďte a používejte povolené uložené testovací soubory nebo vyhrazené úlohy s přístupem k datům; nikdy nevytvářejte zdánlivě bezchybný výsledek přeskočením neúspěšných buněk kódu, globálním potlačením varování nebo tichým použitím jiné datové sady. Přihlašovací údaje a datové sady s omezeným přístupem nepoužívejte při spouštění z forků v PR. Tento zastřešující pracovní postup je pouze návrh; #1103 upravuje dva stávající pracovní postupy, nikoli tento navrhovaný nový kontrolní krok.

## Dodatek k důkazům a závislostem

Strojově čitelné důkazy jsou uchovány v soukromých artefaktech relace: inventář výchozího stavu, výsledky všech 51 notebooků/časování/protokoly, extrahované výsledky odkazů, konečné výsledky prohlížeče, běhy kandidátních PR, kontroly hashů pracovních postupů, verze závislostí/zastaralé výsledky a zveřejněná ID kontrol. Nezpracované JSON bezpečnostních upozornění, soukromé poznámky k doporučením a stažená data korpusu nejsou **zveřejněny** v této zprávě.

Vygenerované části níže zpřístupňují pouze necitlivé důkazy o spouštění/závislostech/a odkazech. Zablokovaná nebo neúspěšná kontrola je záměrně zachována, nikoli nahrazena shrnutím, které by působilo jako úspěch.

<!-- GENERATED_EVIDENCE -->

### A. Inventář závislostí a rozhodnutí o verzích

Níže uvedené importy Pythonu jsou tam, kde je to možné, namapovány na distribuční balíčky. Moduly standardní knihovny a místní moduly repozitáře jsou odděleny; lexikální inventář importů nedokáže zjistit všechny možné dynamicky načítané závislosti. Nainstalované verze popisují izolované prostředí kontroly, nikoli univerzální uzamykací soubor uložený v repozitáři.

Strojově čitelný [inventář závislostí](../../REVIEW_DEPENDENCIES.json) obsahuje mapování importů podle zdrojových souborů/a balíčků R, každou položku v obou uzamykacích souborech npm (bez přihlašovacích údajů registru/adresy URL), přímé manifesty, soubory requirements a izolované ověřovací prostředí. Hodnoty SHA-256 uzamykacích souborů svazují tento inventář s prověřenými soubory.

| Importovaný kořenový modul | Distribuční balíček / nainstalovaná verze | Zdrojové soubory |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Standardní knihovna Pythonu | 1 |
| `collections` | Standardní knihovna Pythonu | 5 |
| `common` | modul lokální v repozitáři | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Standardní knihovna Pythonu | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Standardní knihovna Pythonu | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Standardní knihovna Pythonu | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Standardní knihovna Pythonu | 2 |
| `random` | Standardní knihovna Pythonu | 8 |
| `rlboard` | modul lokální v repozitáři | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Standardní knihovna Pythonu | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Standardní knihovna Pythonu | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Standardní knihovna Pythonu | 4 |
| `zipfile` | Standardní knihovna Pythonu | 4 |

Jediným nalezeným sledovaným souborem požadavků Pythonu v rozsahu je `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, ve kterém nejsou uvedeny žádné verze. Ostatní lekce se spoléhají na pokyny/k importům, nikoli na úplný sdílený soubor se zámkem závislostí.

**Přímý inventář balíčků R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Verze/ani stav zastaralosti nebyly bez R ověřeny; tranzitivní balíčky instalované těmito metabalíčky zde nejsou jednotlivě uzamčeny.

| manifest npm | Přímá závislost | Deklarovaný rozsah |
|---|---|---|
| `package.json` (vývojové závislosti) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (závislosti) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (závislosti) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (závislosti) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (vývojové závislosti) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (vývojové závislosti) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (vývojové závislosti) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (vývojové závislosti) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (vývojové závislosti) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (vývojové závislosti) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (vývojové závislosti) | `vue-eslint-parser` | `^10.0.0` |

Byly zkontrolovány soubory se zámkem závislostí v kořenovém adresáři i v kvízu. Kořenový manifest PDF deklaruje docsify-to-pdf 0.0.5; registr také uváděl 0.0.5 jako nejnovější verzi, což nedokazuje, že její tranzitivní graf ani vykreslování PDF jsou bezpečné. Selhání auditu zůstává nevyřešeno.

| Závislost kvízu nahlášená příkazem npm outdated | Aktuální | Požadovaná | Nejnovější v registru |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Kompilátor 3.6 RC a Vue I18n 12 alpha nebyly přijaty. Router 5 a ESLint 10 jsou další kandidáti na hlavní verze, které nebyly bez upozornění povýšeny ani prezentovány jako otestované validací Router 4 / a ESLint 9. Všechny stávající deklarované rozsahy byly splněny. Jediným nainstalovaným balíčkem Pythonu označeným jako zastaralý byl mpmath 1.3.0 oproti verzi 1.4.1; nainstalovaný SymPy vyžaduje `mpmath>=1.1.0,<1.4`, takže bezhlavá aktualizace by tento požadavek porušila.

**Zastaralá/rozhraní, jejichž použití bylo znovu reprodukováno:** sklearn `multi_class`; hodinové rozhraní pandas `H` a `as_matrix`; NumPy `np.float`; smíšené typy `corr`; seaborn `FacetGrid(size=...)` a poziční `lineplot`; TextBlob `translate`; starší kontrakty Gym pro reset/step/render. V kontrolovaných anglických zdrojích časových řad nebylo nalezeno žádné volání `mean_squared_error(squared=...)` , proto nebyla provedena žádná spekulativní náhrada.

**Prohlížečové/závislosti CDN:** Za běhu byla pozorována verze Docsify 4.13.1. HTML stránky s kuchyní odkazuje na ONNX Runtime Web 1.9.0. Skutečná aplikace v prohlížeči načetla tento runtime/model, odmítla prázdný výběr a vrátila japanese pro soy sauce, což odpovídá nativní inferenci ONNX. Tyto zběžné kontroly nedokazují funkčnost všech kombinací, přesnost, integritu CDN ani podporu budoucích verzí prohlížeče.

### B. Protokol původního spouštění notebooků

Jde o výsledky původního výchozího stavu, nikoli o aktualizované součty po samostatných opravách. Doby jsou měření jednotlivých procesů notebooků, nikoli součet celkového času.

| Notebook | Výsledek výchozího stavu | Sekundy |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | selhalo | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blokováno – R není k dispozici | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | úspěšné | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | úspěšné | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blokováno – R není k dispozici | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | úspěšné | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | úspěšné | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blokováno – R není k dispozici | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | úspěšné | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | úspěšné | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blokováno – R není k dispozici | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | úspěšné | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | selhalo | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | úspěšné | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | úspěšné | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blokováno – R není k dispozici | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | úspěšné | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | úspěšné | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blokováno – R není k dispozici | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | selhalo | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | úspěšné | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blokováno – R není k dispozici | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | úspěšné | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | úspěšné | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | úspěšné | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | úspěšné | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blokováno – R není k dispozici | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | selhalo | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | úspěšné | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blokováno – R není k dispozici | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | selhalo | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | selhalo | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | selhalo | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | selhalo | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | selhalo | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | selhalo | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | selhalo | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | selhalo | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | selhalo | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | selhalo | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | úspěšné | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | selhalo | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | úspěšné | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | selhalo | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | selhalo | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | selhalo | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | selhalo | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | selhalo | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | selhalo | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | selhalo | 41.7 |
| `PyTorch_Fundamentals.ipynb` | úspěšné | 18.6 |

Bylo také provedeno soupisné zmapování devíti zdrojů Rmd, ale nebyly vykresleny. Nezpracované chyby, varování a spuštěné kopie zůstávají neveřejné. Některé původní notebooky interně potlačují varování, takže jejich zachycení není vyčerpávající. Upozornění smyčky událostí Jupyteru ve Windows/a nefatální varování modelů nebyla nesprávně označena jako úspěšné vyřešení zastaralých funkcí.

### C. Externí cíle vracející stav 404/410 ve výchozím stavu

Stav HTTP je pouze momentka, nikoli důkaz trvalého vyřazení. Adresy URL jsou uvedeny jako kód, aby tato příloha s důkazy nepředstavovala známé nefunkční cíle jako doporučené výukové odkazy. Jedenáct vyřazených cílů kvízů R bylo nahrazeno v #1099; zbývající cíle z výchozího stavu je stále třeba upravit a/znovu ověřit.

| Stav | Původní cíl |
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

Čtyři chybějící interní odkazy byly dvě cesty k obrázkům v regresních R noteboocích (`../images/slope.png`, `../images/calculation.png`) a chybějící `https://` na URL balíčku janitor v R notebooku a souboru Rmd. #1048 se týká těchto i souvisejících cest z předchozích lekcí; nebyl považován za již sloučený.

### D. Skupiny reprodukovatelných příkazů a jejich omezení

V dochovaných skriptech relací jsou zaznamenány přesné argumenty a příprava kopií určených k odstranění. Následující položky jsou skupiny příkazů, nikoli tvrzení, že každé volitelné spuštění proběhlo úspěšně.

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

Výše uvedené příkazy kvízu proběhly v novém grafu úspěšně; test produkčních prostředků proběhl úspěšně dvakrát. Zdokumentované `/ml-test/` sestavení se základní cestou i trasa v prohlížeči rovněž proběhly úspěšně. Starý zmrazený proxy testovací nástroj PR-1089 není obecným testem Vite a nebyl prezentován jako úspěšný test nové aplikace.

Klasifikace kandidátů/spuštění posilovacího učení probíhala v kopiích určených k odstranění. Instalační příkazy byly vynechány, aby nedošlo ke změnám ve sdíleném validačním prostředí; buňky kombinující instalaci a/import si své importy ponechaly. Trénovací smyčky nebyly zkráceny. Počáteční selhání Gymu kvůli přeskočenému importu a vypršení časového limitu Q-learningu při krátkém rozpočtu byly chybami v rozpočtu testovacího nástroje; konečné výsledky úplného běhu jsou zaznamenány samostatně, nikoli zamlčeny./Řešení sentimentu později úspěšně prošlo všemi šesti buňkami po přípravě místní volně šiřitelné knihy Project Gutenberg č. 1342 a instalaci prostředku NLTK. Tento místní testovací soubor nebyl zařazen do repozitáře a liší se od úspěšného požadavku na externí překladovou službu, který byl omezen kvůli příliš vysokému počtu požadavků.

Audit npm v kořenovém adresáři selhal; vykreslení R `punkt_tab` a běhy jádra, sestavení kontejneru, úplná řešení hotelových recenzí i jediné sjednocené opakované spuštění veškerého obsahu po opravách zůstávají nedokončené. Tyto mezery neumožňují obecné tvrzení, že vše je v pořádku nebo že byly vyřešeny všechny bezpečnostní problémy.

Audit npm v kořenovém adresáři selhal; vykreslení R/a běhy jádra, sestavení kontejneru, úplná řešení hotelových recenzí i jediné sjednocené opakované spuštění veškerého obsahu po opravách zůstávají nedokončené. Tyto mezery neumožňují obecné tvrzení, že vše je v pořádku nebo že byly vyřešeny všechny bezpečnostní problémy.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->