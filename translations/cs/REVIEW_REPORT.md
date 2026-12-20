# Kontrola stavu repozitáře

Datum kontroly: **9. prosince 2026**. Původní výchozí stav: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Pozdější opravy a ověření kandidátů používaly jednotlivě označené větve popsané níže; jde o **nikoli** jediné čisté potvrzení stavu všech výukových materiálů po opravách.

Kontrola se řídila `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, a `TROUBLESHOOTING.md`. Sparse checkout nezahrnoval generované `translations/` ani `translated_images/`. Opravy se týkají pouze anglických zdrojů; generované překlady kurikula je nutné znovu synchronizovat pomocí Co-op Translator. Stávající autoři, poděkování, licence a zástupné části cvičení pro studenty byly zachovány.

## 1. Shrnutí

**Celkový stav: 5/10, předběžné.** Jde o úsudek správce, nikoli o statistické hodnocení kvality. Provedení, technická přesnost, odkazy, bezpečnostní ověření a automatizace údržby dostávají každý 1/2: byly ověřeny podstatné zlepšení, ale žádná z těchto oblastí není plně vyřešena. Skóre nelze chápat jako schválení vydání.

Původní záznam provádění obsahuje **51 notebooků: 20 prošlo, 22 selhalo a 9 bylo zablokováno, protože R nebylo k dispozici**. Z 42 notebooků Python se zpočátku úspěšně dokončilo 20; do těchto surových počtů jsou zahrnuta i prázdná cvičení. Následná cílená opakovaná spuštění ověřila opravená řešení, obnovenou strukturu úvodních souborů, skutečné predikce Flask, inferenci ONNX, kvízovou aplikaci a navigaci Docsify. Úspěšný prázdný úvodní soubor je pouze kontrolou syntaktického analyzátoru/a smoke testem spuštění, nikoli dokončením lekce.

Bylo otevřeno devět cílených PR s opravami. GitHub následně oznámil, že všech devět bylo sloučeno; ke sloučení došlo mimo příkazy pro sloučení v této relaci. Všech 25 již dříve otevřených PR bylo zkontrolováno s ochranou proti změně cílové větve; dvě kontroly běhu byly aktualizovány po dokončení jejich dlouhých běhů. Sedm původních issues zůstává otevřených; jejich stav a návrhy komentářů jsou uvedeny níže.

### 10 hlavních zbývajících rizik a rozhodnutí

1. **Únik dat při vyhodnocování:** klasifikační data se převzorkují před rozdělením na trénovací/a testovací sadu v původním zdroji. #1069 je podstatná oprava; její společné ověření v Pythonu s #1070 prošlo, ale stále vyžaduje kontrolu správce.
2. **Neúplná kvalifikace napříč jazyky:** devět notebooků R a devět zdrojů Rmd nebylo spuštěno ani/vykresleno. Kompatibilitu balíčků R a HTML generované pomocí R nelze potvrdit běhy Pythonu.
3. **Zastaralá rozhraní pro posilované učení:** #Řešení Gymnasium v 1087 se spouští, ale migrace stále čeká na kontrolu v rámci existujícího funkčního PR. Jeden stochastický běh dosáhl průměrné odměny 190.17; to nepotvrzuje, že úloha CartPole-v1 byla vyřešena.
4. **Nevyřešený bezpečnostní backlog:** výchozí stav obsahoval 26 upozornění Dependabot a 60 upozornění skenování kódu. Čisté místní audity vybraných prostředí tato upozornění neuzavírají ani nepotvrzují bezpečnost celého repozitáře.
5. **Generované HTML R:** 57 upozornění skenování kódu se týká generovaného HTML R/a obsahu dodavatelů. Znovu generujte pomocí podporovaného řetězce nástrojů R a proveďte nové skenování; neupravujte ručně přibalené/minifikované knihovny.
6. **Předpoklady pro externí data:** Řešení recenzí hotelů vyžadují samostatně získanou datovou sadu Kaggle a odvozené soubory. Nebyly obcházeny požadavky na ověření, licencování ani stažení datové sady.
7. **Sémantika ARIMA:** kompatibilita hodinových/tenzorů je opravena, ale opravy horizontu v README/a os v #1072 představují samostatné rozhodnutí při kontrole. Neslučujte tabulku s dalším cílovým horizontem v #1065.
8. **Zbývající dluh v odkazech:** 29 jedinečných externích cílů zpočátku vracelo stav 404/nebo 410 a 32 nebylo možné ověřit. Jedenáct zrušených koncových bodů kvízů R bylo nahrazeno, ale kompletní kontrola odkazů nebyla znovu provedena na jediné konečné společné revizi.
9. **Neúplné automatizované kontroly:** stávající pracovní postupy sestavení nekvalifikují při každém PR všechna řešení v Pythonu a/R, předpoklady datových sad ani odkazy. Automatické slučování v repozitáři je vypnuté; nebylo obcházeno.
10. **Původ vydání stále využívá artefakty ze šablony:** propojení výstupu SLSA je opraveno, ale pracovní postup stále vytváří zástupné artefakty. Správce musí vybrat skutečné artefakty vydání, nebo nepoužívanou šablonu odstranit.

### Prostředí a pokrytí

| Oblast | Naměřený výsledek |
|---|---|
| Python | Izolované prostředí Python 3.11.14; spuštění zdrojů v dočasných kopiích |
| Testovaný základní zásobník | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Další testovaná prostředí | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / kontejner | `Rscript` není k dispozici; linuxový engine Dockeru není dostupný. Netvrdíme, že bylo sestaveno prostředí R 4.x ani devcontainer |
| Integrita kvízů | 52 anglických ID kvízů, 156 otázek, přesně jeden klíč správné odpovědi na otázku |
| Soupis odkazů | 1 409 výskytů extrahovaných odkazů; 570 jedinečných externích URL: 509 úspěšných, 29 HTTP 404/410, 32 blokovaných/neověřených; čtyři skutečně chybějící interní cíle |
| Docsify | Vykreslena verze 4.13.1; kořenový postranní panel měl 19 odkazů; navigace lekce regression-tools se vykreslila s 15 odkazy v postranním panelu a ID kvízů 9/10 |
| Kontrola obsahu | Cílená technická kontrola selhání, rozhraní API, pořadí vyhodnocování, sémantiky předpovědí a kvízů; nejde o vyčerpávající nezávislé ověření každého tvrzení v textu, grafu ani autorského údaje |

Závislosti/Soupis importů zahrnuje pomocné nástroje a buňky notebooků v Pythonu, manifest požadavků Pythonu, oba manifesty npm/a zamykací soubory i deklarace knihoven R. Níže uvedené počty a zastaralá rozhraní API jsou spolehlivější než předpoklad, že každá deklarovaná závislost je samostatně připnutá nebo otestovaná.

## 2. Výsledky jednotlivých lekcí

Tabulka rozlišuje spuštěné řešení od úvodního souboru obsahujícího cvičení. **Blokováno, R** znamená, že nebyl kvalifikován ani notebook R, ani odpovídající Rmd. **N/A** znamená, že v dané lekci není odpovídající notebook, nikoli že byl její text nezávisle ověřen.

Sloupec nefunkčních odkazů uvádí počet jedinečných externích cílů vracejících stav 404/nebo 410 v původním snímku v rámci stromu dané lekce. Nula nevylučuje blokované požadavky, obsah soft-404, obecné odkazy na domovskou stránku kvízů ani chybějící interní cíle. Všech 26 posuzovaných dvojic kvízů a souborů README anglických lekcí bylo opraveno a ověřeno podle aktuálních názvů na #1097.

| Lekce | Běhy (Python/R) | Problémy s přesností / omezení | Zastaralá rozhraní API | Nefunkční odkazy, výchozí stav | Opatření |
|---|---|---|---|---:|---|
| 1. Úvod do strojového učení | N/A / N/A | Tři pojmy v kvízu vyžadovaly přesnější formulaci; netvrdíme, že veškeré ML simuluje mozek | Při cílené kontrole textu nebyla zjištěna žádná | 0 | #1104 mění čtyři anglické řetězce v kvízu |
| 2. Historie strojového učení | N/A / N/A | Při cílené kontrole nebyla zjištěna žádná technická chyba; historická tvrzení nebyla vyčerpávajícím způsobem znovu ověřena ze zdrojů | N/A | 0 | Odkazy v kvízech opraveny; ponechat následnou kontrolu obsahu |
| 3. Spravedlnost | N/A / N/A | Náhrady zdrojů o odpovědné AI byly nezávisle ověřeny | Zrušené cíle zdrojů | 0 | #1046 zkontrolováno; automatické sloučení zamítnuto zásadami repozitáře |
| 4. Techniky strojového učení | N/A / N/A | Nebyla zjištěna žádná cílená chyba; nejde o úplné potvrzení přesnosti | N/A | 0 | Odkazy v kvízech opraveny |
| 5. Nástroje pro regresi | Řešení prošlo; smoke test obnoveného úvodního souboru prošel / Blokováno, R | Prázdný úvodní soubor musí zůstat cvičením, nikoli zkopírovaným řešením | Nic, co by blokovalo řešení v Pythonu | 1 | #1096 sloučeno; ověření v R je stále nutné |
| 6. Regresní data | Úvodní soubor Pythonu/řešení prošlo / Blokováno, R | Nebyla zjištěna žádná nová chyba při spuštění | Nebylo nalezeno žádné rozhraní API Pythonu, které by blokovalo postup | 0 | Zachovat rozdíl mezi výstupem řešení a cvičením pro začátečníky |
| 7. Lineární / polynomiální regrese | Python prošel / Blokováno, R | Navrhovaná náhrada v #1057 odkazuje na část o logaritmické transformaci | Odkaz na zdroj, nikoli rozhraní API modelu | 3 | Návrh vloženého odkazu na polynomiální část zveřejněn; #1048 se týká několika odkazů R/a obrázků |
| 8. Logistická regrese | Python prošel / Blokováno, R | Nebyla zjištěna žádná nová chyba při spuštění | Odstraněný cíl dokumentace pandas vyžaduje správně odpovídající náhradu | 1 | Zachovat sémantiku modelu; dokončit ověření R/a odkazů |
| 9. Webová aplikace UFO | Řešení prošlo; smoke test úvodního souboru prošel / N/A | Testy skutečné predikce/a pořadí příznaků prošly po opravách ověření/a nastavení; bez tvrzení o přesnosti | V nezměněném trénovacím notebooku zůstávají varování | 0 | #1096 a #1100 sloučeny |
| 10. Úvod do klasifikace | Řešení prošlo; znovu spuštěno také s kandidátními opravami / Blokováno, R | SMOTE musí následovat po rozdělení původních dat; starý vyvážený soubor CSV je nutné znovu vygenerovat | Oprava pořadí vyhodnocování, nejen syntaxe | 2 | #1069 zkontrolováno; prošly čtyři společné běhy řešení v Pythonu |
| 11. První klasifikátory | Výchozí běh selhal; kandidátní řešení prošlo / Blokováno, R | Zachovat výslovný záměr OvR a zároveň odstranit zastaralý argument | Odstraněno `multi_class` | 3 | #1070 + #Společný běh 1069 prošel; nejde o nezávislé CI nad hlavou PR |
| 12. Další klasifikátory | Řešení prošlo; opakovaný běh kandidáta také prošel / Blokováno, R | Přebírá klasifikační data/a problém pořadí vyhodnocování | Nebylo zjištěno žádné samostatné blokující rozhraní API | 2 | #1069; R a zdrojové odkazy je stále třeba ověřit |
| 13. Aplikovaná klasifikace | Řešení prošlo; nativní i prohlížečová inference ONNX prošla / N/A | Stejná obava z úniku dat; smoke test inference není ověřením přesnosti | Existující běhové prostředí CDN pro prohlížeč také načetlo model | 0 | #1069 zkontrolováno; vektor sójové omáčky vytvořil výstup `japanese` v obou běhových prostředích |
| 14. Vizualizace shlukování | Výchozí běh selhal; opravené úplné řešení prošlo / Blokováno, R | Korelace omezit na číselné příznaky | `corr` smíšené typy; seaborn `FacetGrid(size=...)` | 3 | #1098 sloučeno; číselné/invarianty grafu prošly |
| 15. K-means | Výchozí běh selhal; opravené úplné řešení prošlo / Blokováno, R | Testovací notebook nesprávně klasifikuje spojitou cílovou proměnnou; záměrně nebyl přepracován | Poziční argumenty seaborn `lineplot`; buňka s textem označena jako Python | 2 | #1098 sloučeno; kontroly lokte/a shluků prošly; u testovacího notebooku je nutné rozhodnutí o modelování |
| 16. Úvod do NLP | N/A / N/A | Kromě balíčků Pythonu je nutné nainstalovat i zdroje NLTK | Korpus/předpoklady týkající se zdrojů | 0 | Nepovažovat instalaci balíčku za instalaci korpusu |
| 17. Úlohy NLP | N/A / N/A | U příkladů obsahujících pouze text se netvrdí, že byly spuštěny | Zrušený externí cíl/zdroje korpusu | 1 | Vybrat náhradní zdroj |
| 18. Překlad / sentimentu | Ve výchozím stavu chyběl místní text; všech šest buněk řešení později prošlo po doplnění předpokladů / N/A | Kniha ve veřejné doméně + `punkt_tab` nutné; nahrazující překladová služba omezovala počet požadavků | Odstraněno `TextBlob.translate()` z textu | 0 | #1071/#1062 zkontrolováno; schválení závislosti zůstává nevyřešeno v soukromé komunikaci |
| 19. Recenze hotelů 1 | Smoke test úvodního souboru prošel; řešení blokoval předpoklad / N/A | Je vyžadována datová sada Kaggle; úplné řešení nebylo kvalifikováno | Kromě blokujícího problému s daty nelze učinit závěr o rozhraní API | 0 | #1096 sloučeno; získat povolenou datovou sadu a spustit znovu |
| 20. Recenze hotelů 2 | Smoke test úvodního souboru prošel; tři řešení blokoval předpoklad / N/A | Zdrojově/filtrovaná data hotelů jsou nutná; přesnost výstupu nebyla ověřena | Kromě blokujícího problému s daty nelze učinit závěr o rozhraní API | 0 | #1096 sloučeno; po povolené přípravě dat spustit všechny fáze |
| 21. Úvod do časových řad | Výchozí běh selhal; úplné opravené řešení prošlo za 46.25 s / N/A | Ověřeno přesné zachování vstupu o 26 304 řádcích | Velká písmena v označení hodinové frekvence | 0 | #1101 sloučeno; zahrnuty všechny kopie pomocných nástrojů |
| 22. ARIMA | Výchozí běh selhal; úplné řešení kompatibility prošlo za 581.67 s / N/A | Horizont/textu/problém s osami zůstává samostatný; uvedená MAPE závisí na konkrétním běhu | `H` frekvence, odstraněna `as_matrix` | 0 | #1101 sloučeno; #1072 zkontrolováno, #1065 požaduje změny |
| 23. SVR | Výchozí běh selhal; řešení prošlo za 45.81 s / N/A | Funkční notebook záměrně končí u `x_train, y_train = None`; nejde o chybu dokončeného řešení | Odstraněno `as_matrix`, hodinová výchozí nastavení | 0 | #1101 sloučeno; varování týkající se názvů příznaků přetrvává |
| 24. Q-learning | Výchozí běh selhal; obě kandidátní řešení prošla / N/A | Hlavní běh 78.5 s, zadání 156.9 s; stochastické časy a výstupy nejsou zaručeně deterministické | Odstraněno `np.float`; odsazení v README | 0 | #1088 zkontrolováno na základě důkazů z posledního úplného běhu |
| 25. Gym | Výchozí běh selhal; úplné kandidátní řešení prošlo za 1 207.9 s / N/A | 100 000 trénovacích epizod; průměrná odměna při vyhodnocení 190.17/100 epizod, nejde o tvrzení, že úloha byla vyřešena | Gym na Gymnasium; rozhraní API reset/step/a render | 1 | #1087 zkontrolováno; sloučit #1082; desktopové rozhraní neověřeno |
| 26. Aplikace v reálném světě | N/A / N/A | Nebyla zjištěna žádná cílená technická chyba | Zrušené zdroje pro nasazení/a segmentaci | 2 | Odkazy v kvízech opraveny; výběr zdrojů je stále třeba dokončit |
| Dodatek k ladění navíc | N/A / N/A | Není definována anglická dvojice kvízu; nevymýšlet ani znovu nepoužívat nesouvisející ID hodnocení | N/A | 0 | Vlastník kurikula musí rozhodnout, zda jde o hodnocenou lekci, nebo nehodnocený dodatek |
| Doplněk: základy PyTorch | Celý notebook proběhl za 18,6 s / N/A | Provedení není úplným potvrzením pedagogického/obsahu | V testovaném PyTorch nebylo zjištěno žádné blokující API | Viz inventář v kořenovém adresáři | Ponechat odděleně od 26 klasických hodnocení ML |

Všech 27 souborů README/k dodatku k lekcím obsahovalo značky úloh,/výzev/k revizi nebo ověření znalostí. Tato strukturální kontrola nedokládá kvalitu ani úplnost jednotlivých cvičení. Navigace v kořenovém adresáři uvádí 25 očíslovaných lekcí a dva dodatky, zatímco repozitář popisuje 26 hodnocených lekcí; tuto prezentaci upřesněte, aniž byste měnili zásluhy autorů nebo vymýšleli hodnocení.

### Kontroly aplikací

Oprava Flasku má deset cílených testů, které používají model natrénovaný ze skutečného řešení notebooku v dočasném datovém stromu. Pokrývají platné/přeházené/desetinné příznaky, přesnou kardinalitu, chybějící/nadbytečný/duplicitní/nenumerický/ne konečný/vstup mimo rozsah, včetně hraničních hodnot, umístění modelu při spuštění z jiného pracovního adresáře, pokyny pro chybějící model a přímé spuštění bez režimu ladění. Starý sledovaný soubor pickle nebyl nahrazen ani prezentován jako přenositelný model.

Model ONNX pro klasifikaci aplikovanou na data se načetl v ONNX Runtime 1.32.0 a vrátil `thai` pro testovací vstup s nulovým vektorem typu float32 a tvarem `(1, 380)`. Skutečná webová aplikace také načetla běhové prostředí z CDN/model: po výběru sójové omáčky vrátil `japanese`, což odpovídá nativní inferenci s nastaveným příznakem 327. Prázdný výběr vyvolal očekávanou validační zprávu; nebyly zaznamenány žádné chyby inference. Jde o kontroly načtení,/vstupu/výstupu a uživatelského rozhraní, nikoli o ověření přesnosti ani všech kombinací vstupů.

## 3. Třídění problémů

Bylo načteno všech sedm otevřených problémů pomocí `gh issue list --state open --limit 500` a strukturovaných polí. Všech sedm je platných vzhledem k příslušnému původnímu stavu; žádný nebyl potichu uzavřen jako zastaralý ani označen za opravený jen proto, že existuje kandidátní PR.

Následující komentáře jsou návrhy, nebyly zveřejněny jako komentáře k problémům. Štítky jsou doporučení, nikoli tvrzení, že byly použity. Do těchto veřejných komentářů k problémům nepatří žádné informace o zranitelnostech.

| # | Název | Kategorie | Reprodukce / stav | Doporučená akce |
|---|---|---|---|---|
| #1084 | Odkaz na datovou sadu úlohy nefunguje (Poetická licence / Emily Dickinson) | Nefunkční odkaz / datová podmínka | Platné; náhradní koncový bod PoetryDB vrátil 446 básnických záznamů a lokální test sentimentu proběhl úspěšně | Odkaz #1085; revize správcem a po sloučení uzavřít/potvrzeno |
| #1081 | 8-Posilované učení/2-Gym zastaralý | Chyba / závislost | Platné selhání starého API; #kandidát 1087 se plně spustí | Sloučit #1087/#1082; migraci neslučovat automaticky |
| #1063 | 7-Časové řady/2-Chyby ARIMA | Obsah / správnost prognózy | Platná chyba horizontu/vykreslování, nezávislá na opravené kompatibilitě pandas | Prověřit #1072; upřednostnit před #1065; ponechat otevřeným, dokud nebude ověřena sémantická oprava |
| #1061 | funkce translate nebyla nalezena v textblob | Chyba / odstraněné API | Platné pro aktuální TextBlob; navržená náhrada narazila na omezení počtu požadavků | Sloučit #1071/#1062; rozhodnutí o závislosti zůstává soukromé |
| #1059 | multi_class použitá v tutoriálu, v sklearn 1.5 zastaralá | Chyba / odstraněné API | Aktuální řešení selhalo; kandidát s explicitním OvR prošel | Prověřit #1070 s #1069; upřednostnit před #1060 |
| #1056 | Odkaz na příklad polynomické regrese je zastaralý | Nefunkční odkaz | Platné; navržená nová stránka problém řeší, ale její podsekce je chybná | Použít vložený návrh na #1057; vhodný malý dokumentační úkol, již má aktivní PR |
| #1055 | SMOTE před train_test_split kontaminuje vyhodnocení | Obsah / správnost vyhodnocení | Platné; syntetické vzorky nesmějí vstupovat do testovací distribuce | Prověřit #1069, znovu vytvořit data a prověřit metriky; nejde o vhodnou modelovací změnu pro začátečníky |

**Návrh pro #1084:** „Děkujeme za nahlášení. Odkaz na korpus v úloze je třeba nahradit. Ověřil jsem koncový bod PoetryDB navržený v #1085: JSON obsahuje názvy a verše básní a příklad sentimentu TextBlob se uloženým souborem/spustí. Prohlédněte si prosím tuto cílenou náhradu; problém by měl zůstat otevřený, dokud nebude aktualizace úlohy sloučena a potvrzena.“

**Návrh pro #1081:** „Potvrzeno při použití aktuálních závislostí. Celé řešení #1087 nyní běží s Gymnasium, včetně 100 000 trénovacích epizod a výstupu GIF v bezobrazovkovém prostředí. Tím se ověřuje spuštění, nikoli skóre vyřešené úlohy ani vykreslení na stolním počítači. Sloučte prosím překrývající se změny v #1082 a tuto položku uzavřete až po kontrole a sloučení migrace.“

**Návrh pro #1063:** „Potvrzeno. Opravy kompatibility v #1101 samy o sobě neřeší sémantiku cíle prognózy a vykreslování popsanou v README. #1072 se těmito problémy zabývá; #1065 místo toho přidává další cíl pro tříkrokový horizont. Před uzavřením ověřte horizonty 1 a 3 a sjednoťte README s řešením.“

**Návrh pro #1061:** „Potvrzeno: aktuální TextBlob již nenabízí translate(). #1071 nabízí samostatnou závislost pro překlad, zatímco #1062 způsobuje, že staré volání nelze spustit. Náhradní požadavek na živou službu byl během revize omezen limitem, proto se neuvádí, že je plně kvalifikován. Před uzavřením prosím rozhodněte o podporovaném přístupu k volitelné službě.“

**Návrh pro #1059:** „Potvrzeno v aktuálním prostředí scikit-learn. Po společném použití #1070 a samostatné opravy pořadí vyhodnocení v #1069 se spustí všechna čtyři řešení klasifikace v Pythonu. Jde o důkazy ze společně aplikované opravy, nikoli o nezávislé CI na hlavě každého PR. Prověřte prosím explicitní změnu OneVsRestClassifier namísto ponechání zastaralého hlavního volání.“

**Návrh pro #1056:** „Potvrzeno. Navržená náhradní stránka v #1057 existuje, ale její část odkazuje na logaritmickou transformaci, nikoli na příklady polynomů. Vložený návrh nyní odkazuje na aktuální část s příklady polynomické regrese. Použijte prosím tuto cílenou opravu a nechte automaticky znovu synchronizovat překlady vygenerované z angličtiny.“

**Návrh pro #1055:** „Rozdělení po převzorkování narušuje distribuci pro vyhodnocení.“ #1069 přesouvá převzorkování do trénovacích dat; všechny čtyři notebooky řešení v Pythonu se s ním a #1070 spustí. Před uzavřením prosím znovu vygenerujte původní vyčištěný nevyvážený CSV soubor, místo abyste použili dříve vyvážený artefakt, a zkontrolujte výsledné metriky na vyhrazených testovacích datech.“

## 4. Revize žádostí o stažení

Původní inventář používal `gh pr list --state open --limit 200`. Všech 25 existujících PR bylo posouzeno z hlediska rozsahu, revize větve, kontrol, CLA, konfliktů,/stavu sloučení, vygenerovaných překladů a stáří. Revize byly zveřejněny až po potvrzení, že PR je stále otevřený na kontrolované revizi; nesprávné ukotvení příkladu polynomů obdrželo skutečný vložený návrh na GitHubu.

Sloupec CI níže obsahuje kontroly, které GitHub uváděl na zachyceném snímku. Úspěšná kontrola CLA nebo CodeQL neznamená, že byl spuštěn notebook. Původní metadata sloučení uváděla, že sloučení je možné, ale blokované/požadavkem na revizi; pozdější odpovědi se seznamem někdy uváděly `UNKNOWN`, což nedokazuje, že konflikt nebo podmínka revize zmizely.

Stáří a neaktivita jsou rozdíly kalendářních dnů v UTC k 9. prosinci 2026, vypočtené z časů vytvoření/a aktualizace zachycených před zveřejněním těchto revizí. Nejde o měření uplynulých hodin ani o důvod automaticky uzavřít jinak platnou opravu.

<!-- PR_TABLE -->

| # | Název | Stáří / dní neaktivity | Snímek CI | Riziko | Rozhodnutí / skutečná revize |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Oprava odstraněného np.float a chyby odsazení v 1-QLearning | 8 / 8 | licence/cla: SUCCESS | Funkční změna lekce | Celý kandidát prošel; lidská revize; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrace lekce 2-Gym ze starého Gym na Gymnasium | 8 / 8 | licence/cla: SUCCESS | Funkční migrace; učení nedeterministické | Celý kandidát prošel; sloučit #1082; lidská revize; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Oprava načítání hodinových dat v pandas 3 | 8 / 8 | licence/cla: SUCCESS | Částečné pokrytí kompatibility | Doporučit uzavření; nahrazeno sloučeným #1101; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Obnovení možnosti stáhnout korpus poezie pro úlohu analýzy sentimentu v NLP | 13 / 13 | licence/cla: SUCCESS | Malá změna dokumentace zdroje dat | Koncový bod/lokální sentiment ověřen; rozhodnutí správce; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Aktualizace kódu v README pro shlukování | 19 / 19 | licence/cla: SUCCESS | Smíšený rozsah pracovního postupu; neplatný notebook | Požadovány změny; rozdělit/odstranit nahrazené změny; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrace příkladů Gym na Gymnasium | 31 / 18 | licence/cla: QUEUED | Překrývající se funkční migrace | Sloučit s #1087; samostatná revize nebyla spuštěna; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | údržba(i18n): synchronizace překladů s nejnovějšími změnami zdroje | 33 / 32 | Analýza (actions): ÚSPĚŠNĚ; Analýza (javascript-typescript): ÚSPĚŠNĚ; Analýza (python): ÚSPĚŠNĚ; licence/cla: QUEUED; CodeQL: SUCCESS | Vygenerované překlady; mimo rozsah úprav | Revize překladů správcem; neslučovat automaticky; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Oprava cílů prognózy ARIMA a os grafu | 33 / 0 | Analýza (actions): ÚSPĚŠNĚ; Analýza (javascript-typescript): ÚSPĚŠNĚ; Analýza (python): ÚSPĚŠNĚ; CodeQL: SUCCESS; licence/cla: SUCCESS | Správnost prognózy | Navržený horizont/ověření vykreslení; lidská revize; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Náhrada odstraněného překladového API TextBlob | 33 / 0 | Analýza (actions): ÚSPĚŠNĚ; Analýza (javascript-typescript): ÚSPĚŠNĚ; Analýza (python): ÚSPĚŠNĚ; CodeQL: SUCCESS; licence/cla: SUCCESS | Nová služba/závislost; omezení rychlosti za běhu | Navržené změny; čeká se na soukromé rozhodnutí o závislosti; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Náhrada zastaralého parametru LogisticRegression multi_class parametr | 33 / 0 | Analýza (actions): ÚSPĚŠNĚ; Analýza (javascript-typescript): ÚSPĚŠNĚ; Analýza (python): ÚSPĚŠNĚ; CodeQL: SUCCESS; licence/cla: SUCCESS | Odstraněné API; zachovat sémantiku OvR | Společná spuštění Pythonu prošla; lidská revize; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Použití SMOTE pouze po rozdělení trénovacích a testovacích dat | 33 / 0 | Analýza (actions): ÚSPĚŠNĚ; Analýza (javascript-typescript): ÚSPĚŠNĚ; Analýza (python): ÚSPĚŠNĚ; CodeQL: SUCCESS; licence/cla: SUCCESS | Únik informací při vyhodnocení / metriky | Společná spuštění Pythonu prošla; lidská/revize; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Oprava výstupní tabulky a vykreslení lekce ARIMA | 33 / 33 | licence/cla: SUCCESS | Nesprávný čtvrtý cíl | Požadovány změny; upřednostnit #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Oprava příkladu TextBlob translate v 3-Translation-Sentiment | 35 / 33 | licence/cla: SUCCESS | Cvičení zůstává nespustitelné | Sloučit přístup s podporovaným řešením v #1071; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Oprava: multi_class chyba zastaralého parametru | 38 / 32 | licence/cla: SUCCESS | Zastaralé hlavní volání zůstalo zachováno | Požadovány změny; upřednostnit #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Oprava nefunkčního odkazu na příklady polynomické regrese (#1056) | 41 / 33 | licence/cla: SUCCESS | Cíl odkazu vede na nesprávnou podsekci | Požadovány změny; vložena náhrada; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licence/cla: QUEUED | Nesouvisející kořenový projekt není integrován | Doporučit uzavření nebo samostatný návrh s vymezeným rozsahem; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Oprava prázdného notebooku obnovením platné struktury JSON (#1010) | 62 / 33 | licence/cla: QUEUED | Funkční řešení nahrazuje cvičení pro studenty | Doporučit uzavření; nahrazeno v #1096; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Oprava cest k obrázkům a odkazů v řešeních notebooků R | 63 / 33 | licence/cla: SUCCESS | Odkazy na dokumentaci ve zdrojích R | Doporučen rebase; vykreslení R není dostupné; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Odkaz STAT 501 na příklady polynomické regrese nasměrovat na aktuální stránku | 72 / 33 | licence/cla: SUCCESS | Vygenerované překlady; nesprávná podsekce | Požadovány změny; sloučit opravu anglického textu; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Náhrada nefunkčního odkazu Microsoft Responsible AI | 72 / 26 | licence/cla: SUCCESS | Triviální změna odkazu na zdroj | Automatické sloučení s kontrolou bylo zamítnuto; rozhodnutí správce; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | oprava zastaralého pandas as_matrix použití | 88 / 33 | licence/cla: SUCCESS | Částečná/duplicitní změna pomocné funkce | Doporučit uzavření; nahrazeno v #1101; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Přidat do README rychlý úvod ke GitHub Codespaces a plán vzdělávacích větví | 88 / 33 | licence/cla: ÚSPĚŠNÁ | podstatné doplnění nastavení/plánu | navržené rozdělení/upřesnění požadavků; kontrola vlastníkem; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | oprava(dokumentace): aktualizace formátování textu v notebooku 2-Regression tools | 90 / 33 | licence/cla: VE FRONTĚ | pracovní příklad nahrazuje úvodní šablonu | doporučuji zavřít; nahrazeno #1096; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Nahradit as_matrix() pomocí to_numpy() pro pole | 121 / 33 | licence/cla: ÚSPĚŠNÁ | duplicitní změna centrální pomocné funkce | doporučuji zavřít; nahrazeno #1101; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Nahradit as_matrix() pomocí to_numpy() kvůli kompatibilitě | 121 / 33 | licence/cla: ÚSPĚŠNÁ | pouze jedna lokální pomocná funkce | doporučuji zavřít; nahrazeno #1101; [KOMENTÁŘ](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Akce sloučení

Jediný pokus o sloučení byl podmíněn `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, po kontrole jeho úzkého rozsahu a cílů nahrazení. GitHub jej odmítl, protože v tomto repozitáři není povoleno automatické sloučení. Následně nedošlo k okamžitému sloučení, použití alternativního rozhraní API pro sloučení, vynucenému pushi ani obcházení ochranných pravidel.

Tato relace automaticky nesloučila žádnou migraci hlavní verze, změnu workflow, vygenerovaný překladový PR ani podstatnou změnu modelování. GitHub později oznámil sloučení nově otevřených opravných PR; jejich aktuální stavy jsou uvedeny níže, aniž by se tyto externí akce sloučení připisovaly této kontrole.

## 5. Bezpečnostní zjištění a omezení

Záznamy citlivých skenerů a výzkum použitelnosti byly uchovány v soukromých artefaktech relace. Veřejné problémy neobsahují žádné podrobnosti o zranitelnostech. Soukromý návrh třídění zaměřený na MSRC **není** odeslaným bezpečnostním doporučením a netvrdí, že zjištění skenerů byla ověřena jako zneužitelné zranitelnosti.

Základní stav zahrnoval **26 otevřených upozornění Dependabotu** (3 kritická, 8 vysoce závažných, 13 středně závažných, 2 málo závažná), **60 otevřených upozornění kontroly kódu** (43 vysoce závažných, 17 středně závažných), přičemž zachycená odpověď API neobsahovala žádné záznamy upozornění skenování tajných údajů. Počty z různých skenerů se překrývají a nelze je sečíst jako počet jedinečných zneužitelných zranitelností. Prázdná odpověď skenování tajných údajů nedokazuje, že se v historii žádný tajný údaj nenachází.

| Závažnost | Oblast | Zjištění / stav důkazů | Oprava nebo další krok | PR |
|---|---|---|---|---|
| KRITICKÁ / VYSOKÁ / STŘEDNÍ / NÍZKÁ, určená skenerem | Upozornění závislostí | 26 upozornění v základním stavu; dopad na celý repozitář a uzavření nebyly zjištěny | Znovu skenovat sloučené grafy závislostí; zbývající upozornění specifická pro manifesty posoudit soukromě | #1102 nahrazuje graf kvízu, nikoli všechny závislosti repozitáře |
| VYSOKÁ / STŘEDNÍ, určená skenerem | Kontrola kódu | 60 upozornění v základním stavu; 57 se týká generovaného HTML R/obsahu dodavatele | Znovu vygenerovat pomocí podporované sady nástrojů R a znovu skenovat; zbývající záznamy v prvním kódu posoudit soukromě | Žádné plošné zamítnutí ani ruční oprava minifikované knihovny |
| Zjištění auditu závislostí, nikoli tvrzení o zneužití | Graf npm kvízu | Původní audit: 41 zjištění; v novém uzamčeném grafu nebylo hlášeno žádné | Úspěšně prošly čistá instalace, sestavení, lint, cílené testy i úplná kontrola v prohlížeči | #1102 |
| NÍZKÁ, posílení zabezpečení | Rozsahy tokenů ve stávajícím workflow | Uzamčení/Sestavení SLSA postrádalo výslovné minimální rozsahy oprávnění | Úloha issue-lock omezena na zápis do issues; výchozí oprávnění sestavení nastavena jen pro čtení; stávající rozsahy původu sestavení zachovány | #1103 |
| NÍZKÁ, správnost / integrita | Výstup workflow původu sestavení | Krok výpočtu hashe vypsal jiný klíč, než očekával konzument výstupu úlohy | Propojit vypsaný `digests` klíč a ověřit skutečné hashe souborů | #1103; o skutečných artefaktech vydání je stále třeba rozhodnout |
| Posílení zabezpečení, vzdálené zneužití nebylo zjištěno | Lokální výukový materiál Flask | Vstup/nastavení/chování ladění bylo křehké; bylo pozorováno pouze načítání důvěryhodného lokálního modelu | Pojmenované konečné/příznaky s ověřeným rozsahem, explicitní chyby, deterministická cesta k modelu a spuštění bez ladicího režimu | #1100 |
| Nepotvrzená použitelnost | Volitelná závislost používaná pouze při ověřování | Otevřený rozsah v historickém doporučení vyvolal dodatečné upozornění; škodlivost pozdější verze nebyla prokázána | Přidání bylo odstraněno bez potlačení upozornění; audit obnoveného prostředí hlásí nulu; soukromé následné šetření pokračuje | Tato kontrola nepřidala žádnou novou závislost z tohoto experimentu |
| Neověřeno | Nástroje PDF v kořeni repozitáře | Audit npm v kořeni selhal s chybou „must provide string spec“ při pokusech přes nakonfigurovaný i přímý registr | Opravit/zopakovat audit/grafu nástrojů samostatně; výsledek není čistý | Následná kontrola správce |

Všech pět kontrolovaných aktuálních workflow už používalo odkazy na akce připnuté ke commit SHA. Nebylo zjištěno `pull_request_target` použití ani přímé vkládání nedůvěryhodných výrazů událostí do příkazů shellu. Nejde o komplexní záruku pro budoucí změny workflow ani vnitřní fungování akcí třetích stran.

Závěrečné prostředí s izolovanou instalací `pip-audit` hlásí nula známých zranitelností **po odstranění volitelné závislosti používané pouze při ověřování**. Nedokazuje to, že předchozí spuštění bylo bezpečné, nepotvrzuje původ artefaktů, neprověřuje všechny možné instalace studentů ani nenahrazuje třídění upozornění GitHubu. Před další prací s nedůvěryhodnými závislostmi znovu vytvořte jednorázová ověřovací prostředí.

### Formát shrnutí bezpečnostní kontroly

Níže uvedené potvrzené zjištění o posílení zabezpečení má nízkou závažnost; nejde o nově prokázanou zneužitelnou zranitelnost. Záznamy pocházející pouze ze skenerů zůstávají oddělené od tohoto zjištění na úrovni zdrojového kódu.

| # | Závažnost | Soubor | Řádky | Zranitelnost | Míra jistoty |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ NÍZKÁ | `.github/workflows/lock.yml` | 10–11, rozsah oprávnění opraven | Chyběl výslovný minimální rozsah tokenu; opraveno | 10/10 pro pozorování konfigurace |

Správce během kontroly zvolil možnost „Opravit všechny problémy“. Výše uvedené omezené opravy byly provedeny; nevyřešená použitelnost zjištění skenerů, opětovné generování R a kvalifikace prostředí zůstávají výslovně otevřené a nejsou vydávány za opravené zranitelnosti.

## 6. Otevřené opravné PR

Každá oprava používá samostatnou větev/téma a zachovává úplnou šablonu překladového PR repozitáře s kontextem/A. Anglický zdroj kvízu v `quiz-app/src/assets/translations/en.json` není vygenerovaný překlad v kořeni repozitáře. Zdrojové soubory kvízů v jiných jazycích nebyly upraveny.

Níže uvedené stavy jsou aktuální snímky, nikoli přísliby budoucího stavu. Úplné důkazy a zbývající omezení jsou v těle každého PR; zprávu je třeba aktualizovat, nikoli potichu považovat každou pozdější změnu repozitáře za součást této kontroly.

<!-- FIX_PR_TABLE -->

| PR | Téma | Aktuální stav | Ověření |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Obnovení čtyř platných prázdných úvodních notebooků | SLOUČENO | Kontroly prázdných notebooků ve formátu nbformat/a/nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Propojení 26 anglických dvojic kvízů v README | SLOUČENO | 52 aktuálních názvů/ID; přesný seznam povoleného obsahu |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kompatibilita pandas pro shlukování/a seaborn | SLOUČENO | Dvě úplná řešení a graf/invarianty shluků |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Oprava zastaralých odkazů na kvízy v anglických zdrojích R | SLOUČENO | 14 souborů / 22 náhrad; 11 aktuálních názvů koncových bodů |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Vstupy predikce Flask a místní nastavení | SLOUČENO | 10 regresních testů se skutečným modelem |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Pomocné funkce časových řad/kompatibilita načítání | SLOUČENO | Pět pomocných funkcí, tři cílené testy, tři úplná řešení |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Kvíz Vue/prostředí běhového prostředí/sladění sestavení | SLOUČENO | Čistá instalace, audit, testy/lint/sestavení a úplná kontrola DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Rozsahy oprávnění workflow a výstup původu sestavení | SLOUČENO | Skutečný hashovací řetězec Bash a invarianty YAML/připnutí |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Přesnost úvodního kvízu v angličtině | SLOUČENO | Pouze čtyři řetězce; integrita kvízu/lint/sestavení |

Klíčové kontroly výsledků:

- Čtyři prázdné soubory se změnily na platné prázdné notebooky formátu 4. Všechny prošly kontrolami nbformat a nbconvert; do cvičení nebyla zkopírována žádná hotová řešení ani externí datové sady.
- Všech 52 vyhodnocených koncových bodů anglických kvízů v README vrátilo HTTP 200 **a očekávaný nadpis H1 kvízu**, nikoli pouze záložní stránku SPA. Následná oprava zdrojů R opravila 22 náhrad ve 14 souborech a ověřila všech 11 různých názvů koncových bodů; netvrdila, že byl spuštěn kód R.
- Obě řešení shlukování se spustila po opravách korelace číselných hodnot, moderního seaborn a typů buněk. Bylo ověřeno deset neklesajících hodnot metody lokte a úplné přiřazení ke třem shlukům.
- Všech pět načítacích pomocných funkcí časových řad/zachovalo přesné hodinové hodnoty a invarianty tensorů, včetně více horizontů. Tři úplná řešení prošla; limity stávajícího filtrování upozornění na názvy příznaků/kovarianci/jsou zaznamenány v #1101.
- Závěrečná kontrola DOM v produkčním prostředí kvízů dokončila všech 52 anglických kvízů, 156 kliknutí na správné odpovědi, 52 kontrol zpětné vazby na nesprávnou odpověď, jeden kvíz v každém ze sedmi jazyků, reset tras, přímou inicializaci francouzského jazyka, záložní použití zděděných klíčů jazyka a vykreslení neznámé trasy. Nasazení do podadresáře také vykreslilo francouzský obsah se správnou základní cestou/k prostředkům routeru.
- Pozdější oprava přesnosti kvízu zahrnující čtyři řetězce prošla testy integrity, lintem a sestavením. Nesmí se nesprávně tvrdit, že předchozí kontrola 52 kvízů v prohlížeči proběhla až po těchto následných úpravách formulací.

## 7. Rozhodnutí a následné kroky pro správce

Tato kontrola potichu neuzavřela žádné issues, nesmazala větve jiných přispěvatelů ani nezměnila autorství/či licencování a ručně neupravovala vygenerované překlady. Zbývající položky představují skutečná omezení ověření/a odpovědnosti, nikoli tvrzení, že chybějící předpoklad je nutně chybou kódu.

Další kvalifikace by měla použít jednu společnou revizi po začlenění zkontrolovaných oprav. Nevytvářejte nový celkový výsledek „vše zelené“ sčítáním běhů z různých větví, prostředí, datových sad a zásad spouštění.

| Rozhodnutí / práce | Požadovaný výsledek |
|---|---|
| Modelování klasifikace | Zkontrolovat #1069/#1070 společně, znovu vygenerovat nevyvážený zdrojový CSV soubor, zopakovat běh v Pythonu a R a vyhodnotit metriky na odložených datech |
| Sémantika ARIMA | Zkontrolovat #1072 po #1101; otestovat horizonty 1/a 3 a grafy; nesprávnou alternativu s dalším cílovým údajem uzavřít až po dohodě |
| Migrace posilovacího učení | Sloučit #1087/#1082, zkontrolovat vykreslení na počítači a zdokumentovat nedeterministický výkon učení; zvážit #samostatně 1088 |
| Cvičení s překladem | Vybrat podporovanou volitelnou službu/a závislost po soukromé kontrole závislostí a ošetření limitů požadavků; sloučit #1071/#1062 |
| Sada nástrojů R | Zajistit R 4.x, balíčky CRAN a jádro Jupyter pro R; spustit devět notebooků R a vykreslit všech devět zdrojů Rmd |
| Generované HTML R | Znovu vygenerovat a skenovat; soukromě uchovat důkazy o použitelnosti zjištění skenerů |
| Hotelové datové sady | Získat data v souladu s jejich podmínkami, vygenerovat požadované filtrované soubory a poté spustit všechny fáze hodnocení hotelů |
| Chybějící interní/odkazy na zdroje | Zkontrolovat #1048, použít #vnitřní opravu 1057 a sestavit zbývající externí zdroje uvedené v dodatku |
| Struktura hodnocení | Rozhodnout, zda se hodnotí ladění; sladit 25 číslovaných lekcí + dodatků s prezentací 26 hodnocení; záměrně synchronizovat lokalizované zdroje kvízů |
| Vydání/Nástroje PDF | Nahradit zástupné předměty SLSA skutečnými artefakty nebo odstranit nepoužívanou šablonu; zopakovat audit sestavení PDF v kořeni repozitáře/než se bude tvrdit, že je podporováno |
| Zásady slučování | Zachovat současný zákaz, nebo výslovně povolit automatické sloučení prostřednictvím obvyklých zásad repozitáře; nikdy je neobcházet |
| Úplnost obsahu | Dokončit nezávislou kontrolu/grafů/prózy/dostupnosti Pythonu a R; strukturální kontroly značek a spuštění nepotvrzují správnost každého vysvětlení |

### Navrhované CI, které nebylo implementováno ani sloučeno

Navrhnout samostatný PR/pro týdenní workflow kvalifikace na `pull_request` a týdenní plán, s výchozími oprávněními jen pro čtení, akcemi připnutými ke SHA, omezenou souběžností/časovými limity a nahranými důkazy o selhání. Mělo by spouštět čistou instalaci kvízu/testy/lint/sestavení a kontroly generovaných prostředků, kontroly odkazů, hotová řešení v Pythonu přes nbconvert a notebooky R/a soubory Rmd v nakonfigurované úloze R 4.x.

Zástupné prvky úvodních šablon klasifikujte odděleně od hotových řešení. Výslovně uveďte požadavky na externí datové sady a používejte povolené cachované testovací soubory nebo úlohy se zvláštním přístupem k datům; nikdy nevytvářejte falešně úspěšný výsledek vynecháním neúspěšných buněk kódu, globálním potlačením upozornění nebo tichým použitím jiné datové sady. Přihlašovací údaje a omezené datové sady nepoužívejte při spouštění PR z forku. Toto zastřešující workflow je pouze návrh; #1103 upravuje dvě stávající workflow, nikoli tento navrhovaný nový kontrolní bod.

## Dodatek k důkazům a závislostem

Strojově čitelné důkazy jsou uchovány v soukromých artefaktech relace: inventář základního stavu, výsledky všech 51 notebooků/doby běhu/protokoly, extrahované výsledky odkazů, konečné výsledky prohlížeče, běhy kandidátních PR, kontroly hashů workflow, verze závislostí/zastaralé výsledky a zveřejněná ID kontrol. Nezpracované JSON soubory bezpečnostních upozornění, soukromé poznámky k doporučením a stažená data korpusu **nejsou** součástí této zprávy.

Níže uvedené generované oddíly zpřístupňují pouze necitlivé důkazy o spuštění/závislostí/a odkazů. Zablokovaná nebo neúspěšná kontrola zůstává záměrně zachována a není nahrazena shrnutím, které budí dojem úspěchu.

<!-- GENERATED_EVIDENCE -->

### A. Inventář závislostí a rozhodnutí o verzích

Importy Pythonu níže jsou tam, kde je to možné, přiřazeny k distribučním balíčkům. Moduly standardní knihovny a lokální moduly repozitáře jsou odděleny; lexikální inventář importů nedokáže odhalit všechny možné dynamicky načítané závislosti. Nainstalované verze popisují izolované prostředí kontroly, nikoli univerzální uzamčený soubor uložený v repozitáři.

Strojově čitelný [inventář závislostí](../../REVIEW_DEPENDENCIES.json) obsahuje mapování importů pro jednotlivé zdroje/a mapování balíčků R, všechny položky v obou uzamykacích souborech npm (bez přihlašovacích údajů k registru/URL), přímé manifesty, soubory requirements a izolované ověřovací prostředí. Hodnoty SHA-256 uzamykacích souborů přiřazují tento inventář ke kontrolovaným souborům.

| Importovaný kořenový modul | Distribuční balíček / nainstalovaná verze | Zdrojové soubory |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python standard library | 1 |
| `collections` | Python standard library | 5 |
| `common` | repository-local module | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python standard library | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python standard library | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python standard library | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python standard library | 2 |
| `random` | Python standard library | 8 |
| `rlboard` | repository-local module | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python standard library | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python standard library | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python standard library | 4 |
| `zipfile` | Python standard library | 4 |

Jediným nalezeným sledovaným souborem požadavků Pythonu v rozsahu je `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, všechny bez připnuté verze. Ostatní lekce se spoléhají na pokyny/k importům namísto úplného sdíleného souboru lockfile.

**Přímý přehled balíčků R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Verze/a stav zastaralosti nebyly bez R ověřeny; tranzitivní balíčky instalované těmito metabalíčky zde nejsou samostatně připnuty.

| Manifest npm | Přímá závislost | Deklarovaný rozsah |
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

Byly prověřeny soubory lock obou kořenových adresářů i kvízu. Kořenový manifest PDF deklaruje docsify-to-pdf 0.0.5; registr také uváděl 0.0.5 jako nejnovější verzi, což nedokazuje, že je její tranzitivní graf ani spouštění PDF bezpečné. Selhání auditu zůstává nevyřešeno.

| Závislost kvízu hlášená příkazem npm outdated | Aktuální | Požadovaná | Nejnovější v registru |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Kompilátor 3.6 RC a Vue I18n 12 alpha nebyly přijaty. Router 5 a ESLint 10 jsou další kandidáti na přechod na hlavní verzi; nebyly bez upozornění aktualizovány ani prezentovány jako otestované při validaci s Router 4 / a ESLint 9. Byly splněny všechny stávající deklarované rozsahy. Jediným nainstalovaným zastaralým balíčkem Pythonu byl mpmath 1.3.0 oproti verzi 1.4.1; nainstalovaný SymPy vyžaduje `mpmath>=1.1.0,<1.4`, takže bezhlavá aktualizace by tento požadavek porušila.

**Zastaralá/odstraněná rozhraní reprodukovaná:** sklearn `multi_class`; hodinové údaje pandas `H` a `as_matrix`; NumPy `np.float`; smíšené typy `corr`; seaborn `FacetGrid(size=...)` a poziční `lineplot`; TextBlob `translate`; starší kontrakty Gym pro reset/a step/a render. Ve zkontrolovaných anglických zdrojích časových řad nebylo nalezeno žádné volání `mean_squared_error(squared=...)` , proto nebyla provedena žádná spekulativní náhrada.

**Prohlížečové/závislosti CDN:** Za běhu byla pozorována verze Docsify 4.13.1. HTML stránky cuisine odkazuje na ONNX Runtime Web 1.9.0. Skutečná aplikace v prohlížeči načetla tento běhový/model, odmítla prázdný výběr a vrátila japanese pro soy sauce, což odpovídá nativní inferenci ONNX. Tyto kouřové testy nedokazují správnost všech kombinací, přesnost, integritu CDN ani podporu budoucích verzí prohlížeče.

### B. Evidence spuštění původních notebooků

Jde o výsledky původního výchozího běhu, nikoli o aktualizované souhrny po nezávislých opravách. Doby jsou měření jednotlivých procesů notebooků, nikoli součet celkového času.

| Notebook | Výsledek výchozího běhu | Sekundy |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | neúspěšné | 4.4 |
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
| `3-Web-App/1-Web-App/notebook.ipynb` | neúspěšné | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | úspěšné | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | úspěšné | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blokováno – R není k dispozici | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | úspěšné | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | úspěšné | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blokováno – R není k dispozici | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | neúspěšné | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | úspěšné | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blokováno – R není k dispozici | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | úspěšné | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | úspěšné | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | úspěšné | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | úspěšné | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blokováno – R není k dispozici | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | neúspěšné | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | úspěšné | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blokováno – R není k dispozici | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | neúspěšné | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | neúspěšné | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | neúspěšné | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | neúspěšné | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | neúspěšné | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | neúspěšné | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | neúspěšné | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | neúspěšné | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | neúspěšné | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | neúspěšné | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | úspěšné | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | neúspěšné | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | úspěšné | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | neúspěšné | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | neúspěšné | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | neúspěšné | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | neúspěšné | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | neúspěšné | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | neúspěšné | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | neúspěšné | 41.7 |
| `PyTorch_Fundamentals.ipynb` | úspěšné | 18.6 |

Bylo také provedeno soupisné zpracování devíti zdrojů Rmd, nebyly však vykresleny. Nezpracované chyby, varování a spuštěné kopie zůstávají neveřejné. Některé původní notebooky interně potlačují varování, takže jejich zachycení není úplné. Upozornění na smyčku událostí ve Windows/Jupyteru a nefatální varování modelů nebyla překlasifikována jako úspěšné odstranění zastaralých rozhraní.

### C. Externí cíle vracející stav 404/410 při výchozím běhu

Stav HTTP je pouze momentální snímek, nikoli důkaz trvalého zrušení. Adresy URL jsou uvedeny jako kód, aby tato příloha s důkazy nezobrazovala známé nefunkční cíle jako doporučené výukové odkazy. Jedenáct zastaralých cílů kvízů R bylo nahrazeno v #1099; zbývající cíle z výchozího běhu stále vyžadují kurátorskou kontrolu/a opětovnou validaci.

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

Čtyři chybějící interní odkazy byly dvě cesty k obrázkům v regresním notebooku R (`../images/slope.png`, `../images/calculation.png`) a chybějící `https://` na adrese URL janitoru v notebooku R a souboru Rmd. #1048 pokrývá tyto i související cesty z předchozích lekcí; nebylo s ním zacházeno jako s již sloučeným.

### D. Opakovatelné rodiny příkazů a omezení

Zachované skripty relace zaznamenávají přesné argumenty a přípravu jednorázových kopií. Následující položky jsou rodiny příkazů, nikoli tvrzení, že každé volitelné spuštění proběhlo úspěšně.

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

Kvízové příkazy uvedené výše prošly nad novým grafem; test produkčních prostředků prošel dvakrát. Zdokumentované `/ml-test/` sestavení se základní cestou a trasa v prohlížeči také prošly. Starý zmrazený proxy testovací rámec PR-1089 není obecným testem Vite a nebyl prezentován jako úspěšný test nové aplikace.

Klasifikace kandidátů/spuštění posilovacího učení probíhala v jednorázových kopiích. Instalační příkazy byly vynechány, aby nedošlo ke změně sdíleného validačního prostředí; smíšenou instalaci/a importní buňky si zachovaly své importy. Trénovací smyčky nebyly zkráceny. Počáteční selhání Gym kvůli přeskočenému importu a vypršení časového limitu Q-learningu při krátkém rozpočtu byly opraveny jako problémy s rozpočtem testovacího rámce;/konečné výsledky úplných běhů jsou zaznamenány zvlášť, nikoli vymazány.

Řešení analýzy sentimentu později úspěšně prošlo všemi šesti buňkami poté, co byla připravena místní kniha z veřejné domény Project Gutenberg č. 1342 a nainstalován zdroj NLTK `punkt_tab` . Tento místní testovací příklad nebyl odevzdán a liší se od úspěšného požadavku na externí překladovou službu, který byl omezen kvůli příliš vysokému počtu požadavků.

Audit npm v kořenovém adresáři selhal; vykreslování R/běhy jádra, sestavení kontejneru, úplná řešení recenzí hotelů a jediné sjednocené opakované spuštění veškerého obsahu po opravách zůstávají nedokončené. Tyto mezery znemožňují paušálně tvrdit, že vše prošlo, nebo že byly vyřešeny všechny bezpečnostní problémy.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->