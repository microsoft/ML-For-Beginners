# Преглед стања складишта

Датум прегледа: **9. децембар 2026.**. Првобитна основа: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Касније исправке и провере кандидата користиле су појединачно идентификоване гране описане у наставку; ово **није** једна јединствена чиста сертификација свих туторијала након исправки.

Преглед је пратио `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, као и `TROUBLESHOOTING.md`. Делимично клонирање искључило је генерисане `translations/` и `translated_images/`. Исправке се односе само на изворе на енглеском; генерисани преводи наставног програма морају поново да се синхронизују помоћу Co-op Translator-а. Постојећи аутори, захвалнице, лиценцирање и места за вежбе полазника су сачувани.

## 1. Извршни сажетак

**Укупно стање: 5/10, привремена оцена.** Ово је процена одржавалаца, а не статистичка оцена квалитета. Извршавање, техничка тачност, везе, безбедносна валидација и аутоматизација одржавања добијају по 1/2: проверена су значајна побољшања, али ниједна од тих области није у потпуности разрешена. Оцену не треба тумачити као одобрење за издање.

Почетни дневник извршавања садржи **51 свеску: 20 је прошло, 22 није прошло, а 9 је било блокирано јер R није био доступан**. Од 42 Python свеске, 20 је у почетку успешно завршило извршавање; празне вежбе су укључене у те необрађене бројеве. Накнадна циљана поновна покретања потврдила су исправљена решења, обновљену почетну структуру, стварна предвиђања у Flask-у, ONNX инференцију, квиз апликацију и Docsify навигацију. Успешно извршавање празне почетне верзије само је провера парсирања/и извршавања, а не завршетак лекције.

Отворено је девет циљаних PR-ова са исправкама. GitHub је накнадно пријавио да је свих девет спојено; та спајања су обављена ван команди за спајање у овој сесији. Сви 25 претходно отворених PR-ова добили су рецензије са заштитом од промене главне гране; две рецензије извршавања ажуриране су након завршетка дуготрајних покретања. Седам првобитних проблема и даље је отворено, са статусима и предлозима коментара у наставку.

### Преосталих 10 највећих ризика и одлука

1. **Цурење података у евалуацију:** подаци за класификацију се поново узоркују пре поделе на скупове за обучавање/и тестирање у првобитном извору. #1069 је суштинска исправка; њена комбинована Python валидација са #1070 је прошла, али и даље захтева рецензију одржавалаца.
2. **Непотпуна квалификација међу језицима:** девет R свезака и девет Rmd извора није извршено/нити рендеровано. Компатибилност R пакета и HTML генерисан помоћу R-а не могу се потврдити Python покретањима.
3. **Застарели API-ји за учење са појачањем:** #решење за 1087 са Gymnasium-ом се извршава, али миграција је и даље постојећи функционални PR који захтева рецензију. Једно насумично покретање имало је просечну награду 190.17; то не доказује да је CartPole-v1 решен.
4. **Нерешени безбедносни задаци:** основно стање имало је 26 Dependabot упозорења и 60 упозорења скенирања кода. Чисте локалне провере изабраних окружења не затварају та упозорења нити потврђују безбедност целог складишта.
5. **Генерисани R HTML:** 57 упозорења скенирања кода односе се на генерисани R HTML/и садржај добављача. Поново генерисати уз подржан ланац алата за R и поново скенирати; не уређивати ручно упаковане/минификоване библиотеке.
6. **Предуслови за спољне податке:** решења за хотелске рецензије захтевају засебно преузет Kaggle скуп података и изведене датотеке. Ниједан предуслов за аутентификацију, лиценцирање или преузимање скупа података није заобиђен.
7. **Семантика ARIMA-е:** компатибилност/тензора по сату је исправљена, али исправке README-а за хоризонт/и осе у #1072 остају засебна одлука за рецензију. Не спајати табелу са додатним циљним вредностима у #1065.
8. **Преостале неусаглашене везе:** 29 јединствених спољних одредишта у почетку је враћало 404/410, а 32 није било могуће проверити. Једанаест повучених R квиз одредишта је замењено, али комплетно скенирање веза није поново покренуто на једној коначној комбинованој ревизији.
9. **Непотпуне аутоматизоване провере:** тренутни токови изградње не квалификују свако Python/и R решење, предуслов за скуп података и везу у сваком PR-у. Аутоматско спајање у складишту је онемогућено; није заобиђено.
10. **Порекло издања и даље користи артефакте шаблона:** веза са SLSA излазом је поправљена, али ток рада и даље прави резервне артефакте. Одржавалац мора да изабере стварне субјекте издања или да уклони некоришћени шаблон.

### Окружење и покривеност

| Област | Измерени резултат |
|---|---|
| Python | Изоловано окружење Python 3.11.14; извршавање извора у привременим копијама |
| Основни тестирани стек | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Остала тестирана окружења за извршавање | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / контејнер | `Rscript` није доступан; Linux машина Docker-а није доступна. Не тврди се да је извршена изградња са R 4.x или devcontainer-ом |
| Интегритет квизова | 52 енглеска ID-а квизова, 156 питања, тачно један кључ одговора по питању |
| Инвентар веза | 1.409 издвојених појављивања веза; 570 јединствених спољних URL-ова: 509 успешних, 29 HTTP 404/410, 32 блокирана/непроверена; четири заиста недостајућа интерна одредишта |
| Docsify | Рендерована верзија 4.13.1; основна бочна трака имала је 19 веза; навигација лекције regression-tools је рендерована са 15 веза на бочној траци и ID-овима квизова 9/10 |
| Преглед садржаја | Циљани технички преглед неуспешних извршавања, API-ја, редоследа евалуације, семантике предвиђања и квизова; није обављена исцрпна независна провера сваке прозне тврдње, графикона или навођења аутора |

Зависности/инвентар увоза обухвата помоћне Python модуле и ћелије свезака, манифест Python захтева, оба npm манифеста/закључане датотеке и декларације R библиотека. Бројеви и застарели API-ји у наставку поузданији су од претпоставке да је свака декларисана зависност засебно закључана или тестирана.

## 2. Резултати по лекцијама

Табела разликује извршено решење од почетне верзије која садржи вежбе. **R блокиран** значи да ни R свеска ни одговарајућа Rmd датотека нису квалификоване. **Н/П** значи да у тој лекцији нема одговарајуће свеске, а не да је њен текст независно потврђен.

Колона о неисправним везама броји јединствена спољна одредишта која су вратила 404/410 у првобитном снимку стабла те лекције. Нула не искључује блокиране захтеве, садржај са лажним 404 одговором, генеричке везе ка почетној страници квиза или недостајућа интерна одредишта. Поправљени су сви 26 парова квизова и README датотека процењених лекција на енглеском, а провера је обављена према актуелним насловима у #1097.

| Лекција | Извршавања (Питон/Р) | Проблеми са тачношћу / Ограничења | Застарели API-ји | Неисправне везе, основно стање | Поступак |
|---|---|---|---|---:|---|
| 1. Увод у машинско учење | Н/П / Н/П | Три појма у квизу захтевала су прецизнију формулацију; нема тврдње да све машинско учење симулира мозак | Ништа није утврђено у циљаном прегледу прозног текста | 0 | #1104 мења четири енглеска текста квиза |
| 2. Историја машинског учења | Н/П / Н/П | У циљаном прегледу није утврђен технички недостатак; историјске тврдње нису у потпуности поново проверене према изворима | Н/П | 0 | Везе квизова су поправљене; оставити накнадни преглед садржаја |
| 3. Правичност | Н/П / Н/П | Замене ресурса за одговорну вештачку интелигенцију су независно разрешене | Повучена одредишта ресурса | 0 | #1046 је прегледан; политика складишта одбила је аутоматско спајање |
| 4. Технике машинског учења | Н/П / Н/П | Није утврђен циљани недостатак; ово није потпуна потврда тачности | Н/П | 0 | Везе квизова су поправљене |
| 5. Алати за регресију | Решење је прошло; провера празне почетне верзије је прошла / R блокиран | Празна почетна верзија мора остати вежба, а не копирано решење | Ништа што блокира Python решење | 1 | #1096 је спојен; валидација за R је и даље потребна |
| 6. Подаци за регресију | Python почетна верзија/решење је прошло / R блокиран | Није утврђен нови недостатак при извршавању | Није пронађен Python API који блокира рад | 0 | Задржати разлику између излаза решења и почетничке вежбе |
| 7. Линеарна / полиномска регресија | Python је прошао / R блокиран | Предложена замена у #1057 упућује на одељак о логаритамској трансформацији | Веза ка ресурсу, а не API модела | 3 | Предлог за сидро полиномске регресије објављен у коментару; #1048 обухвата неколико R веза/слике |
| 8. Логистичка регресија | Python је прошао / R блокиран | Није утврђен нови недостатак при извршавању | Уклоњено одредиште pandas документације треба заменити одговарајућим одредиштем | 1 | Сачувати семантику модела; довршити квалификацију за R/и везе |
| 9. Веб апликација о НЛО-има | Решење је прошло; провера почетне верзије је прошла / Н/П | Провере стварних предвиђања/и редоследа карактеристика прошле су након валидације/исправке подешавања; нема тврдње о тачности | У непромењеној свесци за обучавање и даље има упозорења | 0 | #1096 и #1100 су спојени |
| 10. Увод у класификацију | Решење је прошло; поново покренуто и са исправкама кандидата / R блокиран | SMOTE се мора применити након поделе изворних података; стару уравнотежену CSV датотеку треба поново генерисати | Исправка редоследа евалуације, не само синтаксе | 2 | #1069 је прегледан; прошла су четири комбинована покретања Python решења |
| 11. Први класификатори | Основно извршавање није прошло; решење кандидата је прошло / R блокиран | Сачувати експлицитну намеру OvR-а уз уклањање застарелог аргумента | Уклоњено `multi_class` | 3 | #1070 + #Комбиновано покретање 1069 је прошло; није реч о независном CI-ју главе PR-а |
| 12. Још класификатора | Решење је прошло; поновно покретање кандидата је прошло / R блокиран | Наслеђује проблем са/редоследом евалуације података за класификацију | Није утврђен засебан API који блокира рад | 2 | #1069; R и изворне везе и даље треба квалификовати |
| 13. Примењена класификација | Решење је прошло; изворна и прегледачка ONNX инференција су прошле / Н/П | Иста забринутост због цурења података; провера инференције није валидација тачности | Постојеће CDN окружење за извршавање у прегледачу такође је учитало модел | 0 | #1069 је прегледан; вектор за соја сос дао је резултат `japanese` у оба окружења за извршавање |
| 14. Визуелизација груписања | Основно извршавање није прошло; комплетно поправљено решење је прошло / R блокиран | Ограничити корелацију на нумеричке карактеристике | `corr` мешовити типови; seaborn `FacetGrid(size=...)` | 3 | #1098 је спојен; нумеричке/инваријанте графикона су прошле |
| 15. K-means | Основно извршавање није прошло; комплетно поправљено решење је прошло / R блокиран | Свеска за тестирање погрешно класификује континуалну циљну вредност; намерно није редизајнирана | Позициони seaborn `lineplot`; ћелија прозног текста означена је као Python | 2 | #1098 је спојен; провере лакта/и кластера су прошле; за тестирање је потребна одлука о моделирању |
| 16. Увод у НЛП | Н/П / Н/П | Ресурси NLTK-а морају се инсталирати поред Python пакета | Предуслови за ресурсе/корпуса | 0 | Не сматрати инсталацију пакета инсталацијом корпуса |
| 17. Задаци НЛП-а | Н/П / Н/П | Нема циљане тврдње о извршавању примера који су само прозни текст | Повучено спољно одредиште/ресурса корпуса | 1 | Одабрати одговарајућу замену за ресурс |
| 18. Превођење / анализе сентимента | У основном издању није било локалног текста; свих шест ћелија решења је накнадно прошло уз предуслове / Н/П | Књига у јавном домену + `punkt_tab` је било потребно; замењена услуга превођења враћала је ограничење броја захтева | Уклоњено `TextBlob.translate()` у прозном тексту | 0 | #1071/#1062 је прегледан; одобрење зависности није јавно разрешено |
| 19. Хотелске рецензије 1 | Провера почетне верзије је прошла; решење је блокирано предусловом / Н/П | Потребан је Kaggle скуп података; комплетно решење није квалификовано | Није могуће донети закључак о API-ју, осим да га блокирају подаци | 0 | #1096 је спојен; прибавити дозвољени скуп података и поново покренути |
| 20. Хотелске рецензије 2 | Провера почетне верзије је прошла; три решења су блокирана предусловом / Н/П | Изворно/су били потребни филтрирани подаци о хотелима; тачност излаза није проверена | Није могуће донети закључак о API-ју, осим да га блокирају подаци | 0 | #1096 је спојен; извршити све фазе након припреме дозвољених података |
| 21. Увод у временске серије | Основно извршавање није прошло; комплетно поправљено решење је прошло за 46.25s / Н/П | Потврђено је тачно очување улазних података од 26.304 реда | Фреквенција по сату написана великим словима | 0 | #1101 је спојен; покривене су све копије помоћних функција |
| 22. ARIMA | Основно извршавање није прошло; комплетно решење са исправком компатибилности прошло је за 581.67s / Н/П | Хоризонт/текстуални опис/проблем са осама остаје засебан; пријављени MAPE зависи од покретања | `H` фреквенција, уклоњено `as_matrix` | 0 | #1101 је спојен; #1072 је прегледан, #1065 захтева измене |
| 23. SVR | Основно извршавање није прошло; решење је прошло за 45.81s / Н/П | Радна свеска намерно се зауставља на `x_train, y_train = None`; ово није недостатак комплетног решења | Уклоњено `as_matrix`, подразумевано подешавање по сату | 0 | #1101 је спојен; упозорење о називу карактеристике и даље постоји |
| 24. Q-learning | Основно извршавање није прошло; оба решења кандидата су прошла / Н/П | Главно покретање 78.5s, задатак 156.9s; насумична времена и излази нису детерминистичке гаранције | Уклоњено `np.float`; увлачење у README-у | 0 | #1088 је прегледан на основу доказа из коначног комплетног покретања |
| 25. Gym | Основно извршавање није прошло; комплетно решење кандидата је прошло за 1,207.9s / Н/П | 100.000 епизода обучавања; просечна награда евалуације 190.17/100 епизода, не тврдња да је задатак решен | Прелазак са Gym-а на Gymnasium; API-ји reset/step/render | 1 | #1087 је прегледан; објединити #1082; кориснички интерфејс за рачунар није проверен |
| 26. Примене у стварном свету | Н/П / Н/П | Није утврђен циљани технички недостатак | Повучени ресурси за примену/и сегментацију | 2 | Везе квизова су поправљене; избор ресурса остаје |
| Додатни постскрипт за отклањање грешака | Н/П / Н/П | Није дефинисан пар квизова на енглеском; не измишљати нити поново користити неповезане ID-ове процене | Н/П | 0 | Власник наставног програма мора да одлучи да ли је ово оцењивана лекција или неоцењивани постскрипт |
| Dodatak: osnove PyTorch-a | Cela sveska je prošla za 18,6 s / N/A | Izvršavanje nije potpuna pedagoška/potvrda sadržaja | U testiranom PyTorch-u nema blokirajućeg API-ja | Pogledajte glavni inventar | Zadržati odvojeno od 26 procena klasičnog mašinskog učenja |

Svih 27 nastavnih/datoteka postscript README sadrži oznake za zadatak/izazov/ili proveru znanja. Ova strukturna provera ne potvrđuje kvalitet niti potpunost svake vežbe. Glavna navigacija navodi 25 numerisanih lekcija i dva dodatka, dok repozitorijum opisuje 26 ocenjenih lekcija; razjasniti taj prikaz bez menjanja zasluga autora niti izmišljanja procena.

### Provere aplikacije

Popravka u Flask-u ima deset ciljanih testova koji proveravaju model obučen iz stvarne notebook datoteke sa rešenjem, u privremenom stablu podataka. Testovi obuhvataju ispravne/preuređene/decimalne karakteristike, tačan broj stavki, nedostajuće/dodatne/duplirane/nenumeričke/nefinite/vrednosti van opsega, uključive granice, lokaciju modela iz drugog radnog direktorijuma, uputstva za slučaj nedostajućeg modela i direktno pokretanje bez režima za otklanjanje grešaka. Stari praćeni pickle nije zamenjen niti predstavljen kao prenosiv model.

Model ONNX za klasifikaciju primena učitan je u ONNX Runtime 1.32.0 i vratio je `thai` za probni ulaz nultog vektora tipa float32 oblika `(1, 380)`. Prava veb-aplikacija u pregledaču takođe je učitala CDN okruženje za izvršavanje/modela: izbor soja-sosa dao je `japanese`, što se poklapa sa izvornim zaključivanjem uz postavljenu karakteristiku 327. Prazan izbor prikazao je očekivanu poruku za proveru unosa, bez zabeleženih grešaka pri zaključivanju. Ovo su provere učitavanja,/ulaza,/izlaza i korisničkog interfejsa, a ne provere tačnosti ili svih kombinacija ulaza.

## 3. Trijaža problema

Svih sedam otvorenih problema preuzeto je pomoću `gh issue list --state open --limit 500` i strukturiranih polja. Svih sedam je bilo validno prema relevantnoj početnoj verziji; nijedan nije prećutno zatvoren kao zastareo niti označen kao rešen samo zato što postoji potencijalni PR.

Sledeći komentari su nacrti, nisu objavljeni komentari na problemima. Oznake su preporuke, a ne tvrdnje da su oznake primenjene. U ovim javnim komentarima o problemima nema mesta za informacije o ranjivostima.

| # | Naslov | Kategorija | Reprodukcija / status | Preporučena radnja |
|---|---|---|---|---|
| #1084 | Veza do skupa podataka za zadatak je nevažeća (Poetska licenca / Emily Dickinson) | Neispravna veza / preduslov za podatke | Validno; zamenski krajnji endpoint PoetryDB vratio je 446 pesama, a lokalna provera sentimenta je prošla | Veza #1085; pregled održavaoca, pa zatvoriti nakon spajanja/potvrđeno |
| #1081 | 8-Potkrepljujuće učenje/2-Gym zastareo | Greška / zavisnost | Validan problem sa zastarelim API-jem; #potencijalni PR 1087 se izvršava do kraja | Objediniti sa #1087/#1082; ne spajati migraciju automatski |
| #1063 | 7-Vremenske serije/2-ARIMA greške | Sadržaj / ispravnost prognoze | Validan problem sa horizontom/i grafikonom, nezavisan od rešene kompatibilnosti sa pandas-om | Pregledati #1072; dati prednost u odnosu na #1065; ostaviti otvorenim dok se ne proveri semantička popravka |
| #1061 | funkcija translate nije pronađena u textblob-u | Greška / uklonjen API | Validno uz trenutni TextBlob; predložena zamena naišla je na ograničenje broja zahteva | Objediniti sa #1071/#1062; odluka o zavisnosti ostaje privatna |
| #1059 | multi_class korišćeno u vodiču, zastarelo u sklearn 1.5 | Greška / uklonjen API | Trenutno rešenje nije uspelo; eksplicitni OvR kandidat je prošao | Pregledati #1070 sa #1069; dati prednost u odnosu na #1060 |
| #1056 | Veza ka primeru polinomske regresije je zastarela | Neispravna veza | Validno; predložena nova stranica rešava problem, ali je odeljak pogrešan | Primeniti umetnuti predlog na #1057; prikladan mali zadatak za dokumentaciju, već postoji aktivni PR |
| #1055 | SMOTE pre train_test_split kontaminira evaluaciju | Sadržaj / ispravnost evaluacije | Validno; sintetički uzorci ne smeju dospeti u testnu distribuciju | Pregledati #1069, ponovo generisati podatke i pregledati metrike; nije dobra početna promena modelovanja |

**Nacrt za #1084:** „Hvala što ste prijavili ovo. Potrebno je zameniti vezu ka korpusu za zadatak. Proverio sam predloženi PoetryDB endpoint u #1085: JSON sadrži naslove i stihove pesama, a primer analize sentimenta u TextBlob-u sačuvan u datoteci/se izvršava. Molimo pregledajte tu ciljanu zamenu; ovaj problem treba da ostane otvoren dok se izmena zadatka ne spoji i potvrdi.“

**Nacrt za #1081:** „Potvrđeno sa trenutnim zavisnostima. Celokupno rešenje #1087 sada radi sa Gymnasium-om, uključujući 100.000 epizoda obučavanja i GIF izlaz u okruženju bez grafičkog interfejsa. Ovo potvrđuje izvršavanje, a ne uspešnost rešavanja zadatka niti prikaz na desktopu. Molimo objedinite preklapajuće izmene iz #1082 i zatvorite ovaj problem tek nakon pregleda i spajanja migracije.“

**Nacrt za #1063:** „Potvrđeno. Popravke kompatibilnosti u #1101 same po sebi ne rešavaju semantiku ciljne vrednosti prognoze i grafikona u README-u. #1072 se bavi tim pitanjima; #1065 umesto toga dodaje dodatnu ciljnu vrednost za horizont od tri koraka. Proverite horizonte 1 i 3 i uskladite README i rešenje pre zatvaranja ovog problema.“

**Nacrt za #1061:** „Potvrđeno: trenutni TextBlob više ne izlaže translate(). #1071 nudi zasebnu zavisnost za prevođenje, dok #1062 čini stari poziv neizvršivim. Tokom pregleda, zahtev ka aktivnoj zameni bio je ograničen po broju zahteva, pa se ne navodi da je u potpunosti proverena. Molimo odredite podržani pristup opcionoj usluzi pre zatvaranja ovog problema.“

**Nacrt za #1059:** „Potvrđeno u trenutnom okruženju scikit-learn-a. Kada se zajedno primene #1070 i zasebna ispravka redosleda evaluacije u #1069, sva četiri Python rešenja za klasifikaciju se izvršavaju. Ovo su dokazi iz kombinovane zakrpe, a ne nezavisni CI rezultati na granama PR-ova. Molimo pregledajte izmenu sa eksplicitnim OneVsRestClassifier-om umesto da zadržite zastareli glavni poziv.“

**Nacrt za #1056:** „Potvrđeno. Predložena zamenska stranica u #1057 postoji, ali njen odeljak vodi do logaritamske transformacije, a ne do primera polinomskih modela. Umetnuti predlog sada upućuje na postojeći odeljak polynomial-regression-examples. Molimo primenite tu ciljanu ispravku i ponovo uskladite generisane prevode sa engleskim izvornikom.“

**Nacrt za #1055:** „Potvrđeno. Podela nakon ponovnog uzorkovanja narušava evaluacionu distribuciju. #1069 premešta ponovno uzorkovanje na podatke za obuku; uz njega i #1070, sve četiri Python notebook datoteke sa rešenjima se izvršavaju. Molimo ponovo generišite izvorni očišćeni CSV sa neuravnoteženom distribucijom umesto da ponovo koristite prethodno uravnotežen artefakt i pregledajte dobijene metrike na izdvojenom skupu pre zatvaranja ovog problema.“

## 4. Pregled zahteva za povlačenje

Prvobitni inventar je koristio `gh pr list --state open --limit 200`. Pregledano je svih 25 postojećih PR-ova u pogledu obuhvata, verzije grane, provera, CLA, konflikata,/stanja spajanja, generisanih prevoda i starosti. Pregledi su objavljeni tek nakon potvrde da je PR i dalje otvoren na pregledanoj verziji; za pogrešno sidro polinomske regresije objavljen je stvarni umetnuti predlog na GitHub-u.

Kolona CI u nastavku sadrži provere koje je GitHub prikazao u snimku stanja. Uspešna CLA ili CodeQL provera ne znači da je notebook izvršen. Originalni metapodaci spajanja naveli su da se može spojiti, ali da je blokirano/obaveznim pregledom; kasniji odgovori sa liste ponekad su vraćali `UNKNOWN`, što nije dokaz da je konflikt ili uslov pregleda nestao.

Starost i neaktivnost su razlike u kalendarskim danima po UTC-u do 9. decembra 2026, izračunate prema vremenu kreiranja/i vremena poslednjeg ažuriranja zabeleženim pre objavljivanja ovih pregleda. To nisu merenja proteklih sati niti razlog da se automatski zatvori inače validna ispravka.

<!-- PR_TABLE -->

| # | Naslov | Starost / dana neaktivnosti | CI snimak stanja | Rizik | Odluka / stvarni pregled |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Ispraviti uklonjeni np.float i grešku u uvlačenju u 1-QLearning | 8 / 8 | licenca/cla: SUCCESS | Funkcionalna izmena lekcije | Ceo kandidat je prošao; ljudski pregled; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrirati lekciju 2-Gym sa zastarelog Gym-a na Gymnasium | 8 / 8 | licenca/cla: SUCCESS | Funkcionalna migracija; nedeterminističko učenje | Ceo kandidat je prošao; objediniti sa #1082; ljudski pregled; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Ispraviti učitavanje podataka po satima u pandas 3 | 8 / 8 | licenca/cla: SUCCESS | Delimična pokrivenost kompatibilnosti | Preporučiti zatvaranje; zamenjen spojenim #1101; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Vratiti preuzimljiv korpus poezije za NLP zadatak analize sentimenta | 13 / 13 | licenca/cla: SUCCESS | Mala izmena dokumentacije o izvoru podataka | Krajnji endpoint/lokalna analiza sentimenta proverena; odluka održavaoca; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Ažuriranje koda u README-u za klasterovanje | 19 / 19 | licenca/cla: SUCCESS | Mešovit obuhvat radnog procesa; nevažeća notebook datoteka | Zatražene izmene; razdvojiti/ukloniti zamenjene izmene; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrirati Gym primere na Gymnasium | 31 / 18 | licenca/cla: QUEUED | Preklapajuća funkcionalna migracija | Objediniti sa #1087; zasebna grana nije izvršena; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | chore(i18n): sinhronizovati prevode sa najnovijim izmenama izvornika | 33 / 32 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; license/cla: QUEUED; CodeQL: SUCCESS | Generisani prevodi; van obuhvata izmena | Pregled održavaoca prevoda; ne spajati automatski; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Ispraviti ciljne vrednosti prognoze ARIMA i ose grafikona | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Ispravnost prognoze | Predložena provera horizonta/i grafikona; ljudski pregled; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Zameniti uklonjeni TextBlob API za prevođenje | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Nova usluga/zavisnost; ograničenje broja zahteva pri izvršavanju | Predložene izmene; čeka se privatna odluka o zavisnosti; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Zameniti zastareli parametar za LogisticRegression multi_class parametar | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Uklonjeni API; sačuvati OvR semantiku | Kombinovana Python izvršavanja su prošla; ljudski pregled; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Primeni SMOTE tek nakon podele na podatke za obuku i testiranje | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Curenje podataka u evaluaciju / metrike | Kombinovana Python izvršavanja su prošla; ljudski/pregled; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Ispraviti izlaznu tabelu i grafikone lekcije o ARIMA | 33 / 33 | licenca/cla: SUCCESS | Pogrešna četvrta ciljna vrednost | Zatražene izmene; dati prednost #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Ispraviti primer translate u TextBlob-u u 3-Translation-Sentiment | 35 / 33 | licenca/cla: SUCCESS | Vežba se i dalje ne može izvršiti | Objediniti pristup koji se može podržati sa #1071; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Popravka: multi_class greška zbog zastarelog parametra | 38 / 32 | licenca/cla: SUCCESS | Zadržan zastareli glavni poziv | Zatražene izmene; dati prednost #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Ispraviti neispravnu vezu ka primerima polinomske regresije (#1056) | 41 / 33 | licenca/cla: SUCCESS | Pogrešan odeljak odredišta | Zatražene izmene; objavljena je umetnuta zamena; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licenca/cla: QUEUED | Nepovezan glavni projekat koji nije integrisan | Preporučiti zatvaranje ili zaseban predlog sa jasno definisanim obuhvatom; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Ispraviti praznu notebook datoteku vraćanjem validne JSON strukture (#1010) | 62 / 33 | licenca/cla: QUEUED | Gotovo rešenje zamenjuje vežbu za učenika | Preporučiti zatvaranje; zamenjen sa #1096; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Ispraviti putanje do slika i veze u R notebook datotekama sa rešenjima | 63 / 33 | licenca/cla: SUCCESS | Veze ka dokumentaciji u R izvornim datotekama | Predložiti rebase; R renderovanje nije dostupno; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Usmeriti vezu ka primerima polinomske regresije STAT 501 na aktuelnu stranicu | 72 / 33 | licenca/cla: SUCCESS | Generisani prevodi; pogrešan odeljak | Zatražene izmene; objediniti ispravku engleskog izvornika; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Zameniti povučenu vezu Microsoft Responsible AI | 72 / 26 | licenca/cla: SUCCESS | Trivijalna izmena veze ka resursu | Odbijeno zaštićeno automatsko spajanje; potrebna odluka održavaoca; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | ispraviti zastareli pandas as_matrix način upotrebe | 88 / 33 | licenca/cla: SUCCESS | Delimična/izmena duplirane pomoćne funkcije | Preporučiti zatvaranje; zamenjen sa #1101; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Додавање брзог почетка за GitHub Codespaces и плана пута за наставне програме у README | 88 / 33 | лиценца/CLA: УСПЕШНО | Додатак са значајним подешавањем/плана пута | Предложена подела/појашњење захтева; преглед власника; [КОМЕНТАР](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | исправка(документације): ажурирање форматирања текста у бележници 2-Regression tools | 90 / 33 | лиценца/CLA: У РЕДУ | Радни пример замењује почетни пример | Предлажем затварање; замењено са #1096; [КОМЕНТАР](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Заменити as_matrix() са to_numpy() за низове | 121 / 33 | лиценца/CLA: УСПЕШНО | Дупликат измене централног помоћног програма | Предлажем затварање; замењено са #1101; [КОМЕНТАР](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Заменити as_matrix() са to_numpy() ради компатибилности | 121 / 33 | лиценца/CLA: УСПЕШНО | Само један локални помоћни програм | Предлажем затварање; замењено са #1101; [КОМЕНТАР](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Радње спајања

Једини покушај спајања био је условљен `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, након провере његовог уског опсега и одредишта замене. GitHub га је одбио јер аутоматско спајање није омогућено за ово спремиште. Није уследило непосредно спајање, коришћење алтернативног API-ја за спајање, force push нити заобилажење заштите.

Током ове сесије није аутоматски спојена ниједна миграција главне верзије, измена радног тока, генерисани захтев за превод нити суштинска измена моделовања. GitHub је касније пријавио спајања новоотворених захтева за исправке; њихова тренутна стања наведена су у наставку, без приписивања тих спољних радњи спајања овом прегледу.

## 5. Налази и ограничења безбедносног прегледа

Осетљиви записи скенера и истраживање применљивости чувани су у приватним артефактима сесије. Детаљи о рањивостима нису објављени у јавним issue-има. Приватни нацрт тријаже усмерен на MSRC **није** поднето безбедносно обавештење и не тврди да су налази скенера потврђени као рањивости које је могуће искористити.

Почетна основа је имала **26 отворених Dependabot упозорења** (3 критична, 8 високо ризичних, 13 средњег ризика, 2 ниског ризика), **60 отворених упозорења скенирања кода** (43 високо ризична, 17 средњег ризика), а у забележеном API одговору нису враћени записи упозорења скенирања тајни. Бројеви различитих скенера се преклапају и не смеју се сабирати као број јединствених рањивости које је могуће искористити. Празан одговор скенирања тајни не доказује да у историји не постоји ниједна тајна.

| Озбиљност | Област | Налаз / статус доказа | Исправка или наредна радња | ЗЗ |
|---|---|---|---|---|
| КРИТИЧНО / ВИСОКО / СРЕДЊЕ / НИСКО, доделио скенер | Упозорења о зависностима | 26 упозорења у почетној основи; није утврђено да ли су погођена сва места у спремишту нити да ли су упозорења отклоњена | Поново скенирати спојене графове; приватно тријажирати преостала упозорења специфична за манифесте | #1102 замењује граф зависности квиза, а не све зависности у спремишту |
| ВИСОКО / СРЕДЊЕ, доделио скенер | Скенирање кода | 60 упозорења у почетној основи; 57 се односи на генерисани R HTML/садржај добављача | Поново генерисати уз подржани ланац алата за R и поново скенирати; приватно проценити преостале записе прве стране | Нема општег одбацивања упозорења нити ручне закрпе минификоване библиотеке |
| Налаз ревизије зависности, а не тврдња о искоришћавању | npm граф квиза | Првобитна ревизија: 41 налаз; нови закључани граф: пријављено нула | Успешно су прошли чиста инсталација, изградња, lint, циљани тестови и потпуна провера у прегледачу | #1102 |
| НИСКО, ојачавање безбедности | Опсези токена постојећег радног тока | Закључавање/SLSA изградњи недостајали су експлицитни минимални опсези | Посао за закључавање issue-а ограничен је на упис issue-а; подразумеване дозволе за изградњу постављене су само за читање; постојећи опсези provenance-а су задржани | #1103 |
| НИСКО, исправност / интегритет | Излаз радног тока provenance-а | Корак за хеширање је емитовао другачији кључ од оног који користи потрошач излаза посла | Повезати емитовани `digests` кључ и проверити стварне хешеве датотека | #1103; потребно је донети одлуку о стварним издањима |
| Ојачавање без утврђеног удаљеног искоришћавања | Локални Flask водич | Унос/подешавање/понашање у режиму debug било је крхко; уочено је само учитавање модела из поузданог локалног извора | Именоване коначне/особине провереног опсега, експлицитне грешке, детерминистичка путања модела и покретање без режима debug | #1100 |
| Непотврђена применљивост | Опционална зависност која служи само за валидацију | Отворени опсег историјског безбедносног обавештења произвео је додатно упозорење; злонамерност каснијих верзија није утврђена | Додатак је уклоњен без потискивања упозорења; ревизија враћеног окружења пријављује нула; приватно праћење је задржано | Овим прегледом није додата нова зависност из тог експеримента |
| Непроверено | PDF алати у корену спремишта | npm audit у корену није успео са поруком "must provide string spec" и преко оба покушаја, са конфигурисаним и директним регистром | Поправити/репродуковати ревизију/граф алата засебно; ово није чист резултат | Праћење од стране одржаваоца |

Свих пет прегледаних тренутних радних токова већ је користило референце акција везане за SHA комита. Није утврђена `pull_request_target` употреба нити директно уметање непоузданог израза догађаја у shell команде у оквиру ограниченог прегледа изворног кода. То није свеобухватна гаранција за будуће измене радних токова нити за унутрашњост акција трећих страна.

Коначни резултати у изолованом окружењу `pip-audit` пријављују нула познатих рањивости **након уклањања опционе зависности која служи само за валидацију**. То не доказује да је раније извршавање било безбедно, не утврђује порекло артефаката, не проверава све могуће инсталације полазника нити замењује тријажу GitHub упозорења. Пре даљег рада са непоузданим зависностима поново направите привремена окружења за валидацију.

### Формат резимеа безбедносног прегледа

Потврђено запажање о ојачавању безбедности у наставку има низак степен озбиљности; није реч о новооткривеној рањивости која се може искористити. Записи који потичу само од скенера приказани су одвојено од овог запажања на нивоу изворног кода.

| # | Озбиљност | Датотека | Линије | Рањивост | Поузданост |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ НИСКО | `.github/workflows/lock.yml` | 10–11, опсег је исправљен | Недостајао је експлицитан минимални опсег токена; исправљено | 10/10 за запажање о конфигурацији |

Одржавалац је током прегледа изабрао „Fix all issues“. Примењене су горе наведене исправке са ограниченим опсегом; нерешена применљивост упозорења скенера, поновно генерисање R садржаја и квалификација окружења остају изричито отворени, уместо да се представљају као отклоњене рањивости.

## 6. Отворени захтеви за исправке

Свака исправка користи засебну грану/и задржава комплетан шаблон захтева за превод овог спремишта са контекстом НА/Изворни енглески квиз под `quiz-app/src/assets/translations/en.json` није генерисани превод у корену спремишта. Изворне датотеке квиза на другим језицима нису мењане.

Стања у наставку су тренутни снимци, а не обећања о будућем стању. Сви докази и преостала ограничења наведени су у телу сваког захтева; извештај треба ажурирати, а не прећутно третирати сваку каснију промену у спремишту као део овог прегледа.

<!-- FIX_PR_TABLE -->

| ЗЗ | Тема | Тренутно стање | Валидација |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Враћање четири исправне празне почетне бележнице | СПОЈЕНО | Четири nbformat провере/линкова/nbconvert smoke провере |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Повезивање 26 парова квизова у енглеском README-у | СПОЈЕНО | 52 активна наслова/ID-јева; прецизна allowlist листа само за садржај |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Компатибилност pandas-а/и seaborn-а за кластеровање | СПОЈЕНО | Два комплетна решења плус графикон/инваријанте кластера |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Поправка застарелих веза до квизова у енглеским изворним датотекама R-а | СПОЈЕНО | 14 датотека / 22 замене; 11 активних наслова крајњих тачака |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Уноси за Flask предвиђање и локално подешавање | СПОЈЕНО | 10 регресионих тестова са стварним моделом |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Помоћни програм временских серија/компатибилност учитавача | СПОЈЕНО | Пет помоћних функција, три циљана теста, три комплетна решења |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Vue за квиз/извршно окружење/усклађивање изградње | СПОЈЕНО | Чиста инсталација, ревизија, тестови/lint/изградња и потпуна провера DOM-а |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Опсези радног тока и излаз provenance-а | СПОЈЕНО | Стварни Bash цевовод за хеширање и инваријанте/закачивања верзија YAML-а |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Тачност уводног квиза на енглеском | СПОЈЕНО | Само четири стринга; интегритет квиза/lint/изградња |

Кључне провере исхода:

- Четири почетне датотеке величине нула бајтова постале су исправне празне бележнице формата 4. Све четири су прошле nbformat и nbconvert smoke провере; у вежбе нису копирана готова решења нити спољни скупови података.
- Свих 52 процењених крајњих тачака квизова из енглеског README-а вратило је HTTP 200 **и очекивани H1 квиза**, а не само резервну страницу SPA апликације. Накнадна исправка извора R-а обухватила је 22 замене у 14 датотека и проверила свих 11 различитих наслова крајњих тачака; није тврђено да је R извршен.
- Оба решења за кластеровање извршена су након поправки нумеричких корелација, модерног seaborn-а и типова ћелија. Проверено је да вредности лакта не расту кроз десет корака и да су сва три кластера додељена.
- Свих пет учитавача временских серија/помоћних функција задржало је тачне вредности по сату и инваријанте тензора, укључујући више хоризоната. Три комплетна решења су прошла; ограничења постојећих филтера упозорења за називе карактеристика/и коваријансу/забележена су у #1101.
- Коначна провера продукционог DOM-а обухватила је свих 52 квиза на енглеском, 156 кликова на тачне одговоре, 52 провере повратних информација за нетачне одговоре, по један квиз на сваком од седам језика, ресетовање рута, директно покретање француског језика, резервни избор језика преко наслеђених кључева и приказ непознате руте. При постављању у поддиректоријум, француски садржај је такође приказан са исправном основном путањом/ресурса.
- Каснија исправка тачности квиза од четири стринга прошла је тестове интегритета, lint и изградњу. Не треба погрешно приказати да је претходна провера 52 квиза у прегледачу обављена након тих каснијих измена формулација.

## 7. Одлуке и накнадне радње за људске одржаваоце

Овим прегледом нису прећутно затварани issue-и, брисане гране других сарадника, мењани подаци о ауторству/или лиценцирању нити ручно уређивани генерисани преводи. Преостале ставке представљају стварна ограничења у погледу валидације/и надлежности, а не тврдње да је недостајући предуслов нужно недостатак кода.

Следећа квалификација треба да користи једну обједињену ревизију након прихватања прегледаних исправки. Не израчунавајте нови збирни резултат са свим успешним проверама сабирањем резултата са различитих грана, окружења, скупова података и смерница извршавања.

| Одлука / рад | Захтевани исход |
|---|---|
| Моделовање класификације | Преглед #1069/#1070 заједно, поново генерисати неуравнотежену изворну CSV датотеку, поново покренути Python и R и проценити метрике на издвојеним подацима |
| Семантика ARIMA-е | Преглед #1072 након #1101; тестирати хоризонте 1/и 3 и графиконе; затворити нетачну алтернативу са додатним циљем тек након договора |
| Миграција појачаног учења | Објединити #1087/#1082, прегледати приказ на рачунару, документовати недетерминистичке перформансе учења; размотрити #1088 засебно |
| Вежба превођења | Изабрати подржану опционалну услугу/зависност након приватног прегледа зависности и обраде ограничења учесталости; објединити #1071/#1062 |
| Ланац алата за R | Обезбедити R 4.x, CRAN пакете и R Jupyter кернел; извршити девет R бележница и приказати свих девет извора Rmd |
| Генерисани R HTML | Поново генерисати и скенирати; приватно чувати доказе о применљивости скенера |
| Подаци за хотеле | Набавити податке у складу са условима њиховог коришћења, генерисати предусловне филтриране датотеке, а затим извршити све фазе рецензија хотела |
| Недостају интерни/линкови до ресурса | Преглед #1048, применити #уграђену исправку из 1057 и одабрати преостале спољне ресурсе наведене у додатку |
| Структура процене | Одлучити да ли се оцењује отклањање грешака; усагласити 25 нумерисаних лекција + постскриптума са приказом 26 процена; намерно ускладити локализовани извор квиза |
| Издање/PDF алати | Заменити резервне теме SLSA стварним артефактима или уклонити неискоришћени шаблон; поновити изградњу PDF-а у корену спремишта/и ревизију пре него што се тврди да је подржана |
| Политика спајања | Задржати тренутну забрану или изричито омогућити аутоматско спајање у складу са уобичајеном политиком спремишта; никада је не заобилазити |
| Потпуност садржаја | Завршити независну проверу графикона/прозе/аутора/и доступности Python-а и R-а; структурне провере маркера и извршавање не потврђују исправност сваког објашњења |

### Предлог CI-ја, није имплементиран нити спојен

Предложити засебан захтев за измену/недељни радни ток квалификације на `pull_request` и недељни распоред, са подразумеваним дозволама само за читање, акцијама закаченим за SHA, ограниченим паралелним извршавањем/временским ограничењима и отпремљеним доказима о неуспеху. Требало би да покреће чисту инсталацију квиза/тестове/lint/изградњу и провере генерисаних ресурса, провере линкова, комплетна Python решења преко nbconvert и R бележнице/и Rmd у конфигурисаном задатку R 4.x.

Раздвојити резервисана места у почетним примерима од комплетних решења. Изричито навести захтеве за спољне скупове података и користити дозвољене кеширане тестне податке или посебне послове са омогућеним приступом подацима; никада не приказивати успешан резултат прескакањем неуспешних ћелија кода, глобалним потискивањем упозорења или прећутним коришћењем другог скупа података. Не излагати акредитиве и ограничене скупове података у извршавању захтева за измене из форкова. Овај обједињени радни ток је само предлог; #1103 мења два постојећа радна тока, а не предлаже ову нову проверу.

## Докази и додатак о зависностима

Машински читљиви докази чувају се у приватним артефактима сесије: инвентар почетне основе, резултати свих 51 бележница/трајања/дневници, извучени резултати линкова, коначни резултати прегледача, извршавања кандидата за захтеве за измене, провере хешева радних токова, верзије зависности/застарели резултати и објављени ID-јеви прегледа. Необрађени JSON безбедносних упозорења, приватне белешке о саветодавном обавештењу и преузети подаци корпуса **нису** укључени у овај извештај.

Генерисани одељци у наставку приказују само несенситивне доказе о извршавању/зависностима/и линковима. Блокирана или неуспешна провера намерно је задржана, а не замењена резимеом који изгледа као да је све успело.

<!-- GENERATED_EVIDENCE -->

### А. Инвентар зависности и одлуке о верзијама

Увози из Python-а у наставку повезани су са дистрибуцијама где је то применљиво. Модули стандардне библиотеке и локални модули спремишта наведени су засебно; лексички инвентар увоза не може да открије сваку могућу динамички учитану зависност. Инсталиране верзије описују изоловано окружење за преглед, а не универзалну закључану датотеку у спремишту.

Машински читљив [инвентар зависности](../../REVIEW_DEPENDENCIES.json) обухвата мапирања увоза за сваки извор/и пакета R, сваки унос у обе npm lock датотеке (без акредитива за регистар/URL-ови), директне манифесте, датотеке requirements и изоловано окружење за валидацију. SHA-256 вредности lock датотека повезују тај инвентар са прегледаним датотекама.

| Увезени корен | Дистрибуција / инсталирана верзија | Изворне датотеке |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Стандардна библиотека језика Python | 1 |
| `collections` | Стандардна библиотека језика Python | 5 |
| `common` | модул локалан за репозиторијум | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Стандардна библиотека језика Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Стандардна библиотека језика Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Стандардна библиотека језика Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Стандардна библиотека језика Python | 2 |
| `random` | Стандардна библиотека језика Python | 8 |
| `rlboard` | модул локалан за репозиторијум | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Стандардна библиотека језика Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Стандардна библиотека језика Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Стандардна библиотека језика Python | 4 |
| `zipfile` | Стандардна библиотека језика Python | 4 |

Једина пронађена датотека са захтевима за Python која се прати у овом опсегу је `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, без наведених верзија. Остале лекције се ослањају на упутства/за увоз модула, а не на потпуну заједничку датотеку са закључаним верзијама.

**Инвентар директних пакета за R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`Верзије/Статус застарелости није проверен без R-а; транзитивни пакети које инсталирају ови метапакети овде нису засебно закључани на одређену верзију.

| npm манифест | Директна зависност | Наведени опсег |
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

Пописи су направљени за датотеке закључаних верзија у основном директоријуму и квизу. Основни PDF манифест наводи docsify-to-pdf 0.0.5; регистар је такође навео 0.0.5 као најновију верзију, што не потврђује да је његов транзитивни граф зависности или извршавање PDF-а безбедно. Неуспех ревизије и даље није разрешен.

| Зависност квиза коју је пријавио npm outdated | Тренутна | Жељена | Најновија у регистру |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Vue compiler 3.6 RC и Vue I18n 12 alpha нису усвојени. Router 5 и ESLint 10 су додатни кандидати за прелазак на главну верзију, а нису неприметно надограђени нити представљени као тестирани уз Router 4 / проверу у ESLint 9. Сви постојећи наведени опсези су били задовољени. Једини инсталирани пакет за Python за који је пријављено да је застарео био је mpmath 1.3.0, уместо 1.4.1; инсталирани SymPy захтева `mpmath>=1.1.0,<1.4`, па би насумична надоградња прекршила то ограничење.

**Застарели/поново су произведени уклоњени интерфејси:** sklearn `multi_class`; pandas-ов сатни формат `H` и `as_matrix`; NumPy `np.float`; мешовитих типова `corr`; seaborn `FacetGrid(size=...)` и позиционе `lineplot`; TextBlob `translate`; застарели Gym reset/step/render уговори. Ниједан `mean_squared_error(squared=...)` позив није постојао у прегледаним изворима за временске серије на енглеском језику, па није направљена никаква нагађачка замена.

**Прегледач/CDN зависности:** Docsify 4.13.1 је уочен током извршавања. HTML странице за кухиње упућује на ONNX Runtime Web 1.9.0. Стварна апликација у прегледачу учитала је тај модел у окружењу/извршавања, одбила празан избор и вратила japanese за соја сос, у складу са изворним ONNX закључивањем. Ове површинске провере не доказују исправност свих комбинација, тачност, интегритет CDN-а нити подршку за будуће верзије прегледача.

### Б. Евиденција извршавања изворних свески

Ово су резултати изворне основне верзије, а не освежени збирови након независних исправки. Трајања су мерења процеса за сваку свеску појединачно, а не збирно време извршавања.

| Свеска | Резултат основне верзије | Секунде |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | неуспешно | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | блокирано — R није доступан | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | успешно | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | успешно | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | блокирано — R није доступан | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | успешно | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | успешно | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | блокирано — R није доступан | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | успешно | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | успешно | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | блокирано — R није доступан | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | успешно | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | неуспешно | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | успешно | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | успешно | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | блокирано — R није доступан | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | успешно | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | успешно | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | блокирано — R није доступан | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | неуспешно | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | успешно | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | блокирано — R није доступан | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | успешно | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | успешно | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | успешно | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | успешно | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | блокирано — R није доступан | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | неуспешно | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | успешно | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | блокирано — R није доступан | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | неуспешно | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | неуспешно | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | неуспешно | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | неуспешно | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | неуспешно | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | неуспешно | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | неуспешно | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | неуспешно | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | неуспешно | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | неуспешно | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | успешно | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | неуспешно | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | успешно | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | неуспешно | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | неуспешно | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | неуспешно | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | неуспешно | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | неуспешно | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | неуспешно | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | неуспешно | 41.7 |
| `PyTorch_Fundamentals.ipynb` | успешно | 18.6 |

Извршен је и попис девет Rmd извора, али они нису рендеровани. Необрађене грешке, упозорења и извршене копије остају приватни. Неке изворне свеске интерно потискују упозорења, па бележење упозорења није свеобухватно. Windows/обавештења Jupyter-а о петљи догађаја и упозорења модела која не прекидају извршавање нису погрешно означена као успешно отклањање застарелости.

### В. Спољна одредишта која враћају 404/410 у основној верзији

HTTP статус је снимак тренутног стања, а не доказ трајног повлачења. URL адресе су приказане као код како овај додатак са доказима не би представљао познате неисправне одредишне адресе као препоручене везе за учење. Једанаест повучених R одредишта за квиз замењено је у #1099; преостала одредишта из основне верзије и даље треба уредити и/поново проверити.

| Статус | Изворно одредиште |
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

Четири недостајуће интерне референце биле су две путање до слика у регресионој R свесци (`../images/slope.png`, `../images/calculation.png`) и недостајућа `https://` на URL-у пакета janitor у R свесци и Rmd-у. #1048 обухвата ове и сродне путање из претходних лекција; није третиран као већ спојен.

### Д. Породице поновљивих команди и ограничења

Задржане скрипте сесија бележе тачне аргументе и припрему привремених копија. Следеће су породице команди, а не тврдња да је свако опционо покретање успешно прошло.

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

Горње команде за квиз успешно су прошле на новом графу; тест продукционих ресурса успешно је прошао два пута. Документована `/ml-test/` изградња са основном путањом и рута у прегледачу такође су успешно прошле. Стари замрзнути прокси-харнес PR-1089 није генерички тест за Vite и није представљен као да је успешно прошао на новој апликацији.

Класификација кандидата/извршавања са појачањем користила су привремене копије. Команде за инсталацију су изостављене како би се избегла измена заједничког окружења за валидацију; ћелије са комбинованом инсталацијом/и увозом задржале су своје увозе. Петље за обучавање нису скраћиване. Почетни неуспех Gym-а услед прескоченог увоза и истек времена за Q-learning са кратким буџетом били су исправљени проблеми са буџетом харнеса/; коначни исходи потпуних покретања забележени су засебно, а нису избрисани.

Решење за анализу сентимента касније је успешно прошло свих шест ћелија након припреме локалне књиге из јавног домена Project Gutenberg 1342 и инсталирања NLTK `punkt_tab` ресурса. Тај локални тестни примерак није комитован и разликује се од успешног захтева спољној услузи за превођење, који је ограничен због превеликог броја захтева.

Ревизија npm-а у корену пројекта није успела; R рендеровање/кернела, изградња контејнера, потпуна решења за хотелске рецензије и једно обједињено поновно покретање целог садржаја након исправки и даље нису завршени. Ти недостаци онемогућавају општу тврдњу да је све прошло успешно или да су решени сви безбедносни проблеми.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->