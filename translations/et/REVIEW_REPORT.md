# Andmehoidla seisundi ülevaade

Ülevaatuse kuupäev: **9. detsember 2026**. Algne lähteolukord: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Hilisemad parandused ja kandidaatversioonide valideerimised kasutasid allpool eraldi nimetatud harusid; see **ei ole** kõigi õpetuste üksainus puhas parandamisjärgne sertifitseerimine.

Ülevaatus järgis `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`ning `TROUBLESHOOTING.md`. Osaline väljavõte jättis genereeritud failid välja `translations/` ja `translated_images/`. Parandused puudutavad ainult ingliskeelseid lähtetekste; genereeritud õppekava tõlked tuleb Co-op Translatori kaudu uuesti sünkroonida. Olemasolevad autorid, tänuavaldused, litsentsid ja õppijate harjutuste kohatäited säilitati.

## 1. Kokkuvõte

**Üldine seisund: 5/10-st, esialgne.** See on haldaja hinnang, mitte statistiline kvaliteediskoor. Käivitamine, tehniline täpsus, lingid, turbe valideerimine ja hoolduse automatiseerimine saavad igaüks hinde 1/2-st: olulised parandused on kontrollitud, kuid ühtki valdkonda pole täielikult heaks kiidetud. Skoori ei tohi käsitada väljalaske heakskiiduna.

Esialgne käivitamise arvestus sisaldab **51 sülearvutit: 20 läbisid, 22 ebaõnnestusid ja 9 olid blokeeritud, kuna R polnud saadaval**. 42 Pythoni sülearvutist said esialgu edukalt lõpuni 20; tühjad harjutused sisalduvad nende algarvudes. Hilisemad sihitud korduskäivitused kinnitasid parandatud lahendusi, taastatud alustajate struktuuri, Flaski tegelikke ennustusi, ONNX-järeldamist, viktoriinirakendust ja Docsify navigeerimist. Tühja alustaja edukas läbimine on ainult parseri/käivitamise suitsutest, mitte õppetunni läbimine.

Avati üheksa sihitud parandus-PR-i. GitHub teatas hiljem, et kõik üheksa on ühendatud; ühendamised toimusid väljaspool selle seansi ühendamiskäske. Kõik 25 varem avatud PR-i vaadati üle haru tipu kontrolliga; kahte käitusaja ülevaatust uuendati pärast pikkade käivituste lõppu. Seitse algset probleemi on endiselt avatud ning nende seisukohad ja koostatud kommentaarid on allpool.

### 10 peamist allesjäänud riski ja otsust

1. **Hindamisandmete lekkimine:** klassifitseerimisandmeid tasakaalustatakse enne treeningu/ja testi jaotamist algses lähtekoodis. #1069 on sisuline parandus; selle kombineeritud Pythoni valideerimine koos #1070-ga läbis, kuid vajab siiski haldaja ülevaatust.
2. **Mittetäielik keelteülene kvalifitseerimine:** üheksat R-i sülearvutit ja üheksat Rmd lähtefaili ei käivitatud ega/renderdatud. R-i pakettide ühilduvust ja R-iga loodud HTML-i ei saa Pythoni käivituste põhjal sertifitseerida.
3. **Pärand-API-d tugevdusõppes:** #1087 Gymnasiumi lahendus käivitub, kuid migratsioon on endiselt olemasolev funktsionaalne PR, mis vajab ülevaatust. Ühe juhusliku käivituse keskmine tasu oli 190.17; see ei tõendanud, et CartPole-v1 on lahendatud.
4. **Lahendamata turbevõlg:** lähteolukorras oli 26 Dependaboti ja 60 koodiskannimise hoiatust. Valitud keskkondade lokaalsed puhtad auditid ei kõrvalda neid hoiatusi ega tõenda kogu andmehoidla turvalisust.
5. **Genereeritud R-i HTML:** 57 koodiskannimise hoiatust puudutavad genereeritud R-i HTML-i/tarnijasisu. Genereerige see uuesti toetatud R-i tööriistaahelaga ja skannige uuesti; ärge muutke käsitsi komplekteeritud/minimeeritud teeke.
6. **Välised andmeeeldused:** hotelliarvustuste lahendused vajavad eraldi hangitud Kaggle'i andmestikku ja sellest tuletatud faile. Autentimis-, litsentsimis- ega andmestiku allalaadimise eeldusest ei mindud mööda.
7. **ARIMA semantika:** tunnipõhine/tensorite ühilduvus on parandatud, kuid README prognoosihorisondi/telgede parandused PR-is #1072 on eraldi ülevaatusotsus. Ära ühenda lisasihtmärkide tabelit PR-is #1065.
8. **Allesjäänud lingivõlg:** esialgu tagastasid 29 ainulaadset välist sihtkohta vastuse 404/410 ning 32 sihtkohta ei saanud kontrollida. Üksteist kasutuselt kõrvaldatud R-i viktoriini lõpp-punkti asendati, kuid täielikku lingikontrolli ei korratud üheainsa lõpliku kombineeritud versiooniga.
9. **Mittetäielikud automaatväravad:** praegused järguvood ei kvalifitseeri igas PR-is kõiki Pythoni/ja R-i lahendusi, andmestiku eeldusi ega linke. Andmehoidla automaatne ühendamine on keelatud; sellest ei mindud mööda.
10. **Väljalaske päritoluteave kasutab endiselt mallartefakte:** SLSA väljundühendus on parandatud, kuid järguvoog loob endiselt kohatäiteartefakte. Haldaja peab valima päris väljalaskete lähteobjektid või kasutamata malli kõrvaldama.

### Keskkond ja katvus

| Valdkond | Mõõdetud tulemus |
|---|---|
| Python | Eraldatud Python 3.11.14 keskkond; lähtekoodi käivitamine ajutistes koopiates |
| Testitud põhivirn | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Muud testitud käituskeskkonnad | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / konteiner | `Rscript` pole saadaval; Dockeri Linuxi mootor pole saadaval. R 4.x-i ega devcontaineri järgu kohta väiteid ei esitata |
| Viktoriini terviklus | 52 ingliskeelset viktoriini ID-d, 156 küsimust, iga küsimuse kohta täpselt üks vastusevõti |
| Linkide loend | 1 409 eraldatud lingikasutust; 570 ainulaadset välist URL-i: 509 töötavat, 29 HTTP 404/410, 32 blokeeritud/kontrollimata; neli tõepoolest puuduvat sisemist sihtkohta |
| Docsify | Renderdati versioon 4.13.1; juurekülgribal oli 19 linki; regressioonitööriistade õppetunni navigeerimine renderdati 15 külgriba lingi ja viktoriini ID-dega 9/10 |
| Sisuülevaatus | Tõrgete, API-de, hindamisjärjestuse, prognoosisemantika ja viktoriinide sihitud tehniline ülevaatus; mitte iga proosaväite, diagrammi ega autorimärgistuse ammendav sõltumatu kontroll |

Sõltuvuste/importide loend hõlmab Pythoni abifunktsioone ja märkmikulahtrid, Pythoni nõuete manifesti, mõlemat npm-i manifesti,/lukufaile ja R-i teegideklaratsioone. Allpool toodud arvud ja aegunud API-d on usaldusväärsemad kui eeldus, et iga deklareeritud sõltuvus on eraldi fikseeritud versiooniga või testitud.

## 2. Õppetundide kaupa esitatud tulemused

Tabel eristab käivitatud lahendust harjutusi sisaldavast alustajast. **R blokeeritud** tähendab, et ei R-i märkmikku ega vastavat Rmd-faili ei kvalifitseeritud. **N/A** tähendab, et selles õppetunnis pole vastavat märkmikku, mitte seda, et selle proosat oleks sõltumatult kinnitatud.

Katkiste linkide veerus loendatakse ainulaadseid väliseid sihtkohti, mis tagastasid vastuse 404/410 algses hetktõmmises selle õppetunni puus. Null ei välista blokeeritud päringuid, pehmeid 404-lehti, üldisi viktoriini avalehe linke ega puuduvaid sisemisi sihtkohti. Kõik 26 hinnatud ingliskeelse õppetunni README-viktoriini paari parandati ja kontrolliti kehtivate pealkirjade alusel saidil #1097.

| Õppetund | Käivitused (Python/R) | Täpsusprobleemid / Piirangud | Aegunud API-d | Katkised lingid, lähteolukord | Tegevus |
|---|---|---|---|---:|---|
| 1. Sissejuhatus masinõppesse | N/A / N/A | Kolm viktoriiniküsimuse mõistet vajasid täpsemat sõnastust; ei väideta, et kogu masinõpe jäljendab aju | Sihitud proosaülevaatusel ei tuvastatud midagi | 0 | #1104 muudab nelja ingliskeelset viktoriinitõlget |
| 2. Masinõppe ajalugu | N/A / N/A | Sihitud tehnilist puudust ei tuvastatud; ajaloolisi väiteid ei kontrollitud ammendavalt algallikate põhjal | N/A | 0 | Viktoriinilingid parandatud; jätkata sisukontrolli |
| 3. Õiglus | N/A / N/A | Vastutustundliku tehisintellekti ressursside asendused lahendasid probleemi sõltumatult | Kasutuselt kõrvaldatud ressursi sihtkohad | 0 | #1046 vaadati üle; automaatühendamine lükati hoidla poliitika alusel tagasi |
| 4. Masinõppe tehnikad | N/A / N/A | Sihitud puudust ei tuvastatud; see ei ole täielik täpsussertifikaat | N/A | 0 | Viktoriinilingid parandatud |
| 5. Regressioonitööriistad | Lahendus läbis; taastatud alustaja suitsutest läbis / R blokeeritud | Tühi alustaja peab jääma harjutuseks, mitte muutuma kopeeritud lahenduseks | Pythoni lahendust ei takistanud miski | 1 | #1096 ühendati; R-i valideerimine on endiselt vajalik |
| 6. Regressiooniandmed | Pythoni alustaja/lahendus läbis / R blokeeritud | Uut käivitustõrget ei tuvastatud | Blokeerivat Pythoni API-t ei leitud | 0 | Säilitada lahenduse väljundi ja algaja harjutuse eristus |
| 7. Lineaarne / polünoomregressioon | Python läbis / R blokeeritud | Kavandatud asendus PR-is #1057 viitab logaritmteisenduse jaotisele | Ressursilink, mitte mudeli API | 3 | Polünoomi tekstisisese ankru ettepanek postitati; #1048 hõlmab mitut R-i linki/ja pilte |
| 8. Logistiline regressioon | Python läbis / R blokeeritud | Uut käivitustõrget ei tuvastatud | Eemaldatud pandase dokumentatsioonisihtkoht tuleb asendada õigesti sobitatud sihtkohaga | 1 | Säilitada mudeli semantika; lõpetada R-i/linkide kvalifitseerimine |
| 9. UFO veebirakendus | Lahendus läbis; alustaja suitsutest läbis / N/A | Tegelik ennustus/tunnuste järjekorra testid läbisid pärast valideerimise/seadistuse parandusi; täpsusväidet ei esitata | Muutmata treeningumärkmikus on endiselt hoiatusi | 0 | #1096 ja #1100 ühendati |
| 10. Sissejuhatus klassifitseerimisse | Lahendus läbis; käivitati uuesti ka paranduskandidaatidega / R blokeeritud | SMOTE tuleb rakendada pärast algandmete jaotamist; vana tasakaalustatud CSV tuleb uuesti luua | Hindamisjärjestuse parandus, mitte pelgalt süntaksiparandus | 2 | #1069 vaadati üle; kombineeritud lahenduse neli Pythoni käivitust läbisid |
| 11. Esimesed klassifikaatorid | Lähteversioon ebaõnnestus; kandidaatlahendus läbis / R blokeeritud | Säilitada selgesõnaline OvR-i kavatsus ja eemaldada aegunud argument | Eemaldatud `multi_class` | 3 | #1070 + #1069 kombineeritud käivitus läbis; sõltumatu PR-i tipu CI puudub |
| 12. Veel klassifikaatoreid | Lahendus läbis; kandidaatversiooni korduskäivitus läbis / R blokeeritud | Pärib klassifitseerimisandmete/hindamisjärjestuse probleemi | Eraldi blokeerivat API-t ei tuvastatud | 2 | #1069; R-i ja lähtekoodi lingid vajavad endiselt kvalifitseerimist |
| 13. Rakenduslik klassifitseerimine | Lahendus läbis; ONNX-järeldamine nii algselt kui ka brauseris läbis / N/A | Sama andmelekkekahtlus; järeldamise suitsutest ei valideeri täpsust | Olemasolev brauseri CDN-käituskeskkond laadis samuti mudeli | 0 | #1069 vaadati üle; sojakastme vektor andis tulemuse `japanese` mõlemas käituskeskkonnas |
| 14. Klasterdamise visualiseerimine | Lähteversioon ebaõnnestus; parandatud täielik lahendus läbis / R blokeeritud | Piirata korrelatsioon arvuliste tunnustega | `corr` segatüübid; seaborn `FacetGrid(size=...)` | 3 | #1098 ühendati; arvulise/joonise invariandid läbisid |
| 15. K-keskmiste meetod | Lähteversioon ebaõnnestus; parandatud täielik lahendus läbis / R blokeeritud | Testija märkmik liigitab pideva sihtmuutuja ekslikult; seda ei kujundatud tahtlikult ümber | Seaborn, kasutades positsioonilisi argumente `lineplot`; proosalahter märgitud Pythonina | 2 | #1098 ühendati; küünarnuki/ja klastrite kontrollid läbisid; testija vajab modelleerimisotsust |
| 16. NLP sissejuhatus | N/A / N/A | Lisaks Pythoni pakettidele tuleb installida ka NLTK ressursid | Korpuse/ressursside eeldused | 0 | Ära käsita pakettide installimist korpuse installimisena |
| 17. NLP ülesanded | N/A / N/A | Proosapõhiste näidete käivitamise kohta ei esitata sihitud väiteid | Kasutuselt kõrvaldatud välise korpuse/ressursi sihtkoht | 1 | Vali hoolikalt asendusressurss |
| 18. Tõlkimine / meeleolu | Lähteversioonis puudus kohalik tekst; kõik kuus lahenduslahtrit läbisid hiljem koos eeldustega / N/A | Avalikus omandis raamat ja `punkt_tab` vajalik; asendustõlketeenus piiras päringute sagedust | Eemaldatud `TextBlob.translate()` proosast | 0 | #1071/#1062 vaadati üle; sõltuvuse heakskiit on eraviisiliselt lahendamata |
| 19. Hotelliarvustused 1 | Alustaja suitsutest läbis; lahenduse eeldus blokeeris käivitamise / N/A | Vajalik Kaggle'i andmestik; täielik lahendus pole kvalifitseeritud | Andmeblokeerijast kaugemale ulatuvaid API-järeldusi ei tehta | 0 | #1096 ühendati; hankida lubatud andmestik ja käivitada uuesti |
| 20. Hotelliarvustused 2 | Alustaja suitsutest läbis; andmeeeldused blokeerisid kolm lahendust / N/A | Lähteandmetest/filtreeritud hotelliandmed on vajalikud; väljundi täpsus pole kontrollitud | Andmeblokeerijast kaugemale ulatuvaid API-järeldusi ei tehta | 0 | #1096 ühendati; pärast lubatud andmete ettevalmistamist käivitada kõik etapid |
| 21. Aegridade sissejuhatus | Lähteversioon ebaõnnestus; täielik parandatud lahendus läbis ajaga 46.25 s / N/A | Kontrolliti sisendi täpset säilitamist 26 304 reas | Tunnipõhine suurtähtedega sagedus | 0 | #1101 ühendati; hõlmas kõiki abifunktsioonide koopiaid |
| 22. ARIMA | Lähteversioon ebaõnnestus; täielik ühilduvuslahendus läbis ajaga 581.67 s / N/A | Prognoosihorisondi/proosa/telgede probleem on eraldiseisev; esitatud MAPE sõltub käivitusest | `H` sagedus, eemaldatud `as_matrix` | 0 | #1101 ühendati; #1072 vaadati üle, #1065 puhul paluti muudatusi |
| 23. SVR | Lähteversioon ebaõnnestus; lahendus läbis ajaga 45.81 s / N/A | Töötav märkmik peatub sihilikult kohas `x_train, y_train = None`; see pole lõpetatud lahenduse puudus | Eemaldatud `as_matrix`, tunnipõhised vaikeväärtused | 0 | #1101 ühendati; tunnusenimede hoiatus on alles |
| 24. Q-õpe | Lähteversioon ebaõnnestus; mõlemad kandidaatlahendused läbisid / N/A | Põhiosa 78.5 s, ülesanne 156.9 s; juhuslik käitusaeg ja väljundid pole deterministlikud garantiid | Eemaldatud `np.float`; README taanded | 0 | #1088 vaadati üle lõpliku täieliku käivituse tõenditega |
| 25. Gym | Lähteversioon ebaõnnestus; täielik kandidaatlahendus läbis ajaga 1 207.9 s / N/A | 100 000 treeningepisoodi; hindamise keskmine tasu 190.17/100 episoodi, mitte väide ülesande lahendamise kohta | Gymilt Gymnasiumile; reset-/step-/ja render-API-d | 1 | #1087 vaadati üle; koonda #1082; töölaua kasutajaliidest ei kontrollitud |
| 26. Tegeliku maailma rakendused | N/A / N/A | Sihitud tehnilist puudust ei tuvastatud | Kasutuselt kõrvaldatud juurutuse/segmenteerimisressursid | 2 | Viktoriinilingid parandatud; ressursside valik vajab veel tööd |
| Täiendav silumisjärelsõna | N/A / N/A | Määratletud ingliskeelset viktoriinipaari pole; ära mõtle välja ega kasuta uuesti mitteseotud hindamis-ID-sid | N/A | 0 | Õppekava omanik peab otsustama, kas hinnatav õppetund või hindamata järelsõna |
| Täiendus: PyTorchi põhialused | Kogu märkmik käivitus edukalt 18,6 sekundiga / E/T | Käivitamine ei ole täielik pedagoogilise/sisu sertifitseerimine | Testitud PyTorchi versioonis pole blokeerivat API-t | Vaata juurkausta loendit | Hoia eraldi 26 klassikalise masinõppe hindamisest |

Kõigi 27 õppetunni/postscripti README-failides olid ülesande/väljakutse/ülevaatuse või teadmiste kontrolli markerid. See struktuurikontroll ei tõesta iga harjutuse kvaliteeti ega täielikkust. Juurkausta navigeerimine loetleb 25 nummerdatud õppetundi ja kaks postscripti, samas kui hoidla kirjeldab 26 hinnatavat õppetundi; täpsusta esitust, muutmata autorite tunnustusi ega mõtlemata hindamisi välja.

### Rakenduse kontrollid

Flaski parandusel on kümme sihitud testi, mis kasutavad ajutises andmepuus tegelikust lahenduse märkmikust treenitud mudelit. Need hõlmavad sobivaid/ümber järjestatud/kümnendväärtusega tunnuseid, täpset kardinaalsust, puuduvaid/lisa-/duplikaat-/mittearvulisi/mitte-lõplikke/ja lubatud vahemikust väljas olevaid sisendeid, kaasavaid piire, mudeli asukohta võõrast töökataloogist käivitamisel, puuduva mudeli juhiseid ning mitte-silumisrežiimis otsekäivitust. Vana jälgitavat pickle-faili ei asendatud ega esitletud kaasaskantava mudelina.

Rakendatud klassifitseerimise ONNX-mudel laaditi ONNX Runtime 1.32.0 abil ja tagastas `thai` kujuga `(1, 380)`. Ka päris brauserirakendus laadis oma CDN-i käituskeskkonna/mudel: sojakastme valimine andis tulemuseks `japanese`, mis ühtis omapärase järeldamisega, kus tunnuse 327 väärtus oli seatud. Tühja valiku korral kuvati oodatud valideerimisteade ning järeldamisel ei jäädvustatud vigu. Need on laadimise,/sisendi/väljundi ja kasutajaliidese suitsutestid, mitte täpsuse ega kõigi sisendkombinatsioonide valideerimine.

## 3. Probleemide triaaž

Kõik seitse avatud probleemi laaditi alla koos `gh issue list --state open --limit 500` struktureeritud väljadega. Kõik seitse kehtivad vastava algse lähteversiooni juures; ühtegi ei suletud vaikselt vananenuna ega märgitud parandatuks üksnes seetõttu, et võimalik PR on olemas.

Järgmised kommentaarid on mustandid, mitte postitatud probleemikommentaarid. Sildid on soovitused, mitte väited, et silte on lisatud. Nendesse avalikesse probleemikommentaaridesse ei kuulu turvaaukude teave.

| # | Pealkiri | Kategooria | Reprodutseerimine / olek | Soovitatav tegevus |
|---|---|---|---|---|
| #1084 | Ülesande andmestiku link ei tööta (Luuletaja / Emily Dickinson) | Katkine link / andmete eeltingimus | Kehtib; PoetryDB asendusotspunkt tagastas 446 luuletuse kirjet ja kohalik sentimentaalsuse suitsutest õnnestus | Link #1085; hooldaja ülevaatus, seejärel sulgeda ühendamisel/kinnitatud |
| #1081 | 8-Tugevdusõpe/2-Mittetöötav Gym | Viga / sõltuvus | Kehtiv pärand-API tõrge; #1087 võimalik lahendus töötab täielikult | Koonda #1087/#1082-ga; ära migratsiooni automaatselt ühenda |
| #1063 | 7-Aegrida/2-ARIMA vead | Sisu / prognoosi õigsus | Kehtiv prognoosihorisondi/graafiku probleem, mis ei sõltu parandatud pandase ühilduvusest | Vaata üle #1072; eelista seda #1065-le; jäta avatuks, kuni semantiline parandus on kontrollitud |
| #1061 | translate-funktsiooni ei leitud moodulis textblob | Viga / eemaldatud API | Kehtib praeguse TextBlobi puhul; pakutud asendus sattus päringupiirangusse | Koonda #1071/#1062-ga; sõltuvuse otsus jääb privaatseks |
| #1059 | multi_class õpetuses kasutatav funktsioon on sklearn 1.5-s aegunud | Viga / eemaldatud API | Praegune lahendus ebaõnnestus; selgesõnaline OvR-i võimalik lahendus töötas | Vaata üle #1070 koos #1069-ga; eelista seda #1060 |
| #1056 | Polünoomregressiooni näite link on aegunud | Katkine link | Kehtib; pakutud uus leht lahendab probleemi, kuid selle alajaotis on vale | Rakenda tekstisisene soovitus PR-is #1057; sobiv väike dokumentatsiooniülesanne, millel on juba aktiivne PR |
| #1055 | SMOTE enne train_test_split saastab hindamist | Sisu / hindamise õigsus | Kehtib; sünteetilised näited ei tohi sattuda testjaotusse | Vaata üle #1069; loo andmed uuesti ja vaata mõõdikud üle; ei sobi esmaseks modelleerimisülesandeks |

**Mustand PR-ile #1084:** „Täname sellest teatamast. Ülesande korpuse link tuleb asendada. Kontrollisin aadressil #1085 pakutud PoetryDB lõpp-punkti: JSON sisaldab pealkirju ja luuleread ning salvestatud faili/TextBlobi sentimentaalsuse näide töötab. Palun vaadake see sihitud asendus üle; probleem peaks jääma avatuks, kuni ülesande muudatus on ühendatud ja kinnitatud.”

**Mustand PR-ile #1081:** „Kinnitatud praeguste sõltuvustega. Kogu #1087 lahendus töötab nüüd Gymnasiumiga, sealhulgas 100 000 treeningepisoodi ja GIF-väljundiga peata keskkonnas. See kinnitab käivitumist, mitte ülesande lahendamise tulemust ega töölaual renderdamist. Palun koondage kattuvad #1082 muudatused ja sulgege probleem alles pärast migratsiooni ülevaatamist ning ühendamist.”

**Mustand PR-ile #1063:** „Kinnitatud. Ühilduvusparandused PR-is #1101 ei lahenda iseenesest README prognoosi sihtmuutuja ja graafikute semantikat. #1072 käsitleb neid probleeme; #1065 lisab selle asemel kolme sammu prognoosihorisondile täiendava sihtmuutuja. Palun kontrollige prognoosihorisonte 1 ja 3 ning veenduge enne sulgemist, et README ja lahendus oleksid kooskõlas.”

**Mustand PR-ile #1061:** „Kinnitatud: praegune TextBlob ei paku enam funktsiooni translate(). #1071 pakub eraldi tõlkesõltuvust, samas kui #1062 muudab vana kutse käivitamatuks. Ülevaatuse ajal piirati reaalajas asenduspäringut, seega ei väideta, et see oleks täielikult kvalifitseeritud. Palun otsustage toetatud valikulise teenuse lahendus enne probleemi sulgemist.”

**Mustand PR-ile #1059:** „Kinnitatud praeguses scikit-learn'i keskkonnas. Kui rakendada #1070 ja eraldi hindamise järjekorra parandus #1069 koos, käivituvad kõik neli Pythoni klassifitseerimislahendust. See tõendus põhineb ühendatud paigal, mitte eraldiseisval PR-i tipu CI-l. Palun vaadake aegunud põhilise kutse säilitamise asemel üle selgesõnaline OneVsRestClassifieri muudatus.”

**Mustand PR-ile #1056:** „Kinnitatud. PR-is #1057 pakutud asendusleht on olemas, kuid selle ankur viib logaritmilise teisenduse, mitte polünoomnäidete juurde. Tekstisisene soovitus viitab nüüd töötavale polünoomregressiooni näidete jaotisele. Palun rakendage see sihitud parandus ja laske loodud tõlgetel ingliskeelse lähtega uuesti sünkroonida.”

**Mustand PR-ile #1055:** „Kinnitatud. Pärast tasakaalustamist andmete jagamine kahjustab hindamisjaotust. #1069 paigutab tasakaalustamise treeningandmetele; kõik neli Pythoni lahenduse märkmikku käivituvad koos selle ja #1070-ga. Palun looge algne tasakaalustamata puhastatud CSV uuesti, selle asemel et kasutada varem tasakaalustatud faili, ning vaadake enne sulgemist üle saadud testandmete mõõdikud.”

## 4. Pull request'ide ülevaatus

Algne loend kasutas `gh pr list --state open --limit 200`. Kõik 25 olemasolevat PR-i vaadati üle ulatuse, lähteversiooni, kontrollide, CLA, konfliktide,/ühendamisoleku, loodud tõlgete ja vanuse osas. Ülevaated postitati alles pärast kinnitamist, et PR oli kontrollitud lähteversiooni juures endiselt avatud; vale polünoomankur sai GitHubis tegeliku tekstisisese soovituse.

Allolev CI veerg sisaldab kontrolle, mida GitHub jäädvustatud hetktõmmises näitas. Edukas CLA või CodeQL-i kontroll ei tähenda, et märkmik käivitati. Algse ühendamise metaandmed näitasid, et ühendamine on võimalik, kuid blokeeritud, kuna/ülevaatus on kohustuslik; hilisemad loendi vastused tagastasid mõnikord väärtuse `UNKNOWN`, mis ei tõenda konflikti ega ülevaatuspiirangu kadumist.

Vanus ja tegevusetus on UTC kalendripäevade vahed kuni 9. detsembrini 2026, arvutatud enne nende ülevaatuste postitamist jäädvustatud loomise/ja uuendamise kellaaegade järgi. Need ei mõõda möödunud tunde ega anna põhjust muidu kehtivat parandust automaatselt sulgeda.

<!-- PR_TABLE -->

| # | Pealkiri | Vanus / tegevusetuse päevi | CI hetktõmmis | Risk | Otsus / tegelik ülevaatus |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Paranda eemaldatud np.float ja taandetaande viga failis 1-QLearning | 8 / 8 | litsents/cla: SUCCESS | Õppetunni funktsionaalne muudatus | Kogu kandidaat läbis kontrolli; inimese ülevaatus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migreeri 2-Gym-i õppetund vanalt Gymilt Gymnasiumile | 8 / 8 | litsents/cla: SUCCESS | Funktsionaalne migratsioon; mittedeterministlik õppimine | Kogu kandidaat läbis kontrolli; koonda #1082; inimese ülevaatus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Paranda tunniandmete laadimine pandas 3-s | 8 / 8 | litsents/cla: SUCCESS | Osaline ühilduvuse katvus | Soovita sulgeda; asendatud ühendatud PR-iga #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Taasta NLP sentimentaalsuse ülesande allalaaditav luulekorpus | 13 / 13 | litsents/cla: SUCCESS | Väike andmeressursi dokumentatsiooni muudatus | Lõpp-punkt/kohalik sentimentaalsus kontrollitud; hooldaja otsus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Klastrimise README koodivärskendus | 19 / 19 | litsents/cla: SUCCESS | Segane töövoo ulatus; kehtetu märkmik | Nõuti muudatusi; jaga osadeks/eemalda asendatud muudatused; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migreeri Gymi näited Gymnasiumile | 31 / 18 | litsents/cla: QUEUED | Kattuv funktsionaalne migratsioon | Koonda PR-iga #1087; eraldi lähteversiooni ei käivitatud; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | hooldus(i18n): sünkrooni tõlked uusimate lähtekoodi muudatustega | 33 / 32 | Analüüs (toimingud): SUCCESS; Analüüs (javascript-typescript): SUCCESS; Analüüs (python): SUCCESS; litsents/cla: QUEUED; CodeQL: SUCCESS | Loodud tõlked; muudatuste ulatusest väljas | Tõlkijate ülevaatus; ära ühenda automaatselt; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Paranda ARIMA prognoosi sihtmuutujad ja graafikute teljed | 33 / 0 | Analüüs (toimingud): SUCCESS; Analüüs (javascript-typescript): SUCCESS; Analüüs (python): SUCCESS; CodeQL: SUCCESS; litsents/cla: SUCCESS | Prognoosi õigsus | Soovitatud prognoosihorisondi/graafiku valideerimine; inimese ülevaatus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Asenda eemaldatud TextBlobi tõlke-API | 33 / 0 | Analüüs (toimingud): SUCCESS; Analüüs (javascript-typescript): SUCCESS; Analüüs (python): SUCCESS; CodeQL: SUCCESS; litsents/cla: SUCCESS | Uus teenus/sõltuvus; käitusaja päringupiirang | Soovitatud muudatused; sõltuvuse privaatne otsus ootel; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Asenda aegunud LogisticRegression multi_class parameeter | 33 / 0 | Analüüs (toimingud): SUCCESS; Analüüs (javascript-typescript): SUCCESS; Analüüs (python): SUCCESS; CodeQL: SUCCESS; litsents/cla: SUCCESS | Eemaldatud API; säilita OvR-i semantika | Pythoni ühiskäivitused õnnestusid; inimese ülevaatus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Rakenda SMOTE-t alles pärast treening- ja testandmete jagamist | 33 / 0 | Analüüs (toimingud): SUCCESS; Analüüs (javascript-typescript): SUCCESS; Analüüs (python): SUCCESS; CodeQL: SUCCESS; litsents/cla: SUCCESS | Hindamisandmete lekkimine / mõõdikud | Pythoni ühiskäivitused õnnestusid; inimese/ülevaatus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Paranda ARIMA õppetunni väljundtabel ja graafikud | 33 / 33 | litsents/cla: SUCCESS | Vale neljas sihtmuutuja | Nõuti muudatusi; eelista #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Paranda TextBlobi translate-näide failis 3-Translation-Sentiment | 35 / 33 | litsents/cla: SUCCESS | Harjutus ei ole endiselt käivitatav | Koonda toetatud lahendus PR-iga #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Parandus: multi_class aegunud parameetri viga | 38 / 32 | litsents/cla: SUCCESS | Aegunud põhikutse säilitatud | Nõuti muudatusi; eelista #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Paranda katkine polünoomregressiooni näidete link (#1056) | 41 / 33 | litsents/cla: SUCCESS | Vale alajaotise sihtkoht | Nõuti muudatusi; tekstisisene asendus postitatud; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | VEEBIRAKENDUS | 57 / 33 | litsents/cla: QUEUED | Integreerimata, juurprojektiga seostumatu muudatus | Soovita sulgeda või esitada eraldi piiritletud ettepanek; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Paranda tühi märkmik, taastades kehtiva JSON-struktuuri (#1010) | 62 / 33 | litsents/cla: QUEUED | Töötav lahendus asendab õppija harjutuse | Soovita sulgeda; asendatud PR-iga #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Paranda R-i lahenduse märkmike katkised pilditeed ja lingid | 63 / 33 | litsents/cla: SUCCESS | Dokumentatsiooni lingid R-i lähtefailides | Soovitati baasharuga uuesti ühendada; R-i renderdamine pole saadaval; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Suunake STAT 501 polünoomregressiooni näidete link praegusele lehele | 72 / 33 | litsents/cla: SUCCESS | Loodud tõlked; vale alajaotis | Nõuti muudatusi; koonda ingliskeelne parandus; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Asenda aegunud Microsoft Responsible AI link | 72 / 26 | litsents/cla: SUCCESS | Lihtne ressursilingi muudatus | Piiratud automaatühendamine lükati tagasi; hooldaja otsus; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | paranda aegunud pandas'e as_matrix kasutus | 88 / 33 | litsents/cla: SUCCESS | Osaline/duplikaat-abifunktsiooni muudatus | Soovita sulgeda; asendatud PR-iga #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Lisa README-faili GitHub Codespacesi kiirkäivitus ja õppekavade tegevuskava | 88 / 33 | litsents/cla: SUCCESS | Märkimisväärne seadistustöö/tegevuskava lisamine | Soovitatav jaotus/nõuete täpsustamine; omaniku ülevaatus; [KOMMENTAAR](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | paranda(dokumentatsiooni): värskenda 2-Regression tools märkmiku tekstivormingut | 90 / 33 | litsents/cla: QUEUED | Algse näite asendab töötav näide | Soovitan sulgeda; asendatud järgmisega: #1096; [KOMMENTAAR](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Asenda as_matrix() meetodiga to_numpy() massiivide puhul | 121 / 33 | litsents/cla: SUCCESS | Keskse abifunktsiooni muudatuse duplikaat | Soovitan sulgeda; asendatud järgmisega: #1101; [KOMMENTAAR](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Asenda as_matrix() meetodiga to_numpy() ühilduvuse tagamiseks | 121 / 33 | litsents/cla: SUCCESS | Ainult üks kohalik abifunktsioon | Soovitan sulgeda; asendatud järgmisega: #1101; [KOMMENTAAR](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Ühendamistoimingud

Ainus ühendamiskatse tehti kaitstult `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, pärast selle piiratud ulatuse ja asenduskohtade kontrollimist. GitHub lükkas selle tagasi, sest automaatne ühendamine pole selles hoidlas lubatud. Sellele ei järgnenud kohest ühendamist, alternatiivse ühendamisliidese kasutamist, sundlaadimist ega kaitsemeetmetest möödahiilimist.

Selle seansi käigus ei ühendatud automaatselt ühtegi põhiversiooni migratsiooni, töövoo muudatust, genereeritud tõlke PR-i ega sisulist modelleerimismuudatust. GitHub teatas hiljem äsja avatud parandus-PR-ide ühendamisest; nende hetkeolekud on loetletud allpool, omistamata neid väliseid ühendamistoiminguid sellele ülevaatusele.

## 5. Turbeleiu ja piirangud

Tundliku skanneri kirjeid ja rakendatavuse uuringut hoiti seansi privaatsetes artefaktides. Avalikes probleemikirjetes haavatavuste üksikasju ei avaldatud. Privaatne MSRC-le suunatud hindamise mustand on **mitte** esitatud turvateade ega väida, et skanneri leide oleks valideeritud ärakasutatavate haavatavustena.

Lähteolukorras oli **26 avatud Dependaboti hoiatust** (3 kriitilist, 8 kõrget, 13 keskmist, 2 madalat), **60 avatud koodiskannimise hoiatust** (43 kõrget, 17 keskmist), ning salvestatud API-vastuses ei tagastatud ühtegi saladuste skannimise hoiatuse kirjet. Eri skannerite arvud kattuvad ning neid ei tohi liita ärakasutatavate haavatavuste unikaalseks arvuks. Tühi saladuste skannimise vastus ei tõenda, et ajaloos pole saladusi.

| Raskusaste | Valdkond | Leid / tõendite seis | Parandus või järgmine samm | PR |
|---|---|---|---|---|
| KRIITILINE / KÕRGE / KESKMINE / MADAL, skanneri määratud | Sõltuvuste hoiatused | Lähteolukorras 26 hoiatust; kogu hoidla mõjutatus ja lahendatus pole kindlaks tehtud | Skanni ühendatud sõltuvusgraafid uuesti; hinda ülejäänud manifestipõhiseid hoiatusi privaatselt | #1102 asendab viktoriini sõltuvusgraafi, mitte kõiki hoidla sõltuvusi |
| KÕRGE / KESKMINE, skanneri määratud | Koodiskannimine | Lähteolukorras 60 hoiatust; 57 puudutavad genereeritud R HTML-i/tarnija sisu | Genereeri uuesti toetatud R-i tööriistaahelaga ja skanni uuesti; hinda ülejäänud esimese osapoole kirjeid privaatselt | Ei mingit üldist mahakandmist ega minimeeritud teegi käsitsi paikamist |
| Sõltuvusauditi leid, mitte väide ärakasutatavuse kohta | Viktoriini npm-i sõltuvusgraaf | Algne audit: 41 leidu; uus lukustatud graaf: teatatud leide pole | Puhas paigaldus, järk, lintimine, sihttestid ja täielik brauserikontroll läbitud | #1102 |
| MADAL tugevdamine | Olemasolevad töövoo loaulatuse seaded | Lukusta/SLSA järgul puudusid selgesõnalised minimaalsed õigused | Probleemide lukustamise töö piirdus probleemide kirjutamisega; järgu vaikeõigused muudeti ainult lugemiseks; olemasolevad päritolu tõendamise õigused säilitati | #1103 |
| MADAL korrektsus / terviklus | Päritolu töövoo väljund | Räsisamm väljastas teise võtme kui see, mida järgu väljundi tarbija ootas | Seo väljastatud `digests` võti ja kontrolli tegelikke failiräsisid | #1103; tegelikud väljalaskeobjektid vajavad endiselt otsust |
| Tugevdamine, kaugärakasutust pole kindlaks tehtud | Kohalik Flaski õpetus | Sisendi/seadistus/silumiskäitumine oli habras; täheldati ainult usaldatud mudeli laadimist kohalikult | Nimetatud piiratud/vahemikuga kontrollitud tunnused, selgesõnalised veateated, deterministlik mudelitee ja silumisrežiimita käivitus | #1100 |
| Kinnitamata rakendatavus | Valikuline, ainult valideerimiseks mõeldud sõltuvus | Ajaloolise turvateate lahtine versioonivahemik tekitas lisamärgistuse; hilisemate versioonide pahatahtlikkust ei tuvastatud | Lisandus eemaldati turvateadet maha surumata; taastatud keskkonnaaudit ei näita leide; privaatne järeltegevus säilitati | Selle ülevaatuse käigus ei lisatud katse tõttu ühtegi uut sõltuvust |
| Kontrollimata | Juurtaseme PDF-i tööriistad | Juurtaseme npm-i audit nurjus veaga "must provide string spec" nii mõlema seadistatud registri katse kui ka otse registriga tehtud katse korral | Paranda/korda auditit/tööriistagraaf eraldi; tulemus pole puhas | Hooldaja järeltegevus |

Kõik viis kontrollitud praegust töövoogu kasutasid juba commit-SHA-l põhinevaid tegevusviiteid. Piiratud lähtekoodikontrolliga ei tuvastatud `pull_request_target` kasutust ega usaldamata sündmuseavaldiste otsest interpoleerimist shell-käskudesse. See ei anna igakülgset kinnitust tulevaste töövoomuutuste ega kolmandate osapoolte tegevuste sisemuse kohta.

Lõpliku isoleeritud keskkonna `pip-audit` aruanded näitavad teadaolevate haavatavuste arvuks nulli **pärast valikulise, ainult valideerimiseks mõeldud sõltuvuse eemaldamist**. See ei tõenda, et varasem käivitamine oli ohutu, ei kinnita artefakti päritolu, ei auditeeri kõiki õppijate võimalikke paigaldusi ega asenda GitHubi hoiatuste hindamist. Enne edasist tööd usaldamata sõltuvustega loo valideerimiseks uued ühekordsed keskkonnad.

### Turbeülevaatuse kokkuvõtte vorming

Allpool toodud kinnitatud tugevdamisvaatlus on madala raskusastmega; tegemist pole äsja tõendatud ärakasutatava haavatavusega. Ainult skanneri tekitatud kirjed jäävad sellest lähtekooditaseme vaatlusest eraldi.

| # | Raskusaste | Fail | Read | Haavatavus | Usaldusväärsus |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ MADAL | `.github/workflows/lock.yml` | 10–11, parandatud ulatus | Minimaalne loaulatus polnud selgesõnaliselt määratud; parandatud | 10/10 konfiguratsiooni puudutava tähelepaneku puhul |

Hooldaja valis ülevaatuse käigus „Paranda kõik probleemid”. Eespool kirjeldatud piiratud parandused tehti; lahendamata skanneri leidude rakendatavus, R-i uuesti genereerimine ja keskkonna kvalifitseerimine on sõnaselgelt endiselt lahtised, mitte valesti esitatud parandatud haavatavustena.

## 6. Avatud parandus-PR-id

Iga parandus kasutab eraldi/teemaharu ja säilitab hoidla täieliku tõlke-PR-i malli koos N/A-kontekstiga. Ingliskeelne viktoriini lähtekood asub failis `quiz-app/src/assets/translations/en.json` ega ole genereeritud juurtaseme tõlge. Mitteingliskeelseid viktoriini lähtefaile ei muudetud.

Alltoodud olekud on hetktõmmised, mitte tulevase oleku lubadused. Täielikud tõendid ja ülejäänud piirangud on kirjas iga PR-i sisus; aruannet tuleks värskendada, mitte käsitleda vaikselt iga hilisemat hoidla muudatust selle ülevaatuse osana.

<!-- FIX_PR_TABLE -->

| PR | Teema | Hetkeolek | Valideerimine |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Taasta neli kehtivat tühja algset märkmikku | ÜHENDATUD | Neli nbformat- ja/lingi/nbconverti suitsutesti |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Lisa link 26 ingliskeelsele README viktoriinipaarile | ÜHENDATUD | 52 reaalajas pealkirja/ID-d; täpne sisupõhine lubatud loend |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Pandas-põhine klasterdamine/seaborni ühilduvus | ÜHENDATUD | Kaks täielikku lahendust koos joonisega/klastri invariantide kontrollid |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Paranda pärandviktoriinide lingid ingliskeelsetes R-lähtefailides | ÜHENDATUD | 14 faili / 22 asendust; 11 reaalajas lõpp-punkti pealkirja |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flaski ennustussisendid ja kohalik seadistus | ÜHENDATUD | 10 tegeliku mudeli regressioonitesti |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Aegridade abifunktsiooni/laadija ühilduvus | ÜHENDATUD | Viis abifunktsiooni, kolm sihttesti, kolm täielikku lahendust |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Viktoriini Vue/käitusaeg/järgu vastavusse viimine | ÜHENDATUD | Puhas paigaldus, audit, testid/lintimine/järk ja täielik DOM-i kontroll |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Töövoo õigused ja päritolu väljund | ÜHENDATUD | Tegelik Bashi räsitoru ja YAML-i/lukustuse invariandid |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Sissejuhatava ingliskeelse viktoriini täpsus | ÜHENDATUD | Ainult neli stringi; viktoriini terviklus/lintimine/järk |

Peamised tulemuste kontrollid:

- Neli nullbaidist algset faili muudeti kehtivateks, tühjadeks 4. vormingu märkmikeks. Kõik läbisid nbformat- ja nbconvert-suitsutestid; harjutustesse ei kopeeritud täidetud lahendusi ega väliseid andmestikke.
- Kõik 52 hinnatud ingliskeelse README viktoriini lõpp-punkti tagastasid HTTP 200 **ja oodatud viktoriini H1-pealkirja**, mitte lihtsalt SPA tagavara. R-lähtefailide järelparandus tegi 14 failis 22 asendust ja kontrollis kõiki 11 eri lõpp-punkti pealkirja; R-koodi käivitamist ei väidetud.
- Mõlemad klasterdamislahendused käivitati pärast arvulise korrelatsiooni, tänapäevase seaborn-versiooni ja lahtritüüpide parandamist. Kontrolliti kümmet mittekasvavat küünarnukimeetodi väärtust ja täielikku määramist kolme klastrisse.
- Kõik viis aegridade laaduri/abifunktsiooni säilitasid täpsed tunniväärtused ja tensorite invariandid, sealhulgas mitme horisondi puhul. Kolm täielikku lahendust läbisid kontrolli; olemasolevad tunnuste nimede/kovariatsiooni/hoiatuste filtreerimise piirangud on kirjas #1101.
- Lõplik viktoriinide tootmiskeskkonna DOM-i kontroll hõlmas kõiki 52 ingliskeelset viktoriini, 156 õige vastuse klõpsu, 52 vale vastuse tagasiside kontrolli, üht viktoriini igas seitsmes lokaadis, marsruudi lähtestamisi, prantsuse lokaadi otsealgatamist, päritud võtmega lokaadi tagavara ja tundmatu marsruudi renderdamist. Alamkataloogi juurutamisel renderdati ka prantsuskeelne sisu õige ruuteri/varapõhjaga.
- Hilisem nelja stringi parandus viktoriini täpsuse tagamiseks läbis terviklustestid, lintimise ja järgu. Eelnevat 52 viktoriini brauserikontrolli ei tohi ekslikult esitada pärast neid hilisemaid sõnastusmuudatusi tehtuna.

## 7. Hooldaja otsused ja järeltegevused

Selle ülevaatuse käigus ei suletud märkamatult probleeme, ei kustutatud teiste kaasautorite harusid ega muudetud autorlust/või litsentsimist ega muudetud genereeritud tõlkeid käsitsi. Ülejäänud küsimused puudutavad tegelikke valideerimise ja/vastutuse piire, mitte väidet, et puuduv eeltingimus oleks tingimata koodiviga.

Järgmine kvalifitseerimine tuleks teha ühe kombineeritud revisjoni alusel pärast üle vaadatud paranduste ühendamist. Ära arvuta uut täiesti rohelist kogutulemust eri harude, keskkondade, andmestike ja käivituspoliitikate tulemusi liites.

| Otsus / töö | Nõutav tulemus |
|---|---|
| Klassifitseerimismudeli loomine | Ülevaata #1069/#1070 koos, genereeri tasakaalustamata lähte-CSV uuesti, käivita Python ja R ning hinda eraldatud testandmete mõõdikuid |
| ARIMA semantika | Ülevaata #1072 pärast #1101; testi horisonte 1/ja 3 ning jooniseid; sulge ekslik lisasihtmärgi alternatiiv alles pärast kokkulepet |
| Tugevdusõppe migratsioon | Koonda #1087/#1082, kontrolli töölauavaadet, dokumenteeri mittedeterministlik õpitulemus; kaalu #1088 eraldi |
| Tõlkeharjutus | Vali toetatud valikuline teenuse/sõltuvus pärast privaatset sõltuvusülevaatust ja päringupiirangute käsitlemist; koonda #1071/#1062 |
| R-i tööriistaahel | Paku R 4.x, CRAN-i paketid ja R Jupyteri kernel; käivita üheksa R-märkmikku ning renderda kõik üheksa Rmd-lähtefaili |
| Genereeritud R HTML | Genereeri uuesti ja skanni; säilita skanneri rakendatavuse tõendid privaatselt |
| Hotelliandmestikud | Hangi andmed nende kasutustingimuste kohaselt, genereeri eeldatavad filtreeritud failid ja käivita seejärel kõik hotelliülevaatuse etapid |
| Puuduvad sisemised/ressursilingid | Vaata üle #1048, rakenda #1057 tekstisisene parandus ning kureeri lisas loetletud ülejäänud välisressursid |
| Hindamise struktuur | Otsusta, kas silumist hinnatakse; vii 25 nummerdatud õppetundi ja järelsõnad vastavusse 26 hindamise esitusega; sünkrooni lokaliseeritud viktoriini lähtekood sihipäraselt |
| Väljalaske/PDF-i tööriistad | Asenda SLSA kohatäiteobjektid tegelike artefaktidega või eemalda kasutamata mall; korda juurtaseme PDF-i järgu/audit enne selle toetatuks kuulutamist |
| Ühendamispoliitika | Jäta praegune keeld kehtima või luba automaatne ühendamine selgesõnaliselt hoidla tavapärase poliitika kaudu; ära kunagi mine sellest mööda |
| Sisu täielikkus | Lõpeta sõltumatu diagrammi/proosa/autori/Pythoni ja R-i saadavuse ülevaatus; struktuurimarkerite skannimine ja käivitamine ei tõenda iga selgituse õigsust |

### Soovituslik CI, mida pole rakendatud ega ühendatud

Paku eraldi PR-is/iganädalast kvalifitseerimise töövoogu failis `pull_request` ja iganädalast ajakava, vaikimisi ainult lugemise õiguste, SHA-ga lukustatud tegevuste, piiratud samaaegse käivitamise/ajalõppude ja üles laaditud tõrketõenditega. See peaks käivitama viktoriini puhta paigalduse/testid/lintimise/järgu ja genereeritud varade kontrollid, lingikontrollid, nbconverti abil täielikud Pythoni lahendused ning R-märkmikud/ja Rmd-failid seadistatud R 4.x töös.

Käsitle algsete failide kohatäiteid täielikest lahendustest eraldi. Tee väliste andmestike nõuded selgesõnaliseks ning kasuta lubatud puhverdatud testandmeid või spetsiaalseid andmetega töövooge; ära tekita kunagi rohelist tulemust nurjunud koodilahtrite vahelejätmise, hoiatuste üldise mahasurumise ega vaikselt teise andmestiku kasutamisega. Hoia identimisteave ja piiratud ligipääsuga andmestikud kahvli PR-ide käivitamisest eemal. See koondtöövoog on ainult ettepanek; #1103 muudab kahte olemasolevat töövoogu, mitte seda kavandatud uut kontrollväravat.

## Tõendite ja sõltuvuste lisa

Masinloetavaid tõendeid säilitatakse seansi privaatsetes artefaktides: lähteinventar, kõigi 51 märkmiku tulemused/kestused/logid, eraldatud lingitulemused, lõplikud brauseritulemused, kandidaat-PR-ide käivitused, töövoo räsi kontrollid, sõltuvuste versioonid/aegunud tulemused ja avaldatud ülevaatuse ID-d. Turvahoiatuste algset JSON-i, privaatseid turvateate märkmeid ja allalaaditud korpuseandmeid **ei** lisata sellesse aruandesse.

Allpool genereeritud jaotised esitavad ainult mittetundlikke käitamise/sõltuvuse/ja lingitõendeid. Blokeeritud või nurjunud kontroll jäetakse tahtlikult alles, selle asemel et asendada see eduna näiva kokkuvõttega.

<!-- GENERATED_EVIDENCE -->

### A. Sõltuvuste inventar ja versiooniotsused

Allpool olevad Pythoni impordid on võimaluse korral vastendatud distributsioonidega. Standardteegi ja hoidlasiseseid mooduleid käsitletakse eraldi; leksikaalne impordiinventar ei suuda leida kõiki võimalikke dünaamiliselt laaditavaid sõltuvusi. Paigaldatud versioonid kirjeldavad isoleeritud ülevaatuskeskkonda, mitte universaalset sisse kantud lukustusfaili.

Masinloetav [sõltuvuste inventar](../../REVIEW_DEPENDENCIES.json) sisaldab lähtefailipõhiseid impordi/R-pakettide vastendusi, kõiki mõlema npm-i lukustusfaili kirjeid (ilma registri identimisteabeta/URL-e), otsemanifeste, nõuete loendeid ja isoleeritud valideerimiskeskkonda. Lukustusfailide SHA-256 väärtused seovad selle inventari kontrollitud failidega.

| Imporditud juurmoodul | Distributsioon / paigaldatud versioon | Lähtefailid |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Pythoni standardteek | 1 |
| `collections` | Pythoni standardteek | 5 |
| `common` | hoidlasisene moodul | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Pythoni standardteek | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Pythoni standardteek | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Pythoni standardteek | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Pythoni standardteek | 2 |
| `random` | Pythoni standardteek | 8 |
| `rlboard` | hoidlasisene moodul | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Pythoni standardteek | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Pythoni standardteek | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Pythoni standardteek | 4 |
| `zipfile` | Pythoni standardteek | 4 |

Ainus ulatuses leitud jälgitav Pythoni nõuete fail on `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, millel pole versioonipiiranguid. Teised õppematerjalid tuginevad juhistele/importidele, mitte täielikule ühisele lukustusfailile.

**R-i otseste pakettide loend:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versioonide/aegunuks olemist ei kontrollitud, sest R polnud saadaval; nende metapakettide installitud sõltuvuspakettidele pole siin eraldi versioonipiiranguid seatud.

| npm-i manifest | Otsene sõltuvus | Määratud vahemik |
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

Inventeeriti nii juurkataloogi kui ka viktoriini lukustusfailid. Juure PDF-i manifest määrab docsify-to-pdf versiooniks 0.0.5; registri andmetel on uusim samuti 0.0.5, kuid see ei tõesta, et selle transitiivne sõltuvusgraaf või PDF-i käivitamine oleks ohutu. Audititõrge on endiselt lahendamata.

| npm-i outdated-käsu teatatud viktoriinisõltuvus | Praegune | Soovitud | Registri uusim |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/kompilaatorit 3.6 RC ega Vue I18n 12 alfaversiooni ei võetud kasutusele. Router 5 ja ESLint 10 on täiendavad põhiversiooniuuenduse kandidaadid, mida ei uuendatud märkamatult ega esitata nii, nagu oleks neid testitud Router 4 / ja ESLint 9 valideerimisega. Kõik olemasolevad määratud vahemikud olid täidetud. Ainus aegunuks märgitud installitud Pythoni pakett oli mpmath 1.3.0 (uusim 1.4.1); installitud SymPy nõuab `mpmath>=1.1.0,<1.4`, seega rikuks pime uuendamine seda piirangut.

**Aegunud/eemaldatud liideste taastootmine:** sklearn `multi_class`; pandas'e tunnipõhine `H` ja `as_matrix`; NumPy `np.float`; segatüübiline `corr`; seaborn `FacetGrid(size=...)` ja positsioonipõhised `lineplot`; TextBlob `translate`; Gymi vana reset-/step-/render-leping. Kontrollitud ingliskeelsetest aegridade lähtekoodidest ei leitud ühtegi `mean_squared_error(squared=...)` väljakutset, seega oletuslikku asendust ei tehtud.

**Brauseri/CDN-sõltuvused:** Käitusajal tuvastati Docsify 4.13.1. Köögi HTML viitab ONNX Runtime Webi versioonile 1.9.0. Tegelik brauserirakendus laadis selle käitusaja/mudeli, lükkas tühja valiku tagasi ja tagastas väärtuse japanese, mis vastab algupärasele ONNX-järeldusele. Need suitsutestid ei tõesta kõigi kombinatsioonide ega täpsuse toimimist, CDN-i terviklust ega tuge tulevastele brauseriversioonidele.

### B. Algsete märkmike käivitamise logi

Need on algse lähteolukorra tulemused, mitte pärast sõltumatuid parandusi uuendatud koondtulemused. Kestused on mõõdetud märkmiku protsessi kohta ega summeeru kogu seinakellaajaks.

| Märkmik | Lähteolukorra tulemus | Sekundid |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | nurjus | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blokeeritud – R pole saadaval | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | läbitud | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | läbitud | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blokeeritud – R pole saadaval | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | läbitud | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | läbitud | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blokeeritud – R pole saadaval | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | läbitud | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | läbitud | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blokeeritud – R pole saadaval | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | läbitud | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | nurjus | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | läbitud | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | läbitud | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blokeeritud – R pole saadaval | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | läbitud | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | läbitud | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blokeeritud – R pole saadaval | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | nurjus | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | läbitud | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blokeeritud – R pole saadaval | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | läbitud | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | läbitud | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | läbitud | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | läbitud | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blokeeritud – R pole saadaval | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | nurjus | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | läbitud | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blokeeritud – R pole saadaval | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | nurjus | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | nurjus | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | nurjus | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | nurjus | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | nurjus | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | nurjus | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | nurjus | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | nurjus | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | nurjus | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | nurjus | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | läbitud | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | nurjus | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | läbitud | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | nurjus | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | nurjus | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | nurjus | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | nurjus | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | nurjus | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | nurjus | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | nurjus | 41.7 |
| `PyTorch_Fundamentals.ipynb` | läbitud | 18.6 |

Inventeeriti ka üheksa Rmd-lähtefaili, kuid neid ei renderdatud. Algtoorvead, hoiatused ja käivitatud koopiad jäävad privaatseks. Mõned algsed märkmikud peidavad hoiatusi sisemiselt, seega pole hoiatuste kogumine ammendav. Windowsi/Jupyteri sündmustsükli teateid ja mittekatkestavaid mudelihoiatusi ei nimetatud ekslikult edukaks aegumisega seotud paranduseks.

### C. Välised sihtkohad tagastavad 404/Lähteolukorras 410

HTTP-olek on hetkeülesvõte, mitte tõend püsiva sulgemise kohta. URL-id on koodina, et see tõendite lisa ei esitaks teadaolevalt vigaseid sihtkohti soovitatavate õppelinkidena. Üksteist kasutuselt kõrvaldatud R-i viktoriinisihtkohta asendati #1099; ülejäänud lähteolukorra sihtkohad vajavad endiselt korrastamist ja/uuesti valideerimist.

| Olek | Algne sihtkoht |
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

Neli puuduvat sisemist viidet olid kaks regressioonitesti R-märkmiku pilditeed (`../images/slope.png`, `../images/calculation.png`) ja puuduv `https://` viide janitori URL-ile R-märkmikus ja Rmd-failis. #1048 hõlmab neid ja varasemate õppetundidega seotud teid; seda ei ole käsitatud juba ühendatuna.

### D. Korratavad käsuperekonnad ja piirangud

Säilitatud seansiskriptid dokumenteerivad täpsed argumendid ja ajutiste koopiate ettevalmistamise. Järgnevalt on toodud käsuperekonnad, mitte väide, et iga valikuline käivitus õnnestus.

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

Eespool toodud viktoriinikäsud läbisid kontrolli uuel graafil; tootmiskeskkonna varatest läbis kontrolli kaks korda. Dokumenteeritud `/ml-test/` baasteega järk ja brauseri marsruut läbisid samuti kontrolli. Vana külmutatud PR-1089 puhverserveri testimisraamistik ei ole Vite'i üldine test ning seda ei esitatud uue rakenduse puhul edukalt läbitud testina.

Kandidaatide klassifitseerimine/tugevdusõppe käivitustel kasutati ajutisi koopiaid. Paigalduskäsud jäeti välja, et vältida ühise valideerimiskeskkonna muutmist; paigaldust ja/importi sisaldavates lahtrites säilitati impordid. Treeningtsükleid ei lühendatud. Algne vahele jäetud impordiga seotud Gymi tõrge ja lühikese eelarve tõttu tekkinud Q-õppe ajalõpp olid testimisraamistiku/eelarvega seotud probleemid; lõplike täielike käivituste tulemused on eraldi kirjas, mitte kustutatud.

Sentimendianalüüsi lahendus läbis hiljem kõik kuus lahtrit pärast avalikus omandis Project Gutenbergi raamatu 1342 kohaliku koopia ettevalmistamist ja NLTK `punkt_tab` ressursi paigaldamist. Seda kohalikku näidisandmestikku ei lisatud versioonihaldusse ning see erineb edukast välise tõlketeenuse päringust, millele seati päringupiirang.

Juurkataloogi npm audit nurjus; R-i renderdamise/kerneli käivitused, konteineri järk, hotelliarvustuste täielikud lahendused ja üks koondatud, paranduste järgne kogu sisu korduskäivitus on endiselt lõpetamata. Need lüngad välistavad üldise väite, et kõik on korras või kõik turvaprobleemid lahendatud.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->