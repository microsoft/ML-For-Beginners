# Priedas: modelių derinimas naudojant atsakingo DI informacijos suvestinės komponentus
 

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/)
 
## Įvadas

Mašininis mokymasis daro įtaką mūsų kasdieniam gyvenimui. DI vis dažniau naudojamas kai kuriose svarbiausiose sistemose, darančiose įtaką mums, kaip asmenims, ir visai visuomenei – sveikatos priežiūros, finansų, švietimo ir užimtumo srityse. Pavyzdžiui, sistemos ir modeliai naudojami kasdien priimant sprendimus, pavyzdžiui, diagnozuojant sveikatos sutrikimus ar aptinkant sukčiavimą. Todėl DI pažanga ir spartėjantis jo diegimas susiduria su kintančiais visuomenės lūkesčiais ir vis didesniu reguliavimu. Nuolat matome sričių, kuriose DI sistemos ir toliau nepateisina lūkesčių: jos atskleidžia naujų iššūkių, o vyriausybės pradeda reguliuoti DI sprendimus. Todėl svarbu analizuoti šiuos modelius, kad jie visiems užtikrintų sąžiningus, patikimus, įtraukius, skaidrius ir atskaitingus rezultatus.

Šioje mokymo programoje apžvelgsime praktinius įrankius, kuriais galima įvertinti, ar modelis kelia atsakingo DI problemų. Tradiciniai mašininio mokymosi derinimo metodai paprastai grindžiami kiekybiniais skaičiavimais, pavyzdžiui, bendru tikslumu arba vidutine paklaida. Įsivaizduokite, kas gali nutikti, jei duomenyse, kuriuos naudojate šiems modeliams kurti, trūksta tam tikrų demografinių grupių, pavyzdžiui, pagal rasę, lytį, politines pažiūras ar religiją, arba tokios grupės yra neproporcingai gausiai atstovaujamos. O kas, jei modelio rezultatas interpretuojamas taip, kad būtų palankus kuriai nors demografinei grupei? Dėl to gali būti per daug arba per mažai atstovaujamos šios jautrių požymių grupės, todėl gali kilti modelio sąžiningumo, įtraukumo ar patikimumo problemų. Kitas veiksnys – mašininio mokymosi modeliai laikomi juodosiomis dėžėmis, todėl sunku suprasti ir paaiškinti, kas lemia modelio prognozę. Su visais šiais iššūkiais susiduria duomenų mokslininkai ir DI kūrėjai, kai neturi tinkamų įrankių modelio sąžiningumui ar patikimumui derinti ir vertinti.

Šioje pamokoje sužinosite, kaip derinti modelius naudojant:

-	**Klaidų analizė**: nustatyti, kuriose jūsų duomenų pasiskirstymo vietose modelio klaidų dažnis yra didelis.
-	**Modelio apžvalga**: atlikti skirtingų duomenų kohortų lyginamąją analizę ir aptikti modelio našumo metrikų skirtumus.
-	**Duomenų analizė**: ištirti, ar jūsų duomenys nėra per daug arba per mažai atstovaujami, dėl ko modelis galėtų teikti pirmenybę vienai demografinei grupei, o ne kitai.
-	**Požymių svarba**: suprasti, kurie požymiai lemia modelio prognozes bendruoju arba konkrečiu atveju.

## Būtinosios sąlygos

Prieš tai peržiūrėkite mokomąją medžiagą [Atsakingo DI įrankiai kūrėjams](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF apie atsakingo DI įrankius](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Klaidų analizė

Tradicinės modelio našumo metrikos, naudojamos tikslumui matuoti, dažniausiai skaičiuojamos pagal teisingų ir neteisingų prognozių santykį. Pavyzdžiui, 89 % modelio tikslumas ir 0,001 paklaida gali būti laikomi geru rezultatu. Pagrindiniame duomenų rinkinyje klaidos dažnai pasiskirsto netolygiai. Modelio tikslumas gali siekti 89 %, tačiau galite pastebėti, kad tam tikrose duomenų srityse modelis klysta 42 % atvejų. Tokie nesėkmių dėsningumai tam tikrose duomenų grupėse gali sukelti sąžiningumo ar patikimumo problemų. Labai svarbu suprasti, kuriose srityse modelis veikia gerai, o kuriose – ne. Duomenų sritys, kuriose modelis daro daug netikslumų, gali pasirodyti esančios svarbi demografinė grupė.  

![Modelio klaidų analizė ir derinimas](../../../../translated_images/lt/ea-error-distribution.117452e1177c1dd8.webp)

RAI informacijos suvestinės komponentas „Klaidų analizė“ medžio diagrama parodo, kaip modelio nesėkmės pasiskirsto įvairiose kohortose. Tai padeda nustatyti duomenų rinkinio požymius ar sritis, kuriose klaidų dažnis yra didelis. Matydami, iš kur kyla dauguma modelio netikslumų, galite pradėti tirti pagrindinę jų priežastį. Taip pat galite kurti duomenų kohortas analizei atlikti. Šios duomenų kohortos padeda derinimo procese nustatyti, kodėl modelis vienoje kohortoje veikia gerai, o kitoje – klysta.   

![Klaidų analizė](../../../../translated_images/lt/ea-error-cohort.6886209ea5d438c4.webp)

Vaizdiniai medžio diagramos indikatoriai padeda greičiau nustatyti problemines sritis. Pavyzdžiui, kuo tamsesnė raudona medžio mazgo spalva, tuo didesnis klaidų dažnis.  

Šilumos žemėlapis – dar viena vizualizavimo funkcija, kuria naudotojai gali tirti klaidų dažnį, naudodami vieną arba du požymius, ir nustatyti, kas lemia modelio klaidas visame duomenų rinkinyje arba atskirose kohortose.

![Klaidų analizės šilumos žemėlapis](../../../../translated_images/lt/ea-heatmap.8d27185e28cee383.webp)

Klaidų analizę naudokite, kai reikia:

* Išsamiai suprasti, kaip modelio nesėkmės pasiskirsto duomenų rinkinyje ir pagal įvairius įvesties duomenų bei požymių aspektus.
* Išskaidyti apibendrintas našumo metrikas ir automatiškai aptikti klaidų turinčias kohortas, kad galėtumėte imtis tikslinių jų mažinimo veiksmų.

## Modelio apžvalga

Norint įvertinti mašininio mokymosi modelio našumą, reikia visapusiškai suprasti jo veikimą. Tai galima padaryti peržiūrint daugiau nei vieną metriką, pavyzdžiui, klaidų dažnį, tikslumą, jautrumą, tikslumą arba MAE (vidutinė absoliutinė paklaida) kad būtų galima nustatyti našumo metrikų skirtumus. Viena našumo metrika gali atrodyti puikiai, tačiau kitoje gali išryškėti netikslumų. Be to, metrikų skirtumų palyginimas visame duomenų rinkinyje arba atskirose kohortose padeda suprasti, kur modelis veikia gerai, o kur – ne. Tai ypač svarbu vertinant modelio našumą pagal jautrius ir nejautrius požymius (pvz., paciento rasę, lytį ar amžių) ir atskleisti galimą modelio neteisingumą. Pavyzdžiui, nustačius, kad modelis dažniau klysta kohortoje, kuriai būdingi jautrūs požymiai, gali paaiškėti galimas modelio neteisingumas.

RAI informacijos suvestinės komponentas „Modelio apžvalga“ padeda ne tik analizuoti duomenų atvaizdavimo našumo metrikas kohortoje, bet ir leidžia naudotojams palyginti modelio veikimą skirtingose kohortose.

![Duomenų rinkinio kohortos – modelio apžvalga RAI informacijos suvestinėje](../../../../translated_images/lt/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Šio komponento požymiais pagrįstos analizės funkcija leidžia naudotojams susiaurinti konkretaus požymio duomenų poaibius ir išsamiai nustatyti anomalijas. Pavyzdžiui, informacijos suvestinėje įdiegta funkcija automatiškai generuoja kohortas pagal naudotojo pasirinktą požymį (pvz., *"time_in_hospital < 3"* arba *"time_in_hospital >= 7"*). Taip naudotojas gali išskirti konkretų požymį iš didesnės duomenų grupės ir nustatyti, ar jis yra vienas iš pagrindinių veiksnių, lemiančių klaidingus modelio rezultatus.

![Požymių kohortos – modelio apžvalga RAI informacijos suvestinėje](../../../../translated_images/lt/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponentas „Modelio apžvalga“ palaiko dviejų klasių skirtumų metrikas:

**Modelio našumo skirtumai**: Šios metrikos apskaičiuoja skirtumą (skirtumą) pasirinktos našumo metrikos reikšmėse tarp duomenų poaibių. Štai keli pavyzdžiai:

* Tikslumo rodiklio skirtumas
* Klaidų dažnio skirtumas
* Teigiamų prognozių tikslumo skirtumas
* Jautrumo skirtumas
* Vidutinės absoliutinės paklaidos skirtumas (MAE)

**Atrankos rodiklio skirtumas**: Ši metrika rodo atrankos rodiklio skirtumą (palankioje prognozėje) tarp poaibių. Pavyzdžiui, gali skirtis paskolų patvirtinimo rodikliai. Atrankos rodiklis – tai kiekvienos klasės duomenų taškų, klasifikuojamų kaip 1, dalis (dvejetainėje klasifikacijoje) arba prognozuojamų reikšmių pasiskirstymas (regresijoje).

## Duomenų analizė

> „Jei pakankamai ilgai kankinsite duomenis, jie prisipažins bet ką“ – Ronald Coase

Šis teiginys skamba kraštutinai, tačiau tiesa, kad duomenimis galima manipuliuoti siekiant pagrįsti bet kokią išvadą. Kartais taip nutinka netyčia. Visi mes, žmonės, turime išankstinių nuostatų, ir dažnai sunku sąmoningai pastebėti, kada jas įnešame į duomenis. Sąžiningumo užtikrinimas DI ir mašininiame mokymesi tebėra sudėtingas iššūkis. 

Duomenys yra didelė tradicinių modelio našumo metrikų akloji zona. Tikslumo rodikliai gali būti aukšti, tačiau tai ne visada atspindi pagrindinį duomenų šališkumą, kuris gali būti jūsų duomenų rinkinyje. Pavyzdžiui, jei įmonės darbuotojų duomenų rinkinyje 27 % vadovaujančių pareigų užima moterys, o 73 % – vyrai, pagal šiuos duomenis išmokytas darbo skelbimų DI modelis gali daugiausia taikyti skelbimus vyrams, ieškantiems aukšto lygio pareigų. Šis duomenų disbalansas pakreipė modelio prognozes vienos lyties naudai. Tai atskleidžia sąžiningumo problemą – DI modelyje esantį lyčių šališkumą.  

RAI informacijos suvestinės komponentas „Duomenų analizė“ padeda nustatyti, kur duomenų rinkinyje grupės yra per daug arba per mažai atstovaujamos. Jis padeda naudotojams diagnozuoti pagrindines klaidų ir sąžiningumo problemų, kurias sukelia duomenų disbalansas arba nepakankamas tam tikros duomenų grupės atstovavimas, priežastis. Taip naudotojai gali vizualizuoti duomenų rinkinius pagal prognozuojamus ir faktinius rezultatus, klaidų grupes ir konkrečius požymius. Kartais aptikus nepakankamai atstovaujamą duomenų grupę taip pat paaiškėja, kad modelis neišmoksta tinkamai, todėl daro daug netikslumų. Duomenų šališkumą turintis modelis kelia ne tik sąžiningumo problemų – jis taip pat nėra įtraukus ar patikimas.

![Duomenų analizės komponentas RAI informacijos suvestinėje](../../../../translated_images/lt/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Duomenų analizę naudokite, kai reikia:

* Tyrinėti duomenų rinkinio statistiką, pasirenkant įvairius filtrus, kad duomenis galėtumėte išskaidyti pagal skirtingus aspektus (dar vadinamus kohortomis).
* Suprasti, kaip duomenų rinkinys pasiskirsto pagal skirtingas kohortas ir požymių grupes.
* Nustatyti, ar jūsų išvados, susijusios su sąžiningumu, klaidų analize ir priežastingumu, (gautos iš kitų informacijos suvestinės komponentų,) yra duomenų rinkinio pasiskirstymo rezultatas.
* Nuspręsti, kuriose srityse rinkti daugiau duomenų, kad būtų sumažinta klaidų, kylančių dėl atstovavimo problemų, žymų triukšmo, požymių triukšmo, žymų šališkumo ir panašių veiksnių.

## Modelio interpretavimas

Mašininio mokymosi modeliai dažnai yra juodosios dėžės. Gali būti sunku suprasti, kurie pagrindiniai duomenų požymiai lemia modelio prognozę. Svarbu skaidriai paaiškinti, kodėl modelis pateikia tam tikrą prognozę. Pavyzdžiui, jei DI sistema prognozuoja, kad diabetu sergančiam pacientui gresia pakartotinis hospitalizavimas per mažiau nei 30 dienų, ji turėtų pateikti prognozę pagrindžiančius duomenis. Tokie duomenų rodikliai didina skaidrumą ir padeda gydytojams ar ligoninėms priimti pagrįstus sprendimus. Be to, gebėjimas paaiškinti, kodėl modelis pateikė konkretaus paciento prognozę, užtikrina atskaitomybę laikantis sveikatos priežiūros reglamentų. Kai mašininio mokymosi modeliai naudojami taip, kad daro įtaką žmonių gyvenimui, labai svarbu suprasti ir paaiškinti, kas lemia modelio veikimą. Modelio paaiškinamumas ir interpretavimas padeda atsakyti į tokius klausimus:

* Modelio derinimas: kodėl modelis padarė šią klaidą? Kaip galiu patobulinti modelį?
* Žmogaus ir DI bendradarbiavimas: kaip galiu suprasti modelio sprendimus ir jais pasitikėti?
* Atitiktis teisės aktams: ar mano modelis atitinka teisinius reikalavimus?

RAI informacijos suvestinės komponentas „Požymių svarba“ padeda derinti modelį ir visapusiškai suprasti, kaip jis teikia prognozes. Tai taip pat naudingas įrankis mašininio mokymosi specialistams ir sprendimų priėmėjams, padedantis paaiškinti ir įrodyti, kurie požymiai daro įtaką modelio veikimui, kad būtų laikomasi teisės aktų reikalavimų. Naudotojai gali peržiūrėti bendruosius ir konkretaus atvejo paaiškinimus ir patikrinti, kurie požymiai lemia modelio prognozę. Bendruosiuose paaiškinimuose pateikiami svarbiausi požymiai, turėję įtakos bendroms modelio prognozėms. Konkretaus atvejo paaiškinimuose nurodoma, kurie požymiai lėmė konkretaus atvejo prognozę. Galimybė vertinti konkretaus atvejo paaiškinimus taip pat padeda derinti arba audituoti konkretų atvejį, kad būtų galima geriau suprasti ir interpretuoti, kodėl modelis pateikė teisingą arba neteisingą prognozę. 

![Požymių svarbos komponentas RAI informacijos suvestinėje](../../../../translated_images/lt/9-feature-importance.cd3193b4bba3fd4b.webp)

* Bendrieji paaiškinimai: pavyzdžiui, kurie požymiai daro įtaką bendram diabeto atvejų pakartotinio hospitalizavimo modelio veikimui?
* Konkretaus atvejo paaiškinimai: pavyzdžiui, kodėl buvo prognozuota, kad vyresnis nei 60 metų diabetu sergantis pacientas, anksčiau gulėjęs ligoninėje, bus arba nebus pakartotinai hospitalizuotas per 30 dienų?

Derinant modelį ir nagrinėjant jo našumą skirtingose kohortose, „Požymių svarba“ parodo, kokio lygio įtaką požymis daro skirtingose kohortose. Tai padeda aptikti anomalijas lyginant, kokią įtaką požymis turi klaidingoms modelio prognozėms. Komponentas „Požymių svarba“ gali parodyti, kurios požymio reikšmės teigiamai arba neigiamai paveikė modelio rezultatą. Pavyzdžiui, jei modelis pateikė netikslią prognozę, šis komponentas leidžia išsamiau išnagrinėti atvejį ir nustatyti, kurie požymiai arba jų reikšmės lėmė prognozę. Toks detalumo lygis padeda ne tik derinti modelį, bet ir užtikrina skaidrumą bei atskaitomybę audito metu. Galiausiai komponentas gali padėti nustatyti sąžiningumo problemas. Pavyzdžiui, jei jautrus požymis, toks kaip etninė kilmė ar lytis, daro didelę įtaką modelio prognozei, tai gali reikšti, kad modelis yra šališkas rasės ar lyties atžvilgiu.

![Požymių svarba](../../../../translated_images/lt/9-features-influence.3ead3d3f68a84029.webp)

Interpretavimą naudokite, kai reikia:

* Nustatyti, kiek patikimos yra jūsų DI sistemos prognozės, suprantant, kurie požymiai joms svarbiausi.
* Derinti modelį pirmiausia jį suprantant ir nustatant, ar modelis naudoja tinkamus požymius, ar tik klaidingas koreliacijas.
* Atskleisti galimus neteisingumo šaltinius ir suprasti, ar modelis prognozes grindžia jautriais požymiais, ar su jais glaudžiai susijusiais požymiais.
* Stiprinti naudotojų pasitikėjimą modelio sprendimais, generuojant konkretaus atvejo paaiškinimus, kurie atskleidžia jų pagrindą.
* Atlikti DI sistemos atitikties teisės aktams auditą, kad būtų patvirtintas modelių tinkamumas ir stebimas modelio sprendimų poveikis žmonėms.

## Išvada

Visi RAI informacijos suvestinės komponentai yra praktiniai įrankiai, padedantys kurti mašininio mokymosi modelius, kurie daro mažiau žalos ir kuriais visuomenė gali labiau pasitikėti. Jie padeda užkirsti kelią žmogaus teisių pažeidimams, tam tikrų grupių diskriminavimui ar atskyrimui nuo gyvenimo galimybių ir fizinės ar psichologinės žalos rizikai. Jie taip pat padeda stiprinti pasitikėjimą modelio sprendimais, generuojant konkretaus atvejo paaiškinimus, kurie atskleidžia jų pagrindą. Kai kurią galimą žalą galima suskirstyti į šias kategorijas:

- **Išteklių paskirstymas**, pavyzdžiui, vienai lyčiai ar etninei grupei teikiama pirmenybė kitos atžvilgiu.
- **Paslaugų kokybė**. Jei modelį apmokote tik vienam konkrečiam scenarijui, o tikrovė yra daug sudėtingesnė, paslauga veiks prastai.
- **Stereotipų kūrimas**. Tam tikros grupės siejimas su iš anksto priskirtomis savybėmis.
- **Žeminimas**. Nesąžininga ko nors ar ko nors kritika ir etikečių klijavimas.
- **Perteklinis arba nepakankamas atstovavimas**. Idėja ta, kad tam tikra grupė nėra matoma tam tikroje profesijoje, o bet kuri paslauga ar funkcija, kuri ir toliau tai skatina, prisideda prie žalos.

### Azure RAI valdymo skydas
 
[Azure RAI valdymo skydas](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) sukurtas naudojant atvirojo kodo įrankius, kuriuos sukūrė pirmaujančios akademinės institucijos ir organizacijos, įskaitant „Microsoft“. Šie įrankiai padeda duomenų mokslininkams ir DI kūrėjams geriau suprasti modelių veikimą, aptikti ir sušvelninti nepageidaujamas DI modelių problemas.

- Sužinokite, kaip naudoti įvairius komponentus, peržiūrėję RAI valdymo skydo [dokumentaciją.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Peržiūrėkite keletą RAI valdymo skydo [pavyzdinių užrašinių](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) skirtų atsakingesnio DI scenarijams derinti sistemoje „Azure Machine Learning“. 
  
---
## 🚀 Iššūkis 
 
Kad statistinis šališkumas ar duomenų šališkumas neatsirastų nuo pat pradžių, turėtume: 

- užtikrinti, kad su sistemomis dirbtų įvairios patirties ir požiūrių žmonės 
- investuoti į duomenų rinkinius, atspindinčius mūsų visuomenės įvairovę 
- kurti geresnius metodus šališkumui aptikti ir pašalinti, kai jis pasireiškia 

Pagalvokite apie realaus gyvenimo situacijas, kuriose kuriant ir naudojant modelius akivaizdžiai pasireiškia neteisingumas. Į ką dar turėtume atsižvelgti? 

## [Paskaitos testas](https://ff-quizzes.netlify.app/en/ml/)
## Apžvalga ir savarankiškas mokymasis 
 
Šioje pamokoje susipažinote su kai kuriomis praktinėmis priemonėmis, padedančiomis įtraukti atsakingąjį DI į mašininį mokymąsi.  

Peržiūrėkite šį praktinį seminarą, kad išsamiau susipažintumėte su šiomis temomis: 

- Atsakingojo DI valdymo skydas: vieno langelio principu veikiantis sprendimas, padedantis praktiškai įgyvendinti atsakingąjį DI. Pranešėjai – Besmira Nushi ir Mehrnoosh Sameki

[![Atsakingojo DI valdymo skydas: vieno langelio principu veikiantis sprendimas, padedantis praktiškai įgyvendinti atsakingąjį DI](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Spustelėkite aukščiau esantį vaizdą, kad peržiūrėtumėte vaizdo įrašą: „Atsakingojo DI valdymo skydas: vieno langelio principu veikiantis sprendimas, padedantis praktiškai įgyvendinti atsakingąjį DI“. Pranešėjai – Besmira Nushi ir Mehrnoosh Sameki
 
Peržiūrėkite šią medžiagą, kad sužinotumėte daugiau apie atsakingąjį DI ir kaip kurti patikimesnius modelius: 

- „Microsoft“ atsakingojo DI valdymo skydo įrankiai ML modeliams derinti: [Atsakingojo DI įrankių ištekliai](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Susipažinkite su atsakingojo DI įrankių rinkiniu: [„GitHub“](https://github.com/microsoft/responsible-ai-toolbox)

- „Microsoft“ atsakingojo DI išteklių centras: [Atsakingojo DI ištekliai – „Microsoft AI“](https://www.microsoft.com/en-us/ai/tools-practices)

- „Microsoft“ FATE tyrimų grupė: [FATE: teisingumas, atskaitomybė, skaidrumas ir etika DI srityje – „Microsoft Research“](https://www.microsoft.com/research/theme/fate/) 

## Užduotis

[Susipažinkite su RAI valdymo skydu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->