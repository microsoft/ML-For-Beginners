# Mašininio mokymosi sprendimų kūrimas pasitelkiant atsakingąjį DI
 
![Atsakingojo DI taikymas mašininiame mokymesi: santrauka eskizų pavidalu](../../../../translated_images/lt/ml-fairness.ef296ebec6afc98a.webp)
> Eskizą sukūrė [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Prieš paskaitą atliekama viktorina](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Įvadas

Šioje mokymo programoje pradėsite aiškintis, kaip mašininis mokymasis veikia mūsų kasdienį gyvenimą ir gali jį paveikti. Jau dabar sistemos ir modeliai naudojami priimant kasdienius sprendimus, pavyzdžiui, diagnozuojant ligas, tvirtinant paskolas ar nustatant sukčiavimo atvejus. Todėl svarbu, kad šie modeliai veiktų gerai ir pateiktų patikimus rezultatus. Kaip ir bet kuri programinė įranga, DI sistemos gali neatitikti lūkesčių arba pateikti nepageidaujamų rezultatų. Todėl labai svarbu gebėti suprasti ir paaiškinti DI modelio veikimą. 

Įsivaizduokite, kas gali nutikti, jei duomenyse, kuriuos naudojate šiems modeliams kurti, trūksta tam tikrų demografinių grupių, pavyzdžiui, pagal rasę, lytį, politines pažiūras ar religiją, arba jos pateikiamos neproporcingai dažnai. O kas, jei modelio rezultatai interpretuojami taip, kad būtų palankūs kuriai nors demografinei grupei? Kokios to pasekmės programai? Be to, kas nutinka, kai modelis pateikia nepalankų rezultatą ir padaro žmonėms žalos? Kas atsako už DI sistemų veikimą? Tai keli klausimai, kuriuos nagrinėsime šioje mokymo programoje. 

Šioje pamokoje jūs: 

- Geriau suprasite teisingumo mašininiame mokymesi svarbą ir su neteisingumu susijusią žalą.
- Susipažinsite su išskirčių ir neįprastų scenarijų nagrinėjimu, siekiant užtikrinti patikimumą ir saugą.
- Suprasite, kodėl svarbu įgalinti visus žmones kuriant įtraukiąsias sistemas.
- Išnagrinėsite, kaip svarbu apsaugoti duomenų ir žmonių privatumą bei saugumą.
- Suprasite, kaip svarbu taikyti „stiklinės dėžės“ principą aiškinant DI modelių veikimą.
- Įsisąmoninsite, kad atskaitomybė yra būtina norint pelnyti pasitikėjimą DI sistemomis.

## Būtinosios žinios

Prieš pradėdami, išklausykite „Responsible AI Principles“ mokymosi kelią ir peržiūrėkite toliau pateiktą vaizdo įrašą šia tema:

Sužinokite daugiau apie atsakingąjį DI, pasirinkę šį [mokymosi kelią](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![„Microsoft“ požiūris į atsakingąjį DI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Spustelėkite aukščiau esantį vaizdą ir peržiūrėkite vaizdo įrašą „Microsoft“ požiūris į atsakingąjį DI

## Teisingumas

DI sistemos turėtų su visais elgtis teisingai ir panašių žmonių grupių nepaveikti skirtingai. Pavyzdžiui, kai DI sistemos teikia rekomendacijas dėl gydymo, paskolos paraiškų ar įdarbinimo, jos turėtų pateikti tas pačias rekomendacijas visiems, kurių simptomai, finansinė padėtis ar profesinė kvalifikacija panaši. Kiekvienas iš mūsų, žmonių, turi įgimtų šališkumų, kurie veikia mūsų sprendimus ir veiksmus. Šie šališkumai gali atsispindėti duomenyse, kuriais mokome DI sistemas. Kartais tokie iškraipymai atsiranda netyčia. Dažnai sunku sąmoningai pastebėti, kad į duomenis įtraukiate šališkumą. 

**“Neteisingumas”** apima neigiamą poveikį arba „žalą“ žmonių grupei, pavyzdžiui, apibrėžtai pagal rasę, lytį, amžių ar negalią. Pagrindines su teisingumu susijusios žalos rūšis galima suskirstyti taip: 

- **Išteklių paskirstymas**, pavyzdžiui, kai vienai lyčiai ar etninei grupei teikiama pirmenybė kitos atžvilgiu.
- **Paslaugų kokybė**. Jei duomenis išmokote naudodami tik vieną konkretų scenarijų, o tikrovė yra kur kas sudėtingesnė, paslauga veiks prastai. Pavyzdžiui, skysto muilo dozatorius, kuris, regis, neatpažino tamsiaodžių žmonių. [Šaltinis](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Menkinimas**. Neteisingai ką nors ar ką nors kritikuoti ir apibūdinti neigiamai. Pavyzdžiui, vaizdų žymėjimo technologija pagarsėjo tuo, kad tamsiaodžių žmonių nuotraukas klaidingai pažymėjo kaip gorilų vaizdus.
- **Perteklinis arba nepakankamas atstovavimas**. Tam tikra grupė nėra matoma tam tikroje profesijoje, o bet kuri paslauga ar funkcija, kuri ir toliau tai skatina, daro žalą.
- **Stereotipų kūrimas**. Tam tikros grupės siejimas su iš anksto jai priskirtais požymiais. Pavyzdžiui, anglų ir turkų kalbų vertimo sistemoje gali pasitaikyti netikslumų dėl su lytimi stereotipiškai siejamų žodžių.

![vertimas į turkų kalbą](../../../../translated_images/lt/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> vertimas į turkų kalbą

![vertimas atgal į anglų kalbą](../../../../translated_images/lt/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> vertimas atgal į anglų kalbą

Kurdami ir bandydami DI sistemas turime užtikrinti, kad jos būtų teisingos ir nebūtų užprogramuotos priimti šališkų ar diskriminacinių sprendimų, kuriuos žmonėms taip pat draudžiama priimti. Teisingumo užtikrinimas DI ir mašininiame mokymesi tebėra sudėtingas sociotechninis iššūkis. 

### Patikimumas ir sauga

Kad pelnytų pasitikėjimą, DI sistemos turi veikti patikimai, saugiai ir nuosekliai įprastomis bei netikėtomis sąlygomis. Svarbu žinoti, kaip DI sistemos elgsis įvairiose situacijose, ypač išskirtinėmis aplinkybėmis. Kuriant DI sprendimus, reikia itin daug dėmesio skirti tam, kaip jie tvarkysis su įvairiausiomis aplinkybėmis, su kuriomis gali susidurti. Pavyzdžiui, savaeigio automobilio svarbiausias prioritetas turi būti žmonių sauga. Todėl automobilio DI turi atsižvelgti į visus galimus scenarijus, pavyzdžiui, naktį, perkūniją ar pūgą, į gatvę išbėgančius vaikus, augintinius, kelio darbus ir kt. Tai, kaip patikimai ir saugiai DI sistema veikia įvairiomis sąlygomis, parodo, kiek duomenų mokslininkas ar DI kūrėjas numatė kurdamas ir bandydamas sistemą.  

> [🎥 Spustelėkite čia ir peržiūrėkite vaizdo įrašą „DI patikimumas ir sauga“](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Įtraukumas

DI sistemos turėtų būti kuriamos taip, kad įtrauktų ir įgalintų visus. Kurdami ir diegdami DI sistemas, duomenų mokslininkai ir DI kūrėjai nustato galimas sistemos kliūtis, dėl kurių žmonės gali būti netyčia atskirti, ir jas šalina. Pavyzdžiui, pasaulyje yra 1 milijardas žmonių su negalia. Tobulėjant DI, jie gali lengviau pasiekti įvairią informaciją ir naudotis galimybėmis kasdieniame gyvenime. Šalinant kliūtis atsiranda galimybių kurti naujoves ir DI produktus, kurie suteikia geresnę patirtį ir naudingi visiems. 

> [🎥 Spustelėkite čia ir peržiūrėkite vaizdo įrašą „Įtraukumas DI srityje“](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Saugumas ir privatumas 

DI sistemos turi būti saugios ir gerbti žmonių privatumą. Žmonės mažiau pasitiki sistemomis, kurios kelia pavojų jų privatumui, informacijai ar gyvybei. Mokydami mašininio mokymosi modelius, geriausiems rezultatams pasiekti naudojame duomenis. Tai darydami turime atsižvelgti į duomenų kilmę ir vientisumą. Pavyzdžiui, ar duomenis pateikė naudotojas, ar jie buvo viešai prieinami? Be to, dirbant su duomenimis labai svarbu kurti DI sistemas, kurios apsaugotų konfidencialią informaciją ir būtų atsparios atakoms. DI vis labiau plintant, privatumo apsauga ir svarbios asmeninės bei verslo informacijos saugumas tampa vis svarbesni ir sudėtingesni. DI srityje privatumo ir duomenų saugumo klausimams būtina skirti ypač daug dėmesio, nes prieiga prie duomenų yra būtina tam, kad DI sistemos galėtų tiksliai ir pagrįstai prognozuoti bei priimti sprendimus apie žmones. 

> [🎥 Spustelėkite čia ir peržiūrėkite vaizdo įrašą „Saugumas DI srityje“](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Kaip pramonės šaka padarėme didelę pažangą privatumo ir saugumo srityje, daugiausia dėl tokių reglamentų kaip BDAR (Bendrasis duomenų apsaugos reglamentas). 
- Tačiau DI sistemose turime pripažinti įtampą tarp poreikio rinkti daugiau asmens duomenų, kad sistemos būtų labiau pritaikytos asmeniui ir veiksmingesnės, ir privatumo apsaugos. 
- Kaip ir atsiradus prie interneto prijungtiems kompiuteriams, taip ir dabar matome, kad DI susijusių saugumo problemų skaičius smarkiai auga. 
- Kita vertus, matome, kad DI naudojamas saugumui gerinti. Pavyzdžiui, šiandien dauguma šiuolaikinių antivirusinių skaitytuvų veikia pasitelkdami DI euristiką. 
- Turime užtikrinti, kad mūsų duomenų mokslo procesai darniai derėtų su naujausiomis privatumo ir saugumo praktikomis. 


### Skaidrumas
DI sistemos turi būti suprantamos. Svarbi skaidrumo dalis yra DI sistemų ir jų komponentų veikimo paaiškinimas. Norint geriau suprasti DI sistemas, suinteresuotosios šalys turi suvokti, kaip ir kodėl jos veikia, kad galėtų nustatyti galimas veikimo problemas, saugos ir privatumo klausimus, šališkumą, atskirtį lemiančią praktiką ar nenumatytus rezultatus. Taip pat manome, kad DI sistemų naudotojai turėtų atvirai ir sąžiningai nurodyti, kada, kodėl ir kaip nusprendžia jas naudoti, taip pat informuoti apie naudojamų sistemų apribojimus. Pavyzdžiui, jei bankas naudoja DI sistemą sprendimams dėl vartojimo paskolų priimti, svarbu išnagrinėti rezultatus ir suprasti, kokie duomenys veikia sistemos rekomendacijas. Vyriausybės pradeda reguliuoti DI įvairiose pramonės šakose, todėl duomenų mokslininkai ir organizacijos turi paaiškinti, ar DI sistema atitinka reguliavimo reikalavimus, ypač kai pasiekiamas nepageidaujamas rezultatas. 

> [🎥 Spustelėkite čia ir peržiūrėkite vaizdo įrašą „Skaidrumas DI srityje“](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- DI sistemos yra tokios sudėtingos, kad sunku suprasti, kaip jos veikia, ir interpretuoti jų rezultatus. 
- Šis supratimo trūkumas veikia tai, kaip šios sistemos valdomos, eksploatuojamos ir dokumentuojamos. 
- Dar svarbiau, šis supratimo trūkumas veikia sprendimus, priimamus remiantis šių sistemų pateikiamais rezultatais. 

### Atskaitomybė 
 
DI sistemas projektuojantys ir diegiantys žmonės turi atsakyti už tai, kaip jų sistemos veikia. Atskaitomybė ypač svarbi naudojant jautrias technologijas, tokias kaip veido atpažinimas. Pastaruoju metu veido atpažinimo technologijos paklausa auga, ypač teisėsaugos institucijose, kurios mato galimybę ją naudoti, pavyzdžiui, dingusiems vaikams surasti. Tačiau vyriausybė galėtų šias technologijas panaudoti piliečių pagrindinėms laisvėms pažeisti, pavyzdžiui, sudaryti sąlygas nuolat stebėti konkrečius asmenis. Todėl duomenų mokslininkai ir organizacijos turi atsakyti už tai, kaip jų DI sistema veikia asmenis ar visuomenę.

[![Žymus DI tyrėjas įspėja apie masinį stebėjimą naudojant veido atpažinimo technologiją](../../../../translated_images/lt/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Spustelėkite aukščiau esantį vaizdą ir peržiūrėkite vaizdo įrašą „Įspėjimai apie masinį stebėjimą naudojant veido atpažinimo technologiją“ 

Galiausiai vienas svarbiausių mūsų kartos, pirmosios kartos, įvedančios DI į visuomenę, klausimų yra tai, kaip užtikrinti, kad kompiuteriai liktų atskaitingi žmonėms, o kompiuterius kuriantys žmonės būtų atskaitingi visiems kitiems.

## Poveikio vertinimas 

Prieš mokant mašininio mokymosi modelį svarbu atlikti poveikio vertinimą ir išsiaiškinti DI sistemos paskirtį, numatytą naudojimą, diegimo vietą ir tai, kas sąveikaus su sistema. Tai padeda sistemą vertinanti(ems) arba bandantiems asmenims nustatyti, į kokius veiksnius reikia atsižvelgti vertinant galimą riziką ir numatomas pasekmes.

Atliekant poveikio vertinimą daugiausia dėmesio reikėtų skirti šioms sritims:

* **Neigiamas poveikis asmenims**.  Norint užtikrinti, kad sistema nebūtų naudojama taip, jog galėtų pakenkti asmenims, labai svarbu žinoti visus naudojimo apribojimus ar reikalavimus, nepalaikomus naudojimo būdus ir žinomus veiksnius, trukdančius sistemai veikti.
* **Duomenų reikalavimai**.  Supratimas, kaip ir kur sistema naudos duomenis, leidžia vertintojams išsiaiškinti, į kokius duomenų reikalavimus reikėtų atsižvelgti, (pvz., BDAR arba HIPAA duomenų reglamentus). Be to, įvertinkite, ar duomenų šaltinis ir jų kiekis yra tinkami modelio mokymui.
* **Poveikio santrauka**.  Sudarykite galimų žalingų pasekmių, kurias galėtų sukelti sistemos naudojimas, sąrašą. Per visą mašininio mokymosi gyvavimo ciklą tikrinkite, ar nustatytos problemos yra sušvelnintos arba išspręstos.
* **Taikomi tikslai** kiekvienam iš šešių pagrindinių principų. Įvertinkite, ar įgyvendinami kiekvieno principo tikslai ir ar yra spragų.


## Derinimas taikant atsakingojo DI principus  

Kaip ir derinant programinę įrangą, DI sistemos derinimas yra būtinas procesas, padedantis nustatyti ir pašalinti sistemos problemas. Yra daug veiksnių, dėl kurių modelis gali veikti ne taip, kaip tikėtasi, arba neatsakingai. Dauguma tradicinių modelio veikimo metrikų yra kiekybiniai bendrieji modelio veikimo rodikliai, kurių nepakanka norint išanalizuoti, kaip modelis pažeidžia atsakingojo DI principus. Be to, mašininio mokymosi modelis yra „juodoji dėžė“, todėl sunku suprasti, kas lemia jo rezultatus, arba paaiškinti, kodėl jis suklydo. Vėliau šiame kurse sužinosime, kaip naudoti atsakingojo DI ataskaitų sritį DI sistemoms derinti. Ši ataskaitų sritis yra išsamus įrankis, kuriuo duomenų mokslininkai ir DI kūrėjai gali atlikti:

* **Klaidų analizę**.  Nustatyti modelio klaidų pasiskirstymą, galintį paveikti sistemos teisingumą arba patikimumą.
* **Modelio apžvalgą**. Nustatyti, kuriuose duomenų pogrupiuose skiriasi modelio veikimo rezultatai.
* **Duomenų analizę**.  Suprasti duomenų pasiskirstymą ir nustatyti galimą duomenų šališkumą, galintį sukelti teisingumo, įtraukumo ir patikimumo problemų.
* **Modelio interpretavimą**. Suprasti, kas veikia arba daro įtaką modelio prognozėms. Tai padeda paaiškinti modelio veikimą, o tai svarbu skaidrumui ir atskaitomybei.


## 🚀 Iššūkis 
 
Kad žala apskritai neatsirastų, turėtume: 

- užtikrinti, kad sistemas kuriantys žmonės turėtų įvairios patirties ir požiūrių 
- investuoti į duomenų rinkinius, atspindinčius mūsų visuomenės įvairovę 
- visame mašininio mokymosi gyvavimo cikle kurti geresnius metodus neatsakingam DI aptikti ir ištaisyti, kai jis pasitaiko 

Pagalvokite apie realaus gyvenimo scenarijus, kuriuose modelio nepatikimumas akivaizdus jį kuriant ir naudojant. Į ką dar turėtume atsižvelgti? 

## [Po paskaitos atliekama viktorina](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Apžvalga ir savarankiškas mokymasis 
 
Šioje pamokoje sužinojote mašininio mokymosi teisingumo ir neteisingumo sampratų pagrindus.  
 
Peržiūrėkite šį seminarą ir išsamiau susipažinkite su temomis: 

- Atsakingojo DI link: principų taikymas praktikoje. Autoriai: Besmira Nushi, Mehrnoosh Sameki ir Amit Sharma

[![Atsakingo DI įrankių rinkinys: atvirojo kodo sistema atsakingam DI kurti](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Spustelėkite aukščiau esantį vaizdą, kad peržiūrėtumėte vaizdo įrašą „RAI Toolbox: atvirojo kodo sistema atsakingam DI kurti“, kurį pristato Besmira Nushi, Mehrnoosh Sameki ir Amit Sharma

Taip pat skaitykite: 

- „Microsoft“ atsakingo DI išteklių centras: [Atsakingo DI ištekliai – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- „Microsoft“ FATE tyrimų grupė: [FATE: teisingumas, atskaitomybė, skaidrumas ir etika dirbtinio intelekto srityje – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Atsakingo DI įrankių rinkinio „GitHub“ saugykla](https://github.com/microsoft/responsible-ai-toolbox)

Sužinokite apie „Azure Machine Learning“ įrankius teisingumui užtikrinti:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Užduotis

[Susipažinkite su RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->