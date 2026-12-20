# Įvadas į mašininį mokymąsi

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Mašininis mokymasis pradedantiesiems – įvadas į mašininį mokymąsi pradedantiesiems](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir pažiūrėkite trumpą vaizdo įrašą, kuriame aptariama ši pamoka.

Sveiki atvykę į šį klasikinio mašininio mokymosi kursą pradedantiesiems! Nesvarbu, ar ši tema jums visiškai nauja, ar esate patyręs mašininio mokymosi specialistas, norintis atnaujinti žinias kurioje nors srityje, džiaugiamės, kad prisijungėte! Norime sukurti draugišką atspirties tašką jūsų mašininio mokymosi studijoms ir mielai įvertinsime, atsakysime į jūsų [atsiliepimus](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Įvadas į mašininį mokymąsi](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir pažiūrėkite vaizdo įrašą: MIT profesorius Johnas Guttagas pristato mašininį mokymąsi

---
## Darbo su mašininiu mokymusi pradžia

Prieš pradėdami mokytis pagal šią programą, turite paruošti kompiuterį, kad galėtumėte jame paleisti bloknotus.

- **Paruoškite kompiuterį naudodami šiuos vaizdo įrašus**. Naudokitės šiomis nuorodomis ir sužinokite, [kaip įdiegti Python](https://youtu.be/CXZYvNRIAKM) savo sistemoje ir [kaip paruošti teksto rengyklę](https://youtu.be/EU8eayHWoZg) programavimui.
- **Išmokite Python**. Taip pat rekomenduojama turėti pagrindinių žinių apie [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), duomenų mokslininkams naudingą programavimo kalbą, kurią naudojame šiame kurse.
- **Išmokite Node.js ir JavaScript**. Kurdami žiniatinklio programas šiame kurse kelis kartus naudosime ir JavaScript, todėl turėsite būti įdiegę [node](https://nodejs.org) ir [npm](https://www.npmjs.com/) , taip pat turėti [Visual Studio Code](https://code.visualstudio.com/) programavimui Python ir JavaScript kalbomis.
- **Sukurkite GitHub paskyrą**. Kadangi mus radote čia, [GitHub](https://github.com), galbūt jau turite paskyrą. Jei ne, susikurkite ją ir išsišakokite šią mokymo programą, kad galėtumėte ja naudotis savarankiškai. (Taip pat galite paspausti žvaigždutę 😊)
- **Susipažinkite su Scikit-learn**. Susipažinkite su [Scikit-learn](https://scikit-learn.org/stable/user_guide.html)– mašininio mokymosi bibliotekų rinkiniu, kurį naudojame šiose pamokose.

---
## Kas yra mašininis mokymasis?

Sąvoka „mašininis mokymasis“ šiandien yra viena populiariausių ir dažniausiai vartojamų. Jei bent kiek domitės technologijomis, kad ir kokioje srityje dirbtumėte, tikriausiai esate ją girdėję bent kartą. Tačiau daugumai žmonių mašininio mokymosi veikimo principai lieka paslaptimi. Pradedantiesiems ši tema kartais gali atrodyti pernelyg sudėtinga. Todėl svarbu suprasti, kas iš tikrųjų yra mašininis mokymasis, ir nagrinėti jį žingsnis po žingsnio, pasitelkiant praktinius pavyzdžius.

---
## Ažiotažo kreivė

![mašininio mokymosi ažiotažo kreivė](../../../../translated_images/lt/hype.07183d711a17aafe.webp)

> Google Trends rodo pastarojo meto sąvokos „mašininis mokymasis“ ažiotažo kreivę

---
## Paslaptinga visata

Gyvename visatoje, kupinoje žavių paslapčių. Tokie didūs mokslininkai kaip Stephenas Hawkingas, Albertas Einsteinas ir daugelis kitų visą gyvenimą paskyrė prasmingos informacijos paieškai, padedančiai atskleisti mus supančio pasaulio paslaptis. Toks yra žmogaus mokymosi pobūdis: augdamas iki pilnametystės, žmogus kasmet išmoksta naujų dalykų ir vis geriau perpranta jį supančio pasaulio sandarą.

---
## Vaiko smegenys

Vaiko smegenys ir pojūčiai suvokia aplinkos faktus ir pamažu išmoksta atpažinti paslėptus gyvenimo dėsningumus. Jie padeda vaikui suformuluoti logines taisykles, leidžiančias atpažinti išmoktus dėsningumus. Žmogaus smegenų gebėjimas mokytis paverčia mus sudėtingiausiais gyvais padarais šiame pasaulyje. Nuolat mokydamiesi, atrasdami paslėptus dėsningumus ir kurdami naujoves jų pagrindu, visą gyvenimą galime tapti vis geresni. Šis gebėjimas mokytis ir tobulėti siejamas su sąvoka [smegenų plastiškumas](https://www.simplypsychology.org/brain-plasticity.html). Paviršutiniškai lyginant, galima įžvelgti tam tikrų motyvuojančių panašumų tarp žmogaus smegenų mokymosi proceso ir mašininio mokymosi sąvokų.

---
## Žmogaus smegenys

Žmogaus [smegenys](https://www.livescience.com/29365-human-brain.html) suvokia tikrovės objektus, apdoroja gautą informaciją, priima racionalius sprendimus ir, atsižvelgdamos į aplinkybes, atlieka tam tikrus veiksmus. Tai vadiname protingu elgesiu. Kai užprogramuojame mašiną imituoti šį protingo elgesio procesą, tai vadinama dirbtiniu intelektu (DI).

---
## Kai kurios sąvokos

Nors šias sąvokas galima supainioti, mašininis mokymasis (MM) yra svarbi dirbtinio intelekto šaka. **Mašininis mokymasis apima specializuotų algoritmų taikymą, siekiant iš suvoktų duomenų gauti prasmingos informacijos ir aptikti paslėptus dėsningumus, kurie padeda pagrįsti racionalių sprendimų priėmimo procesą**.

---
## DI, mašininis mokymasis, gilusis mokymasis

![DI, mašininis mokymasis, gilusis mokymasis, duomenų mokslas](../../../../translated_images/lt/ai-ml-ds.537ea441b124ebf6.webp)

> Diagrama, kurioje pavaizduoti DI, mašininio mokymosi, giliojo mokymosi ir duomenų mokslo tarpusavio ryšiai. Infografiką sukūrė [Jen Looper](https://twitter.com/jenlooper) įkvėpta [šios iliustracijos](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Nagrinėjamos sąvokos

Šioje mokymo programoje aptarsime tik pagrindines mašininio mokymosi sąvokas, kurias turi žinoti pradedantysis. Daugiausia dėmesio skirsime vadinamajam „klasikiniam mašininiam mokymuisi“ ir naudosime Scikit-learn – puikią biblioteką, kurią daugelis studentų pasitelkia pagrindams išmokti. Norint suprasti platesnes dirbtinio intelekto ar giliojo mokymosi sąvokas, būtina tvirtai išmanyti mašininio mokymosi pagrindus, todėl norime juos pristatyti šioje programoje.

---
## Šiame kurse išmoksite:

- pagrindines mašininio mokymosi sąvokas
- mašininio mokymosi istoriją
- mašininį mokymąsi ir teisingumą
- regresijos metodus mašininiame mokymesi
- klasifikavimo metodus mašininiame mokymesi
- grupavimo metodus mašininiame mokymesi
- natūraliosios kalbos apdorojimo metodus mašininiame mokymesi
- laiko eilučių prognozavimo metodus mašininiame mokymesi
- pastiprinamąjį mokymąsi
- mašininio mokymosi taikymą realiame pasaulyje

---
## Ko nenagrinėsime

- gilusis mokymasis
- neuroniniai tinklai
- DI

Siekdami užtikrinti geresnę mokymosi patirtį, vengsime neuroninių tinklų sudėtingumo, „giliojo mokymosi“ – daugiasluoksnių modelių kūrimo naudojant neuroninius tinklus – ir DI. Šias temas aptarsime kitoje mokymo programoje. Taip pat netrukus parengsime duomenų mokslo mokymo programą, kurioje daugiausia dėmesio skirsime šiam platesnės srities aspektui.

---
## Kodėl verta mokytis mašininio mokymosi?

Sistemų požiūriu mašininis mokymasis apibrėžiamas kaip automatizuotų sistemų, gebančių mokytis iš duomenų paslėptų dėsningumų ir padėti priimti protingus sprendimus, kūrimas.

Šį siekį iš dalies įkvėpė tai, kaip žmogaus smegenys iš išorinio pasaulio suvokiamų duomenų mokosi tam tikrų dalykų.

✅ Trumpai pagalvokite, kodėl įmonė norėtų išbandyti mašininio mokymosi metodus, užuot kūrusi griežtai užkoduotomis taisyklėmis pagrįstą sistemą.

---
## Kodėl svarbi duomenų kokybė

Aukštos kokybės duomenys pagerina modelio veikimą. Prastos kokybės ar triukšmingi duomenys gali lemti netikslias prognozes, net jei naudojami pažangūs mašininio mokymosi algoritmai.

---
## Mašininio mokymosi taikymas

Šiandien mašininis mokymasis taikomas beveik visur ir yra toks pat paplitęs kaip duomenys, cirkuliuojantys mūsų visuomenėje ir generuojami išmaniųjų telefonų, prijungtų įrenginių bei kitų sistemų. Atsižvelgdami į didžiulį pažangiausių mašininio mokymosi algoritmų potencialą, tyrėjai nagrinėja jų galimybes spręsti daugialypes ir įvairias realaus pasaulio problemas, pasiekdami puikių rezultatų.

---
## Mašininio mokymosi taikymo pavyzdžiai

**Mašininį mokymąsi galima taikyti įvairiai**:

- Prognozuoti ligos tikimybę pagal paciento ligos istoriją ar medicininius įrašus.
- Pasitelkti orų duomenis ir prognozuoti meteorologinius reiškinius.
- Nustatyti teksto toną.
- Aptikti netikras naujienas ir stabdyti propagandos plitimą.

Finansų, ekonomikos, Žemės mokslų, kosmoso tyrimų, biomedicinos inžinerijos, kognityvinių mokslų ir net humanitarinių mokslų srityse mašininis mokymasis pritaikytas spręsti sudėtingas, daug duomenų apdorojimo reikalaujančias problemas.

---
## Išvada

Mašininis mokymasis automatizuoja dėsningumų paiešką – iš realaus pasaulio ar sugeneruotų duomenų išgaunamos prasmingos įžvalgos. Jis pasirodė esąs itin vertingas verslo, sveikatos priežiūros, finansų ir kitose srityse.

Artimiausioje ateityje mašininio mokymosi pagrindų išmanymas bus būtinas bet kurios srities žmonėms, nes ši technologija plačiai taikoma.

---
# 🚀 Iššūkis

Nupieškite popieriuje arba internetinėje programėlėje, pavyzdžiui, [Excalidraw](https://excalidraw.com/), kaip suprantate DI, mašininio mokymosi, giliojo mokymosi ir duomenų mokslo skirtumus. Pridėkite keletą problemų, kurias geriausiai padeda spręsti kiekvienas iš šių metodų.

# [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Apžvalga ir savarankiškas mokymasis

Jei norite sužinoti daugiau, kaip dirbti su mašininio mokymosi algoritmais debesyje, sekite šį [mokymosi kelią](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Pasirinkite [mokymosi kelią](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) ir susipažinkite su mašininio mokymosi pagrindais.

---
# Užduotis

[Pradėti naudotis](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->