# Įprastos natūraliosios kalbos apdorojimo užduotys ir metodai

Daugumai *natūraliosios kalbos apdorojimo* užduočių tekstą, kurį reikia apdoroti, būtina suskaidyti, išanalizuoti, o rezultatus išsaugoti arba susieti su taisyklėmis ir duomenų rinkiniais. Šios užduotys leidžia programuotojui nustatyti _prasmę_ arba _intenciją_ arba tik _dažnį_ tekste vartojamų terminų ir žodžių.

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Susipažinkime su įprastais teksto apdorojimo metodais. Kartu su mašininiu mokymusi šie metodai padeda efektyviai analizuoti didelius teksto kiekius. Tačiau prieš taikydami mašininį mokymąsi šioms užduotims atlikti, aptarkime problemas, su kuriomis susiduria natūraliosios kalbos apdorojimo specialistai.

## Įprastos natūraliosios kalbos apdorojimo užduotys

Yra įvairių būdų analizuoti tekstą, su kuriuo dirbate. Galite atlikti įvairias užduotis, kurios padės suprasti tekstą ir padaryti išvadas. Paprastai šias užduotis atliekate nuosekliai.

### Tokenizavimas

Tikriausiai pirmiausia dauguma natūraliosios kalbos apdorojimo algoritmų turi suskaidyti tekstą į žetonus arba žodžius. Nors tai skamba paprastai, dėl skyrybos ženklų ir skirtingų kalbų žodžių bei sakinių skirtukų tenka spręsti keblią užduotį. Riboms nustatyti gali tekti taikyti įvairius metodus.

![tokenizavimas](../../../../translated_images/lt/tokenization.1641a160c66cd2d9.webp)
> Sakinio iš **Puikybės ir prietarų**. Infografiką parengė [Jen Looper](https://twitter.com/jenlooper)

### Įterpiniai

[Žodžių įterpiniai](https://wikipedia.org/wiki/Word_embedding) yra būdas skaitmeniniu pavidalu pateikti tekstinius duomenis. Įterpiniai sudaromi taip, kad panašios reikšmės arba kartu vartojami žodžiai būtų sugrupuoti.

![žodžių įterpiniai](../../../../translated_images/lt/embedding.2cf8953c4b3101d1.webp)
> „Labai gerbiu jūsų nervus, jie – seni mano bičiuliai.“ – sakinio iš „Puikybės ir prietarų“ žodžių įterpiniai **Puikybė ir prietarai**. Infografiką parengė [Jen Looper](https://twitter.com/jenlooper)

✅ Išbandykite [šį įdomų įrankį](https://projector.tensorflow.org/) ir eksperimentuokite su žodžių įterpiniais. Spustelėjus žodį, parodomos panašių žodžių grupės: „toy“ grupuojamas su „disney“, „lego“, „playstation“ ir „console“.

### Sintaksinė analizė ir kalbos dalių žymėjimas

Kiekvienam tokenizuotam žodžiui galima priskirti kalbos dalies žymą – daiktavardžio, veiksmažodžio ar būdvardžio. Sakinys `the quick red fox jumped over the lazy brown dog` galėtų būti pažymėtas taip: fox = daiktavardis, jumped = veiksmažodis.

![sintaksinė analizė](../../../../translated_images/lt/parse.d0c5bbe1106eae8f.webp)

> Sakinio iš **Puikybės ir prietarų**. Infografiką parengė [Jen Looper](https://twitter.com/jenlooper)

Sintaksinė analizė padeda atpažinti, kurie sakinio žodžiai susiję tarpusavyje, pavyzdžiui, `the quick red fox jumped` yra būdvardžio, daiktavardžio ir veiksmažodžio seka, atskirta nuo `lazy brown dog` sekos.  

### Žodžių ir frazių dažniai

Naudinga procedūra analizuojant didelį teksto kiekį – sudaryti visų dominančių žodžių ar frazių žodyną ir nurodyti, kaip dažnai jie pasitaiko. Frazės `the quick red fox jumped over the lazy brown dog` dažnis yra 2, skaičiuojant „the“.

Panagrinėkime pavyzdinį tekstą ir suskaičiuokime žodžių dažnius. Rudyard Kiplingo eilėraštyje „The Winners“ yra tokia strofa:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Kadangi frazių dažniai gali būti skaičiuojami neatsižvelgiant į didžiąsias ir mažąsias raides arba į jas atsižvelgiant, frazė `a friend` pasitaiko 2 kartus, o frazė `the` pasitaiko 6 kartus, o frazė `travels` – 2 kartus.

### N-gramos

Tekstą galima suskaidyti į nustatyto ilgio žodžių sekas: vienas žodis vadinamas (vienžode n-grama), du žodžiai – (dvižode n-grama), trys žodžiai – (trižode n-grama) ar bet koks žodžių skaičius – (n-grama).

Pavyzdžiui, `the quick red fox jumped over the lazy brown dog` kai n-gramos įvertis yra 2, gaunamos šios n-gramos:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Tai galima lengviau įsivaizduoti kaip slankų langelį, judantį per sakinį. Štai kaip atrodo 3 žodžių n-gramos; kiekviename sakinyje n-grama paryškinta:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![n-gramų slankusis langas](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> 3 n-gramos reikšmė: infografiką parengė [Jen Looper](https://twitter.com/jenlooper)

### Daiktavardinių frazių išskyrimas

Daugumoje sakinių yra daiktavardis, kuris yra sakinio veiksnys arba papildinys. Anglų kalboje prieš jį dažnai eina „a“, „an“ arba „the“. Sakinio veiksnio arba papildinio nustatymas „išskiriant daiktavardinę frazę“ yra įprasta natūraliosios kalbos apdorojimo užduotis, kai siekiama suprasti sakinio reikšmę.

✅ Ar šiame sakinyje galite nustatyti daiktavardines frazes: „Negaliu tiksliai prisiminti nei valandos, nei vietos, nei žvilgsnio, nei žodžių, padėjusių pamatus. Tai buvo taip seniai. Jau buvau įsitraukusi į visa tai, dar nesupratusi, kad pradėjau.“?

Sakinyje `the quick red fox jumped over the lazy brown dog` yra 2 daiktavardinės frazės: **quick red fox** ir **lazy brown dog**.

### Sentimentų analizė

Sakinį ar tekstą galima analizuoti siekiant nustatyti jo sentimentą, t. y. ar jis yra *teigiamas* ar *neigiamas* . Sentimentas vertinamas pagal *poliarumą* ir *objektyvumą/subjektyvumą*. Poliarumas vertinamas nuo -1.0 iki 1.0 (nuo neigiamo iki teigiamo) o nuo 0.0 iki 1.0 (nuo objektyviausio iki subjektyviausio).

✅ Vėliau sužinosite, kad sentimentą mašininiu mokymusi galima nustatyti įvairiais būdais. Vienas iš jų – turėti teigiamais arba neigiamais žmogaus eksperto priskirtų žodžių ir frazių sąrašą ir taikyti šį modelį tekstui, kad būtų apskaičiuotas poliarumo įvertis. Ar įžvelgiate, kokiais atvejais tai veiktų gerai, o kokiais – prasčiau?

Natūraliosios kalbos apdorojimo įrankiai išmoksta šablonus iš tekstų, kuriems kurti jie buvo naudojami, todėl skirtingose kalbose, tarmėse ir kultūriniuose kontekstuose gali veikti nevienodai. Sentimento įvertis gali neaptikti sarkazmo, idiomų, neiginių ar pokalbio konteksto. Laikykite jį užuomina, kurią verta panagrinėti, o ne žmogaus vertinimu.

### Žodžių formų kaita

Žodžių formų kaitos analizė leidžia gauti žodžio vienaskaitos arba daugiskaitos formą.

### Lematizavimas

Žodžio *lemma* yra žodžių grupės šaknis arba antraštinis žodis, pavyzdžiui, *flew*, *flies*, *flying* turi veiksmažodžio *fly*.

lemma. Natūraliosios kalbos apdorojimo tyrėjams taip pat prieinamos naudingos duomenų bazės, ypač:

### WordNet

[WordNet](https://wordnet.princeton.edu/) yra duomenų bazė, kurioje pateikiami žodžiai, sinonimai, antonimai ir daug kitos informacijos apie įvairių kalbų žodžius. Ji itin naudinga kuriant vertimo, rašybos tikrinimo ar bet kokius kitus kalbos įrankius.

## Natūraliosios kalbos apdorojimo bibliotekos

Laimei, jums nereikia patiems kurti visų šių metodų, nes yra puikių Python bibliotekų, kurios gerokai palengvina darbą kūrėjams, nespecializuojantiems natūraliosios kalbos apdorojimo ar mašininio mokymosi srityje. Kitose pamokose pateikiama daugiau jų pavyzdžių, o čia sužinosite kelis naudingus pavyzdžius, padėsiančius atlikti kitą užduotį.

### Praktinė užduotis – naudokite `TextBlob` biblioteką

Naudokime biblioteką TextBlob, nes joje yra naudingų API, skirtų tokioms užduotims atlikti. TextBlob „remiasi milžinų pečiais – [NLTK](https://nltk.org) ir [pattern](https://github.com/clips/pattern), be to, puikiai dera su abiem.“ Jo API yra integruota nemažai mašininio mokymosi funkcijų.

> Pastaba. Patyrusiems Python kūrėjams skirtas naudingas [greitos pradžios](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) vadovas, rekomenduojamas naudoti su TextBlob 

Bandant nustatyti *daiktavardines frazes,*, TextBlob siūlo kelis išskyriklius, kuriais galima rasti daiktavardines frazes. 

1. Pažvelkite į `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Kas čia vyksta? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) yra „daiktavardinių frazių išskyriklis, kuriame naudojama skaidinių analizė, išmokyta naudojant ConLL-2000 mokymo korpusą“. ConLL-2000 – tai 2000 m. vykusi konferencija „Conference on Computational Natural Language Learning“. Kasmet konferencijoje rengtos dirbtuvės, skirtos sudėtingoms natūraliosios kalbos apdorojimo problemoms spręsti, o 2000 m. tema buvo daiktavardinių grupių išskyrimas. Modelis buvo išmokytas naudojant „Wall Street Journal“ duomenis: „15–18 skyriai buvo mokymo duomenys (211727 žetonai) o 20 skyrius – testavimo duomenys (47377 žetonai)“. Galite perskaityti [bendros užduoties straipsnį](https://aclanthology.org/W00-0726/) ir [rezultatus](https://ifarm.nl/erikt/research/np-chunking.html).

### Iššūkis – patobulinkite savo pokalbių robotą naudodami natūraliosios kalbos apdorojimą

Ankstesnėje pamokoje sukūrėte labai paprastą klausimų ir atsakymų robotą. Dabar padarykite Marviną šiek tiek supratingesnį: analizuokite įvesties sentimentą ir pateikite jį atitinkantį atsakymą. Taip pat turėsite nustatyti `noun_phrase` ir apie jį paklausti.

Geresnio pokalbių roboto kūrimo etapai:

1. Pateikite instrukcijas, kaip naudotis robotu
2. Pradėkite ciklą 
   1. Priimkite naudotojo įvestį
   2. Jei naudotojas nori išeiti, išeikite
   3. Apdorokite naudotojo įvestį ir nustatykite tinkamą atsakymą pagal sentimentą
   4. Jei sentimente aptinkama daiktavardinė frazė, paverskite ją daugiskaita ir paprašykite daugiau informacijos šia tema
   5. Pateikite atsakymą
3. grįžkite prie 2 veiksmo

Štai kodo fragmentas, kuriuo naudojant TextBlob nustatomas sentimentas. Atkreipkite dėmesį, kad yra tik keturi *laipsniai* sentimentą atitinkančio atsakymo (jų galite sukurti ir daugiau, jei norite):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Štai pavyzdinė išvestis, kuria galite vadovautis (naudotojo įvestis pateikiama eilutėse, prasidedančiose >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Vienas iš galimų užduoties sprendimų yra [čia](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Žinių patikrinimas

1. Ar manote, kad supratingi atsakymai galėtų „apgauti“ žmogų ir priversti jį manyti, jog robotas iš tiesų jį suprato?
2. Ar daiktavardinės frazės nustatymas padaro robotą „įtikinamesnį“?
3. Kodėl gali būti naudinga iš sakinio išskirti „daiktavardinę frazę“?

---

Įgyvendinkite ankstesniame žinių patikrinime aptartą robotą ir išbandykite jį su draugu. Ar jis gali draugą apgauti? Ar galite padaryti robotą „įtikinamesnį“?

## 🚀 Iššūkis

Pasirinkite ankstesnio žinių patikrinimo užduotį ir pabandykite ją įgyvendinti. Išbandykite robotą su draugu. Ar jis gali draugą apgauti? Ar galite padaryti robotą „įtikinamesnį“?

## [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Apžvalga ir savarankiškas mokymasis

Per kelias kitas pamokas daugiau sužinosite apie sentimento analizę. Panagrinėkite šį įdomų metodą, pavyzdžiui, šiuose straipsniuose, paskelbtuose svetainėje [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Užduotis 

[Priverskite robotą atsakyti](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->