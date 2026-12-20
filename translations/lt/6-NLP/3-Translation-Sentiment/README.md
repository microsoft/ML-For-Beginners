# Vertimas ir sentimentų analizė naudojant ML

Ankstesnėse pamokose išmokote kurti paprastą robotą naudodami `TextBlob`, biblioteką, kuri fone pasitelkia ML pagrindinėms NLP užduotims, pavyzdžiui, daiktavardinių frazių išskyrimui, atlikti. Kita svarbi kompiuterinės lingvistikos užduotis – tikslus _vertimas_ sakinio iš vienos šnekamosios ar rašytinės kalbos į kitą.

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Vertimas yra labai sudėtinga užduotis, kurią dar apsunkina tai, kad egzistuoja tūkstančiai kalbų, kurių gramatikos taisyklės gali labai skirtis. Vienas iš būdų – vienos kalbos, pavyzdžiui, anglų, formaliosios gramatikos taisykles paversti nuo konkrečios kalbos nepriklausančia struktūra, o tada ją išversti, paverčiant kitos kalbos struktūra. Taikant šį būdą, reikėtų atlikti šiuos veiksmus:

1. **Atpažinimas**. Atpažinkite arba pažymėkite įvesties kalbos žodžius kaip daiktavardžius, veiksmažodžius ir kt.
2. **Vertimo kūrimas**. Pateikite tiesioginį kiekvieno žodžio vertimą į tikslinės kalbos formatą.

### Sakinio pavyzdys: iš anglų į airių kalbą

Anglų kalboje sakinys _I feel happy_ sudarytas iš trijų žodžių, išdėstytų tokia tvarka:

- **veiksnys** (I)
- **veiksmažodis** (feel)
- **būdvardis** (happy)

Tačiau airių kalboje to paties sakinio gramatinė struktūra labai skiriasi – tokios emocijos kaip "*happy*" arba "*sad*" išreiškiamos kaip esančios *ant* tavęs.

Angliška frazė `I feel happy` airių kalba būtų `Tá athas orm`. Tiesioginis *pažodinis* vertimas būtų `Happy is upon me`.

Airiškai kalbantis žmogus, versdamas į anglų kalbą, pasakytų `I feel happy`, o ne `Happy is upon me`, nes jis supranta sakinio prasmę, net jei žodžiai ir sakinio struktūra skiriasi.

Formali sakinio tvarka airių kalboje yra tokia:

- **veiksmažodis** (Tá arba is)
- **būdvardis** (athas arba happy)
- **veiksnys** (orm arba upon me)

## Vertimas

Naivus vertimo įrankis gali versti tik žodžius, nepaisydamas sakinio struktūros.

✅ Jei suaugę išmokote antrąją (arba trečiąją ar dar daugiau) kalbą, galbūt pradžioje mąstėte gimtąja kalba, mintyse versdami sąvokas po vieną žodį į antrąją kalbą, o paskui sakydami savo vertimą. Panašiai veikia ir naivios kompiuterinės vertimo programos. Norint laisvai kalbėti, svarbu įveikti šį etapą!

Naivus vertimas lemia prastus (o kartais ir nepaprastai juokingus) klaidingus vertimus: `I feel happy` pažodžiui verčiamas kaip `Mise bhraitheann athas` airių kalba. Tai reiškia (pažodžiui) `me feel happy` ir nėra taisyklingas airių kalbos sakinys. Nors anglų ir airių kalbomis kalbama dviejose greta esančiose salose, tai labai skirtingos kalbos, kurių gramatinės struktūros nevienodos.

> Galite pažiūrėti keletą vaizdo įrašų apie airių kalbos tradicijas, pavyzdžiui, [šį](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Mašininio mokymosi metodai

Iki šiol susipažinote su natūraliosios kalbos apdorojimu, paremtu formaliomis taisyklėmis. Kitas būdas – nekreipti dėmesio į žodžių reikšmę ir _vietoj to pasitelkti mašininį mokymąsi dėsningumams aptikti_. Šis metodas gali pasiteisinti verčiant, jei turite daug tekstų (– *tekstyną*) arba tekstus (*– tekstynus*) ir pradine, ir tiksline kalbomis.

Pavyzdžiui, panagrinėkime *„Puikybę ir prietarus“*, – gerai žinomą anglų romaną, kurį 1813 m. parašė Jane Austen. Jei palygintumėte knygą anglų kalba su jos vertimu į *prancūzų kalbą,*, galėtumėte pastebėti, kaip vienos kalbos frazės _perteikiamos idiomatiškai_ kitoje kalboje. Tai netrukus ir padarysite.

Pavyzdžiui, kai angliška frazė, tokia kaip `I have no money` pažodžiui išverčiama į prancūzų kalbą, ji gali tapti `Je n'ai pas de monnaie`. „Monnaie“ yra klastingas prancūziškas „klaidingas draugas“, nes „money“ ir „monnaie“ nėra sinonimai. Žmogaus atliktas geresnis vertimas galėtų būti `Je n'ai pas d'argent`, nes taip geriau perteikiama mintis, kad neturite pinigų (o ne „smulkių monetų“, kuri yra žodžio „monnaie“ reikšmė).

![monnaie](../../../../translated_images/lt/monnaie.606c5fa8369d5c3b.webp)

> Paveikslėlio autorė: [Jen Looper](https://twitter.com/jenlooper)

Jei ML modelis apmokomas naudojant pakankamai žmonių atliktų vertimų, jis gali tiksliau versti, atpažindamas įprastus dėsningumus tekstuose, kuriuos anksčiau vertė abiem kalbomis laisvai kalbantys specialistai.

### Pasirenkama užduotis – mašininis vertimas

`TextBlob.translate()` pašalinta iš TextBlob 0.18.0. Toliau pateiktose vietinėse sentimentų analizės užduotyse naudojama `TextBlob` ir nereikia vertimo paslaugos. Jei norite išbandyti mašininį vertimą, galite pasirinktinai naudoti `GoogleTranslator` iš `deep-translator` bibliotekos.

Vertimas realiuoju laiku yra pasirenkamas. Jei turite prieigą prie interneto ir veikia „Google“ vertėjas, įdiekite bibliotekas aktyvioje Python aplinkoje:

```bash
python -m pip install deep-translator textblob
```

Išbandykite garsiąją pirmąją romano **„Puikybė ir prietarai“**. eilutę. Paleidus šį pavyzdį sakinys siunčiamas į išorinę „Google“ vertimo paslaugą, todėl naudokite tik šį viešai paskelbtą Jane Austen tekstą, niekada nesiųskite asmeninio, privataus ar jautraus teksto:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

„Google“ vertėjas gali pateikti tokį vertimą: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!“. Tai tik pavyzdys, o ne dabartinio paleidimo rezultatas; tikslus tekstas gali keistis atnaujinant paslaugą.

Palyginkite jį su 1932 m. V. Leconte'o ir Ch. Pressoir vertimu į prancūzų kalbą:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.“

1932 m. vertime pateikiama daugiau detalių nei pradiniame sakinyje. Pavyzdžiais apsvarstykite, kaip vertimo pasirinkimai gali paveikti prasmę ir kontekstą; nei mašininis, nei žmogaus atliktas vertimas ne visada yra geresnis.

> Kas čia vyksta? Fone `GoogleTranslator` naudojamas „Google“ vertėjas – sudėtingas DI įrankis, galintis išanalizuoti milijonus frazių ir numatyti tinkamiausią variantą konkrečiai užduočiai. Šiam pavyzdžiui reikia interneto ryšio, bet nereikia API rakto. Tekstas siunčiamas išorinei paslaugai, todėl nenaudokite jautraus ar privataus teksto. Paslaugos prieinamumas ir užklausų dažnio apribojimai gali turėti įtakos užduočiai.

Jei negalite pasiekti „Google“ vertėjo arba jis neveikia ar pasiekė užklausų dažnio ribą, praleiskite tiesioginį pavyzdį ir naudokite du aukščiau pateiktus pavyzdžius. Nereikia mokėti prancūzų kalbos ar įdiegti bibliotekos: angliškame sakinyje teigiama, kad iš turtingo nevedusio vyro tikimasi noro turėti žmoną. 1932 m. tekste toliau aprašoma, kaip kaimynai jį laiko galimu savo dukterų jaunikiu. Šis kontekstas padeda aptarti prasmę, tačiau vien teksto ilgis neparodo vertimo tikslumo ar tono. Tada apsvarstykite:

- Kurios angliško sakinio mintys pateikiamos kiekviename pavyzdyje? Kokia papildoma mintis atsiranda 1932 m. tekste?
- Kaip šis papildomas kontekstas veikia prasmę ir tikslumą?
- Ką galite pastebėti apie teksto ilgį ir formuluotes? Norint įvertinti tikslią prasmę ar toną, ką reikėtų žinoti apie prancūzų kalbą?
- Ar papildomos detalės savaime pagerina vertimą? Kodėl taip arba ne?

✅ Jei vertimas realiuoju laiku prieinamas, išbandykite dar kelis sakinius. Palyginkite rezultatus su pateiktais pavyzdžiais ir aptarkite, kada gali praversti skirtingi vertimo pasirinkimai.

## Sentimentų analizė

Kita sritis, kurioje mašininis mokymasis gali būti labai veiksmingas, yra sentimentų analizė. Sentimentų analizės metodas be ML – atpažinti „teigiamus“ ir „neigiamus“ žodžius bei frazes. Tada, gavus naują tekstą, apskaičiuojama teigiamų, neigiamų ir neutralių žodžių bendra vertė, siekiant nustatyti bendrą sentimentą. 

Šį metodą lengva apgauti, kaip galėjote pastebėti atlikdami Marvin užduotį – sakinys `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` yra sarkastiškas ir perteikia neigiamą sentimentą, tačiau paprastas algoritmas žodžius „great“, „wonderful“ ir „glad“ laiko teigiamais, o „waste“, „lost“ ir „dark“ – neigiamais. Bendrą sentimentą lemia šie tarpusavyje prieštaraujantys žodžiai.

✅ Trumpam sustokite ir pagalvokite, kaip mes, žmonės, perteikiame sarkazmą. Didelę reikšmę turi balso intonacija. Pabandykite skirtingai pasakyti frazę „Na, tas filmas buvo nuostabus“ ir pastebėkite, kaip balsu perteikiate prasmę.

### ML metodai

Taikant ML metodą, rankiniu būdu surenkami neigiami ir teigiami tekstai – tviterio įrašai, filmų apžvalgos ar bet kokie kiti tekstai, kuriems žmogus yra skyręs įvertinimą *ir* raštu išsakęs nuomonę. Tuomet nuomonėms ir įvertinimams galima taikyti NLP metodus, kad išryškėtų dėsningumai (pavyzdžiui, teigiamose filmų apžvalgose frazė „vertas „Oskaro““ pasitaiko dažniau nei neigiamose, o teigiamose restoranų apžvalgose žodis „gurmaniškas“ vartojamas kur kas dažniau nei „šlykštus“).

> ⚖️ **Pavyzdys**: Tarkime, dirbate politiko biure ir svarstomas naujas įstatymas. Rinkėjai gali rašyti biurui el. laiškus, kuriais įstatymą palaiko arba jam prieštarauja. Tarkime, jums pavesta perskaityti laiškus ir suskirstyti juos į dvi krūvas: *palaikančius* ir *prieštaraujančius*. Jei laiškų būtų daug, skaitydami juos visus galite pervargti. Argi nebūtų puiku, jei robotas galėtų perskaityti visus laiškus, juos suprasti ir pasakyti, kuriai krūvai priskirti kiekvieną laišką? 
> 
> Vienas iš būdų tai padaryti – pasitelkti mašininį mokymąsi. Modelį apmokytumėte naudodami dalį *prieštaraujančių* laiškų ir dalį *palaikančių* laiškų. Modelis susietų tam tikras frazes ir žodžius su prieštaraujančiųjų arba palaikančiųjų puse, *tačiau nesuprastų turinio*, tik pastebėtų, kad tam tikri žodžiai ir dėsningumai dažniau pasitaiko *prieštaraujančiame* arba *palaikančiame* laiške. Galėtumėte išbandyti modelį su keliais laiškais, kurių nenaudojote jam apmokyti, ir patikrinti, ar jis padarė tokią pačią išvadą kaip jūs. Kai modelio tikslumas jus tenkintų, galėtumėte apdoroti būsimus laiškus jų neskaitydami po vieną.

✅ Ar šis procesas primena procesus, kuriuos taikėte ankstesnėse pamokose?

## Praktinė užduotis – sentimentus perteikiantys sakiniai

Sentimentas matuojamas naudojant *poliškumą* nuo -1 iki 1: -1 reiškia patį neigiamiausią sentimentą, o 1 – patį teigiamiausią. Objektyvumas taip pat vertinamas balu nuo 0 iki 1 (0) ir subjektyvumas. (1).

Dar kartą pažvelkite į Jane Austen romaną *„Puikybė ir prietarai“.*. Tekstą rasite svetainėje [„Project Gutenberg“](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Toliau pateiktame pavyzdyje rodoma trumpa programa, kuri analizuoja pirmąjį ir paskutinįjį knygos sakinius ir pateikia jų sentimentų poliškumą bei subjektyvumą/ir objektyvumo įvertį.

Ši užduotis vykdoma vietoje, naudojant TextBlob, įtrauktą į [kurso reikalavimus](../../../../requirements.txt). Jei atliekate tik šią užduotį, įdiekite ją `python -m pip install textblob` aktyvioje aplinkoje. Knygos atsisiųsti nereikia, taip pat nereikia `deep-translator` įvertinti šių dviejų sakinių.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Perskaitykite `polarity` ir `subjectivity` reikšmes, pateiktas šalia kiekvieno sakinio. Kurį sakinį TextBlob įvertino kaip teigiamesnį? Palyginkite jo pasirinkimą su tuo, kaip suprantate žodžius *good fortune* ir *warmest gratitude*.

## Iššūkis – patikrinkite sentimentų poliškumą

Jūsų užduotis – naudojant sentimentų poliškumą nustatyti, ar *romane „Puikybė ir prietarai“* yra daugiau visiškai teigiamų sakinių nei visiškai neigiamų. Atliekant šią užduotį galima laikyti, kad poliškumo įvertis 1 arba -1 reiškia atitinkamai visiškai teigiamą arba neigiamą sentimentą.

**Veiksmai:**

1. Pasirinkite **Plain Text UTF-8** puslapyje [„Project Gutenberg“ knygos puslapis](https://www.gutenberg.org/ebooks/1342). Išsaugokite jį kaip `pride.txt` šalia bloknoto, kuriame paleisite kodą. Pašalinkite pradžioje ir pabaigoje esančius metaduomenis, palikdami tik knygos tekstą. Šiai visos knygos užduočiai TextBlob taip pat reikia NLTK angliškų sakinių skirstytuvo: paleiskite `python -m nltk.downloader punkt_tab` vieną kartą aktyvioje aplinkoje.
2. Atverkite failą Python aplinkoje ir išskirkite jo turinį kaip eilutę
3. Sukurkite TextBlob objektą naudodami knygos eilutę
4. Ciklu išanalizuokite kiekvieną knygos sakinį
   1. Jei poliškumas yra 1 arba -1, išsaugokite sakinį teigiamų arba neigiamų pranešimų masyve ar sąraše
5. Pabaigoje išspausdinkite visus teigiamus ir neigiamus sakinius (atskirai) ir nurodykite kiekvienos grupės skaičių.

Pavyzdinis [sprendimas](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Žinių patikrinimas

1. Sentimentas nustatomas pagal sakinyje pavartotus žodžius, bet ar kodas *supranta* žodžius?
2. Ar manote, kad sentimentų poliškumo įvertis tikslus, kitaip tariant, ar *sutinkate* su įverčiais?
   1. Ypač – ar sutinkate, kad toliau pateiktų sakinių poliškumas yra visiškai **teigiamas** ?
      * „Koks puikus tėvas jums teko, mergaitės!, – tarė ji, kai durys užsidarė.“
      * „Jūsų nuomone apie poną Darcy jau pasirūpinta, kaip spėju, – tarė panelė Bingley. – Ir koks, sakykite, rezultatas? – Esu visiškai įsitikinusi, kad ponas Darcy neturi nė vieno trūkumo.“
      * Kaip nuostabiai susiklosto tokie dalykai!
      * Visame pasaulyje labiausiai nemėgstu tokių dalykų.
      * Charlotte, sakyčiau, yra puiki vadybininkė.
      * „Tai išties nuostabu“.!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Kiti 3 sakiniai buvo įvertinti kaip išreiškiantys absoliučiai teigiamą sentimentą, tačiau atidžiau juos perskaičius matyti, kad jie nėra teigiami. Kodėl sentimentų analizė juos įvertino kaip teigiamus?
      * Laiminga būsiu, kai jo viešnagė Netherfilde pasibaigs!” „Norėčiau galėti pasakyti ką nors, kas jus paguostų“, – atsakė Elizabeth; „tačiau tai visiškai ne mano valioje.
      * Kad tik galėčiau matyti tave laimingą!
      * Mūsų sielvartas, brangioji Lizzy, labai didelis.
   3. Ar sutinkate, ar nesutinkate su absoliučiai **neigiamu** šių sakinių poliškumu?
      - Visiems kelia pasibjaurėjimą jo išdidumas.
      - „Norėčiau sužinoti, kaip jis elgiasi tarp nepažįstamųjų.“ „Tuomet išgirsi, bet pasiruošk kažkam išties siaubingam.“
      - Ši pauzė Elizabetai buvo siaubinga.
      - Tai būtų siaubinga!

✅ Kiekvienas Jane Austen kūrybos gerbėjas žino, kad ji savo knygomis dažnai kritikuoja juokingiausius Anglijos regentystės laikotarpio visuomenės aspektus. Elizabeth Bennett, pagrindinė veikėja romane *Puikybė ir prietarai*, yra įžvalgi visuomenės stebėtoja (kaip ir autorė) o jos kalba dažnai kupina subtilių niuansų. Net ponas Darcy (romano meilės objektas) pastebi žaismingą ir pašaipų Elizabeth kalbos vartojimą: „Pakankamai ilgai su jumis bendrauju, kad žinočiau, jog jums labai patinka kartais reikšti nuomones, kurios iš tiesų nėra jūsų.“

---

## 🚀Iššūkis

Ar gali dar patobulinti Marviną, iš naudotojo įvesties išgaudamas kitų požymių?

## [Paskaitos pabaigos testas](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Apžvalga ir savarankiškas mokymasis

Sentimentą iš teksto galima nustatyti įvairiais būdais. Pagalvokite, kokiose verslo srityse ši technika galėtų būti naudojama ir kaip jos taikymas galėtų nepavykti. Dar kartą peržiūrėkite *Puikybė ir prietarai* aukščiau pateiktus pavyzdžius: kokio konteksto ar niuansų neaprėpia žodžiais pagrįstas įvertis?

## Užduotis 

[Poetinė laisvė](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->