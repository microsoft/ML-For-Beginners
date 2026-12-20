# Sentimentų analizė pagal viešbučių atsiliepimus – duomenų apdorojimas

Šiame skyriuje pritaikysite ankstesnėse pamokose išmoktas technikas didelei duomenų aibei tirti ir atlikti tiriamąją duomenų analizę. Gerai supratę įvairių stulpelių naudą, sužinosite: 

- kaip pašalinti nereikalingus stulpelius
- kaip apskaičiuoti naujus duomenis remiantis esamais stulpeliais
- kaip išsaugoti gautą duomenų rinkinį, kad galėtumėte jį naudoti baigiamajame iššūkyje

## [Viktorina prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Įvadas

Iki šiol sužinojote, kad tekstiniai duomenys gerokai skiriasi nuo skaitinių duomenų. Jei tekstą parašė ar ištarė žmogus, jį galima analizuoti ieškant dėsningumų ir dažnių, nuotaikų bei reikšmių. Šioje pamokoje nagrinėsite tikrą duomenų rinkinį ir spręsite tikrą iššūkį: **[515 tūkst. viešbučių atsiliepimų Europoje](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** ir jam taikoma [CC0: viešojo domeno licencija](https://creativecommons.org/publicdomain/zero/1.0/). Duomenys buvo surinkti iš viešų Booking.com šaltinių. Duomenų rinkinio kūrėjas – Jiashen Liu.

### Pasiruošimas

Jums reikės:

* galimybės naudoti .ipynb bloknotus su Python 3
* pandas
* NLTK, [kurį reikėtų įsidiegti vietoje](https://www.nltk.org/install.html)
* duomenų rinkinio, pasiekiamo Kaggle platformoje [515 tūkst. viešbučių atsiliepimų Europoje](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Išskleistas jis užima apie 230 MB. Atsisiųskite jį į šakniniame kataloge esantį `/data` aplanką, susietą su šiomis NLP pamokomis.

## Tiriamoji duomenų analizė

Šiame iššūkyje daroma prielaida, kad kuriate viešbučių rekomendavimo pokalbių robotą, naudojantį nuotaikų analizę ir svečių atsiliepimų balus. Naudojamame duomenų rinkinyje yra atsiliepimų apie 1493 skirtingus viešbučius 6 miestuose. 

Naudodami Python, viešbučių atsiliepimų duomenų rinkinį ir NLTK nuotaikų analizę, galėtumėte išsiaiškinti:

* Kokie žodžiai ir frazės atsiliepimuose vartojami dažniausiai?
* Ar oficialios *žymos,* apibūdinančios viešbutį, susijusios su atsiliepimų balais, (pavyzdžiui, ar tam tikras viešbutis sulaukia daugiau neigiamų atsiliepimų iš  *Family with young children* nei iš *Solo traveller,*, galbūt tai rodytų, kad viešbutis labiau tinka *Solo travellers?*?)
* Ar NLTK nuotaikų balai „sutampa“ su skaitiniu viešbučio vertintojo balu?

#### Duomenų rinkinys

Panagrinėkime jūsų atsisiųstą ir vietoje išsaugotą duomenų rinkinį. Atidarykite failą naudodami redaktorių, pavyzdžiui, VS Code, arba net Excel.

Duomenų rinkinio antraštės:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Štai jos sugrupuotos taip, kad jas būtų lengviau peržiūrėti: 
##### Viešbučio stulpeliai

* `Hotel_Name`, `Hotel_Address`, `lat` (platuma), `lng` (ilguma)
  * Naudodami *lat* ir *lng* galėtumėte su Python nubraižyti žemėlapį, kuriame būtų parodytos viešbučių vietos (galbūt spalvomis pažymint teigiamus ir neigiamus atsiliepimus)
  * Hotel_Address mums nėra akivaizdžiai naudingas, todėl tikriausiai pakeisime jį šalies pavadinimu, kad būtų lengviau rūšiuoti ir ieškoti

**Viešbučio metaduomenų stulpeliai**

* `Average_Score`
  * Pasak duomenų rinkinio kūrėjo, šis stulpelis rodo *vidutinį viešbučio balą, apskaičiuotą pagal naujausią per pastaruosius metus pateiktą komentarą*. Tai gana neįprastas balo apskaičiavimo būdas, bet tokie duomenys buvo surinkti, tad kol kas priimkime juos tokius, kokie yra. 
  
  ✅ Remdamiesi kitais šio rinkinio stulpeliais, ar galite sugalvoti kitą būdą vidutiniam balui apskaičiuoti?

* `Total_Number_of_Reviews`
  * Bendras šio viešbučio gautų atsiliepimų skaičius – neaišku, (jei neparašysime kodo,) ar tai nurodo duomenų rinkinyje esančių atsiliepimų skaičių.
* `Additional_Number_of_Scoring`
  * Tai reiškia, kad buvo pateiktas atsiliepimo balas, tačiau vertintojas neparašė nei teigiamo, nei neigiamo atsiliepimo

**Atsiliepimų stulpeliai**

- `Reviewer_Score`
  - Tai skaitinė reikšmė su ne daugiau kaip vienu skaitmeniu po kablelio, patenkanti į intervalą nuo 2.5 iki 10
  - Nepaaiškinta, kodėl mažiausias galimas balas yra 2.5
- `Negative_Review`
  - Jei vertintojas nieko neparašė, šiame lauke bus nurodyta "**No Negative**"
  - Atkreipkite dėmesį, kad vertintojas neigiamo atsiliepimo stulpelyje gali parašyti teigiamą atsiliepimą, (pavyzdžiui, „šiame viešbutyje nėra nieko blogo“)
- `Review_Total_Negative_Word_Counts`
  - Didesnis neigiamų žodžių skaičius reiškia žemesnį balą, (neatsižvelgiant į teksto nuotaiką)
- `Positive_Review`
  - Jei vertintojas nieko neparašė, šiame lauke bus nurodyta "**No Positive**"
  - Atkreipkite dėmesį, kad vertintojas teigiamo atsiliepimo stulpelyje gali parašyti neigiamą atsiliepimą, (pavyzdžiui, „šiame viešbutyje visiškai nėra nieko gero“)
- `Review_Total_Positive_Word_Counts`
  - Didesnis teigiamų žodžių skaičius reiškia aukštesnį balą, (neatsižvelgiant į teksto nuotaiką)
- `Review_Date` ir `days_since_review`
  - Atsiliepimui galima pritaikyti naujumo arba senumo rodiklį, (nes senesni atsiliepimai gali būti ne tokie tikslūs kaip naujesni: galėjo pasikeisti viešbučio vadovybė, būti atlikta renovacija, įrengtas baseinas ir pan.)
- `Tags`
  - Tai trumpi aprašai, kuriuos vertintojas gali pasirinkti, norėdamas nurodyti, kokio tipo svečias buvo, (pavyzdžiui, keliavo vienas arba su šeima), kokio tipo kambaryje apsistojo, kiek laiko viešėjo ir kaip pateikė atsiliepimą. 
  - Deja, šių žymų naudojimas kelia problemų. Jų naudingumas aptariamas toliau esančiame skyriuje.

**Vertintojų stulpeliai**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Tai galėtų būti veiksnys rekomendavimo modelyje, pavyzdžiui, jei pavyktų nustatyti, kad itin aktyvūs vertintojai, parašę šimtus atsiliepimų, dažniau pateikia neigiamus, o ne teigiamus atsiliepimus. Tačiau konkretaus atsiliepimo vertintojas nėra nurodytas unikaliu kodu, todėl jo negalima susieti su atsiliepimų rinkiniu. Yra 30 vertintojų, parašiusių bent 100 atsiliepimų, bet sunku įsivaizduoti, kaip tai galėtų padėti rekomendavimo modeliui.
- `Reviewer_Nationality`
  - Kai kas gali manyti, kad tam tikrų tautybių žmonės dėl tautinio polinkio dažniau pateikia teigiamus arba neigiamus atsiliepimus. Būkite atsargūs įtraukdami tokias anekdotines įžvalgas į savo modelius. Tai tautiniai, (o kartais ir rasiniai,) stereotipai; kiekvienas vertintojas buvo atskiras žmogus, parašęs atsiliepimą remdamasis savo patirtimi. Ją galėjo paveikti daugybė veiksnių, pavyzdžiui, ankstesnės viešnagės viešbučiuose, kelionės atstumas ir asmeninis temperamentas. Sunku pagrįsti teiginį, kad atsiliepimo balą lėmė vertintojo tautybė.

##### Pavyzdžiai

| Vidutinis balas | Bendras atsiliepimų skaičius | Vertintojo balas | Neigiamas <br />atsiliepimas                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Teigiamas atsiliepimas                 | Žymos                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Šiuo metu tai ne viešbutis, o statybvietė. Nuo pat ankstyvo ryto ir visą dieną, kol ilsėjausi po ilgos kelionės ir dirbau kambaryje, mane kankino nepriimtinas statybų triukšmas. Žmonės visą dieną dirbo gretimuose kambariuose, pavyzdžiui, kalė perforatoriais. Paprašiau pakeisti kambarį, bet laisvo tylaus kambario nebuvo. Dar blogiau – iš manęs paėmė per didelį mokestį. Kadangi turėjau išvykti labai anksti, vakare išsiregistravau ir gavau tinkamą sąskaitą. Po dienos viešbutis be mano sutikimo nuskaičiavo dar vieną sumą, viršijančią užsakymo kainą. Tai siaubinga vieta. Nekankinkite savęs – neužsisakykite čia. | Nieko. Siaubinga vieta. Venkite jos. | Verslo kelionė                                Pora Standartinis dvivietis kambarys Viešnagė truko 2 naktis |

Kaip matote, šis svečias viešbutyje praleido nemalonią viešnagę. Vidutinis viešbučio balas yra geras – 7.8, o atsiliepimų skaičius siekia 1945, tačiau šis vertintojas skyrė 2.5 balo ir parašė 115 žodžių apie tai, kokia nemaloni buvo jo viešnagė. Jei jis nebūtų parašęs nieko į Positive_Review stulpelį, galėtumėte manyti, kad nebuvo nieko teigiamo, bet jis parašė 7 įspėjamuosius žodžius. Jei skaičiuotume vien žodžius, neatsižvelgdami į jų reikšmę ar nuotaiką, galėtume klaidingai suprasti vertintojo ketinimus. Keista, bet jo 2.5 balo įvertinimas glumina: jei viešnagė buvo tokia bloga, kodėl jis skyrė bent kiek balų? Atidžiai išnagrinėję duomenų rinkinį pamatysite, kad mažiausias galimas balas yra 2.5, o ne 0. Didžiausias galimas balas – 10.

##### Žymos

Kaip minėta pirmiau, iš pirmo žvilgsnio atrodo prasminga naudoti `Tags` duomenims suskirstyti pagal kategorijas. Deja, šios žymos nėra standartizuotos, todėl skirtinguose viešbučiuose galimi tokie variantai: *Single room*, *Twin room*, ir *Double room,*, o kitame viešbutyje – *Deluxe Single Room,*, *Classic Queen Room*, ir *Executive King Room.*. Tai gali reikšti tą patį, tačiau variantų tiek daug, kad tenka rinktis iš dviejų galimybių:

1. Pabandyti visus terminus suvienodinti, o tai labai sudėtinga, nes neaišku, kaip kiekvienu atveju juos reikėtų konvertuoti (pavyzdžiui, *Classic single room* atitinka *Single room,* tačiau *Superior Queen Room with Courtyard Garden or City View* susieti su atitinkamu variantu daug sunkiau)

1. Galime taikyti NLP metodą ir išmatuoti tam tikrų terminų, pavyzdžiui, *Solo,*, *Business Traveller,*, arba *Family with young kids,* dažnį kiekviename viešbutyje ir įtraukti šį veiksnį į rekomendaciją  

Žymos paprastai būna (bet ne visada –) viename lauke pateiktas 5–6 kableliais atskirtų reikšmių sąrašas, atitinkantis šias kategorijas: *kelionės tipas*, *svečių tipas*, *kambario tipas*, *naktų skaičius*, ir *įrenginio, kuriuo pateiktas atsiliepimas, tipas*. Tačiau kai kurie vertintojai užpildo ne visus laukus, (vieną lauką gali palikti tuščią,)todėl reikšmių tvarka ne visada vienoda.

Pavyzdžiui, panagrinėkime *grupės tipą.*. Šiame lauke yra 1025 unikalios reikšmės `Tags` stulpelyje, ir, deja, tik dalis jų nurodo grupę; (kai kurios nurodo kambario tipą ir pan.). Jei atrinksite tik tas reikšmes, kuriose minima šeima, rezultatuose bus daug *Family room* tipo reikšmių. Jei įtrauksite žodį *with,*, t. y. skaičiuosite reikšmes, kuriose yra *Family with,* rezultatai bus geresni: iš 515 000 rezultatų daugiau nei 80 000 bus su frazėmis „Family with young children“ arba „Family with older children“.

Taigi žymų stulpelis nėra visiškai nenaudingas, tačiau reikės padirbėti, kad jis taptų naudingas.

##### Vidutinis viešbučio balas

Duomenų rinkinyje yra keletas keistų dalykų ar neatitikimų, kurių negaliu paaiškinti. Juos pateikiu čia, kad žinotumėte apie juos kurdami savo modelius. Jei rasite paaiškinimą, praneškite mums diskusijų skiltyje!

Duomenų rinkinyje yra šie stulpeliai, susiję su vidutiniu balu ir atsiliepimų skaičiumi: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Daugiausia atsiliepimų šiame duomenų rinkinyje turintis viešbutis yra *Britannia International Hotel Canary Wharf* – 4789 iš 515 000 atsiliepimų. Tačiau pažvelgus į šio viešbučio `Total_Number_of_Reviews` reikšmę, matyti, kad ji yra 9086. Galima numanyti, kad yra daug daugiau balų be atsiliepimų, tad gal reikėtų pridėti `Additional_Number_of_Scoring` stulpelio reikšmę. Ji yra 2682, o pridėjus ją prie 4789 gauname 7471 – vis tiek 1615 mažiau nei `Total_Number_of_Reviews`. 

Jei paimtumėte `Average_Score` stulpelius, galėtumėte manyti, kad tai yra duomenų rinkinio atsiliepimų vidurkis, tačiau Kaggle pateiktame apraše nurodyta, kad tai yra "*vidutinis viešbučio balas, apskaičiuotas pagal naujausią per pastaruosius metus pateiktą komentarą*". Tai neatrodo labai naudinga, tačiau galime apskaičiuoti savo vidurkį pagal duomenų rinkinyje pateiktus atsiliepimų balus. Pavyzdžiui, to paties viešbučio nurodytas vidutinis balas yra 7.1, o apskaičiuotas balas – (vidutinis vertintojų balas *šiame* duomenų rinkinyje) – 6.8. Tai artima, bet ne ta pati reikšmė, ir galime tik spėlioti, kad atsiliepimų balai `Additional_Number_of_Scoring` padidino vidurkį iki 7.1. Deja, neturėdami būdo šiam teiginiui patikrinti ar įrodyti, negalime patikimai naudoti `Average_Score`, `Additional_Number_of_Scoring` ir `Total_Number_of_Reviews` kai jie pagrįsti duomenimis, kurių neturime, arba į juos nurodo.

Dar painiau, kad antras pagal atsiliepimų skaičių viešbutis turi apskaičiuotą 8.12 vidutinį balą, o duomenų rinkinyje nurodyta `Average_Score` 8.1. Ar šis teisingas balas tėra sutapimas, ar pirmojo viešbučio reikšmė yra neatitikimas? 

Jei manytume, kad šie viešbučiai gali būti išskirtys, o daugumos reikšmės sutampa, (bet kai kurios dėl tam tikros priežasties – ne,) toliau parašysime trumpą programą, kad išnagrinėtume duomenų rinkinio reikšmes ir nustatytume, kaip jas reikėtų naudoti, (arba nenaudoti,) .

> 🚨 Įspėjimas
>
> Dirbdami su šiuo duomenų rinkiniu rašysite kodą, kuris apskaičiuoja tam tikrus dalykus iš teksto, jums patiems jo neskaitant ir neanalizuojant. Tai ir yra NLP esmė – suprasti reikšmę ar nuotaiką, kai to nereikia daryti žmogui. Vis dėlto gali būti, kad perskaitysite kai kuriuos neigiamus atsiliepimus. Raginu jūsų to nedaryti, nes to nereikia. Kai kurie atsiliepimai yra kvaili arba nepagrįstai neigiami, pavyzdžiui: „Oras nebuvo puikus“ – tai nepriklauso nuo viešbučio ar, tiesą sakant, nuo niekieno. Tačiau kai kuriuose atsiliepimuose esama ir tamsiosios pusės. Kartais neigiami atsiliepimai būna rasistiniai, seksistiniai arba diskriminuojantys dėl amžiaus. Tai apgailėtina, tačiau to galima tikėtis iš viešoje svetainėje surinkto duomenų rinkinio. Kai kurie atsiliepimų autoriai rašo tai, kas jums gali pasirodyti atgrasu, kelti nejaukumą ar nuliūdinti. Verčiau leiskite kodui įvertinti nuotaiką, užuot patys skaitę atsiliepimus ir dėl jų nusiminę. Vis dėlto tokius dalykus rašo tik mažuma, nors tokių žmonių yra. 

## Praktinė užduotis – duomenų tyrinėjimas
### Įkelkite duomenis

Pakanka apžiūrinėti duomenis – dabar parašysite kodą ir gausite atsakymus! Šiame skyriuje naudojama pandas biblioteka. Pirmiausia turite įsitikinti, kad galite įkelti ir perskaityti CSV duomenis. pandas bibliotekoje yra greita CSV įkėlimo priemonė, o rezultatas įkeliamas į duomenų rėmelį, kaip ir ankstesnėse pamokose. Įkeliamame CSV faile yra daugiau nei pusė milijono eilučių, bet tik 17 stulpelių. pandas suteikia daug veiksmingų būdų dirbti su duomenų rėmeliu, įskaitant galimybę atlikti operacijas su kiekviena eilute. 

Toliau šioje pamokoje rasite kodo fragmentų, paaiškinimų apie kodą ir aptarimų, ką reiškia gauti rezultatai. Naudokite pridėtą _notebook.ipynb_ savo kodui rašyti.

Pradėkime nuo duomenų failo, kurį naudosite, įkėlimo:

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

Dabar, kai duomenys įkelti, galime atlikti su jais įvairias operacijas. Kitoje dalyje palikite šį kodą programos viršuje.

## Tyrinėkite duomenis

Šiuo atveju duomenys jau yra *išvalyti*, tai reiškia, kad jie paruošti darbui ir juose nėra kitų kalbų simbolių, kurie galėtų suklaidinti algoritmus, tikinčius, jog tekstą sudaro tik angliški simboliai. 

✅ Gali tekti dirbti su duomenimis, kuriuos prieš taikant NLP metodus reikia iš anksto apdoroti ir suformatuoti, tačiau šįkart to nereikia. Kaip tvarkytumėtės su kitų kalbų simboliais, jei to prireiktų?

Skirkite akimirką ir įsitikinkite, kad įkėlę duomenis galite juos tyrinėti naudodami kodą. Labai lengva susitelkti į `Negative_Review` ir `Positive_Review` stulpelius. Juose yra natūralios kalbos tekstas, kurį apdoros jūsų NLP algoritmai. Bet palaukite! Prieš imdamiesi NLP ir nuotaikų analizės, vadovaukitės toliau pateiktu kodu ir patikrinkite, ar duomenų rinkinyje pateiktos reikšmės sutampa su tomis, kurias apskaičiuojate naudodami pandas.

## Operacijos su duomenų rėmeliais

Pirmoji šios pamokos užduotis – parašyti kodą, kuris išnagrinėja duomenų rėmelį ir patikrina, ar teisingi šie teiginiai (jo nekeisdamas).

> Kaip ir daugelį programavimo užduočių, šią galima atlikti keliais būdais, tačiau patartina rinktis paprasčiausią ir lengviausiai suprantamą būdą, ypač jei vėliau norėsite grįžti prie šio kodo. Duomenų rėmeliams skirtas išsamus API, kuriame dažnai rasite veiksmingą būdą norimam rezultatui pasiekti.

Laikykite šiuos klausimus programavimo užduotimis ir pabandykite į juos atsakyti nežiūrėdami į sprendimą. 

1. Atspausdinkite duomenų rėmelio *shape* kurį ką tik įkėlėte, (shape nurodo eilučių ir stulpelių skaičių)
2. Apskaičiuokite atsiliepimų autorių tautybių dažnių pasiskirstymą:
   1. Kiek skirtingų reikšmių yra stulpelyje `Reviewer_Nationality` ir kokios jos?
   2. Kokia atsiliepimų autoriaus tautybė duomenų rinkinyje pasitaiko dažniausiai (atspausdinkite šalį ir atsiliepimų skaičių)?
   3. Kokios yra kitos 10 dažniausiai pasitaikančių tautybių ir koks jų dažnis?
3. Kuris viešbutis sulaukė daugiausia atsiliepimų iš kiekvienos iš 10 dažniausiai pasitaikančių atsiliepimų autorių tautybių?
4. Kiek atsiliepimų tenka kiekvienam viešbučiui (viešbučių dažnių pasiskirstymas) duomenų rinkinyje?
5. Nors duomenų rinkinyje kiekvienam viešbučiui yra `Average_Score` stulpelis, taip pat galite apskaičiuoti vidutinį balą (apskaičiuodami kiekvieno viešbučio visų duomenų rinkinio atsiliepimų autorių balų vidurkį). Įtraukite į duomenų rėmelį naują stulpelį, kurio antraštė `Calc_Average_Score` ir kuriame būtų apskaičiuotas vidurkis. 
6. Ar yra viešbučių, kurių (suapvalintas iki vieno skaitmens po kablelio) `Average_Score` ir `Calc_Average_Score`?
   1. Pabandykite parašyti Python funkciją, kuri priima Series (eilutę) kaip argumentą ir palygina reikšmes, o kai jos nesutampa, išspausdina pranešimą. Tada naudokite `.apply()` metodą, kad funkcija būtų pritaikyta kiekvienai eilutei.
7. Apskaičiuokite ir atspausdinkite eilučių, kurių stulpelio `Negative_Review` reikšmė yra „No Negative“, skaičių 
8. Apskaičiuokite ir atspausdinkite eilučių, kurių stulpelio `Positive_Review` reikšmė yra „No Positive“, skaičių
9. Apskaičiuokite ir atspausdinkite eilučių, kurių stulpelio `Positive_Review` reikšmė yra „No Positive“, skaičių **ir** `Negative_Review` reikšmė yra „No Negative“
### Kodo sprendimai

1. Atspausdinkite duomenų rėmelio *shape* kurį ką tik įkėlėte, (shape nurodo eilučių ir stulpelių skaičių)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Apskaičiuokite atsiliepimų autorių tautybių dažnių pasiskirstymą:

   1. Kiek skirtingų reikšmių yra stulpelyje `Reviewer_Nationality` ir kokios jos?
   2. Kokia atsiliepimų autoriaus tautybė duomenų rinkinyje pasitaiko dažniausiai (atspausdinkite šalį ir atsiliepimų skaičių)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. Kokios yra kitos 10 dažniausiai pasitaikančių tautybių ir koks jų dažnis?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. Kuris viešbutis sulaukė daugiausia atsiliepimų iš kiekvienos iš 10 dažniausiai pasitaikančių atsiliepimų autorių tautybių?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. Kiek atsiliepimų tenka kiekvienam viešbučiui (viešbučių dažnių pasiskirstymas) duomenų rinkinyje?

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   Galbūt pastebėsite, kad *duomenų rinkinyje suskaičiuoti* rezultatai nesutampa su reikšme `Total_Number_of_Reviews`Neaišku, ar ši duomenų rinkinio reikšmė nurodo bendrą viešbučio atsiliepimų skaičių, iš kurio ne visi atsiliepimai buvo surinkti, ar ji apskaičiuota kitu būdu. `Total_Number_of_Reviews` dėl šio neaiškumo modelyje nenaudojama.

5. Nors duomenų rinkinyje kiekvienam viešbučiui yra `Average_Score` stulpelis, taip pat galite apskaičiuoti vidutinį balą (apskaičiuodami kiekvieno viešbučio visų duomenų rinkinio atsiliepimų autorių balų vidurkį). Įtraukite į duomenų rėmelį naują stulpelį, kurio antraštė `Calc_Average_Score` ir kuriame būtų apskaičiuotas vidurkis. Atspausdinkite stulpelius `Hotel_Name`, `Average_Score`, ir `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   Taip pat gali kilti klausimas dėl `Average_Score` reikšmės ir kodėl ji kartais skiriasi nuo apskaičiuoto vidutinio balo. Negalime žinoti, kodėl kai kurios reikšmės sutampa, o kitos skiriasi, todėl šiuo atveju saugiausia patiems apskaičiuoti vidurkį pagal turimus atsiliepimų balus. Skirtumai paprastai būna labai maži. Štai viešbučiai, kurių duomenų rinkinio vidurkis labiausiai skiriasi nuo apskaičiuoto vidurkio:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   Kadangi tik vieno viešbučio balų skirtumas yra didesnis nei 1, tikriausiai galime jo nepaisyti ir naudoti apskaičiuotą vidutinį balą.

6. Apskaičiuokite ir atspausdinkite eilučių, kurių stulpelio `Negative_Review` reikšmė yra „No Negative“, skaičių 

7. Apskaičiuokite ir atspausdinkite eilučių, kurių stulpelio `Positive_Review` reikšmė yra „No Positive“, skaičių

8. Apskaičiuokite ir atspausdinkite eilučių, kurių stulpelio `Positive_Review` reikšmė yra „No Positive“, skaičių **ir** `Negative_Review` reikšmė yra „No Negative“

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## Kitas būdas

Kitas būdas – suskaičiuoti elementus nenaudojant lambda funkcijų, o eilutėms suskaičiuoti naudoti sum:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   Galbūt pastebėjote, kad 127 eilutėse stulpelių reikšmės yra „No Negative“ ir „No Positive“ `Negative_Review` ir `Positive_Review` atitinkamai. Tai reiškia, kad atsiliepimo autorius įvertino viešbutį skaitiniu balu, bet neparašė nei teigiamo, nei neigiamo atsiliepimo. Laimei, tokių eilučių yra nedaug (127 iš 515738, arba 0,02 %), todėl tai tikriausiai neiškreips mūsų modelio ar rezultatų kuria nors kryptimi. Vis dėlto galbūt nesitikėjote, kad atsiliepimų duomenų rinkinyje bus eilučių be atsiliepimų, todėl verta tyrinėti duomenis ir aptikti tokius atvejus.

Dabar, kai ištyrinėjote duomenų rinkinį, kitoje pamokoje filtruosite duomenis ir pridėsite nuotaikų analizę.

---
## 🚀Iššūkis

Kaip matėme ankstesnėse pamokose, ši pamoka parodo, kaip svarbu gerai suprasti duomenis ir jų ypatumus prieš atliekant su jais operacijas. Tekstinius duomenis ypač svarbu atidžiai išnagrinėti. Išnagrinėkite įvairius tekstinius duomenų rinkinius ir pabandykite aptikti aspektų, galinčių sukelti šališkumą arba iškreipti modelio nustatomą nuotaiką. 

## [Baigiamosios paskaitos viktorina](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Apžvalga ir savarankiškas mokymasis

Išbandykite [šį NLP mokymosi kelią](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) ir susipažinkite su įrankiais, kuriuos galite išbandyti kurdami kalbos ir tekstinius modelius.

## Užduotis 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->