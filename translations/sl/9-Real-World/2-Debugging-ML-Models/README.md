# Dodatek: odpravljanje napak v modelih strojnega učenja z uporabo komponent nadzorne plošče Responsible AI
 

## [Preizkus pred predavanjem](https://ff-quizzes.netlify.app/en/ml/)
 
## Uvod

Strojno učenje vpliva na naše vsakdanje življenje. Umetna inteligenca se uveljavlja v nekaterih najpomembnejših sistemih, ki vplivajo na nas kot posameznike in na družbo, od zdravstva, financ in izobraževanja do zaposlovanja. Sistemi in modeli so na primer del vsakodnevnih procesov odločanja, kot sta postavljanje diagnoz ali odkrivanje goljufij. Zaradi napredka na področju umetne inteligence in njene vse hitrejše uporabe se spreminjajo pričakovanja družbe in krepijo predpisi. Nenehno opažamo primere, ko sistemi umetne inteligence še vedno ne izpolnjujejo pričakovanj, razkrivajo nove izzive, vlade pa začenjajo urejati področje rešitev umetne inteligence. Zato je pomembno, da te modele analiziramo in vsem zagotovimo poštene, zanesljive, vključujoče, pregledne in odgovorne rezultate.

V tem učnem načrtu bomo obravnavali praktična orodja, s katerimi lahko ocenimo, ali ima model težave z odgovorno umetno inteligenco. Tradicionalne tehnike odpravljanja napak v strojnem učenju običajno temeljijo na kvantitativnih izračunih, kot sta skupna točnost ali povprečna izguba napake. Predstavljajte si, kaj se lahko zgodi, če podatki, ki jih uporabljate za gradnjo teh modelov, ne vključujejo določenih demografskih skupin, na primer glede na raso, spol, politična prepričanja ali veroizpoved, ali če so te skupine nesorazmerno zastopane. Kaj pa, če se rezultat modela razlaga tako, da daje prednost določeni demografski skupini? Zaradi tega so lahko te občutljive skupine glede na značilnosti preveč ali premalo zastopane, kar povzroči težave s poštenostjo, vključujočnostjo ali zanesljivostjo modela. Dodatna težava je, da modeli strojnega učenja veljajo za črne skrinjice, zato je težko razumeti in pojasniti, kaj vpliva na napoved modela. To so izzivi, s katerimi se srečujejo podatkovni znanstveniki in razvijalci umetne inteligence, kadar nimajo ustreznih orodij za odpravljanje napak ter ocenjevanje poštenosti ali zaupanja vrednosti modela.

V tej lekciji se boste naučili odpravljati napake v modelih z uporabo:

-	**Analiza napak**: ugotovite, na katerih območjih porazdelitve podatkov ima model visoke stopnje napak.
-	**Pregled modela**: izvedete primerjalno analizo različnih skupin podatkov in odkrijete razlike v metrikah učinkovitosti modela.
-	**Analiza podatkov**: preverite, kje so vaši podatki lahko preveč ali premalo zastopani, kar lahko povzroči, da model daje prednost eni demografski skupini pred drugo.
-	**Pomembnost značilnosti**: razumete, katere značilnosti vplivajo na napovedi modela na globalni ali lokalni ravni.

## Predpogoj

Kot predpogoj si oglejte gradivo [Orodja Responsible AI za razvijalce](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![Animacija orodij Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analiza napak

Tradicionalne metrike učinkovitosti modela za merjenje točnosti večinoma temeljijo na izračunih pravilnih in napačnih napovedi. Ugotovitev, da je model na primer 89-odstotno točen in ima izgubo napake 0,001, lahko pomeni dobro učinkovitost. Napake pogosto niso enakomerno porazdeljene v osnovnem naboru podatkov. Model je lahko 89-odstotno točen, vendar ugotovite, da na različnih območjih podatkov odpove v 42 % primerov. Posledice teh vzorcev napak pri določenih skupinah podatkov lahko povzročijo težave s poštenostjo ali zanesljivostjo. Bistveno je razumeti, na katerih območjih model deluje dobro in na katerih ne. Območja podatkov, na katerih je v modelu veliko netočnosti, se lahko izkažejo za pomembno demografsko skupino.  

![Analizirajte napake modela in odpravljajte težave](../../../../translated_images/sl/ea-error-distribution.117452e1177c1dd8.webp)

Komponenta za analizo napak na nadzorni plošči RAI s prikazom drevesa ponazarja, kako so napake modela porazdeljene med različnimi skupinami. To je uporabno za prepoznavanje značilnosti ali območij, na katerih je stopnja napak v naboru podatkov visoka. Ko vidite, od kod izvira večina netočnosti modela, lahko začnete raziskovati njihov temeljni vzrok. Ustvarite lahko tudi skupine podatkov za analizo. Te skupine pomagajo pri odpravljanju napak, saj lahko ugotovite, zakaj model v eni skupini deluje dobro, v drugi pa napačno.   

![Analiza napak](../../../../translated_images/sl/ea-error-cohort.6886209ea5d438c4.webp)

Vizualni kazalniki na drevesnem zemljevidu omogočajo hitrejše iskanje problematičnih območij. Temnejši odtenek rdeče barve vozlišča na primer pomeni višjo stopnjo napak.  

Toplotni zemljevid je še ena funkcija za vizualizacijo, s katero lahko uporabniki preiskujejo stopnjo napak na podlagi ene ali dveh značilnosti in ugotovijo, kaj prispeva k napakam modela v celotnem naboru podatkov ali v posameznih skupinah.

![Toplotni zemljevid analize napak](../../../../translated_images/sl/ea-heatmap.8d27185e28cee383.webp)

Analizo napak uporabite, kadar želite:

* Podrobno razumeti, kako so napake modela porazdeljene po naboru podatkov in po več vhodnih dimenzijah ter dimenzijah značilnosti.
* Razčleniti skupne metrike učinkovitosti in samodejno odkriti skupine z napakami, da boste lahko načrtovali ciljno usmerjene ukrepe za njihovo ublažitev.

## Pregled modela

Za ocenjevanje učinkovitosti modela strojnega učenja je treba celovito razumeti njegovo delovanje. To lahko dosežemo s pregledom več kot ene metrike, na primer stopnje napak, točnosti, priklica, natančnosti ali MAE (povprečna absolutna napaka) ter tako poiščemo razlike med metrikami učinkovitosti. Ena metrika učinkovitosti je lahko videti odlična, vendar se netočnosti lahko pokažejo pri drugi metriki. Poleg tega primerjava razlik med metrikami za celoten nabor podatkov ali za posamezne skupine pomaga razjasniti, na katerih območjih model deluje dobro in na katerih ne. To je še posebej pomembno pri pregledu učinkovitosti modela glede na občutljive in neobčutljive značilnosti (npr. rasa, spol ali starost pacienta) ter pri odkrivanju morebitne nepravičnosti modela. Če na primer ugotovimo, da ima model več napak v skupini z občutljivimi značilnostmi, lahko to razkrije morebitno nepravičnost modela.

Komponenta Pregled modela na nadzorni plošči RAI ne pomaga le pri analizi metrik učinkovitosti predstavitve podatkov v posamezni skupini, temveč uporabnikom omogoča tudi primerjavo delovanja modela med različnimi skupinami.

![Skupine podatkov – pregled modela na nadzorni plošči RAI](../../../../translated_images/sl/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Funkcija analize na podlagi značilnosti v tej komponenti uporabnikom omogoča, da znotraj določene značilnosti zožijo izbor podskupin podatkov in tako na podrobni ravni prepoznajo anomalije. Nadzorna plošča ima na primer vgrajeno funkcijo, ki samodejno ustvari skupine za značilnost, ki jo izbere uporabnik (npr. *"time_in_hospital < 3"* ali *"time_in_hospital >= 7"*). Tako lahko uporabnik iz večje skupine podatkov izloči določeno značilnost in preveri, ali pomembno vpliva na napačne rezultate modela.

![Skupine značilnosti – pregled modela na nadzorni plošči RAI](../../../../translated_images/sl/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponenta Pregled modela podpira dve vrsti metrik razlik:

**Razlike v učinkovitosti modela**: Te metrike izračunajo razliko (razliko) med vrednostmi izbrane metrike učinkovitosti v podskupinah podatkov. Nekaj primerov:

* Razlika v stopnji točnosti
* Razlika v stopnji napak
* Razlika v natančnosti
* Razlika v priklicu
* Razlika v povprečni absolutni napaki (MAE)

**Razlika v stopnji izbire**: Ta metrika predstavlja razliko v stopnji izbire (ugodne napovedi) med podskupinami. Primer je razlika v stopnji odobritve posojil. Stopnja izbire pomeni delež podatkovnih točk v vsakem razredu, ki so razvrščene kot 1 (pri binarni klasifikaciji) ali porazdelitev napovedanih vrednosti (pri regresiji).

## Analiza podatkov

> »Če podatke dovolj dolgo mučite, bodo priznali karkoli.« – Ronald Coase

Ta izjava se sliši skrajno, vendar je res, da je mogoče podatke prirediti tako, da podpirajo kateri koli sklep. Do takšnega prirejanja lahko včasih pride nenamerno. Vsi ljudje smo pristranski in pogosto težko zavestno prepoznamo, kdaj vnašamo pristranskost v podatke. Zagotavljanje poštenosti v umetni inteligenci in strojnem učenju ostaja zapleten izziv. 

Podatki so velika slepa pega tradicionalnih metrik učinkovitosti modela. Model je lahko zelo točen, vendar to ne odraža vedno temeljne pristranskosti v podatkih, ki je lahko prisotna v naboru. Če je na primer med zaposlenimi v podjetju na vodstvenih položajih 27 % žensk in 73 % moških, lahko model umetne inteligence za oglaševanje delovnih mest, ki se uči na teh podatkih, oglase za višje položaje prikazuje predvsem moškemu občinstvu. To neravnovesje v podatkih je vplivalo na napoved modela, da daje prednost enemu spolu. To razkriva težavo s poštenostjo: model umetne inteligence je pristranski glede na spol.  

Komponenta Analiza podatkov na nadzorni plošči RAI pomaga prepoznati območja, na katerih so podatki v naboru preveč ali premalo zastopani. Uporabnikom pomaga diagnosticirati temeljni vzrok napak in težav s poštenostjo, ki so posledica neravnovesij v podatkih ali pomanjkljive zastopanosti določene skupine podatkov. Uporabniki lahko tako vizualizirajo nabore podatkov glede na napovedane in dejanske rezultate, skupine napak ter določene značilnosti. Včasih odkritje premalo zastopane skupine podatkov pokaže tudi, da se model ne uči dobro, kar pojasni veliko netočnost. Pristranskost podatkov v modelu ni zgolj težava s poštenostjo, temveč kaže tudi, da model ni vključujoč ali zanesljiv.

![Komponenta Analiza podatkov na nadzorni plošči RAI](../../../../translated_images/sl/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Analizo podatkov uporabite, kadar želite:

* Raziskati statistične podatke svojega nabora podatkov z izbiro različnih filtrov in razčlenitvijo podatkov po različnih dimenzijah (znanih tudi kot skupine).
* Razumeti porazdelitev nabora podatkov med različnimi skupinami in skupinami značilnosti.
* Ugotoviti, ali so vaše ugotovitve v zvezi s poštenostjo, analizo napak in vzročnostjo (pridobljene iz drugih komponent nadzorne plošče) posledica porazdelitve vašega nabora podatkov.
* Odločiti se, na katerih območjih zbrati več podatkov, da bi ublažili napake zaradi težav z zastopanostjo, šuma oznak, šuma značilnosti, pristranskosti oznak in podobnih dejavnikov.

## Interpretabilnost modela

Modeli strojnega učenja so običajno črne skrinjice. Ugotoviti, katere ključne značilnosti podatkov vplivajo na napoved modela, je lahko zahtevno. Pomembno je pojasniti, zakaj model poda določeno napoved. Če na primer sistem umetne inteligence napove, da obstaja tveganje, da bo diabetični pacient v manj kot 30 dneh ponovno sprejet v bolnišnico, bi moral navesti podatke, na katerih temelji napoved. Podatki, ki utemeljujejo napoved, zagotavljajo preglednost in pomagajo zdravnikom ali bolnišnicam sprejemati dobro informirane odločitve. Poleg tega možnost pojasnila, zakaj je model podal napoved za posameznega pacienta, omogoča odgovornost v okviru zdravstvenih predpisov. Kadar modele strojnega učenja uporabljate na načine, ki vplivajo na življenja ljudi, je ključnega pomena razumeti in pojasniti, kaj vpliva na delovanje modela. Pojasnljivost in interpretabilnost modela pomagata odgovoriti na vprašanja v primerih, kot so:

* Odpravljanje napak v modelu: Zakaj je model naredil to napako? Kako lahko izboljšam model?
* Sodelovanje človeka in umetne inteligence: Kako lahko razumem odločitve modela in jim zaupam?
* Skladnost s predpisi: Ali moj model izpolnjuje zakonske zahteve?

Komponenta Pomembnost značilnosti na nadzorni plošči RAI vam pomaga odpravljati napake in celovito razumeti, kako model podaja napovedi. Je tudi uporabno orodje za strokovnjake za strojno učenje in odločevalce, ki morajo pojasniti in dokazati, katere značilnosti vplivajo na delovanje modela, da zagotovijo skladnost s predpisi. Uporabniki lahko nato raziščejo globalne in lokalne razlage ter preverijo, katere značilnosti vplivajo na napoved modela. Globalne razlage navajajo najpomembnejše značilnosti, ki so vplivale na splošne napovedi modela. Lokalne razlage prikazujejo, katere značilnosti so vplivale na napoved modela za posamezen primer. Možnost vrednotenja lokalnih razlag je koristna tudi pri odpravljanju napak ali reviziji posameznega primera, saj pomaga bolje razumeti in razložiti, zakaj je model podal pravilno ali napačno napoved. 

![Komponenta Pomembnost značilnosti na nadzorni plošči RAI](../../../../translated_images/sl/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globalne razlage: Katere značilnosti na primer vplivajo na splošno delovanje modela za napoved ponovnega sprejema diabetičnih pacientov v bolnišnico?
* Lokalne razlage: Zakaj je bilo na primer napovedano, da bo diabetični pacient, starejši od 60 let in z več predhodnimi hospitalizacijami, v 30 dneh ponovno sprejet v bolnišnico ali ne?

Pri odpravljanju napak in pregledu učinkovitosti modela v različnih skupinah Pomembnost značilnosti prikaže, kako močno posamezna značilnost vpliva na te skupine. Pomaga razkriti anomalije pri primerjavi stopnje vpliva značilnosti na napačne napovedi modela. Komponenta Pomembnost značilnosti lahko pokaže, katere vrednosti značilnosti so pozitivno ali negativno vplivale na rezultat modela. Če je model na primer podal napačno napoved, lahko s to komponento podrobneje raziščete, katere značilnosti ali njihove vrednosti so vplivale nanjo. Ta raven podrobnosti pomaga pri odpravljanju napak, zagotavlja pa tudi preglednost in odgovornost pri revizijah. Komponenta vam lahko nazadnje pomaga prepoznati težave s poštenostjo. Če na primer občutljiva značilnost, kot sta etnična pripadnost ali spol, močno vpliva na napoved modela, je to lahko znak rasne ali spolne pristranskosti v modelu.

![Pomembnost značilnosti](../../../../translated_images/sl/9-features-influence.3ead3d3f68a84029.webp)

Interpretabilnost uporabite, kadar želite:

* Ugotoviti, kako zaupanja vredne so napovedi vašega sistema umetne inteligence, tako da razumete, katere značilnosti so za napovedi najpomembnejše.
* Odpravljati napake v modelu tako, da ga najprej razumete in ugotovite, ali uporablja smiselne značilnosti ali zgolj lažne korelacije.
* Odkriti morebitne vire nepravičnosti tako, da ugotovite, ali model napovedi temelji na občutljivih značilnostih ali značilnostih, ki so z njimi močno povezane.
* Okrepiti zaupanje uporabnikov v odločitve modela z ustvarjanjem lokalnih razlag, ki ponazarjajo njihove rezultate.
* Opraviti regulativno revizijo sistema umetne inteligence za preverjanje modelov in spremljanje vpliva odločitev modela na ljudi.

## Zaključek

Vse komponente nadzorne plošče RAI so praktična orodja, ki vam pomagajo graditi modele strojnega učenja, ki so manj škodljivi in družbi vzbujajo več zaupanja. Pomagajo preprečevati ogrožanje človekovih pravic, diskriminacijo ali izključevanje določenih skupin iz življenjskih priložnosti ter tveganje telesnih ali duševnih poškodb. Pomagajo tudi krepiti zaupanje v odločitve modela z ustvarjanjem lokalnih razlag, ki ponazarjajo njihove rezultate. Nekatere morebitne škodljive posledice lahko razvrstimo takole:

- **Dodeljevanje**, če ima na primer en spol ali etnična skupina prednost pred drugo.
- **Kakovost storitve**. Če model učite za en sam konkreten primer, čeprav je resničnost veliko bolj zapletena, bo storitev delovala slabo.
- **Stereotipiziranje**. Pripisovanje vnaprej določenih lastnosti določeni skupini.
- **Omalovaževanje**. Nepravično kritizirati in označiti nekaj ali nekoga.
- **Prekomerna ali premajhna zastopanost**. Gre za to, da določena skupina ni zastopana v določenem poklicu, vsaka storitev ali funkcija, ki to še naprej spodbuja, pa prispeva k škodi.

### Nadzorna plošča Azure RAI
 
[Nadzorna plošča Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) temelji na odprtokodnih orodjih, ki so jih razvile vodilne akademske ustanove in organizacije. Microsoftova orodja so podatkovnim znanstvenikom in razvijalcem UI v veliko pomoč pri boljšem razumevanju vedenja modelov ter odkrivanju in odpravljanju neželenih težav v modelih UI.

- Naučite se uporabljati različne komponente tako, da si ogledate dokumentacijo nadzorne plošče RAI [dokumentacijo](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Oglejte si nekaj [vzorčnih zvezkov](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) za odpravljanje napak v zahtevnejših scenarijih odgovorne UI v Azure Machine Learning. 
  
---
## 🚀 Izziv 
 
Da bi preprečili vnos statističnih ali podatkovnih pristranskosti že na začetku, bi morali: 

- poskrbeti za raznoliko ozadje in različne poglede ljudi, ki delajo na sistemih 
- vlagati v nabore podatkov, ki odražajo raznolikost naše družbe 
- razvijati boljše metode za odkrivanje in odpravljanje pristranskosti, ko se pojavijo 

Razmislite o primerih iz resničnega življenja, v katerih sta nepravičnost očitna pri izdelavi in uporabi modelov. Kaj bi morali še upoštevati? 

## [Preverjanje znanja po predavanju](https://ff-quizzes.netlify.app/en/ml/)
## Pregled in samostojno učenje 
 
V tej lekciji ste spoznali nekaj praktičnih orodij za vključevanje načel odgovorne UI v strojno učenje.  

Za podrobnejšo obravnavo teh tem si oglejte delavnico: 

- Nadzorna plošča odgovorne UI: enotno mesto za uvajanje odgovorne UI v prakso, avtorici Besmira Nushi in Mehrnoosh Sameki

[![Nadzorna plošča odgovorne UI: enotno mesto za uvajanje odgovorne UI v prakso](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Kliknite zgornjo sliko za ogled videoposnetka: Nadzorna plošča odgovorne UI: enotno mesto za uvajanje odgovorne UI v prakso, avtorici Besmira Nushi in Mehrnoosh Sameki
 
Za več informacij o odgovorni UI in o tem, kako ustvariti bolj zaupanja vredne modele, si oglejte naslednja gradiva: 

- Microsoftova orodja nadzorne plošče RAI za odpravljanje napak v modelih strojnega učenja: [viri z orodji za odgovorno UI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Raziščite zbirko orodij za odgovorno UI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Microsoftov center z viri o RAI: [Viri o odgovorni UI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoftova raziskovalna skupina FATE: [FATE: Pravičnost, odgovornost, preglednost in etika na področju UI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Naloga

[Raziščite nadzorno ploščo RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->