# Tehnike strojnog učenja

Proces izrade, uporabe i održavanja modela strojnog učenja i podataka koje oni koriste uvelike se razlikuje od mnogih drugih razvojnih postupaka. U ovoj ćemo lekciji razjasniti taj proces i predstaviti glavne tehnike koje trebate poznavati. Naučit ćete:

- Na visokoj razini razumjeti procese koji čine temelj strojnog učenja.
- Istražiti osnovne pojmove kao što su „modeli”, „predviđanja” i „podaci za treniranje”.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Strojno učenje za početnike – Tehnike strojnog učenja](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Kliknite gornju sliku da biste pogledali kratki video o ovoj lekciji.

## Uvod

Na visokoj razini, umijeće stvaranja procesa strojnog učenja (ML) sastoji se od niza koraka:

1. **Odredite pitanje**. Većina procesa strojnog učenja počinje pitanjem na koje se ne može odgovoriti jednostavnim uvjetnim programom ili sustavom temeljenim na pravilima. Ta se pitanja često odnose na predviđanja na temelju skupa podataka.
2. **Prikupite i pripremite podatke**. Da biste mogli odgovoriti na svoje pitanje, potrebni su vam podaci. Kvaliteta, a ponekad i količina podataka, odredit će koliko dobro možete odgovoriti na početno pitanje. Vizualizacija podataka važan je dio ove faze. Ona obuhvaća i podjelu podataka u skupove za treniranje i testiranje kako biste izradili model.
3. **Odaberite metodu treniranja**. Ovisno o vašem pitanju i prirodi podataka, trebate odabrati način treniranja modela koji će najbolje odražavati vaše podatke i omogućiti točna predviđanja na temelju njih. Taj dio procesa strojnog učenja zahtijeva posebno stručno znanje i često znatnu količinu eksperimentiranja.
4. **Trenirajte model**. Pomoću podataka za treniranje koristit ćete razne algoritme kako biste istrenirali model da prepoznaje obrasce u podacima. Model može upotrebljavati interne težine koje se mogu prilagođavati tako da se pojedinim dijelovima podataka pridaje veća važnost nego drugima, čime se izrađuje bolji model.
5. **Procijenite model**. Upotrijebite podatke koje model dosad nije vidio (svoje podatke za testiranje) iz prikupljenog skupa da biste vidjeli kako model radi.
6. **Podešavanje parametara**. Na temelju rezultata modela možete ponoviti postupak s drukčijim parametrima ili varijablama koje upravljaju ponašanjem algoritama upotrijebljenih za treniranje modela.
7. **Predviđajte**. Upotrijebite nove ulazne podatke da biste provjerili točnost modela.

## Koje pitanje postaviti

Računala su osobito dobra u otkrivanju skrivenih obrazaca u podacima. Ta je mogućnost vrlo korisna istraživačima koji imaju pitanja o određenom području na koja nije lako odgovoriti izradom sustava pravila temeljenog na uvjetima. Primjerice, u aktuarskom zadatku podatkovni znanstvenik mogao bi izraditi prilagođena pravila o smrtnosti pušača u usporedbi s nepušačima.

Međutim, kad se u jednadžbu uključi mnogo drugih varijabli, model strojnog učenja može se pokazati učinkovitijim za predviđanje budućih stopa smrtnosti na temelju prethodne zdravstvene povijesti. Vedriji primjer mogao bi biti predviđanje vremena za travanj na određenoj lokaciji na temelju podataka koji obuhvaćaju geografsku širinu, geografsku dužinu, klimatske promjene, blizinu oceana, obrasce mlazne struje i drugo.

✅ Ovaj [skup slajdova](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) o vremenskim modelima pruža povijesni pregled primjene strojnog učenja u analizi vremena.  

## Zadaci prije izrade

Prije nego što počnete izrađivati model, morate obaviti nekoliko zadataka. Da biste provjerili svoje pitanje i oblikovali hipotezu na temelju predviđanja modela, trebate odrediti i konfigurirati nekoliko elemenata.

### Podaci

Da biste s određenom sigurnošću mogli odgovoriti na svoje pitanje, potrebna vam je dovoljna količina podataka odgovarajuće vrste. U ovom trenutku trebate učiniti dvije stvari:

- **Prikupite podatke**. Imajući na umu prethodnu lekciju o pravednosti u analizi podataka, pažljivo prikupite podatke. Obratite pozornost na izvore tih podataka, moguće pristranosti koje oni sadrže i zabilježite njihovo podrijetlo.
- **Pripremite podatke**. Priprema podataka sastoji se od nekoliko koraka. Možda ćete morati objediniti podatke i normalizirati ih ako potječu iz različitih izvora. Kvalitetu i količinu podataka možete poboljšati raznim metodama, primjerice pretvaranjem nizova znakova u brojeve (kao što činimo u [Grupiranju](../../5-Clustering/1-Visualize/README.md)). Možete i generirati nove podatke na temelju izvornih (kao što činimo u [Klasifikaciji](../../4-Classification/1-Introduction/README.md)). Podatke možete očistiti i urediti (kao što ćemo učiniti prije [lekcije o web-aplikaciji](../../3-Web-App/README.md) lekcije). Naposljetku, ovisno o tehnikama treniranja, možda ćete ih morati i nasumično rasporediti i promiješati.

✅ Nakon što prikupite i obradite podatke, odvojite trenutak da provjerite omogućuje li njihov oblik odgovaranje na pitanje koje ste postavili. Možda se pokaže da podaci nisu prikladni za zadani zadatak, kao što ćemo otkriti u lekcijama o [Grupiranju](../../5-Clustering/1-Visualize/README.md) lekcijama!

### Značajke i ciljna vrijednost

Značajka [značajka](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) mjerljivo je svojstvo vaših podataka. U mnogim skupovima podataka prikazuje se kao naziv stupca, primjerice „datum”, „veličina” ili „boja”. Vaša varijabla značajke, obično prikazana kao `X` u kodu, predstavlja ulaznu varijablu koja će se upotrijebiti za treniranje modela.

Ciljna vrijednost ono je što pokušavate predvidjeti. Ciljna vrijednost, obično prikazana kao `y` u kodu, predstavlja odgovor na pitanje koje želite postaviti svojim podacima: koja će **boja** bundeva biti najjeftinija u prosincu? U San Franciscu, u kojim će četvrtima cijene nekretnina biti najpovoljnije? **cijena**? Ciljna vrijednost ponekad se naziva i atributom oznake.

### Odabir varijable značajke

🎓 **Odabir i izdvajanje značajki** Kako znati koju varijablu odabrati pri izradi modela? Vjerojatno ćete odabrati odgovarajuće varijable postupkom odabira ili izdvajanja značajki kako biste dobili što učinkovitiji model. To, međutim, nije isto: „Izdvajanje značajki stvara nove značajke na temelju funkcija izvornih značajki, dok se odabirom značajki vraća podskup značajki.” ([izvor](https://wikipedia.org/wiki/Feature_selection))

### Vizualizirajte podatke

Važan dio alata podatkovnog znanstvenika jest mogućnost vizualizacije podataka pomoću izvrsnih biblioteka kao što su Seaborn ili MatPlotLib. Vizualni prikaz podataka može vam pomoći otkriti skrivene korelacije koje možete iskoristiti. Vizualizacije vam mogu pomoći i da otkrijete pristranost ili neuravnoteženost podataka (kao što otkrivamo u [Klasifikaciji](../../4-Classification/2-Classifiers-1/README.md)).

### Podijelite skup podataka

Prije treniranja trebate podijeliti skup podataka na dva ili više dijelova različite veličine koji i dalje dobro predstavljaju podatke.

- **Treniranje**. Ovaj se dio skupa podataka upotrebljava za treniranje modela. Čini većinu izvornog skupa podataka.
- **Testiranje**. Testni skup podataka neovisna je skupina podataka, često prikupljena iz izvornih podataka, koju upotrebljavate za provjeru učinkovitosti izrađenog modela.
- **Validacija**. Validacijski skup manja je neovisna skupina primjera koju upotrebljavate za podešavanje hiperparametara ili arhitekture modela kako biste ga poboljšali. Ovisno o veličini podataka i pitanju koje postavljate, možda nećete morati izraditi ovaj treći skup (kao što napominjemo u [Predviđanju vremenskih nizova](../../7-TimeSeries/1-Introduction/README.md)).

## Izrada modela

Pomoću podataka za treniranje cilj vam je izraditi model, odnosno statistički prikaz podataka, koristeći razne algoritme kako biste ga **istrenirali** . Treniranje modela izlaže ga podacima i omogućuje mu da donosi pretpostavke o uočenim obrascima koje otkriva, provjerava te prihvaća ili odbacuje.

### Odaberite metodu treniranja

Ovisno o vašem pitanju i prirodi podataka, odabrat ćete metodu treniranja. Prolaskom kroz [dokumentaciju za Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — koji upotrebljavamo u ovom tečaju — možete istražiti mnoge načine treniranja modela. Ovisno o svom iskustvu, možda ćete morati isprobati nekoliko različitih metoda da biste izradili najbolji model. Vjerojatno ćete proći kroz postupak u kojem podatkovni znanstvenici procjenjuju učinkovitost modela tako što mu daju podatke koje još nije vidio, provjeravaju točnost, pristranost i druge probleme koji narušavaju kvalitetu te odabiru najprikladniju metodu treniranja za zadani zadatak.

### Istrenirajte model

Kad imate podatke za treniranje, spremni ste ih „prilagoditi” kako biste izradili model. Primijetit ćete da se u mnogim bibliotekama za strojno učenje pojavljuje kod „model.fit” — u tom trenutku kao polje vrijednosti prosljeđujete varijablu značajke (obično „X”) i ciljnu varijablu (obično „y”).

### Procijenite model

Nakon dovršetka postupka treniranja (treniranje velikog modela može zahtijevati mnogo iteracija ili „epoha”), kvalitetu modela moći ćete procijeniti pomoću testnih podataka kako biste provjerili njegovu učinkovitost. To je podskup izvornih podataka koji model prethodno nije analizirao. Možete ispisati tablicu mjernih vrijednosti o kvaliteti modela.

🎓 **Prilagodba modela**

U kontekstu strojnog učenja, prilagodba modela odnosi se na točnost temeljne funkcije modela dok pokušava analizirati nepoznate podatke.

🎓 **Nedovoljna prilagodba** i **prekomjerna prilagodba** česti su problemi koji narušavaju kvalitetu modela jer model podatke prilagođava nedovoljno ili previše. Zbog toga model predviđa podatke koji su previše ili premalo usklađeni s podacima za treniranje. Model s prekomjernom prilagodbom predviđa podatke za treniranje previše dobro jer je naučio previše pojedinosti i šuma u tim podacima. Model s nedovoljnom prilagodbom nije točan jer ne može precizno analizirati ni podatke za treniranje ni podatke koje još nije „vidio”.

![model s prekomjernom prilagodbom](../../../../translated_images/hr/overfitting.1c132d92bfd93cb6.webp)
> Infografika: [Jen Looper](https://twitter.com/jenlooper)

## Podešavanje parametara

Nakon dovršetka početnog treniranja promatrajte kvalitetu modela i razmislite o tome da ga poboljšate mijenjanjem njegovih „hiperparametara”. Više o tom postupku pročitajte [u dokumentaciji](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Predviđanje

Sada možete upotrijebiti potpuno nove podatke kako biste provjerili točnost modela. U „primijenjenom” okruženju strojnog učenja, u kojem izrađujete web-resurse za uporabu modela u produkciji, taj postupak može obuhvaćati prikupljanje korisničkog unosa (primjerice pritisak gumba) kako bi se postavila varijabla i poslala modelu na zaključivanje ili procjenu.

U ovim ćete lekcijama naučiti kako upotrijebiti ove korake za pripremu, izradu, testiranje, procjenu i predviđanje — sve aktivnosti podatkovnog znanstvenika i još mnogo toga — dok napredujete na putu prema tome da postanete „full stack” inženjer strojnog učenja.

---

## 🚀Izazov

Nacrtajte dijagram tijeka koji prikazuje korake podatkovnog stručnjaka. Gdje se trenutačno nalazite u tom procesu? Gdje mislite da ćete naići na poteškoće? Što vam se čini jednostavnim?

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Ponavljanje i samostalno učenje

Na internetu potražite intervjue s podatkovnim znanstvenicima koji govore o svojem svakodnevnom poslu. Evo [jednog](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Zadatak

[Intervjuirajte podatkovnog znanstvenika](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->