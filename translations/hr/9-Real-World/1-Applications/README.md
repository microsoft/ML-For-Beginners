# Postskriptum: Strojno učenje u stvarnom svijetu


![Sažetak strojnog učenja u stvarnom svijetu u obliku sketchnotea](../../../../translated_images/hr/ml-realworld.26ee274671615577.webp)
> Sketchnote autorice [Tomomi Imura](https://www.twitter.com/girlie_mac)

U ovom ste kurikulumu naučili mnogo načina za pripremu podataka za treniranje i izradu modela strojnog učenja. Izradili ste niz klasičnih modela za regresiju, grupiranje, klasifikaciju, obradu prirodnog jezika i vremenske nizove. Čestitamo! Možda se sada pitate čemu sve to služi... koje su stvarne primjene tih modela?

Iako je umjetna inteligencija, koja se obično oslanja na duboko učenje, privukla veliko zanimanje industrije, klasični modeli strojnog učenja i dalje imaju vrijedne primjene. Možda neke od njih koristite i danas! U ovoj ćete lekciji istražiti kako osam različitih industrija i stručnih područja upotrebljava ove vrste modela kako bi njihove aplikacije bile učinkovitije, pouzdanije, inteligentnije i korisnije korisnicima.

## [Kviz prije lekcije](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Financije

Financijski sektor nudi brojne mogućnosti za strojno učenje. Mnogi problemi u ovom području mogu se modelirati i riješiti primjenom strojnog učenja.

### Otkrivanje prijevara s kreditnim karticama

Ranije tijekom tečaja učili smo o [k-means grupiranju](../../5-Clustering/2-K-Means/README.md) ali kako se ono može upotrijebiti za rješavanje problema povezanih s prijevarama s kreditnim karticama?

k-means grupiranje korisno je u tehnici otkrivanja prijevara s kreditnim karticama koja se naziva **otkrivanje odstupajućih vrijednosti**. Odstupajuće vrijednosti ili odstupanja u opažanjima skupa podataka mogu nam pokazati upotrebljava li se kreditna kartica uobičajeno ili se događa nešto neobično. Kao što je prikazano u radu na poveznici u nastavku, podatke o kreditnim karticama možete razvrstati algoritmom k-means grupiranja te svaku transakciju dodijeliti grupi ovisno o tome koliko se čini odstupajućom. Zatim možete procijeniti najrizičnije grupe kako biste utvrdili sadrže li prijevarne ili legitimne transakcije.
[Referenca](https://ijariie.com/manuscript/4783)

### Upravljanje imovinom

Upravljanje imovinom podrazumijeva da pojedinac ili tvrtka upravlja ulaganjima u ime svojih klijenata. Njihov je posao dugoročno očuvati i povećati imovinu, stoga je nužno odabrati ulaganja koja ostvaruju dobre rezultate.

Jedan od načina procjene uspješnosti određenog ulaganja jest statistička regresija. [Linearna regresija](../../2-Regression/1-Tools/README.md) vrijedan je alat za razumijevanje uspješnosti fonda u odnosu na određenu referentnu vrijednost. Možemo utvrditi i jesu li rezultati regresije statistički značajni odnosno koliko bi utjecali na ulaganja klijenta. Analizu možete dodatno proširiti višestrukom regresijom, koja uzima u obzir dodatne čimbenike rizika. Primjer primjene na određeni fond potražite u radu u nastavku, koji se bavi procjenom uspješnosti fonda regresijom.
[Referenca](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Obrazovanje

Obrazovni sektor također je vrlo zanimljivo područje za primjenu strojnog učenja. Ondje postoje zanimljivi problemi koje treba riješiti, poput otkrivanja varanja na testovima ili u esejima te upravljanja pristranošću, namjernom ili nenamjernom, u postupku ocjenjivanja.

### Predviđanje ponašanja učenika

[Coursera](https://www.coursera.org/), pružatelj otvorenih internetskih tečajeva, ima izvrstan tehnološki blog na kojem raspravlja o brojnim inženjerskim odlukama. U ovoj studiji slučaja prikazali su regresijski pravac kako bi istražili postoji li korelacija između niske ocjene NPS-a (Net Promoter Score) i zadržavanja polaznika na tečaju ili njihova odustajanja od njega.
[Referenca](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Ublažavanje pristranosti

[Grammarly](https://grammarly.com), pomoćnik za pisanje koji provjerava pravopisne i gramatičke pogreške, upotrebljava napredne [sustave za obradu prirodnog jezika](../../6-NLP/README.md) u svojim proizvodima. Na svom su tehnološkom blogu objavili zanimljivu studiju slučaja o tome kako su se nosili s rodnom pristranošću u strojnom učenju, o kojoj ste učili u našoj [uvodnoj lekciji o pravednosti](../../1-Introduction/3-fairness/README.md).
[Referenca](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Maloprodaja

Maloprodajni sektor svakako može imati koristi od strojnog učenja, bilo da je riječ o stvaranju boljeg korisničkog iskustva ili optimalnom upravljanju zalihama.

### Personalizacija korisničkog iskustva

Wayfair, tvrtka koja prodaje proizvode za dom poput namještaja, nastoji kupcima pomoći da pronađu odgovarajuće proizvode prema svom ukusu i potrebama. U ovom članku inženjeri tvrtke opisuju kako upotrebljavaju strojno učenje i obradu prirodnog jezika kako bi „prikazali kupcima odgovarajuće rezultate”. Posebno je zanimljivo da je njihov mehanizam za prepoznavanje namjere upita osmišljen tako da koristi izdvajanje entiteta, treniranje klasifikatora, izdvajanje značajki i mišljenja te označavanje sentimenta u recenzijama kupaca. Ovo je klasičan primjer primjene obrade prirodnog jezika u internetskoj maloprodaji.
[Referenca](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Upravljanje zalihama

Inovativne i prilagodljive tvrtke poput [StitchFixa](https://stitchfix.com), usluge koja potrošačima šalje kutije s odjećom, uvelike se oslanjaju na strojno učenje za preporuke i upravljanje zalihama. Njihovi stilisti zapravo surađuju s timovima za nabavu: „jedan od naših podatkovnih znanstvenika eksperimentirao je s genetskim algoritmom i primijenio ga na odjeću kako bi predvidio koji bi odjevni predmet koji danas ne postoji bio uspješan. To smo predstavili timu za robu i sada to mogu koristiti kao alat.”
[Referenca](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Zdravstvo

Zdravstveni sektor može se koristiti strojnim učenjem za optimizaciju istraživačkih zadataka, ali i logističkih problema, poput ponovnog prijema pacijenata ili sprečavanja širenja bolesti.

### Upravljanje kliničkim ispitivanjima

Toksičnost u kliničkim ispitivanjima velika je briga proizvođača lijekova. Kolika je toksičnost prihvatljiva? U ovoj je studiji analiza različitih metoda kliničkih ispitivanja dovela do razvoja novog pristupa za predviđanje vjerojatnosti ishoda kliničkih ispitivanja. Konkretno, uspjeli su primijeniti nasumičnu šumu za izradu [klasifikatora](../../4-Classification/README.md) koji može razlikovati skupine lijekova.
[Referenca](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Upravljanje ponovnim prijemom u bolnicu

Bolničko liječenje skupo je, osobito kada se pacijenti moraju ponovno primiti. U ovom se radu govori o tvrtki koja upotrebljava strojno učenje za predviđanje vjerojatnosti ponovnog prijema pomoću algoritama za [grupiranje](../../5-Clustering/README.md) . Te grupe analitičarima pomažu „otkriti skupine ponovnih prijema koje možda imaju zajednički uzrok”.
[Referenca](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Upravljanje bolestima

Tijekom pandemije bolesti COVID-19 istraživači su usporedili modele SIR, linearne regresije, logističke funkcije i ARIMA kako bi prognozirali broj slučajeva.
[Referenca](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekologija i zelena tehnologija

Priroda i ekologija obuhvaćaju mnoge osjetljive sustave u kojima su međudjelovanja životinja i prirode u središtu pozornosti. Važno je moći precizno mjeriti te sustave i primjereno reagirati ako se nešto dogodi, primjerice šumski požar ili smanjenje životinjske populacije.

### Upravljanje šumama

Učili ste o [učenju s potkrepljenjem](../../8-Reinforcement/README.md) u prethodnim lekcijama. Ono može biti vrlo korisno pri predviđanju obrazaca u prirodi. Konkretno, može se koristiti za praćenje ekoloških problema poput šumskih požara i širenja invazivnih vrsta. U Kanadi je skupina istraživača upotrijebila učenje s potkrepljenjem za izradu modela dinamike šumskih požara na temelju satelitskih snimki. Inovativnim „prostorno širećim procesom (SSP)” šumski su požar zamislili kao „agenta u bilo kojoj ćeliji krajolika”. „Skup radnji koje požar može poduzeti s određene lokacije u bilo kojem trenutku obuhvaća širenje prema sjeveru, jugu, istoku ili zapadu ili nesprečavanje širenja.”

Ovaj pristup obrće uobičajenu postavku učenja s potkrepljenjem jer je dinamika odgovarajućeg Markovljeva procesa odlučivanja (MDP) poznata funkcija neposrednog širenja šumskog požara.” Više o klasičnim algoritmima koje je ova skupina primijenila pročitajte na poveznici u nastavku.
[Referenca](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Praćenje kretanja životinja

Iako je duboko učenje revolucioniralo vizualno praćenje kretanja životinja (ovdje možete izraditi vlastiti [uređaj za praćenje polarnih medvjeda](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) klasično strojno učenje), ipak je i dalje korisno za ovaj zadatak.

Senzori za praćenje kretanja domaćih životinja i internet stvari koriste se ovom vrstom vizualne obrade, ali za predobradu podataka korisne su i jednostavnije tehnike strojnog učenja. Primjerice, u ovom su radu položaji ovaca praćeni i analizirani različitim algoritmima klasifikacije. Možda ćete prepoznati ROC krivulju na stranici 335.
[Referenca](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Upravljanje energijom
  
U našim lekcijama o [prognoziranju vremenskih nizova](../../7-TimeSeries/README.md)spomenuli smo ideju pametnih parkirnih automata koji bi gradu donosili prihod na temelju razumijevanja ponude i potražnje. U ovom se članku detaljno opisuje kako su grupiranje, regresija i prognoziranje vremenskih nizova zajedno pomogli predvidjeti buduću potrošnju energije u Irskoj na temelju pametnih brojila.
[Referenca](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Osiguranje

Sektor osiguranja još je jedan sektor koji upotrebljava strojno učenje za izradu i optimizaciju održivih financijskih i aktuarskih modela. 

### Upravljanje volatilnošću

MetLife, osiguravatelj života, otvoreno govori o načinu na koji analizira i ublažava volatilnost u svojim financijskim modelima. U ovom ćete članku primijetiti vizualizacije binarne i ordinalne klasifikacije. Otkrit ćete i vizualizacije prognoza.
[Referenca](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (arhivirana kopija)

## 🎨 Umjetnost, kultura i književnost

U umjetnosti, primjerice u novinarstvu, postoji mnogo zanimljivih problema. Otkrivanje lažnih vijesti velik je problem jer se pokazalo da one utječu na mišljenje ljudi, pa čak i ruše demokracije. Muzeji se također mogu koristiti strojnim učenjem za sve, od pronalaženja veza između artefakata do planiranja resursa.

### Otkrivanje lažnih vijesti

Otkrivanje lažnih vijesti postalo je igrom mačke i miša u današnjim medijima. U ovom članku istraživači predlažu ispitivanje sustava koji objedinjuje nekoliko tehnika strojnog učenja koje smo proučili te primjenu najboljeg modela: „Ovaj se sustav temelji na obradi prirodnog jezika za izdvajanje značajki iz podataka, a zatim se te značajke koriste za treniranje klasifikatora strojnog učenja kao što su Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)i Logistic Regression(LR)."
[Referenca](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Ovaj članak pokazuje kako kombiniranje različitih područja strojnog učenja može dovesti do zanimljivih rezultata koji mogu pomoći u sprečavanju širenja lažnih vijesti i stvaranja stvarne štete; u ovom je slučaju povod bilo širenje glasina o liječenju bolesti COVID-19 koje su potaknule nasilje rulje.

### Strojno učenje u muzejima

Muzeji su na pragu revolucije umjetne inteligencije: s napretkom tehnologije postaje lakše katalogizirati i digitalizirati zbirke te pronalaziti veze među artefaktima. Projekti poput [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) pomažu otključati tajne nedostupnih zbirki, poput Vatikanskog arhiva. No i poslovanje muzeja može imati koristi od modela strojnog učenja.

Primjerice, Art Institute of Chicago izradio je modele za predviđanje onoga što zanima publiku i vremena kada će posjetiti izložbe. Cilj je stvoriti prilagođeno i optimizirano iskustvo za svakog posjetitelja pri svakom posjetu muzeju. „Tijekom fiskalne 2017. godine model je predvidio posjećenost i broj ulaznica s točnošću od 99 posto, kaže Andrew Simnick, viši potpredsjednik Art Institutea.”
[Referenca](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentacija kupaca

Najučinkovitije marketinške strategije obraćaju se kupcima na različite načine, ovisno o raznim skupinama kojima pripadaju. Analiza grupiranja može pomoći u prepoznavanju skupina kupaca radi usmjerenijeg marketinga. Saznajte više u ovom [pregledu analize grupiranja u marketingu](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Izazov

Odredite još jedan sektor koji ima koristi od nekih tehnika koje ste naučili u ovom kurikulumu i istražite kako se ondje upotrebljava strojno učenje.

## [Kviz nakon lekcije](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Ponavljanje i samostalno učenje

Tim za podatkovnu znanost u Wayfairu objavio je nekoliko zanimljivih videozapisa o tome kako upotrebljavaju strojno učenje u svojoj tvrtki. Vrijedi ih [pogledati](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Zadatak

[Lov na primjene strojnog učenja](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->