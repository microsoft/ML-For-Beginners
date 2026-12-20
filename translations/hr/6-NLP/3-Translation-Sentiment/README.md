# Prevođenje i analiza sentimenta pomoću ML-a

U prethodnim lekcijama naučili ste kako izraditi osnovnog bota pomoću `TextBlob`, biblioteke koja u pozadini koristi ML za izvođenje osnovnih zadataka obrade prirodnog jezika, kao što je izdvajanje imenskih fraza. Još jedan važan izazov računalne lingvistike jest točan _prijevod_ rečenice s jednog govornog ili pisanog jezika na drugi.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Prevođenje je vrlo težak problem, a dodatno ga otežava činjenica da postoje tisuće jezika i da svaki može imati vrlo različita gramatička pravila. Jedan je pristup pretvoriti formalna gramatička pravila jednog jezika, primjerice engleskog, u strukturu neovisnu o jeziku, a zatim ih prevesti pretvaranjem te strukture natrag u drugi jezik. Taj pristup podrazumijeva sljedeće korake:

1. **Identifikacija**. Prepoznajte ili označite riječi u ulaznom jeziku kao imenice, glagole itd.
2. **Izrada prijevoda**. Izradite izravan prijevod svake riječi u obliku koji odgovara ciljnom jeziku.

### Primjer rečenice: s engleskog na irski

U „engleskom” je rečenica _Osjećam se sretno_ sastavljena od tri riječi ovim redoslijedom:

- **subjekt** (ja)
- **glagol** (osjećam)
- **pridjev** (sretno)

Međutim, u „irskom” jeziku ista rečenica ima posve drukčiju gramatičku strukturu – osjećaji poput "*sretan*" ili "*tužan*" izražavaju se kao nešto što je *na* tebi.

Engleski izraz `I feel happy` na irskom bi glasio `Tá athas orm`. Doslovan *doslovan* prijevod bi glasio `Happy is upon me`.

Govornik irskog koji prevodi na engleski rekao bi `I feel happy`, a ne `Happy is upon me`, jer razumije značenje rečenice, čak i ako se riječi i struktura rečenice razlikuju.

Uobičajeni redoslijed rečenice na irskom jest:

- **glagol** (Tá ili jest)
- **pridjev** (athas ili sretan)
- **subjekt** (orm ili na meni)

## Prevođenje

Jednostavan program za prevođenje mogao bi prevoditi samo riječi, zanemarujući strukturu rečenice.

✅ Ako ste kao odrasla osoba naučili drugi (ili treći ili još neki) jezik, možda ste počeli razmišljajući na svom materinskom jeziku, prevodeći pojam u mislima riječ po riječ na drugi jezik, a zatim izgovarajući svoj prijevod. Slično rade i jednostavni računalni programi za prevođenje. Važno je nadići tu fazu kako biste postigli tečnost!

Jednostavno prevođenje dovodi do loših (a ponekad i urnebesnih) pogrešnih prijevoda: `I feel happy` doslovno se prevodi kao `Mise bhraitheann athas` na irskom. To znači (doslovno) `me feel happy` i nije valjana rečenica na irskom. Iako se engleski i irski govore na dvama susjednim otocima, riječ je o vrlo različitim jezicima s različitim gramatičkim strukturama.

> Možete pogledati nekoliko videozapisa o irskim jezičnim tradicijama, primjerice [ovaj](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Pristupi strojnog učenja

Dosad ste učili o pristupu obradi prirodnog jezika koji se temelji na formalnim pravilima. Drugi je pristup zanemariti značenje riječi i _umjesto toga upotrijebiti strojno učenje za otkrivanje obrazaca_. To može funkcionirati pri prevođenju ako imate mnogo tekstova (korpus *korpus*) ili tekstove (*korpusi*) na izvornom i ciljnom jeziku.

Razmotrite, primjerice, slučaj romana *Ponos i predrasude*, poznatog engleskog romana koji je Jane Austen napisala 1813. Ako usporedite knjigu na engleskom s ljudskim prijevodom knjige na *francuski*, mogli biste uočiti izraze koji su u jednom tekstu _idiomatski_ prevedeni u drugom. To ćete uskoro učiniti.

Primjerice, kada se engleski izraz kao što je `I have no money` doslovno prevede na francuski, mogao bi glasiti `Je n'ai pas de monnaie`. „Monnaie” je varljiv francuski „lažni prijatelj”, jer „money” i „monnaie” nisu istoznačnice. Bolji prijevod koji bi mogao upotrijebiti čovjek bio bi `Je n'ai pas d'argent`, jer bolje prenosi značenje da nemate novca (umjesto „sitniša”, što je značenje riječi „monnaie”).

![monnaie](../../../../translated_images/hr/monnaie.606c5fa8369d5c3b.webp)

> Slika: [Jen Looper](https://twitter.com/jenlooper)

Ako ML model ima dovoljno ljudskih prijevoda na kojima se može izgraditi, može povećati točnost prijevoda prepoznavanjem uobičajenih obrazaca u tekstovima koje su prethodno preveli stručni govornici obaju jezika.

### Neobavezna vježba – strojno prevođenje

`TextBlob.translate()` uklonjen je u TextBlobu 0.18.0. Lokalne vježbe analize sentimenta u nastavku upotrebljavaju `TextBlob` i ne trebaju uslugu prevođenja. Ako želite istražiti strojno prevođenje, možete po želji upotrijebiti `GoogleTranslator` iz biblioteke `deep-translator` .

Prevođenje uživo nije obavezno. Ako imate pristup internetu i dostupan vam je Google Translate, instalirajte biblioteke u svoje aktivno Pythonovo okruženje:

```bash
python -m pip install deep-translator textblob
```

Isprobajte poznati prvi redak romana **Ponos i predrasude**. Pokretanjem ovog primjera šalje se rečenica Googleovoj vanjskoj usluzi prevođenja, stoga upotrijebite samo ovaj objavljeni tekst Jane Austen, nikada osobni, privatni ili osjetljivi tekst:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate može izraditi prijevod poput ovoga: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Ovo je ogledni primjer, a ne rezultat vašeg trenutačnog pokretanja; točan se rezultat može promijeniti ažuriranjem usluge.

Usporedite ga s francuskim prijevodom knjige iz 1932. koji su izradili V. Leconte i Ch. Pressoir:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

Verzija iz 1932. sadrži pojedinosti kojih nema u izvornoj rečenici. Pomoću primjera razmotrite kako odabir prijevoda može utjecati na značenje i kontekst; ni strojni ni ljudski prijevod nije uvijek bolji.

> Što se ovdje događa? U pozadini, `GoogleTranslator` upotrebljava Google Translate, naprednu umjetnu inteligenciju koja može raščlaniti milijune fraza kako bi predvidjela najbolje nizove riječi za dani zadatak. Za ovaj primjer potrebna je internetska veza, ali ne i API ključ. Tekst se šalje vanjskoj usluzi, stoga nemojte upotrebljavati osjetljiv ni privatan tekst. Dostupnost usluge i ograničenja broja zahtjeva mogu utjecati na vježbu.

Ako ne možete pristupiti Google Translateu ili usluga nije dostupna odnosno ograničava broj zahtjeva, preskočite primjer prevođenja uživo i upotrijebite dva gornja primjera. Ne morate znati francuski ni instalirati biblioteku: engleska rečenica kaže da se od bogatog neoženjenog muškarca očekuje da želi suprugu. Odlomak iz 1932. nadalje opisuje kako ga susjedi smatraju mogućim suprugom za svoje kćeri. Taj vam kontekst pomaže raspravljati o značenju, ali sama duljina ne pokazuje točnost ni ton. Zatim razmotrite sljedeće:

- Koje se ideje iz engleske rečenice pojavljuju u svakom primjeru? Koja se dodatna ideja pojavljuje u odlomku iz 1932.?
- Kako taj dodatni kontekst utječe na značenje i točnost?
- Što možete primijetiti o duljini i formulaciji? Koje bi procjene točnog značenja ili tona zahtijevale poznavanje francuskog?
- Čini li dodavanje pojedinosti prijevod automatski boljim? Zašto da ili zašto ne?

✅ Ako je prevođenje uživo dostupno, isprobajte još nekoliko rečenica. Usporedite rezultate s priloženim primjerima i raspravite o tome kada bi različiti prijevodni odabiri mogli biti korisni.

## Analiza sentimenta

Još jedno područje u kojem strojno učenje može vrlo dobro funkcionirati jest analiza sentimenta. Pristup sentimentu bez strojnog učenja sastoji se od prepoznavanja riječi i izraza koji su „pozitivni” i „negativni”. Zatim se za novi tekst zbrajaju vrijednosti pozitivnih, negativnih i neutralnih riječi kako bi se odredio ukupni sentiment. 

Ovaj se pristup lako može zavarati, kao što ste možda vidjeli u zadatku s Marvinom – rečenica `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` sarkastična je i negativnog sentimenta, no jednostavan algoritam prepoznaje riječi „odlično”, „divno” i „drago mi je” kao pozitivne, a „gubitak vremena”, „izgubljeno” i „mračno” kao negativne. Ukupnu procjenu sentimenta iskrivljuju te proturječne riječi.

✅ Zastanite na trenutak i razmislite o tome kako ljudi izražavaju sarkazam. Intonacija ima veliku ulogu. Pokušajte izgovoriti izraz „Pa, taj je film bio sjajan” na različite načine i otkrijte kako glasom prenosite značenje.

### Pristupi strojnog učenja

Pristup strojnim učenjem bio bi da ručno prikupite negativne i pozitivne tekstove – objave na Twitteru, filmske kritike ili bilo što drugo za što je čovjek dao ocjenu *i* napisao mišljenje. Zatim se na mišljenja i ocjene mogu primijeniti tehnike obrade prirodnog jezika kako bi se uočili obrasci (primjerice, pozitivne filmske kritike češće sadržavaju izraz „vrijedan Oscara” nego negativne filmske kritike, a pozitivne recenzije restorana mnogo češće upotrebljavaju riječ „gurmanski” nego „odvratno”).

> ⚖️ **Primjer**: Ako radite u uredu političara i raspravlja se o nekom novom zakonu, građani bi uredu mogli slati poruke e-pošte u znak potpore ili protivljenja tom zakonu. Recimo da vam je zadatak pročitati poruke i razvrstati ih u dvije skupine, *za* i *protiv*. Ako bi bilo mnogo poruka e-pošte, moglo bi vas opteretiti čitanje svih njih. Ne bi li bilo lijepo kad bi ih bot mogao sve pročitati, razumjeti i reći vam u koju skupinu pripada svaka poruka? 
> 
> Jedan od načina da se to postigne jest primijeniti strojno učenje. Model biste trenirali na dijelu *poruka protiv* i dijelu *poruka za* . Model bi povezivao izraze i riječi sa stavom protiv ili za, *ali ne bi razumio sadržaj*, nego samo da se određene riječi i obrasci vjerojatnije pojavljuju u poruci *protiv* ili poruci *za* . Mogli biste ga testirati porukama koje nisu upotrijebljene za treniranje modela i provjeriti dolazi li do istog zaključka kao vi. Zatim biste, kada biste bili zadovoljni točnošću modela, mogli obrađivati buduće poruke e-pošte bez čitanja svake pojedinačno.

✅ Zvuči li vam ovaj postupak slično postupcima koje ste primjenjivali u prethodnim lekcijama?

## Vježba – rečenice i sentiment

Sentiment se mjeri *polaritetom* u rasponu od -1 do 1, pri čemu -1 označava najnegativniji, a 1 najpozitivniji sentiment. Objektivnost se također mjeri ocjenom od 0 do 1 (0) kao i subjektivnost (1).

Ponovno pogledajte roman Jane Austen *Ponos i predrasude*. Tekst je dostupan ovdje na stranici [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Donji primjer prikazuje kratak program koji analizira sentiment prve i posljednje rečenice knjige te prikazuje polaritet i subjektivnost sentimenta/odnosno ocjenu objektivnosti.

Ova se vježba izvodi lokalno pomoću TextBloba, uključenog u [zahtjeve kolegija](../../../../requirements.txt). Ako radite samo ovu vježbu, instalirajte ga `python -m pip install textblob` u svoje aktivno okruženje. Ne trebate preuzeti knjigu niti `deep-translator` izračunavati ocjene tih dviju rečenica.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Pročitajte `polarity` i `subjectivity` vrijednosti ispisane uz svaku rečenicu. Koju rečenicu TextBlob ocjenjuje pozitivnijom? Usporedite njegov odabir s vlastitim tumačenjem riječi *dobro bogatstvo* i *najtoplija zahvalnost*.

## Izazov – provjerite polaritet sentimenta

Vaš je zadatak pomoću polariteta sentimenta utvrditi ima li roman *Ponos i predrasude* više posve pozitivnih nego posve negativnih rečenica. Za ovaj zadatak možete pretpostaviti da ocjena polariteta 1 ili -1 označava posve pozitivan, odnosno negativan sentiment.

**Koraci:**

1. Odaberite **običan tekst UTF-8** na stranici knjige u sklopu projekta [Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Spremite je kao `pride.txt` uz bilježnicu koju ćete pokrenuti. Uklonite metapodatke s početka i kraja te ostavite samo tekst knjige. Za ovu vježbu s cijelom knjigom TextBlobu je potreban i NLTK-ov engleski tokenizer rečenica: pokrenite `python -m nltk.downloader punkt_tab` jednom u aktivnom okruženju.
2. Otvorite datoteku u Pythonu i izdvojite njezin sadržaj kao niz znakova
3. Izradite objekt TextBlob pomoću niza znakova knjige
4. U petlji analizirajte svaku rečenicu u knjizi
   1. Ako je polaritet 1 ili -1, pohranite rečenicu u polje ili popis pozitivnih odnosno negativnih poruka
5. Na kraju ispišite sve pozitivne i negativne rečenice (zasebno) te broj rečenica u svakoj skupini.

Ovdje je ogledno [rješenje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Provjera znanja

1. Sentiment se određuje na temelju riječi upotrijebljenih u rečenici, no razumije li kod *značenje* tih riječi?
2. Mislite li da je polaritet sentimenta točan, ili drugim riječima, *slažete li se* s ocjenama?
   1. Konkretno, slažete li se s apsolutno **pozitivnim** polaritetom sljedećih rečenica ili se ne slažete s njim?
      * „Kakva vam je izvrsna oca, djevojke!”, rekla je kad su se vrata zatvorila.
      * „Pretpostavljam da ste završili s procjenom gospodina Darcyja”, rekla je gospođica Bingley; „i recite mi, kakav je zaključak?” „Potpuno sam uvjerena da gospodin Darcy nema nijednu manu.”
      * Kako se divno takve stvari događaju!
      * Na svijetu ne podnosim takve stvari.
      * Charlotte je, usuđujem se reći, izvrsna upraviteljica.
      * „Ovo je doista divno.!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Sljedeće 3 rečenice ocijenjene su kao izrazito pozitivne, no pomnijim čitanjem vidi se da nisu pozitivne. Zašto je analiza sentimenta zaključila da su pozitivne?
      * Bit ću sretna kad njegov boravak u Netherfieldu završi!” “Voljela bih kad bih mogla reći bilo što da te utješim”, odgovorila je Elizabeth; “ali to je potpuno izvan moje moći.
      * Kad bih te barem mogla vidjeti sretnu!
      * Naša je nevolja, draga Lizzy, vrlo velika.
   3. Slažete li se ili ne slažete s apsolutnom **negativnom** polarnošću sljedećih rečenica?
      - Svima se gadi njegova oholost.
      - „Voljela bih znati kako se ponaša među strancima.” „Onda ćeš čuti — ali pripremi se na nešto vrlo strašno.”
      - Pauza je bila strašna za Elizabethine osjećaje.
      - Bilo bi strašno!

✅ Svaki obožavatelj Jane Austen razumjet će da se ona u svojim knjigama često služi kritikom apsurdnijih aspekata engleskog društva u doba regentstva. Elizabeth Bennett, glavna junakinja romana *Ponos i predrasude*, pronicljiva je promatračica društva (poput autorice) a njezin je jezik često vrlo nijansiran. Čak i gospodin Darcy (ljubavni interes u priči) primjećuje Elizabethinu razigranu i zadirkivačku upotrebu jezika: „Dovoljno dugo imam zadovoljstvo poznavati vas da znam kako silno uživate u tome da povremeno iznosite mišljenja koja zapravo nisu vaša.”

---

## 🚀 Izazov

Možete li Marvina učiniti još boljim tako da iz korisničkog unosa izdvojite i druge značajke?

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Ponavljanje i samostalno učenje

Postoji mnogo načina za procjenu sentimenta u tekstu. Razmislite o poslovnim primjenama koje bi mogle koristiti ovu tehniku i o tome kako bi mogle poći po zlu. Ponovno razmotrite primjere iz romana *Ponos i predrasude* navedene iznad: koji kontekst ili nijansu propušta ocjena temeljena na riječima?

## Zadatak 

[Pjesnička sloboda](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->