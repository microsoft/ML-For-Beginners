# Prevajanje in analiza sentimenta s strojnim učenjem

V prejšnjih lekcijah ste se naučili, kako zgraditi osnovnega bota z uporabo `TextBlob`, knjižnice, ki v ozadju uporablja strojno učenje za izvajanje osnovnih opravil obdelave naravnega jezika, kot je izluščanje samostalniških besednih zvez. Drug pomemben izziv računalniškega jezikoslovja je natančno _prevajanje_ stavka iz enega govorjenega ali pisnega jezika v drugega.

## [Preverjanje pred predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Prevajanje je zelo težaven problem, ki ga še dodatno zaplete dejstvo, da obstaja na tisoče jezikov in ima vsak lahko zelo drugačna slovnična pravila. Eden od pristopov je pretvorba formalnih slovničnih pravil enega jezika, na primer angleščine, v strukturo, ki ni odvisna od jezika, nato pa prevajanje v drug jezik s pretvorbo nazaj. Pri tem pristopu bi izvedli naslednje korake:

1. **Prepoznavanje**. Prepoznajte ali označite besede v izvornem jeziku kot samostalnike, glagole itd.
2. **Ustvarjanje prevoda**. Ustvarite neposreden prevod vsake besede v obliko ciljnega jezika.

### Primer stavka: iz angleščine v irščino

V »angleščini« je stavek _Počutim se srečno_ sestavljen iz treh besed v naslednjem vrstnem redu:

- **osebek** (jaz)
- **glagol** (počutim se)
- **pridevnik** (srečno)

Vendar ima isti stavek v »irščini« zelo drugačno slovnično zgradbo – čustva, kot sta "*srečen*" ali "*žalosten*" so izražena tako, kot da so *na* tebi.

Angleška fraza `I feel happy` bi se v irščino prevedla kot `Tá athas orm`. Dobesedni *dobesedni* prevod bi bil `Happy is upon me`.

Govorec irščine bi stavek v angleščino prevedel kot `I feel happy`, ne pa `Happy is upon me`, saj razume pomen stavka, četudi so besede in zgradba stavka drugačni.

Formalni vrstni red besed v irskem stavku je:

- **glagol** (Tá ali je)
- **pridevnik** (athas ali srečen)
- **osebek** (orm ali na meni)

## Prevajanje

Naiven prevajalski program bi lahko prevajal samo besede in prezrl zgradbo stavka.

✅ Če ste se kot odrasli naučili še enega (ali tretjega oziroma še več) jezika, ste morda sprva razmišljali v svojem maternem jeziku, v mislih prevajali pojem v drugi jezik besedo za besedo in nato izgovorili prevod. Podobno delujejo naivni računalniški prevajalski programi. Pomembno je preseči to fazo, da dosežete tekoče znanje jezika!

Naiven prevod vodi do slabih (in včasih smešnih) napačnih prevodov: `I feel happy` se dobesedno prevede kot `Mise bhraitheann athas` v irščini. To pomeni (dobesedno) `me feel happy` in ni veljaven irski stavek. Čeprav se angleščina in irščina govorita na dveh bližnjih sosednjih otokih, sta to zelo različna jezika z različno slovnično zgradbo.

> Ogledate si lahko nekaj videoposnetkov o irski jezikovni tradiciji, na primer [tega](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Pristopi strojnega učenja

Doslej ste spoznali pristop k obdelavi naravnega jezika, ki temelji na formalnih pravilih. Drug pristop je, da prezremo pomen besed in _namesto tega uporabimo strojno učenje za zaznavanje vzorcev_. To lahko deluje pri prevajanju, če imate veliko besedil (korpus *korpus*) ali besedila (*korpusa*) v izvirnem in ciljnem jeziku.

Oglejmo si na primer *Prevzetnost in pristranost*, znani angleški roman, ki ga je Jane Austen napisala leta 1813. Če si ogledate angleško knjigo in njen človeški prevod v *francoščino*, lahko zaznate fraze v enem jeziku, ki so v drugem _idiomatsko_ prevedene. To boste naredili čez trenutek.

Na primer, ko je angleška fraza, kot je `I have no money` dobesedno prevedena v francoščino, lahko postane `Je n'ai pas de monnaie`. »Monnaie« je zapleten francoski »lažni prijatelj«, saj besedi »money« in »monnaie« nista sopomenki. Boljši prevod, ki bi ga izbral človek, bi bil `Je n'ai pas d'argent`, saj bolje izraža pomen, da nimate denarja (in ne drobiža, kar pomeni »monnaie«).

![monnaie](../../../../translated_images/sl/monnaie.606c5fa8369d5c3b.webp)

> Slika: [Jen Looper](https://twitter.com/jenlooper)

Če ima model strojnega učenja dovolj človeških prevodov, na katerih lahko temelji, lahko izboljša natančnost prevajanja tako, da prepozna pogoste vzorce v besedilih, ki so jih že prevedli izkušeni govorci obeh jezikov.

### Izbirna vaja – strojno prevajanje

`TextBlob.translate()` je bila odstranjena v TextBlob 0.18.0. Spodnje lokalne vaje za analizo sentimenta uporabljajo `TextBlob` in ne potrebujejo prevajalske storitve. Če želite raziskati strojno prevajanje, lahko po želji uporabite `GoogleTranslator` iz knjižnice `deep-translator` .

Prevajanje v živo ni obvezno. Če imate dostop do interneta in je na voljo Google Translate, namestite knjižnice v aktivno okolje Pythona:

```bash
python -m pip install deep-translator textblob
```

Preizkusite znameniti prvi stavek romana **Prevzetnost in pristranost**. Pri zagonu tega primera se stavek pošlje zunanji prevajalski storitvi Google, zato uporabite samo to objavljeno besedilo Jane Austen, nikoli pa osebnih, zasebnih ali občutljivih besedil:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate lahko ustvari prevod, kot je: »C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!«. To je ponazoritveni primer, ne pa rezultat vašega trenutnega zagona; natančen rezultat se lahko spremeni s posodobitvami storitve.

Primerjajte ga s francoskim prevodom knjige iz leta 1932, ki sta ga pripravila V. Leconte in Ch. Pressoir:

»C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.«

Različica iz leta 1932 vsebuje podrobnosti, ki jih v izvirnem stavku ni. Na podlagi primerov razmislite, kako lahko izbira prevoda vpliva na pomen in kontekst; strojni prevod ni vedno boljši od človeškega in obratno.

> Kaj se tu dogaja? V ozadju `GoogleTranslator` uporablja Google Translate, napredno umetno inteligenco, ki lahko obdela milijone fraz in za dano nalogo napove najboljše nize besed. Za ta primer potrebujete internetno povezavo, ne pa ključa API. Besedilo se pošlje zunanji storitvi, zato ne uporabljajte občutljivih ali zasebnih besedil. Razpoložljivost storitve in omejitve števila zahtevkov lahko vplivajo na vajo.

Če ne morete dostopati do Google Translate oziroma storitev ni na voljo ali je dosežena omejitev števila zahtevkov, preskočite primer prevajanja v živo in uporabite zgornja primera. Ni vam treba znati francoščine ali namestiti knjižnice: angleški stavek pravi, da se od bogatega neporočenega moškega pričakuje, da si bo želel ženo. Odlomek iz leta 1932 nadaljuje z opisom sosedov, ki ga imajo za možnega ženina svojih hčera. Ta kontekst vam pomaga razpravljati o pomenu, vendar sama dolžina ne pove ničesar o natančnosti ali tonu. Nato razmislite o naslednjem:

- Katere zamisli iz angleškega stavka se pojavijo v vsakem primeru? Katera dodatna zamisel se pojavi v odlomku iz leta 1932?
- Kako dodani kontekst vpliva na pomen in natančnost? Kaj lahko opazite glede dolžine in ubeseditve? Katere presoje o natančnem pomenu ali tonu bi zahtevale znanje francoščine?
- Kaj lahko opazite glede dolžine in ubeseditve? Katere presoje o natančnem pomenu ali tonu bi zahtevale znanje francoščine?
- Ali dodajanje podrobnosti samodejno izboljša prevod? Zakaj oziroma zakaj ne?

✅ Če je prevajanje v živo na voljo, poskusite prevesti še nekaj stavkov. Rezultate primerjajte s podanimi primeri in razpravljajte o tem, kdaj bi bile različne prevajalske rešitve lahko uporabne.

## Analiza sentimenta

Drugo področje, na katerem se lahko strojno učenje zelo dobro obnese, je analiza sentimenta. Pristop k sentimentu brez strojnega učenja je, da prepoznamo besede in fraze, ki so »pozitivne« in »negativne«. Nato na podlagi novega besedila seštejemo vrednosti pozitivnih, negativnih in nevtralnih besed, da določimo splošni sentiment. 

Ta pristop je mogoče zlahka pretentati, kot ste morda opazili pri nalogi z Marvinom – stavek `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` izraža sarkastičen, negativen sentiment, vendar preprost algoritem besede »great«, »wonderful« in »glad« zazna kot pozitivne, besede »waste«, »lost« in »dark« pa kot negativne. Na splošni sentiment vplivajo te nasprotujoče si besede.

✅ Za trenutek se ustavite in razmislite, kako ljudje izražamo sarkazem. Veliko vlogo ima intonacija. Poskusite na različne načine izgovoriti frazo »No, ta film je bil pa odličen« in ugotovite, kako vaš glas izraža pomen.

### Pristopi strojnega učenja

Pri pristopu s strojnim učenjem bi ročno zbrali negativna in pozitivna besedila – tvite, filmske kritike ali karkoli drugega, čemur je človek dodelil oceno *in* pisno mnenje. Nato lahko za mnenja in ocene uporabimo tehnike obdelave naravnega jezika, da se pokažejo vzorci (na primer: pozitivne filmske kritike pogosto vsebujejo frazo »vreden oskarja« pogosteje kot negativne filmske kritike, pozitivne ocene restavracij pa veliko pogosteje uporabljajo besedo »gurmanski« kot »nagnusen«).

> ⚖️ **Primer**: Če bi delali v pisarni politika in bi se razpravljalo o novem zakonu, bi lahko občani pisarni pisali e-poštna sporočila v podporo ali proti določenemu zakonu. Recimo, da morate prebrati e-poštna sporočila in jih razvrstiti v dva kupa: *za* in *proti*. Če bi bilo e-poštnih sporočil veliko, bi vas lahko poskus branja vseh povsem prevzel. Ali ne bi bilo lepo, če bi jih bot lahko prebral namesto vas, jih razumel in vam povedal, v kateri kup spada posamezno sporočilo? 
> 
> Eden od načinov, kako to doseči, je uporaba strojnega učenja. Model bi naučili na delu *sporočil proti* in delu *sporočil za* . Model bi fraze in besede povezoval s stranjo »proti« oziroma »za«, *vendar vsebine ne bi razumel*, – zaznal bi le, da se določene besede in vzorci pogosteje pojavljajo v *sporočilu proti* ali *sporočilu za* . Preizkusili bi ga lahko na sporočilih, ki jih niste uporabili za učenje modela, in preverili, ali je prišel do enakega sklepa kot vi. Ko bi bili z natančnostjo modela zadovoljni, bi lahko obdelovali prihodnja sporočila, ne da bi morali prebrati vsako posebej.

✅ Se vam ta postopek zdi podoben postopkom, ki ste jih uporabili v prejšnjih lekcijah?

## Vaja – stavki in sentiment

Sentiment se meri z vrednostjo *polarnosti* od -1 do 1, pri čemer -1 pomeni najbolj negativen sentiment, 1 pa najbolj pozitiven. Sentiment se meri tudi z vrednostjo objektivnosti (0) in subjektivnosti od 0 do 1. (1).

Znova si oglejte roman Jane Austen *Prevzetnost in pristranost*. Besedilo je na voljo tukaj: [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Spodnji primer prikazuje kratek program, ki analizira sentiment prvega in zadnjega stavka knjige ter izpiše njegovo polarnost sentimenta in subjektivnost/oziroma oceno objektivnosti.

Ta vaja se izvaja lokalno s TextBlob, ki je vključen v [zahteve za tečaj](../../../../requirements.txt). Če izvajate samo to vajo, ga namestite z ukazom `python -m pip install textblob` v aktivnem okolju. Knjige vam ni treba prenesti in `deep-translator` za ta dva stavka ni treba izračunati ocene.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Preberite `polarity` in `subjectivity` vrednosti, izpisane ob vsakem stavku. Kateri stavek TextBlob oceni kot bolj pozitiven? Svojo presojo primerjajte z branjem besed *sreča* in *najiskrenejša hvaležnost*.

## Izziv – preverite polarnost sentimenta

Vaša naloga je z uporabo polarnosti sentimenta ugotoviti, ali ima roman *Prevzetnost in pristranost* več povsem pozitivnih stavkov kot povsem negativnih. Pri tej nalogi lahko predpostavite, da ocena polarnosti 1 oziroma -1 pomeni povsem pozitiven oziroma negativen sentiment.

**Koraki:**

1. Izberite **Navadno besedilo UTF-8** na strani knjige [Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Shranite jo kot `pride.txt` poleg beležnice, ki jo boste zagnali. Odstranite metapodatke na začetku in koncu ter pustite samo besedilo knjige. Za to vajo, ki zajema celotno knjigo, TextBlob potrebuje tudi angleški razčlenjevalnik stavkov NLTK: zaženite `python -m nltk.downloader punkt_tab` enkrat v aktivnem okolju.
2. V Pythonu odprite datoteko in njeno vsebino pridobite kot niz
3. Ustvarite objekt TextBlob z nizom, ki vsebuje knjigo
4. Z zanko analizirajte vsak stavek v knjigi
   1. Če je polarnost 1 ali -1, shranite stavek v polje ali seznam pozitivnih oziroma negativnih sporočil
5. Na koncu izpišite vse pozitivne in negativne stavke (ločeno) ter število stavkov v vsaki skupini.

Tukaj je vzorčna [rešitev](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Preverjanje znanja

1. Sentiment temelji na uporabljenih besedah v stavku, toda ali koda besede *razume* ?
2. Ali menite, da je polarnost sentimenta natančna oziroma, drugače povedano, ali se *strinjate* z ocenami?
   1. Zlasti: ali se strinjate z absolutno **pozitivno** polarnostjo naslednjih stavkov ali se z njo ne strinjate?
      * »Kako izvrstnega očeta imate, dekleta!« je rekla, ko so se vrata zaprla.
      * »Vaša presoja gospoda Darcyja je končana, predvidevam,« je rekla gospodična Bingley; »in povejte, kakšen je rezultat?« »Popolnoma sem prepričana, da gospod Darcy nima nobene pomanjkljivosti.
      * Kako čudovito se dogajajo takšne stvari!
      * Na svetu ne maram ničesar bolj kot prav takšne stvari.
      * Charlotte je, upam si trditi, izvrstna upraviteljica.
      * »To je resnično čudovito!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Naslednje 3 povedi so bile ocenjene kot povsem pozitivne, vendar ob natančnejšem branju niso pozitivne. Zakaj je analiza sentimenta menila, da so pozitivne?
      * Vesela bom, ko bo konec njegovega bivanja v Netherfieldu!” “Želim si, da bi ti lahko rekla kaj v tolažbo,« je odgovorila Elizabeth; »vendar je to povsem zunaj moje moči.
      * Ko bi te le lahko videla tako srečno!
      * Naša stiska, draga Lizzy, je zelo velika.
   3. Se strinjate ali ne strinjate s povsem **negativno** polariteto naslednjih povedi?
      - Vsem se gnusi njegov ponos.
      - »Rada bi vedela, kako se vede med neznanci.« »Potem boste izvedeli – toda pripravite se na nekaj zelo grozljivega.«
      - Premor je bil za Elizabeth grozljiv.
      - Bilo bi grozljivo!

✅ Vsak ljubitelj Jane Austen bo razumel, da v svojih knjigah pogosto kritizira bolj smešne vidike angleške družbe v obdobju regentstva. Elizabeth Bennett, glavna junakinja v *Prevzetnost in pristranost*, je pozorna opazovalka družbe (tako kot avtorica) in njen jezik je pogosto poln odtenkov. Celo gospod Darcy (romantični izbranec v zgodbi) opaža Elizabethino igrivo in zbadljivo rabo jezika: »Poznam vas že dovolj dolgo, da vem, kako zelo uživate v tem, da občasno izražate mnenja, ki v resnici niso vaša.«

---

## 🚀Izziv

Ali lahko Marvina še izboljšate tako, da iz uporabniškega vnosa izluščite še druge značilnosti?

## [Kviz po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Ponovitev in samostojno učenje

Obstaja veliko načinov za ocenjevanje sentimenta v besedilu. Razmislite o poslovnih aplikacijah, ki bi lahko uporabljale to tehniko, in o tem, kako bi lahko šlo kaj narobe. Znova si oglejte *Prevzetnost in pristranost* zgornje primere: kateri kontekst ali odtenek spregleda ocena, ki temelji na besedah?

## Naloga 

[Pesniška svoboda](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->