# Uvod v obdelavo naravnega jezika

Ta lekcija obravnava kratko zgodovino in pomembne pojme s področja *obdelave naravnega jezika*, podpodročja *računalniškega jezikoslovja*.

## [Preizkus pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Uvod

Obdelava naravnega jezika, kot ji pogosto pravimo, je eno najbolj znanih področij uporabe strojnega učenja v programski opremi, ki se uporablja v praksi.

✅ Se lahko spomnite programske opreme, ki jo uporabljate vsak dan in verjetno vključuje obdelavo naravnega jezika? Kaj pa programi za urejanje besedil ali mobilne aplikacije, ki jih redno uporabljate?

Naučili se boste:

- **Zamisel o jezikih**. Kako so se jeziki razvijali in katera so bila glavna področja preučevanja.
- **Definicije in pojmi**. Spoznali boste tudi definicije in pojme, povezane z računalniško obdelavo besedila, vključno z razčlenjevanjem, slovnico ter prepoznavanjem samostalnikov in glagolov. V tej lekciji je nekaj programerskih nalog, predstavljenih pa je tudi več pomembnih pojmov, za katere se boste v naslednjih lekcijah naučili napisati kodo.

## Računalniško jezikoslovje

Računalniško jezikoslovje je raziskovalno in razvojno področje, ki se razvija že več desetletij ter preučuje, kako lahko računalniki delajo z jeziki, jih celo razumejo, prevajajo in z njimi komunicirajo. Obdelava naravnega jezika (ONJ) je sorodno področje, osredotočeno na to, kako lahko računalniki obdelujejo »naravne« oziroma človeške jezike.

### Primer – narekovanje v telefonu

Če ste kdaj narekovali besedilo telefonu namesto tipkanja ali zastavili vprašanje virtualnemu pomočniku, je bil vaš govor pretvorjen v besedilno obliko, nato pa obdelan oziroma *razčlenjen* iz jezika, v katerem ste govorili. Zaznane ključne besede so bile nato pretvorjene v obliko, ki jo je telefon ali pomočnik lahko razumel in na podlagi nje ukrepal.

![razumevanje](../../../../translated_images/sl/comprehension.619708fc5959b0f6.webp)
> Pravo jezikovno razumevanje je težavno! Slika: [Jen Looper](https://twitter.com/jenlooper)

### Kako je ta tehnologija mogoča?

To je mogoče, ker je nekdo napisal računalniški program, ki to počne. Pred nekaj desetletji so nekateri pisci znanstvene fantastike napovedovali, da se bodo ljudje z računalniki večinoma pogovarjali, računalniki pa bodo vedno natančno razumeli, kaj ljudje mislijo. Žal se je izkazalo, da je ta problem težavnejši, kot so mnogi pričakovali. Čeprav ga danes razumemo veliko bolje, so pri doseganju »popolne« obdelave naravnega jezika še vedno precejšnji izzivi, zlasti pri razumevanju pomena stavka. To je še posebej težavno pri razumevanju humorja ali zaznavanju čustev, kot je sarkazem v stavku.

Morda se zdaj spominjate šolskih ur, pri katerih je učitelj obravnaval stavčne člene. V nekaterih državah se učenci slovnice in jezikoslovja učijo kot samostojnega predmeta, v mnogih drugih pa sta ti temi del učenja jezika: bodisi prvega jezika v osnovni šoli (učenja branja in pisanja) bodisi morda drugega jezika v višjih razredih osnovne šole ali v srednji šoli. Ne skrbite, če ne znate zanesljivo razlikovati samostalnikov od glagolov ali prislovov od pridevnikov!

Če vam je težko razlikovati med *enostavnim sedanjikom* in *sedanjim trajnim časom*, niste edini. To je težavno za mnoge ljudi, tudi za materne govorce jezika. Dobra novica je, da računalniki zelo dobro uporabljajo formalna pravila in naučili se boste napisati kodo, ki bo znala *razčleniti* stavek tako dobro kot človek. Večji izziv, ki ga boste raziskali pozneje, je razumevanje *pomena*, in *sentimenta*, stavka.

## Predpogoji

Glavni predpogoj za to lekcijo je, da znate brati in razumeti jezik, v katerem je napisana. Ni vam treba reševati matematičnih nalog ali enačb. Čeprav je avtor lekcijo prvotno napisal v angleščini, je prevedena tudi v druge jezike, zato morda berete prevod. V njej so primeri, v katerih je uporabljenih več različnih jezikov (za primerjavo različnih slovničnih pravil teh jezikov). Ti primeri *niso* prevedeni, prevedeno pa je pojasnjevalno besedilo, zato bi moral biti pomen jasen.

Pri programerskih nalogah boste uporabljali Python, primeri pa so napisani za Python 3.8.

V tem razdelku boste potrebovali in uporabljali:

- **znanje Pythona 3**.  Znanje programskega jezika Python 3; v tej lekciji boste uporabljali vhodne podatke, zanke, branje datotek in polja.
- **Visual Studio Code + razširitev**. Uporabljali bomo Visual Studio Code in njegovo razširitev za Python. Uporabite lahko tudi poljubno razvojno okolje za Python.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) je poenostavljena knjižnica za obdelavo besedila v Pythonu. Upoštevajte navodila na spletnem mestu TextBlob in jo namestite v svoj sistem (namestite tudi korpuse, kot je prikazano spodaj):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Nasvet: Python lahko izvajate neposredno v okoljih VS Code. Za več informacij si oglejte [dokumentacijo](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Pogovarjanje s stroji

Zgodovina poskusov, da bi računalniki razumeli človeški jezik, sega več desetletij v preteklost. Eden prvih znanstvenikov, ki so se ukvarjali z obdelavo naravnega jezika, je bil *Alan Turing*.

### »Turingov test«

Ko je Turing raziskoval *umetno inteligenco* v petdesetih letih 20. stoletja, je razmišljal, ali bi lahko človeka in računalnik preizkusili s pogovorom (prek pisne korespondence) pri katerem človek ne bi vedel, ali se pogovarja z drugim človekom ali z računalnikom.

Če človek po določenem času pogovora ne bi mogel ugotoviti, ali so odgovore podali računalniki, ali bi lahko rekli, da računalnik *razmišlja*?

### Navdih – »igra posnemanja«

Zamisel za to izvira iz družabne igre z imenom *Igra posnemanja* pri kateri je zasliševalec sam v sobi in mora ugotoviti, katera od dveh oseb (v drugi sobi) je moški in katera ženska. Zasliševalec lahko pošilja sporočila in skuša zastaviti vprašanja, katerih pisni odgovori bi razkrili spol neznane osebe. Seveda si igralca v drugi sobi prizadevata pretentati zasliševalca: odgovarjata tako, da ga zavedeta ali zmedeta, hkrati pa dajeta vtis iskrenih odgovorov.

### Razvoj Elize

V šestdesetih letih 20. stoletja je znanstvenik z MIT-a z imenom *Joseph Weizenbaum* razvil [*Elizo*](https://wikipedia.org/wiki/ELIZA), računalniškega »terapevta«, ki je človeku postavljal vprašanja in ustvarjal vtis, da razume njegove odgovore. Čeprav je Eliza lahko razčlenila stavek in prepoznala določene slovnične strukture ter ključne besede, da je lahko podala smiseln odgovor, pa ni mogoče reči, da *razume* stavek. Če bi Elizi predstavili stavek v obliki "**Žalosten sem** <u>žalosten</u>«, bi lahko besede v stavku preuredila in zamenjala ter oblikovala odgovor »Kako dolgo ste že **vi** <u>žalostni</u>". 

?«. Tako je ustvarila vtis, da je razumela izjavo in zastavila nadaljnje vprašanje, v resnici pa je spremenila čas in dodala nekaj besed. Če Eliza ni prepoznala ključne besede, za katero je imela pripravljen odgovor, je namesto tega podala naključen odgovor, primeren za številne različne izjave. Elizo je bilo mogoče zlahka pretentati: če je na primer uporabnik napisal "**Vi ste** eno <u>kolo</u>«, bi morda odgovorila »Kako dolgo sem že **jaz** eno <u>kolo</u>?« namesto da bi podala bolj premišljen odgovor.

[![Pogovor z Elizo](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Kliknite zgornjo sliko za ogled videoposnetka o izvirnem programu ELIZA

> Opomba: Izvirni opis programa [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) iz leta 1966 si lahko preberete, če imate račun ACM. Lahko pa o Elizi preberete na [Wikipediji](https://wikipedia.org/wiki/ELIZA)

## Vaja – programiranje preprostega pogovornega bota

Pogovorni bot, kot je bila Eliza, je program, ki pridobi uporabnikov vnos ter daje vtis, da ga razume in se nanj inteligentno odziva. Za razliko od Elize naš bot ne bo imel več pravil, ki bi ustvarjala vtis inteligentnega pogovora. Imel bo samo eno zmožnost: nadaljevati pogovor z naključnimi odgovori, ki bi lahko ustrezali skoraj vsakemu preprostemu pogovoru.

### Načrt

Koraki za izdelavo pogovornega bota:

1. Izpišite navodila, ki uporabniku pojasnijo, kako naj komunicira z botom
2. Začnite zanko
   1. Sprejmite uporabnikov vnos
   2. Če želi uporabnik končati, zaključite izvajanje
   3. Obdelajte uporabnikov vnos in določite odgovor (V tem primeru naključno izberite odgovor s seznama možnih splošnih odgovorov)
   4. Izpišite odgovor
3. Vrnite se na 2. korak

### Izdelava bota

Zdaj izdelajmo bota. Začeli bomo z določitvijo nekaj fraz.

1. Sami ustvarite tega bota v Pythonu z naslednjimi naključnimi odgovori:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Tukaj je primer izhoda, ki vam bo v pomoč (uporabnikov vnos je v vrsticah, ki se začnejo z `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Ena od možnih rešitev naloge je [tukaj](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Izziv

Izberite enega od zgornjih razdelkov »Ustavi se in razmisli« ter ga poskusite implementirati v kodi ali pa rešitev zapišite na papir v psevdokodi.

V naslednji lekciji boste spoznali še več drugih pristopov k razčlenjevanju naravnega jezika in strojnemu učenju.

## [Preizkus po lekciji](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Ponovitev in samostojno učenje

Za dodatno branje si oglejte spodnje reference.

### Reference

1. Schubert, Lenhart, »Računalniško jezikoslovje«, *Stanfordova enciklopedija filozofije* (izdaja, pomlad 2020), Edward N. Zalta (ur.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Univerza Princeton, »O WordNetu« [WordNet](https://wordnet.princeton.edu/). Univerza Princeton. 2010. 

## Naloga 

[Poiščite bota](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->