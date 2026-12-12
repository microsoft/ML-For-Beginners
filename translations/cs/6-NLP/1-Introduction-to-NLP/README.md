# Úvod do zpracování přirozeného jazyka

Tato lekce se věnuje stručné historii a důležitým pojmům *zpracování přirozeného jazyka*, podoboru *výpočetní lingvistiky*.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Úvod

Zpracování přirozeného jazyka, běžně označované jako NLP, je jednou z nejznámějších oblastí, kde se strojové učení uplatňuje a používá v produkčním softwaru.

✅ Napadá vás nějaký software, který používáte každý den a který pravděpodobně obsahuje NLP? Co třeba programy na zpracování textu nebo mobilní aplikace, které pravidelně používáte?

Dozvíte se o:

- **Myšlence jazyků**. Jak se jazyky vyvíjely a jaké byly hlavní oblasti jejich studia.
- **Definicích a pojmech**. Dozvíte se také definice a pojmy týkající se toho, jak počítače zpracovávají text, včetně syntaktické analýzy, gramatiky a určování podstatných jmen a sloves. Tato lekce obsahuje několik programátorských úkolů a představí vám několik důležitých pojmů, které se naučíte programovat v následujících lekcích.

## Výpočetní lingvistika

Výpočetní lingvistika je oblast výzkumu a vývoje, která se po mnoho desetiletí zabývá tím, jak mohou počítače pracovat s jazyky, a dokonce jim rozumět, překládat je a komunikovat v nich. Zpracování přirozeného jazyka (NLP) je příbuzný obor zaměřený na to, jak mohou počítače zpracovávat „přirozené“, tedy lidské jazyky.

### Příklad – diktování do telefonu

Pokud jste někdy místo psaní diktovali do telefonu nebo položili otázku virtuálnímu asistentovi, vaše řeč byla převedena do textové podoby a poté zpracována neboli *syntakticky analyzována* v jazyce, kterým jste mluvili. Rozpoznaná klíčová slova se pak převedla do formátu, kterému telefon nebo asistent dokázal porozumět a podle kterého mohl jednat.

![porozumění](../../../../translated_images/cs/comprehension.619708fc5959b0f6.webp)
> Skutečné jazykové porozumění je obtížné! Obrázek: [Jen Looper](https://twitter.com/jenlooper)

### Jak tato technologie funguje?

Je to možné díky tomu, že někdo napsal počítačový program, který to dokáže. Před několika desetiletími někteří autoři science fiction předpovídali, že lidé budou většinou mluvit se svými počítači a počítače vždy přesně pochopí, co mají na mysli. Bohužel se ukázalo, že jde o obtížnější problém, než si mnozí představovali. Ačkoli mu dnes rozumíme mnohem lépe, dosažení „dokonalého“ zpracování přirozeného jazyka, pokud jde o pochopení významu věty, stále představuje značnou výzvu. Zvlášť obtížné je porozumět humoru nebo rozpoznat emoce, jako je sarkasmus ve větě.

Možná si teď vzpomínáte na školní hodiny, ve kterých učitel probíral větné členy. V některých zemích se žáci učí gramatiku a lingvistiku jako samostatný předmět, v mnoha jiných jsou však tato témata součástí výuky jazyka: buď vašeho mateřského jazyka na prvním stupni základní školy (čtení a psaní) a případně druhého jazyka na druhém stupni základní školy nebo na střední škole. Nedělejte si starosti, pokud nedokážete snadno rozlišit podstatná jména od sloves nebo příslovce od přídavných jmen!

Pokud vám dělá potíže rozlišit *prostý přítomný čas* a *přítomný průběhový čas*, nejste sami. Pro mnoho lidí, dokonce i pro rodilé mluvčí, je to obtížné. Dobrou zprávou je, že počítače umějí velmi dobře uplatňovat formální pravidla a naučíte se psát kód, který dokáže *syntakticky analyzovat* větu stejně dobře jako člověk. Větší výzvou, kterou budete zkoumat později, je porozumět *významu*, a *sentimentu*, věty.

## Předpoklady

Hlavním předpokladem pro tuto lekci je schopnost číst a rozumět jazyku, ve kterém je napsaná. Nemusíte řešit žádné matematické úlohy ani rovnice. Původní autor sice lekci napsal anglicky, ale byla přeložena i do dalších jazyků, takže možná čtete překlad. Některé příklady používají několik různých jazyků (k porovnání gramatických pravidel různých jazyků). Tyto příklady *nejsou* přeloženy, ale vysvětlující text ano, takže význam by měl být jasný.

Při programátorských úkolech budete používat Python a příklady jsou napsány pro Python 3.8.

V této části budete potřebovat a používat:

- **Znalost Pythonu 3**.  Znalost programování v Pythonu 3; tato lekce používá vstup, cykly, čtení souborů a pole.
- **Visual Studio Code + rozšíření**. Budeme používat Visual Studio Code a jeho rozšíření pro Python. Můžete také použít libovolné vývojové prostředí pro Python.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) je zjednodušená knihovna pro zpracování textu v Pythonu. Nainstalujte ji do svého systému podle pokynů na webu TextBlob (a nainstalujte také korpusy, jak je ukázáno níže):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tip: Python můžete spouštět přímo v prostředí VS Code. Další informace najdete v [dokumentaci](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Rozhovory se stroji

Historie snah naučit počítače rozumět lidskému jazyku sahá několik desetiletí zpět. Jedním z prvních vědců, kteří se zabývali zpracováním přirozeného jazyka, byl *Alan Turing*.

### „Turingův test“

Když Turing v 50. letech 20. století zkoumal *umělou inteligenci* , uvažoval, zda by bylo možné podrobit člověka a počítač konverzačnímu testu (prostřednictvím psané komunikace) , při kterém by člověk v rozhovoru nevěděl, zda komunikuje s jiným člověkem, nebo s počítačem.

Pokud by člověk po určité době rozhovoru nedokázal určit, zda odpovědi pocházejí od počítače, mohl by se počítač označit za *myslící*?

### Inspirace – „napodobovací hra“

Tento nápad vycházel ze společenské hry zvané *Napodobovací hra* , při níž je tazatel sám v místnosti a jeho úkolem je určit, která ze dvou osob (v jiné místnosti) je muž a která žena. Tazatel může posílat poznámky a musí se pokusit vymyslet otázky, jejichž písemné odpovědi odhalí pohlaví tajemné osoby. Hráči v druhé místnosti se samozřejmě snaží tazatele oklamat tím, že odpovídají způsobem, který ho uvede v omyl nebo zmate, a přitom se tváří, že odpovídají upřímně.

### Vývoj Elizy

V 60. letech 20. století vyvinul vědec z MIT jménem *Joseph Weizenbaum* program [*Eliza*](https://wikipedia.org/wiki/ELIZA), počítačovou „terapeutku“, která kladla člověku otázky a vytvářela dojem, že jeho odpovědím rozumí. Eliza sice dokázala syntakticky analyzovat větu a rozpoznat určité gramatické konstrukce a klíčová slova, aby mohla poskytnout přiměřenou odpověď, ale nedalo se říct, že větě *rozumí* . Pokud Eliza dostala větu ve tvaru "**Jsem** <u>smutný</u>“, mohla přeuspořádat a nahradit slova ve větě a vytvořit odpověď „Jak dlouho už jste **byl** <u>smutný</u>". 

?“ To vyvolávalo dojem, že Eliza výroku rozuměla a kladla doplňující otázku, ve skutečnosti však pouze změnila čas a přidala několik slov. Pokud Eliza nedokázala rozpoznat klíčové slovo, na které měla připravenou odpověď, místo toho odpověděla náhodně něčím, co se mohlo hodit k mnoha různým výrokům. Elizu bylo možné snadno zmást; například pokud uživatel napsal "**Jste** nějaké <u>jízdní kolo</u>“, mohla odpovědět „Jak dlouho už jsem **byl** nějaké <u>jízdní kolo</u>?“, místo aby poskytla smysluplnější odpověď.

[![Rozhovor s Elizou](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Kliknutím na obrázek výše spustíte video o původním programu ELIZA

> Poznámka: Původní popis programu [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) vydaný v roce 1966 si můžete přečíst, pokud máte účet ACM. Případně si o Elize přečtěte na [Wikipedii](https://wikipedia.org/wiki/ELIZA)

## Cvičení – naprogramujte jednoduchého konverzačního bota

Konverzační bot, jako je Eliza, je program, který získává vstup od uživatele a zdánlivě mu rozumí a inteligentně odpovídá. Na rozdíl od Elizy nebude náš bot používat několik pravidel, která by vytvářela dojem inteligentního rozhovoru. Bude umět pouze jednu věc: udržovat konverzaci pomocí náhodných odpovědí, které se mohou hodit téměř do jakéhokoli jednoduchého rozhovoru.

### Plán

Postup při vytváření konverzačního bota:

1. Vypište pokyny, které uživateli vysvětlí, jak s botem komunikovat
2. Spusťte cyklus
   1. Přijímejte vstup od uživatele
   2. Pokud chce uživatel skončit, ukončete cyklus
   3. Zpracujte vstup od uživatele a určete odpověď (v tomto případě je odpovědí náhodná volba ze seznamu obecných možných odpovědí)
   4. Vypište odpověď
3. Vraťte se ke kroku 2

### Vytvoření bota

Pojďme bota vytvořit. Začneme definováním několika frází.

1. Vytvořte si tohoto bota v Pythonu s následujícími náhodnými odpověďmi:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Zde je ukázkový výstup, který vám poslouží jako vodítko (vstup uživatele je na řádcích začínajících `>`):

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

    Jedno z možných řešení úkolu je [zde](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Výzva

Vyberte si některou z výše uvedených částí „Zastavte se a zamyslete se“ a buď se ji pokuste naprogramovat, nebo napište řešení na papír pomocí pseudokódu.

V příští lekci se seznámíte s několika dalšími přístupy k syntaktické analýze přirozeného jazyka a ke strojovému učení.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Opakování a samostudium

Níže uvedené zdroje si můžete přečíst jako další studijní materiály.

### Zdroje

1. Schubert, Lenhart, „Computational Linguistics“, *Stanfordská encyklopedie filozofie* (jarní vydání 2020), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, „O WordNetu“. [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Zadání 

[Vyhledejte bota](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->