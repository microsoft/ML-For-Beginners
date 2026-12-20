# Úvod do zpracování přirozeného jazyka

Tato lekce se věnuje stručné historii a důležitým konceptům *zpracování přirozeného jazyka*, podoboru *výpočetní lingvistiky*.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Úvod

Zpracování přirozeného jazyka, běžně označované zkratkou NLP, je jednou z nejznámějších oblastí, v nichž se strojové učení uplatnilo a používá v produkčním softwaru.

✅ Napadá vás nějaký software, který používáte každý den a který pravděpodobně obsahuje prvky zpracování přirozeného jazyka? A co vaše textové editory nebo mobilní aplikace, které pravidelně používáte?

Dozvíte se o:

- **Jazycích**. Jak se jazyky vyvíjely a jaké byly hlavní oblasti jejich studia.
- **Definicích a konceptech**. Dozvíte se také definice a koncepty týkající se toho, jak počítače zpracovávají text, včetně syntaktické analýzy, gramatiky a určování podstatných jmen a sloves. V této lekci jsou také programovací úkoly a představíme několik důležitých konceptů, které se naučíte programovat v dalších lekcích.

## Výpočetní lingvistika

Výpočetní lingvistika je oblast výzkumu a vývoje, která se rozvíjí již mnoho desetiletí a zkoumá, jak mohou počítače pracovat s jazyky, a dokonce jim rozumět, překládat je a komunikovat v nich. Zpracování přirozeného jazyka (ZPJ) je příbuzný obor zaměřený na to, jak mohou počítače zpracovávat „přirozené“, tedy lidské jazyky.

### Příklad – diktování do telefonu

Pokud jste někdy diktovali do telefonu místo psaní nebo položili otázku virtuálnímu asistentovi, vaše řeč se převedla na text a poté zpracovala nebo *syntakticky analyzovala* podle jazyka, kterým jste mluvili. Rozpoznaná klíčová slova se pak převedla do formátu, kterému telefon nebo asistent rozuměl a podle kterého mohl jednat.

![porozumění](../../../../translated_images/cs/comprehension.619708fc5959b0f6.webp)
> Skutečné jazykové porozumění je obtížné! Obrázek od [Jen Looper](https://twitter.com/jenlooper)

### Jak tato technologie funguje?

Je to možné díky tomu, že někdo napsal počítačový program, který to dokáže. Před několika desetiletími někteří autoři sci-fi předpovídali, že lidé budou s počítači většinou mluvit a počítače vždy přesně pochopí, co mají na mysli. Ukázalo se však, že jde o obtížnější problém, než si mnozí představovali. Ačkoli mu dnes rozumíme mnohem lépe, při snaze dosáhnout „dokonalého“ zpracování přirozeného jazyka stále narážíme na značné překážky, pokud jde o pochopení významu věty. Obzvlášť obtížné je porozumět humoru nebo rozpoznat emoce, například sarkasmus ve větě.

Možná si teď vzpomínáte na hodiny ve škole, kde učitel probíral větné členy a slovní druhy. V některých zemích se žáci učí gramatiku a lingvistiku jako samostatný předmět, v mnoha zemích jsou však tato témata součástí výuky jazyka: buď vašeho mateřského jazyka na základní škole (při výuce čtení a psaní) a případně druhého jazyka na druhém stupni nebo na střední škole. Nedělejte si starosti, pokud nedokážete snadno rozlišit podstatná jména od sloves nebo příslovce od přídavných jmen!

Pokud máte potíže s rozlišením mezi *prostým přítomným časem* a *přítomným průběhovým časem*, nejste sami. Pro mnoho lidí, dokonce i pro rodilé mluvčí, je to náročné. Dobrou zprávou je, že počítače umějí velmi dobře uplatňovat formální pravidla a naučíte se psát kód, který dokáže větu *syntakticky analyzovat* stejně jako člověk. Větší výzvou, kterou se budeme zabývat později, je porozumění *významu*, a *sentimentu*, věty.

## Předpoklady

Hlavním předpokladem pro tuto lekci je schopnost číst a rozumět jazyku, ve kterém je napsaná. Nemusíte řešit žádné matematické úlohy ani rovnice. Původní autor sice lekci napsal anglicky, ale byla přeložena i do dalších jazyků, takže možná čtete překlad. Najdete tu příklady, v nichž se používá několik různých jazyků (pro porovnání gramatických pravidel jednotlivých jazyků). Tyto příklady *nejsou* přeložené, ale vysvětlující text ano, takže by měl být jejich význam jasný.

V programovacích úkolech budete používat Python a příklady jsou napsané pro Python 3.8.

V této části budete potřebovat a používat:

- **Znalost Pythonu 3**.  Znalost programování v Pythonu 3; v této lekci se používá vstup, cykly, čtení souborů a pole.
- **Visual Studio Code + rozšíření**. Budeme používat Visual Studio Code a jeho rozšíření pro Python. Můžete také použít libovolné vývojové prostředí pro Python.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) je zjednodušená knihovna pro zpracování textu v Pythonu. Při instalaci do svého systému postupujte podle pokynů na webu TextBlob (a nainstalujte také korpusy, jak je ukázáno níže):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tip: Python můžete spouštět přímo v prostředí VS Code. Další informace najdete v [dokumentaci](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Komunikace se stroji

Snaha naučit počítače rozumět lidskému jazyku trvá už desetiletí a jedním z prvních vědců, kteří se zabývali zpracováním přirozeného jazyka, byl *Alan Turing*.

### Turingův test

Když Turing v 50. letech 20. století zkoumal *umělou inteligenci* uvažoval, zda by bylo možné podrobit člověka a počítač konverzačnímu testu (prostřednictvím psané komunikace) při němž by člověk v rozhovoru nevěděl, zda komunikuje s jiným člověkem, nebo s počítačem.

Pokud by člověk po určité době rozhovoru nedokázal poznat, zda odpovědi pocházejí od počítače, mohl by se počítač považovat za *myslící*?

### Inspirace – „hra na imitaci“

Nápad vycházel z párty hry nazvané *Hra na imitaci* v níž je tazatel sám v místnosti a má za úkol určit, která ze dvou osob (v jiné místnosti) je muž a která žena. Tazatel může posílat lístky s otázkami a musí se pokusit vymyslet takové otázky, aby písemné odpovědi odhalily pohlaví neznámé osoby. Hráči v druhé místnosti se samozřejmě snaží tazatele oklamat: odpovídají tak, aby ho uvedli v omyl nebo zmátli, a přitom působili, jako by odpovídali poctivě.

### Vývoj Elizy

V 60. letech 20. století vyvinul vědec z MIT jménem *Joseph Weizenbaum* program [*Elizu*](https://wikipedia.org/wiki/ELIZA), počítačovou „terapeutku“, která kladla člověku otázky a budila dojem, že jeho odpovědím rozumí. Eliza však dokázala pouze syntakticky analyzovat větu a rozpoznat určité gramatické konstrukce a klíčová slova, aby mohla vytvořit přijatelnou odpověď; nedalo se říct, že by větě skutečně *rozuměla* . Pokud Eliza dostala větu ve tvaru "**Jsem** <u>smutný</u>“ mohla ve větě přeskládat a nahradit slova a vytvořit odpověď „Jak dlouho už jste **byl** <u>smutný</u>". 

“. Vypadalo to, jako by Eliza výroku rozuměla a pokládala navazující otázku, ve skutečnosti však jen změnila slovesný čas a přidala několik slov. Pokud Eliza nedokázala rozpoznat klíčové slovo, na které měla připravenou odpověď, místo toho odpověděla náhodně něčím, co se hodilo k mnoha různým výrokům. Elizu bylo snadné oklamat. Například pokud uživatel napsal "**Jste** na <u>jízdním kole</u>“, mohla odpovědět „Jak dlouho už **jsem byl** na <u>jízdním kole</u>?“, místo aby poskytla smysluplnější odpověď.

[![Rozhovor s Elizou](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Kliknutím na obrázek výše spustíte video o původním programu ELIZA

> Poznámka: Původní popis programu [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) vydaný v roce 1966, si můžete přečíst, pokud máte účet ACM. Případně si můžete přečíst informace o Elize na [Wikipedii](https://wikipedia.org/wiki/ELIZA)

## Cvičení – naprogramujte jednoduchého konverzačního bota

Konverzační bot, jako je Eliza, je program, který získává vstupy od uživatele a zdánlivě jim rozumí a inteligentně na ně odpovídá. Na rozdíl od Elizy nebude mít náš bot sadu pravidel, díky nimž by působil, jako že vede inteligentní rozhovor. Bude umět pouze jednu věc: udržovat konverzaci pomocí náhodných odpovědí, které se mohou hodit téměř do jakéhokoli jednoduchého rozhovoru.

### Plán

Při vytváření konverzačního bota postupujte takto:

1. Vypište pokyny, které uživateli poradí, jak s botem komunikovat
2. Spusťte cyklus
   1. Přijměte vstup od uživatele
   2. Pokud chce uživatel skončit, ukončete program
   3. Zpracujte vstup od uživatele a určete odpověď (v tomto případě bude odpovědí náhodně vybraná možnost ze seznamu obecných odpovědí)
   4. Vypište odpověď
3. Vraťte se ke kroku 2

### Vytvoření bota

Teď si bota vytvoříme. Začneme definováním několika frází.

1. Vytvořte si tohoto bota sami v Pythonu s následujícími náhodnými odpověďmi:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Pro představu se podívejte na tento ukázkový výstup (vstup uživatele je na řádcích začínajících na `>`):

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

    Jedním z možných řešení úkolu je [zde](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Výzva

Vyberte si jeden z výše uvedených prvků „Zastavte se a zamyslete se“ a buď ho zkuste naprogramovat, nebo řešení napište na papír pomocí pseudokódu.

V příští lekci se seznámíte s několika dalšími přístupy k syntaktické analýze přirozeného jazyka a strojovému učení.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Opakování a samostudium

Pro další čtení se podívejte na níže uvedené odkazy.

### Odkazy

1. Schubert, Lenhart, „Computational Linguistics“, *Stanfordská encyklopedie filozofie* (jarní vydání 2020), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, „O projektu WordNet.“ [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Zadání 

[Vyhledejte bota](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->