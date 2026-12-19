# Analýza sentimentu recenzí hotelů – zpracování dat

V této části použijete techniky z předchozích lekcí k průzkumné analýze velkého datového souboru. Jakmile dobře porozumíte užitečnosti jednotlivých sloupců, naučíte se: 

- jak odstranit nepotřebné sloupce
- jak vypočítat nová data na základě stávajících sloupců
- jak uložit výsledný datový soubor pro závěrečnou výzvu

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Úvod

Dosud jste se naučili, že textová data se od číselných typů dat značně liší. Text napsaný nebo pronesený člověkem lze analyzovat a hledat v něm vzory a četnosti, sentiment i význam. V této lekci se seznámíte se skutečným datovým souborem a skutečnou výzvou: **[515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** a zahrnuje licenci [CC0: Public Domain](https://creativecommons.org/publicdomain/zero/1.0/). Data byla získána z veřejně dostupných zdrojů na Booking.com. Tvůrcem datového souboru je Jiashen Liu.

### Příprava

Budete potřebovat:

* možnost spouštět notebooky .ipynb v Pythonu 3
* pandas
* NLTK, [který byste si měli nainstalovat lokálně](https://www.nltk.org/install.html)
* datový soubor dostupný na Kaggle [515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Po rozbalení má přibližně 230 MB. Stáhněte jej do kořenové `/data` složky těchto lekcí NLP.

## Průzkumná analýza dat

Předpokládá se, že v této výzvě vytváříte hotelového doporučovacího chatbota, který využívá analýzu sentimentu a hodnocení hostů. Datový soubor, se kterým budete pracovat, obsahuje recenze 1493 různých hotelů v 6 městech. 

Pomocí Pythonu, datového souboru hotelových recenzí a analýzy sentimentu NLTK můžete zjistit:

* Která slova a fráze se v recenzích používají nejčastěji?
* Odpovídají oficiální *štítky* popisující hotel hodnocením recenzí (například, zda jsou negativnější recenze konkrétního hotelu od  *rodin s malými dětmi* než od *samostatných cestovatelů*, což by mohlo naznačovat, že hotel je vhodnější pro *samostatné cestovatele*?)
* „Souhlasí“ skóre sentimentu NLTK s číselným hodnocením recenzenta hotelu?

#### Datový soubor

Prozkoumejme datový soubor, který jste stáhli a uložili lokálně. Otevřete soubor v editoru, například ve VS Code nebo třeba v Excelu.

Hlavičky v datovém souboru jsou následující:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Zde jsou seskupené způsobem, který by se mohl snadněji prozkoumávat: 
##### Sloupce hotelu

* `Hotel_Name`, `Hotel_Address`, `lat` (zeměpisná šířka), `lng` (zeměpisná délka)
  * Pomocí *lat* a *lng* byste mohli v Pythonu vykreslit mapu s polohami hotelů (a případně je barevně rozlišit podle negativních a pozitivních recenzí)
  * Hotel_Address nám zjevně příliš neprospívá a pravděpodobně jej nahradíme názvem země, aby se data snáze řadila a prohledávala

**Sloupce s metadaty hotelu**

* `Average_Score`
  * Podle tvůrce datového souboru tento sloupec obsahuje *průměrné hodnocení hotelu vypočítané na základě nejnovějšího komentáře za poslední rok*. Zdá se, že jde o neobvyklý způsob výpočtu hodnocení, ale tato data byla získána z webu, takže je zatím můžeme brát tak, jak jsou. 
  
  ✅ Dokážete na základě ostatních sloupců těchto dat vymyslet jiný způsob výpočtu průměrného hodnocení?

* `Total_Number_of_Reviews`
  * Celkový počet recenzí, které hotel obdržel – není jasné, (aniž bychom napsali nějaký kód,) zda se to vztahuje k recenzím v datovém souboru.
* `Additional_Number_of_Scoring`
  * To znamená, že bylo uděleno hodnocení recenze, ale recenzent nenapsal pozitivní ani negativní recenzi

**Sloupce recenzí**

- `Reviewer_Score`
  - Jde o číselnou hodnotu s nejvýše jedním desetinným místem v rozsahu od minimální hodnoty 2.5 do maximální hodnoty 10
  - Není vysvětleno, proč je nejnižší možné hodnocení 2.5
- `Negative_Review`
  - Pokud recenzent nic nenapsal, bude toto pole obsahovat hodnotu "**No Negative**"
  - Všimněte si, že recenzent může do sloupce negativní recenze napsat pozitivní recenzi (například „na tomto hotelu není nic špatného“)
- `Review_Total_Negative_Word_Counts`
  - Vyšší počet negativních slov znamená nižší hodnocení (bez kontroly sentimentu)
- `Positive_Review`
  - Pokud recenzent nic nenapsal, bude toto pole obsahovat hodnotu "**No Positive**"
  - Všimněte si, že recenzent může do sloupce pozitivní recenze napsat negativní recenzi (například „na tomto hotelu není vůbec nic dobrého“)
- `Review_Total_Positive_Word_Counts`
  - Vyšší počet pozitivních slov znamená vyšší hodnocení (bez kontroly sentimentu)
- `Review_Date` a `days_since_review`
  - Na recenzi lze použít ukazatel aktuálnosti nebo zastaralosti (starší recenze nemusí být tak přesné jako novější, protože se mohla změnit správa hotelu, mohlo dojít k rekonstrukci nebo mohl být přidán bazén apod.)
- `Tags`
  - Jde o stručné popisy, které si recenzent může vybrat, aby popsal typ hosta, kterým byl (například samostatný cestovatel nebo rodina), typ pokoje, ve kterém bydlel, délku pobytu a způsob odeslání recenze. 
  - Použití těchto štítků je bohužel problematické. Jejich užitečnost rozebírá níže uvedená část.

**Sloupce recenzenta**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - To by mohl být jeden z faktorů doporučovacího modelu. Mohli byste například zjistit, zda recenzenti s mnoha stovkami recenzí častěji píší negativní než pozitivní hodnocení. Recenzent konkrétní recenze však není označen jedinečným kódem, a proto jej nelze propojit se skupinou recenzí. Existuje 30 recenzentů se 100 nebo více recenzemi, ale není jasné, jak by to mohlo doporučovacímu modelu pomoci.
- `Reviewer_Nationality`
  - Někteří lidé si mohou myslet, že některé národnosti častěji píší pozitivní nebo negativní recenze kvůli národnostním sklonům. Dávejte pozor, abyste do svých modelů nezapracovali takovéto nepodložené představy. Jde o národnostní (a někdy i rasové) stereotypy a každý recenzent je jednotlivec, který napsal recenzi na základě své vlastní zkušenosti. Jeho pohled mohlo ovlivnit mnoho faktorů, například předchozí pobyty v hotelech, délka cesty nebo osobní povaha. Tvrzení, že důvodem uděleného hodnocení byla jeho národnost, se obhajuje jen těžko.

##### Příklady

| Průměrné hodnocení | Celkový počet recenzí | Hodnocení recenzenta | Negativní <br />recenze                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pozitivní recenze                 | Štítky                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Momentálně nejde o hotel, ale o staveniště. Už od časného rána a celý den mě při odpočinku po dlouhé cestě a práci na pokoji terorizoval nepřijatelný hluk ze stavebních prací. V sousedních pokojích se celý den pracovalo, například s pneumatickými kladivy. Požádal jsem o výměnu pokoje, ale žádný tichý pokoj nebyl k dispozici. Aby toho nebylo málo, naúčtovali mi příliš vysokou částku. Večer jsem se odhlásil, protože jsem musel odjet velmi brzy kvůli letu, a dostal jsem odpovídající účet. O den později mi hotel bez mého souhlasu naúčtoval další částku, která přesahovala cenu rezervace. Je to hrozné místo. Netrestejte se tím, že si ho zarezervujete. | Nic. Hrozné místo. Vyhněte se mu. | Služební cesta                                Pár Standardní dvoulůžkový pokoj  Pobyt na 2 noci |

Jak vidíte, tento host neměl v hotelu příjemný pobyt. Hotel má dobré průměrné hodnocení 7.8 a 1945 recenzí, ale tento recenzent mu dal 2.5 a napsal 115 slov o tom, jak negativní jeho pobyt byl. Kdyby do sloupce Positive_Review nenapsal vůbec nic, mohli byste usoudit, že na pobytu nebylo nic pozitivního, ale místo toho napsal 7 slov na varování. Kdybychom pouze počítali slova, místo abychom brali v úvahu jejich význam nebo sentiment, mohli bychom záměr recenzenta zkreslit. Zvláštní je, že jeho hodnocení 2.5 nedává smysl: pokud byl pobyt v hotelu tak špatný, proč vůbec udělit nějaké body? Při bližším prozkoumání datového souboru zjistíte, že nejnižší možné hodnocení je 2.5, nikoli 0. Nejvyšší možné hodnocení je 10.

##### Štítky

Jak už bylo zmíněno, na první pohled dává použití `Tags` ke kategorizaci dat smysl. Tyto štítky bohužel nejsou standardizované, což znamená, že u jednoho hotelu mohou být možnosti *jednolůžkový pokoj*, *pokoj se dvěma samostatnými lůžky*, a *dvoulůžkový pokoj*, zatímco u dalšího hotelu jde o *deluxe jednolůžkový pokoj*, *klasický pokoj s manželskou postelí Queen*, a *executive pokoj s postelí King*. Může jít o stejné věci, ale možností je tolik, že se nabízí volba:

1. Pokusit se převést všechny výrazy na jediný standard. To je velmi obtížné, protože v každém případě není jasné, jak by převod měl probíhat (například *klasický jednolůžkový pokoj* se mapuje na *jednolůžkový pokoj* ale *pokoj Superior s postelí Queen a výhledem do zahrady ve vnitrobloku nebo na město* se mapuje mnohem hůře)

1. Můžeme zvolit přístup NLP a měřit četnost určitých výrazů, například *samostatný cestovatel*, *služební cestující*, nebo *rodina s malými dětmi* a zohlednit je u každého hotelu v doporučení  

Štítky obvykle tvoří (ale ne vždy) jediné pole obsahující seznam 5 až 6 hodnot oddělených čárkami, které odpovídají položkám *Typ cesty*, *Typ hostů*, *Typ pokoje*, *Počet nocí*, a *Typ zařízení, ze kterého byla recenze odeslána*. Protože však někteří recenzenti nevyplní všechna pole (a některé nechají prázdné), hodnoty nejsou vždy ve stejném pořadí.

Jako příklad si vezměme položku *Typ skupiny*. V tomto poli je v `Tags` sloupci 1025 jedinečných možností a bohužel jen některé z nich označují skupinu (některé označují například typ pokoje). Pokud vyfiltrujete jen ty, které zmiňují rodinu, výsledky obsahují mnoho položek *rodinný pokoj* typu. Pokud zahrnete výraz *s*, tedy započítáte hodnoty *Rodina s* , výsledky jsou lepší: více než 80 000 z 515 000 výsledků obsahuje frázi „Rodina s malými dětmi“ nebo „Rodina s většími dětmi“.

To znamená, že sloupec se štítky pro nás není úplně zbytečný, ale jeho využití bude vyžadovat určitou práci.

##### Průměrné hodnocení hotelu

V datovém souboru je řada zvláštností či nesrovnalostí, které nedokážu vysvětlit. Uvádím je zde, abyste o nich věděli při vytváření svých modelů. Pokud na to přijdete, dejte nám prosím vědět v diskusní části!

Datový soubor obsahuje následující sloupce týkající se průměrného hodnocení a počtu recenzí: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotel s největším počtem recenzí v tomto datovém souboru je *Britannia International Hotel Canary Wharf* s 4789 recenzemi z celkových 515 000. Když se ale podíváme na hodnotu `Total_Number_of_Reviews` tohoto hotelu, je to 9086. Mohli byste usoudit, že existuje mnoho hodnocení bez recenzí, takže bychom možná měli přičíst hodnotu sloupce `Additional_Number_of_Scoring` . Ta činí 2682, a když ji přičteme k 4789, dostaneme 7471, což je stále o 1615 méně než `Total_Number_of_Reviews`. 

Když se podíváte na sloupce `Average_Score` , mohli byste usoudit, že jde o průměr recenzí v datovém souboru, ale popis na Kaggle zní "*Průměrné hodnocení hotelu vypočítané na základě nejnovějšího komentáře za poslední rok*". To nevypadá příliš užitečně, ale můžeme vypočítat vlastní průměr na základě hodnocení recenzí v datovém souboru. U stejného hotelu je například uvedeno průměrné hodnocení 7.1, ale vypočítané hodnocení (průměrné hodnocení recenzentů *v* datovém souboru) je 6.8. Je to blízko, ale nejde o stejnou hodnotu a můžeme pouze hádat, že hodnocení uvedená v `Additional_Number_of_Scoring` recenzích zvýšila průměr na 7.1. Bohužel bez možnosti toto tvrzení ověřit či dokázat je obtížné těmto hodnotám důvěřovat nebo je používat `Average_Score`, `Additional_Number_of_Scoring` a `Total_Number_of_Reviews` pokud jsou založené na datech, která nemáme, nebo se na ně odkazují.

Situaci ještě komplikuje fakt, že hotel s druhým nejvyšším počtem recenzí má vypočítané průměrné hodnocení 8.12 a hodnota v datovém souboru `Average_Score` je 8.1. Je tato správná hodnota náhoda, nebo jde u prvního hotelu o nesrovnalost? 

Pokud připustíme možnost, že tyto hotely jsou odlehlými hodnotami a že se většina hodnot možná shoduje (ale některé se z nějakého důvodu neshodují) napíšeme v další části krátký program, který prozkoumá hodnoty v datovém souboru a určí, jak je správně používat (nebo nepoužívat) tyto hodnoty.

> 🚨 Upozornění
>
> Při práci s tímto datasetem budete psát kód, který z textu něco vypočítá, aniž byste ho museli sami číst nebo analyzovat. To je podstata NLP: interpretovat význam nebo sentiment, aniž by to musel dělat člověk. Je však možné, že si některé negativní recenze přečtete. Doporučuji vám to nedělat, protože nemusíte. Některé jsou hloupé nebo obsahují irelevantní negativní hodnocení hotelu, například „Počasí nebylo nic moc“ — něco, co hotel, ani kdokoli jiný, nemůže ovlivnit. Některé recenze ale mají i svou temnou stránku. Negativní recenze jsou někdy rasistické, sexistické nebo diskriminující vůči starším lidem. To je politováníhodné, ale u datasetu získaného z veřejného webu se to dá očekávat. Někteří recenzenti píší recenze, které vám mohou připadat nevkusné, nepříjemné nebo znepokojivé. Lepší je nechat kód změřit sentiment, než si je sami číst a rozrušit se. To neznamená, že takové věci píše většina recenzentů, ale i tak se vyskytují. 

## Cvičení – Průzkum dat
### Načtení dat

Dost bylo vizuálního zkoumání dat, teď napíšete nějaký kód a zjistíte odpovědi! V této části se používá knihovna pandas. Nejdříve se musíte ujistit, že umíte načíst a přečíst data CSV. Knihovna pandas nabízí rychlé načítání CSV a výsledek se uloží do datového rámce, stejně jako v předchozích lekcích. Načítaný soubor CSV obsahuje přes půl milionu řádků, ale pouze 17 sloupců. Pandas nabízí spoustu výkonných způsobů práce s datovým rámcem, včetně možnosti provádět operace s každým řádkem. 

Od této chvíle budou v lekci uvedeny úryvky kódu, jejich vysvětlení a diskuse o tom, co výsledky znamenají. Pro svůj kód použijte přiložený _notebook.ipynb_ .

Začněme načtením datového souboru, který budete používat:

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

Teď, když jsou data načtená, můžeme s nimi provádět různé operace. Pro další část ponechte tento kód na začátku svého programu.

## Prozkoumání dat

V tomto případě jsou data již *vyčištěná*, to znamená, že jsou připravena k práci a neobsahují znaky v jiných jazycích, které by mohly zmást algoritmy očekávající pouze anglické znaky. 

✅ Možná budete muset pracovat s daty, která před použitím technik NLP vyžadují úvodní zpracování a formátování, tentokrát to ale není třeba. Jak byste postupovali, kdybyste museli zpracovávat znaky jiných jazyků?

Věnujte chvíli tomu, abyste se ujistili, že po načtení dat je dokážete prozkoumat pomocí kódu. Je velmi snadné zaměřit se na sloupce `Negative_Review` a `Positive_Review` . Jsou vyplněné přirozeným textem, který mají vaše algoritmy NLP zpracovat. Ale pozor! Než se pustíte do NLP a analýzy sentimentu, měli byste podle níže uvedeného kódu ověřit, zda hodnoty uvedené v datasetu odpovídají hodnotám, které vypočítáte pomocí pandas.

## Operace s datovým rámcem

Prvním úkolem v této lekci je ověřit, zda jsou následující tvrzení správná. Napište kód, který prozkoumá datový rámec (aniž byste ho měnili).

> Stejně jako u mnoha programátorských úkolů existuje několik způsobů, jak je splnit. Dobrou radou je zvolit ten nejjednodušší a nejsrozumitelnější, zvlášť pokud se vám kód bude v budoucnu lépe chápat, až se k němu vrátíte. Datové rámce mají rozsáhlé API, které často nabízí efektivní způsob, jak dosáhnout požadovaného výsledku.

Považujte následující otázky za programátorské úkoly a zkuste na ně odpovědět, aniž byste se podívali na řešení. 

1. Vypište *tvar* právě načteného datového rámce (tvar udává počet řádků a sloupců)
2. Vypočítejte četnost národností recenzentů:
   1. Kolik různých hodnot obsahuje sloupec `Reviewer_Nationality` a jaké to jsou?
   2. Která národnost recenzentů se v datasetu vyskytuje nejčastěji (vypište zemi a počet recenzí)?
   3. Kterých dalších 10 národností se vyskytuje nejčastěji a jaká je jejich četnost?
3. Který hotel měl nejvíce recenzí od recenzentů z každé z 10 nejčastějších národností?
4. Kolik recenzí připadá na jednotlivé hotely (četnost hotelu) v datasetu?
5. Ačkoli je v datasetu pro každý hotel k dispozici sloupec `Average_Score` s jeho skóre, můžete také vypočítat průměrné skóre (jako průměr všech skóre recenzentů v datasetu pro každý hotel). Přidejte do datového rámce nový sloupec s názvem `Calc_Average_Score` obsahující vypočítaný průměr. 
6. Mají některé hotely stejné (zaokrouhlené na jedno desetinné místo) `Average_Score` ? `Calc_Average_Score`?
   1. Zkuste napsat funkci v Pythonu, která jako argument přijímá řadu (řádek) a porovnává hodnoty. Pokud se neshodují, vypíše zprávu. Poté použijte metodu `.apply()` ke zpracování každého řádku pomocí této funkce.
7. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Negative_Review` jsou „No Negative“ 
8. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Positive_Review` jsou „No Positive“
9. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Positive_Review` jsou „No Positive“ **a** `Negative_Review` hodnoty ve sloupci jsou „No Negative“
### Řešení kódu

1. Vypište *tvar* právě načteného datového rámce (tvar udává počet řádků a sloupců)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Vypočítejte četnost národností recenzentů:

   1. Kolik různých hodnot obsahuje sloupec `Reviewer_Nationality` a jaké to jsou?
   2. Která národnost recenzentů se v datasetu vyskytuje nejčastěji (vypište zemi a počet recenzí)?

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

   3. Kterých dalších 10 národností se vyskytuje nejčastěji a jaká je jejich četnost?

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

3. Který hotel měl nejvíce recenzí od recenzentů z každé z 10 nejčastějších národností?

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

4. Kolik recenzí připadá na jednotlivé hotely (četnost hotelu) v datasetu?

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
   
   Možná jste si všimli, že počet *započítaný v datasetu* neodpovídá hodnotě v `Total_Number_of_Reviews`. Není jasné, zda tato hodnota v datasetu představuje celkový počet recenzí hotelu, z nichž se nepodařilo všechny získat, nebo zda jde o výsledek jiného výpočtu. `Total_Number_of_Reviews` Kvůli této nejasnosti se v modelu nepoužívá.

5. Ačkoli je v datasetu pro každý hotel k dispozici sloupec `Average_Score` s jeho skóre, můžete také vypočítat průměrné skóre (jako průměr všech skóre recenzentů v datasetu pro každý hotel). Přidejte do datového rámce nový sloupec s názvem `Calc_Average_Score` obsahující vypočítaný průměr. Vypište sloupce `Hotel_Name`, `Average_Score`a `Calc_Average_Score`.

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

   Možná vás také zajímá `Average_Score` a důvod, proč se někdy liší od vypočítaného průměrného skóre. Nemůžeme vědět, proč se některé hodnoty shodují, zatímco jiné se liší, proto je v tomto případě nejbezpečnější použít skóre recenzí, která máme, a průměr si vypočítat sami. Rozdíly jsou obvykle velmi malé. Zde jsou hotely s největší odchylkou mezi průměrem v datasetu a vypočítaným průměrem:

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

   Protože pouze jeden hotel má rozdíl ve skóre větší než 1, můžeme tento rozdíl pravděpodobně ignorovat a použít vypočítané průměrné skóre.

6. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Negative_Review` jsou „No Negative“ 

7. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Positive_Review` jsou „No Positive“

8. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Positive_Review` jsou „No Positive“ **a** `Negative_Review` hodnoty ve sloupci jsou „No Negative“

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

## Jiný způsob

Další způsob, jak počítat položky bez lambd a počítat řádky pomocí součtu:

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

   Možná jste si všimli, že 127 řádků obsahuje ve sloupcích hodnoty „No Negative“ i „No Positive“ `Negative_Review` a `Positive_Review` . To znamená, že recenzent udělil hotelu číselné skóre, ale nenapsal kladnou ani zápornou recenzi. Naštěstí jde o malý počet řádků (127 z 515738, tedy 0,02 %), takže to pravděpodobně nijak neovlivní náš model ani výsledky. Možná jste však nečekali, že dataset recenzí bude obsahovat řádky bez recenzí, proto stojí za to data prozkoumat a takové řádky najít.

Teď, když jste dataset prozkoumali, budete v další lekci data filtrovat a přidáte analýzu sentimentu.

---
## 🚀Výzva

Tato lekce ukazuje, stejně jako ty předchozí, jak zásadní je porozumět svým datům a jejich úskalím, než s nimi začnete pracovat. Zejména textová data je třeba pečlivě prozkoumat. Projděte si různé datasety s velkým množstvím textu a zjistěte, zda v nich najdete oblasti, které by mohly do modelu vnést zkreslení nebo ovlivnit jeho analýzu sentimentu. 

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Opakování a samostudium

Projděte si [tuto studijní cestu o NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) a seznamte se s nástroji, které můžete vyzkoušet při tvorbě modelů pracujících s řečí a velkým množstvím textu.

## Úkol 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->