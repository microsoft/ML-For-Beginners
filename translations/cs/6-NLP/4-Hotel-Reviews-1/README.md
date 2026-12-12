# Analýza sentimentu recenzí hotelů – zpracování dat

V této části použijete postupy z předchozích lekcí k průzkumné analýze velkého souboru dat. Až dobře porozumíte užitečnosti jednotlivých sloupců, naučíte se: 

- jak odstranit nepotřebné sloupce
- jak vypočítat nová data na základě stávajících sloupců
- jak uložit výsledný soubor dat pro použití v závěrečné výzvě

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Úvod

Dosud jste se naučili, že textová data se od číselných typů dat značně liší. Text napsaný nebo pronesený člověkem lze analyzovat a hledat v něm vzorce a četnosti, sentiment i význam. V této lekci se seznámíte se skutečným souborem dat a skutečnou výzvou: **[515 tisíc recenzí hotelů v Evropě](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** a je k dispozici pod licencí [CC0: volné dílo](https://creativecommons.org/publicdomain/zero/1.0/). Data byla získána z veřejných zdrojů na Booking.com. Autorem souboru dat je Jiashen Liu.

### Příprava

Budete potřebovat:

* možnost spouštět notebooky .ipynb v Pythonu 3
* pandas
* NLTK, [který si nainstalujte lokálně](https://www.nltk.org/install.html)
* soubor dat dostupný na Kaggle [515 tisíc recenzí hotelů v Evropě](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Po rozbalení má přibližně 230 MB. Stáhněte jej do kořenové `/data` složky této série lekcí o NLP.

## Průzkumná analýza dat

Předpokládá se, že v této výzvě vytváříte hotelového doporučovacího robota využívajícího analýzu sentimentu a hodnocení hostů. Soubor dat, se kterým budete pracovat, obsahuje recenze 1493 různých hotelů v 6 městech. 

Pomocí Pythonu, souboru dat s recenzemi hotelů a analýzy sentimentu v NLTK můžete zjistit:

* Jaká slova a fráze se v recenzích používají nejčastěji?
* Odpovídají oficiální *štítky* popisující hotel hodnocení recenzí (například zda jsou negativnější recenze konkrétního hotelu od  *rodin s malými dětmi* než od *osamělých cestovatelů*, což by mohlo naznačovat, že je vhodnější pro *osamělé cestovatele*?)
* „Souhlasí“ skóre sentimentu NLTK s číselným hodnocením recenzenta hotelu?

#### Soubor dat

Prozkoumejme soubor dat, který jste stáhli a uložili lokálně. Otevřete jej v editoru, jako je VS Code, nebo třeba v Excelu.

Záhlaví v souboru dat jsou následující:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, štítky, days_since_review, zeměpisná šířka, zeměpisná délka*

Zde jsou seskupena způsobem, který by mohl usnadnit jejich prohlížení: 
##### Sloupce týkající se hotelů

* `Hotel_Name`, `Hotel_Address`, `lat` (zeměpisná šířka), `lng` (zeměpisná délka)
  * Pomocí *lat* a *lng* byste mohli v Pythonu vykreslit mapu s polohami hotelů (případně barevně rozlišenými podle negativních a pozitivních recenzí)
  * Hotel_Address nám zjevně příliš nepomáhá, a nejspíš ji nahradíme údajem o zemi, který usnadní řazení a vyhledávání

**Sloupce s metadaty hotelů**

* `Average_Score`
  * Podle autora souboru dat tento sloupec obsahuje *průměrné hodnocení hotelu vypočítané na základě nejnovějšího komentáře za poslední rok*. Takový způsob výpočtu hodnocení je neobvyklý, ale jde o data získaná z webu, takže je zatím můžeme přijmout tak, jak jsou. 
  
  ✅ Dokážete na základě ostatních sloupců v těchto datech vymyslet jiný způsob výpočtu průměrného hodnocení?

* `Total_Number_of_Reviews`
  * Celkový počet recenzí, které hotel obdržel – není jasné, (aniž bychom napsali nějaký kód,) zda se to týká recenzí v tomto souboru dat.
* `Additional_Number_of_Scoring`
  * To znamená, že bylo uděleno hodnocení, ale recenzent nenapsal pozitivní ani negativní recenzi

**Sloupce s recenzemi**

- `Reviewer_Score`
  - Jde o číselnou hodnotu s nejvýše jedním desetinným místem, v rozmezí od minimální hodnoty 2,5 do maximální hodnoty 10
  - Není vysvětleno, proč je nejnižším možným hodnocením 2,5
- `Negative_Review`
  - Pokud recenzent nic nenapsal, bude toto pole obsahovat "**Žádné negativní**"
  - Všimněte si, že recenzent může do sloupce negativní recenze napsat pozitivní recenzi (například „na tomto hotelu není nic špatného“)
- `Review_Total_Negative_Word_Counts`
  - Vyšší počet negativních slov znamená nižší hodnocení (pokud neověříme sentiment)
- `Positive_Review`
  - Pokud recenzent nic nenapsal, bude toto pole obsahovat "**Žádné pozitivní**"
  - Všimněte si, že recenzent může do sloupce pozitivní recenze napsat negativní recenzi (například „na tomto hotelu není vůbec nic dobrého“)
- `Review_Total_Positive_Word_Counts`
  - Vyšší počet pozitivních slov znamená vyšší hodnocení (pokud neověříme sentiment)
- `Review_Date` a `days_since_review`
  - U recenze by se mohla použít míra aktuálnosti nebo zastaralosti (starší recenze nemusejí být tak přesné jako novější, protože se změnilo vedení hotelu, proběhla rekonstrukce nebo přibyl bazén apod.)
- `Tags`
  - Jde o stručné popisy, které si recenzent může vybrat, aby uvedl, jakým typem hosta byl (například zda cestoval sám nebo s rodinou), jaký měl pokoj, jak dlouho se zdržel a jakým způsobem recenzi odeslal. 
  - Používání těchto štítků je bohužel problematické. Jejich užitečnost rozebírá následující část.

**Sloupce týkající se recenzentů**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - To by mohlo být jedním z faktorů v doporučovacím modelu. Například byste mohli zjistit, zda recenzenti s mnoha stovkami recenzí častěji píší negativní než pozitivní hodnocení. Recenzent konkrétní recenze však není označen jedinečným kódem, a proto jej nelze propojit se souborem jeho recenzí. Třicet recenzentů napsalo alespoň 100 recenzí, ale těžko říct, jak by to mohlo doporučovacímu modelu pomoci.
- `Reviewer_Nationality`
  - Někteří lidé se mohou domnívat, že některé národnosti častěji píší pozitivní nebo negativní recenze kvůli sklonům daným národností. Při začleňování takových nepodložených představ do modelů buďte opatrní. Jde o národní (a někdy rasové) stereotypy a každý recenzent je jednotlivec, který napsal recenzi na základě své zkušenosti. Tu mohlo ovlivnit mnoho faktorů, například předchozí pobyty v hotelech, vzdálenost, kterou urazil, nebo jeho osobní povaha. Je těžké obhájit tvrzení, že důvodem hodnocení byla jeho národnost.

##### Příklady

| Průměrné hodnocení | Celkový počet recenzí | Hodnocení recenzenta | Negativní <br />recenze                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pozitivní recenze                 | Štítky                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | V současnosti to není hotel, ale staveniště. Od časného rána a celý den mě při odpočinku po dlouhé cestě terorizoval nepřijatelný stavební hluk. Pracovalo se celý den, například se sbíječkami v sousedních pokojích. Požádal jsem o změnu pokoje, ale žádný tichý nebyl k dispozici. Aby toho nebylo málo, naúčtovali mi příliš vysokou cenu. Odhlásil jsem se večer, protože jsem musel odjet velmi brzy ráno na let, a dostal jsem odpovídající účet. O den později mi hotel bez mého souhlasu naúčtoval další částku převyšující cenu rezervace. Je to hrozné místo. Netrestejte se tím, že si ho rezervujete. | Nic. Hrozné místo. Držte se dál. | Služební cesta                                Pár Standardní dvoulůžkový pokoj  Pobyt na 2 noci |

Jak vidíte, tento host si pobyt v hotelu neužil. Průměrné hodnocení hotelu je dobrých 7,8 a má 1945 recenzí, ale tento recenzent mu udělil 2,5 a napsal 115 slov o tom, jak špatný jeho pobyt byl. Kdyby do sloupce Positive_Review nenapsal vůbec nic, mohli byste usoudit, že na pobytu nebylo nic pozitivního. Napsal však 7 varovných slov. Kdybychom pouze počítali slova, místo abychom zohlednili jejich význam či sentiment, mohli bychom si záměr recenzenta vyložit zkresleně. Je zvláštní, že jeho hodnocení 2,5 je matoucí: pokud byl pobyt v hotelu tak špatný, proč mu vůbec udělit nějaké body? Při podrobnějším zkoumání souboru dat zjistíte, že nejnižší možné hodnocení je 2,5, nikoli 0. Nejvyšší možné hodnocení je 10.

##### Štítky

Jak už bylo zmíněno, na první pohled dává použití `Tags` ke kategorizaci dat smysl. Tyto štítky bohužel nejsou standardizované, takže se v jednom hotelu mohou používat možnosti *Jednolůžkový pokoj*, *Pokoj se dvěma lůžky*, a *Dvoulůžkový pokoj*, zatímco v dalším hotelu to mohou být *Jednolůžkový pokoj Deluxe*, *Pokoj Classic Queen*, a *Pokoj Executive King*. Může jít o stejné typy pokojů, ale variant je tolik, že se nabízí následující volby:

1. Pokusit se převést všechny výrazy na jednotný standard. To je velmi obtížné, protože není jasné, jak by se měl převod v jednotlivých případech provést. (např. *klasický jednolůžkový pokoj* se převede na *jednolůžkový pokoj* ale *pokoj Superior Queen s výhledem do zahrady ve vnitrobloku nebo na město* se převádí mnohem obtížněji)

1. Můžeme použít přístup NLP a měřit četnost určitých výrazů, například *Samostatně*, *Služební cestující*, nebo *Rodina s malými dětmi* ve vztahu ke každému hotelu a zohlednit je při tvorbě doporučení  

Štítky obvykle (ale ne vždy) tvoří jedno pole se seznamem 5 až 6 hodnot oddělených čárkami, které odpovídají položkám *Typ cesty*, *Typ hostů*, *Typ pokoje*, *Počet nocí*, a *Typ zařízení, ze kterého byla recenze odeslána*. Protože však někteří recenzenti nevyplní všechna pole (mohou některá nechat prázdná), hodnoty nejsou vždy ve stejném pořadí.

Vezměme si jako příklad *Typ skupiny*. V tomto poli je 1025 jedinečných možností ve `Tags` sloupci a bohužel jen některé z nich označují skupinu (některé označují například typ pokoje). Pokud vyfiltrujete pouze položky obsahující slovo „rodina“, výsledky zahrnují mnoho *pokojů pro rodiny* . Pokud zahrnete výraz *s*, tedy budete počítat hodnoty *Rodina s* , výsledky budou lepší: ve více než 80 000 z 515 000 výsledků se vyskytuje fráze „Rodina s malými dětmi“ nebo „Rodina se staršími dětmi“.

Sloupec se štítky tedy není úplně zbytečný, ale bude potřeba zapracovat na tom, aby byl užitečný.

##### Průměrné hodnocení hotelu

V souboru dat je několik zvláštností nebo nesrovnalostí, které nedokážu vysvětlit. Uvádím je zde, abyste o nich věděli při vytváření modelů. Pokud na to přijdete, dejte nám prosím vědět v diskuzní části!

Soubor dat obsahuje následující sloupce týkající se průměrného hodnocení a počtu recenzí: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotel s největším počtem recenzí v tomto souboru dat je *Britannia International Hotel Canary Wharf* s 4789 recenzemi z celkových 515 000. Pokud se ale podíváme na hodnotu `Total_Number_of_Reviews` u tohoto hotelu, činí 9086. Mohli bychom usuzovat, že existuje mnoho hodnocení bez recenzí, takže bychom možná měli přičíst hodnotu sloupce `Additional_Number_of_Scoring` . Ta je 2682 a po přičtení k 4789 dostaneme 7471, což je stále o 1615 méně než `Total_Number_of_Reviews`. 

Pokud se podíváte na `Average_Score` sloupce, mohli byste usuzovat, že jde o průměr recenzí v souboru dat. Popis na Kaggle ale zní: "*Průměrné hodnocení hotelu vypočítané na základě nejnovějšího komentáře za poslední rok*". To se nezdá příliš užitečné, ale můžeme vypočítat vlastní průměr na základě hodnocení recenzí v souboru dat. Vezmeme-li jako příklad stejný hotel, jeho průměrné hodnocení je uvedeno jako 7,1, ale vypočítané hodnocení (průměrné hodnocení recenzentů *v* souboru dat) je 6,8. Je to blízko, ale nejde o stejnou hodnotu. Můžeme jen hádat, že recenze v `Additional_Number_of_Scoring` zvýšily průměr na 7,1. Toto tvrzení však nelze nijak ověřit ani prokázat, takže je obtížné důvěřovat `Average_Score`, `Additional_Number_of_Scoring` a `Total_Number_of_Reviews` pokud vycházejí z dat, která nemáme, nebo se na ně odkazují.

Situaci ještě komplikuje fakt, že hotel s druhým nejvyšším počtem recenzí má vypočítané průměrné hodnocení 8,12 a v souboru dat je uvedeno `Average_Score` 8,1. Je toto správné hodnocení pouhá náhoda, nebo je v údajích o prvním hotelu nesrovnalost? 

Pokud připustíme, že by tyto hotely mohly být odlehlé hodnoty a že se možná většina údajů shoduje (a jen některé se z nějakého důvodu liší) v další části napíšeme krátký program, který prozkoumá hodnoty v souboru dat a určí, jak je správně používat (nebo nepoužívat) .

> 🚨 Upozornění
>
> Při práci s touto datovou sadou budete psát kód, který z textu něco vypočítá, aniž byste jej museli sami číst nebo analyzovat. To je podstata NLP: interpretovat význam nebo sentiment bez nutnosti zapojit člověka. Je však možné, že si některé negativní recenze přečtete. Doporučuji vám to nedělat, protože nemusíte. Některé jsou pošetilé nebo se týkají nepodstatných negativních hodnocení hotelů, například „Počasí nebylo nic moc“ – což hotel, a vlastně nikdo jiný, nemůže ovlivnit. Některé recenze ale mají i svou temnou stránku. Negativní recenze jsou někdy rasistické, sexistické nebo diskriminační vůči starším lidem. Je to politováníhodné, ale u datové sady získané z veřejného webu se to dá očekávat. Někteří recenzenti píší věci, které by vám mohly připadat nevkusné, nepříjemné nebo znepokojivé. Lepší je nechat kód změřit sentiment, než si je sami číst a rozrušit se. To neznamená, že takové věci píše většina recenzentů, ale přesto se vyskytují. 

## Cvičení – průzkum dat
### Načtení dat

Dost bylo vizuálního zkoumání dat, teď napíšete nějaký kód a získáte odpovědi! Tato část používá knihovnu pandas. Vaším úplně prvním úkolem je ověřit, že dokážete načíst a přečíst data CSV. Knihovna pandas nabízí rychlé načítání souborů CSV a výsledek se uloží do datového rámce, stejně jako v předchozích lekcích. Načítaný soubor CSV má přes půl milionu řádků, ale pouze 17 sloupců. Pandas nabízí mnoho účinných způsobů práce s datovým rámcem, včetně možnosti provádět operace v každém řádku. 

Od této chvíle se v lekci budou objevovat úryvky kódu, jejich vysvětlení i komentáře k tomu, co výsledky znamenají. Použijte přiložený _notebook.ipynb_ pro svůj kód.

Začněme načtením datového souboru, se kterým budete pracovat:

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

Teď, když jsou data načtena, můžeme s nimi provádět různé operace. V další části ponechte tento kód na začátku programu.

## Prozkoumání dat

V tomto případě jsou data již *vyčištěná*, to znamená, že jsou připravena k práci a neobsahují znaky v jiných jazycích, které by mohly zmást algoritmy očekávající pouze anglické znaky. 

✅ Možná budete muset pracovat s daty, která před použitím technik NLP vyžadují počáteční zpracování a úpravu formátu, tentokrát to ale není potřeba. Jak byste postupovali, kdybyste museli zpracovávat znaky jiných jazyků?

Chvíli se ujistěte, že po načtení můžete data prozkoumávat pomocí kódu. Je velmi snadné chtít zaměřit se na `Negative_Review` a `Positive_Review` sloupce. Jsou vyplněné přirozeným textem, který budou vaše algoritmy NLP zpracovávat. Ale počkat! Než se pustíte do NLP a analýzy sentimentu, měli byste podle níže uvedeného kódu ověřit, zda hodnoty uvedené v datové sadě odpovídají hodnotám vypočítaným pomocí pandas.

## Operace s datovým rámcem

Prvním úkolem v této lekci je ověřit, zda jsou následující tvrzení správná. Napište kód, který prozkoumá datový rámec (aniž by ho změnil).

> Stejně jako u mnoha programátorských úkolů existuje několik způsobů, jak je splnit. Dobrou radou je zvolit co nejjednodušší postup, zvlášť pokud bude díky tomu kód srozumitelnější, až se k němu v budoucnu vrátíte. Datové rámce mají rozsáhlé API, které často nabízí efektivní způsob, jak dosáhnout požadovaného výsledku.

Následující otázky považujte za programátorské úkoly a pokuste se na ně odpovědět, aniž byste se dívali na řešení. 

1. Vypište *tvar* právě načteného datového rámce (tvar udává počet řádků a sloupců)
2. Vypočítejte četnost jednotlivých národností recenzentů:
   1. Kolik různých hodnot obsahuje sloupec `Reviewer_Nationality` a jaké to jsou?
   2. Která národnost recenzentů je v datové sadě nejčastější (vypište zemi a počet recenzí)?
   3. Kterých dalších 10 národností se vyskytuje nejčastěji a jaká je jejich četnost?
3. Který hotel měl nejvíce recenzí od příslušníků každé z 10 nejčastějších národností recenzentů?
4. Kolik recenzí připadá na jednotlivé hotely (četnost hotelu) v datové sadě?
5. Přestože existuje sloupec `Average_Score` pro každý hotel v datové sadě, můžete také vypočítat průměrné skóre (jako průměr skóre všech recenzentů daného hotelu v datové sadě). Přidejte do datového rámce nový sloupec s názvem `Calc_Average_Score` obsahující vypočítaný průměr. 
6. Mají některé hotely stejné (zaokrouhlené na jedno desetinné místo) `Average_Score` ? `Calc_Average_Score`?
   1. Zkuste napsat funkci Pythonu, která přijímá objekt Series (řádek) jako argument a porovnává hodnoty; pokud se neshodují, vypíše zprávu. Poté použijte metodu `.apply()` ke zpracování každého řádku pomocí této funkce.
7. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Negative_Review` jsou „No Negative“ 
8. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Positive_Review` jsou „No Positive“
9. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Positive_Review` jsou „No Positive“ **a** `Negative_Review` „No Negative“
### Řešení pomocí kódu

1. Vypište *tvar* právě načteného datového rámce (tvar udává počet řádků a sloupců)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Vypočítejte četnost jednotlivých národností recenzentů:

   1. Kolik různých hodnot obsahuje sloupec `Reviewer_Nationality` a jaké to jsou?
   2. Která národnost recenzentů je v datové sadě nejčastější (vypište zemi a počet recenzí)?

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

3. Který hotel měl nejvíce recenzí od příslušníků každé z 10 nejčastějších národností recenzentů?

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

4. Kolik recenzí připadá na jednotlivé hotely (četnost hotelu) v datové sadě?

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
   
   Možná jste si všimli, že počet recenzí *uvedený v datové sadě* se neshoduje s hodnotou ve sloupci `Total_Number_of_Reviews`. Není jasné, zda tato hodnota v datové sadě představuje celkový počet recenzí hotelu, i když nebyly všechny staženy, nebo zda jde o jiný výpočet. `Total_Number_of_Reviews` kvůli této nejasnosti se v modelu nepoužívá.

5. Přestože existuje sloupec `Average_Score` pro každý hotel v datové sadě, můžete také vypočítat průměrné skóre (jako průměr skóre všech recenzentů daného hotelu v datové sadě). Přidejte do datového rámce nový sloupec s názvem `Calc_Average_Score` obsahující vypočítaný průměr. Vypište sloupce `Hotel_Name`, `Average_Score`, a `Calc_Average_Score`.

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

   Možná vás také zajímá hodnota `Average_Score` a proč se někdy liší od vypočítaného průměrného skóre. Nemůžeme vědět, proč se některé hodnoty shodují, zatímco jiné se liší. V tomto případě je proto nejbezpečnější vypočítat průměr sami z dostupných skóre recenzí. Rozdíly jsou obvykle velmi malé; zde jsou hotely s největší odchylkou mezi průměrem v datové sadě a vypočítaným průměrem:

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

   Rozdíl ve skóre větší než 1 má pouze jeden hotel, takže rozdíl můžeme pravděpodobně ignorovat a použít vypočítané průměrné skóre.

6. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Negative_Review` jsou „No Negative“ 

7. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Positive_Review` jsou „No Positive“

8. Vypočítejte a vypište počet řádků, jejichž hodnoty ve sloupci `Positive_Review` jsou „No Positive“ **a** `Negative_Review` „No Negative“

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

Další možností je spočítat položky bez použití lambda funkcí a k počítání řádků použít sum:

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

   Možná jste si všimli, že 127 řádků má ve sloupcích hodnoty „No Negative“ i „No Positive“ `Negative_Review` a `Positive_Review` v uvedeném pořadí. To znamená, že recenzent udělil hotelu číselné skóre, ale nenapsal ani pozitivní, ani negativní recenzi. Naštěstí jde o malý počet řádků (127 z 515738, tedy 0,02 %), takže to pravděpodobně neovlivní náš model ani výsledky žádným konkrétním směrem. Možná jste ale nečekali, že datová sada recenzí bude obsahovat řádky bez recenzí, proto se vyplatí data prozkoumat a takové řádky odhalit.

Teď, když jste datovou sadu prozkoumali, budete v příští lekci data filtrovat a přidáte analýzu sentimentu.

---
## 🚀 Výzva

Tato lekce ukazuje, stejně jako ty předchozí, jak zásadní je porozumět svým datům a jejich specifikům ještě předtím, než s nimi začnete pracovat. Zvláštní pozornost vyžadují zejména textová data. Prozkoumejte různé datové sady s velkým množstvím textu a zkuste zjistit, zda neobsahují prvky, které by mohly do modelu vnést zkreslení nebo ovlivnit výsledky analýzy sentimentu. 

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Opakování a samostudium

Projděte si [tuto studijní cestu o NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) a objevte nástroje, které můžete vyzkoušet při tvorbě modelů pracujících s řečí a velkým množstvím textu.

## Zadání 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->