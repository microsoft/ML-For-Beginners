# Analýza sentimentu recenzí hotelů

Teď, když jste si dataset podrobně prohlédli, je čas vyfiltrovat sloupce a potom použít na dataset techniky NLP, abyste získali nové poznatky o hotelech.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtrování a operace analýzy sentimentu

Jak jste si nejspíš všimli, dataset má několik problémů. Některé sloupce obsahují zbytečné informace, jiné se zdají být nesprávné. Pokud jsou správné, není jasné, jak byly vypočítány, a jejich správnost nelze nezávisle ověřit vlastními výpočty.

## Cvičení: ještě trochu zpracování dat

Data ještě trochu vyčistěte. Přidejte sloupce, které se vám budou později hodit, změňte hodnoty v jiných sloupcích a některé sloupce zcela odeberte.

1. Počáteční zpracování sloupců

   1. Odeberte `lat` a `lng`

   2. Nahraďte `Hotel_Address` hodnoty následujícími hodnotami (pokud adresa obsahuje název města a země, změňte ji pouze na město a zemi).

      V datasetu jsou pouze tato města a země:

      Amsterdam, Nizozemsko

      Barcelona, Španělsko

      Londýn, Spojené království

      Milán, Itálie

      Paříž, Francie

      Vídeň, Rakousko 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      Nyní můžete pracovat s daty na úrovni zemí:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Nizozemsko |    105     |
      | Barcelona, Španělsko       |    211     |
      | Londýn, Spojené království |    400     |
      | Milán, Itálie           |    162     |
      | Paříž, Francie          |    458     |
      | Vídeň, Rakousko        |    158     |

2. Zpracování sloupců metarecenzí hotelů

  1. Odeberte `Additional_Number_of_Scoring`

  1. Nahraďte `Total_Number_of_Reviews` celkovým počtem recenzí daného hotelu, které jsou skutečně v datasetu 

  1. Nahraďte `Average_Score` naším vlastním vypočítaným skóre

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Zpracování sloupců recenzí

   1. Odeberte `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` a `days_since_review`

   2. Ponechte `Reviewer_Score`, `Negative_Review`, a `Positive_Review` beze změny,
     
   3. Ponechte `Tags` zatím

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Zpracování sloupců recenzentů

  1. Odeberte `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Ponechte `Reviewer_Nationality`

### Sloupce štítků

Sloupec `Tag` je problematický, protože jde o seznam (v textové podobě) uložený ve sloupci. Pořadí a počet podsekcí v tomto sloupci bohužel nejsou vždy stejné. Pro člověka je obtížné určit, které fráze jsou důležité, protože dataset obsahuje 515 000 řádků a 1 427 hotelů a každý z nich nabízí mírně odlišné možnosti, z nichž si recenzent může vybrat. Právě tady vyniká NLP. Text můžete prohledat, najít nejčastější fráze a spočítat jejich výskyt.

Bohužel nás nezajímají jednotlivá slova, ale víceslovné fráze (např. *služební cesta*). Spuštění algoritmu rozdělení četností víceslovných frází na takovém množství dat (6 762 646 slov) by mohlo zabrat mimořádně mnoho času. Bez prozkoumání dat by se však zdálo, že se tomu nelze vyhnout. Právě proto se hodí průzkumná analýza dat: viděli jste totiž ukázku štítků, například `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , a můžete se začít ptát, zda lze výrazně omezit množství potřebného zpracování. Naštěstí to možné je, ale nejprve musíte provést několik kroků, abyste zjistili, které štítky vás zajímají.

### Filtrování štítků

Pamatujte, že cílem datasetu je doplnit sentiment a sloupce, které vám pomohou vybrat nejlepší hotel (pro sebe nebo třeba pro klienta, který vás pověřil vytvořením robota pro doporučování hotelů). Musíte si položit otázku, zda jsou štítky ve výsledném datasetu užitečné. Jedním z možných výkladů je následující (pokud byste dataset potřebovali z jiných důvodů, mohly by v něm zůstat jiné štítky/mimo výběr):

1. Typ cesty je důležitý, a proto by měl zůstat
2. Typ skupiny hostů je důležitý, a proto by měl zůstat
3. Typ pokoje, apartmá nebo studia, ve kterém byl host ubytován, není důležitý (všechny hotely mají v podstatě stejné pokoje)
4. Zařízení, ze kterého byla recenze odeslána, není důležité
5. Počet nocí, které recenzent v hotelu strávil, *mohl* být důležitý, pokud byste delší pobyty spojovali s tím, že se hostům hotel líbil více, ale to už je trochu přitažené za vlasy a nejspíš to není důležité

Shrnutí: **ponechte 2 druhy štítků a ostatní odeberte**.

Nejprve nechcete štítky počítat, dokud nebudou ve vhodnějším formátu, což znamená odstranit hranaté závorky a uvozovky. Lze to udělat několika způsoby, ale měli byste zvolit ten nejrychlejší, protože zpracování velkého množství dat může trvat dlouho. Naštěstí pandas nabízí snadný způsob, jak provést každý z těchto kroků.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Každý štítek bude vypadat například takto: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Dále narazíme na problém. Některé recenze neboli řádky mají 5 sloupců, některé 3 a některé 6. Je to důsledek způsobu, jakým byl dataset vytvořen, a oprava je obtížná. Chcete spočítat četnost každé fráze, ale v jednotlivých recenzích jsou seřazeny různě, takže výsledek může být nepřesný a hotel nemusí dostat štítek, který si zasloužil.

Místo toho využijete různé pořadí ve svůj prospěch, protože každý štítek se skládá z více slov a zároveň je oddělen čárkou! Nejjednodušší způsob je vytvořit 6 dočasných sloupců a vložit do nich jednotlivé štítky podle jejich pořadí. Potom můžete těchto 6 sloupců sloučit do jednoho velkého sloupce a použít metodu `value_counts()` na výsledný sloupec. Když si výsledek vypíšete, uvidíte, že obsahuje 2 428 jedinečných štítků. Zde je malá ukázka:

| Štítek                            | Počet  |
| ------------------------------ | ------ |
| Rekreační cesta                   | 417778 |
| Odesláno z mobilního zařízení | 307640 |
| Pár                         | 252294 |
| Pobyt na 1 noc                 | 193645 |
| Pobyt na 2 noci                | 133937 |
| Cestující sám                  | 108545 |
| Pobyt na 3 noci                | 95821  |
| Služební cesta                  | 82939  |
| Skupina                          | 65392  |
| Rodina s malými dětmi     | 61015  |
| Pobyt na 4 noci                | 47817  |
| Dvoulůžkový pokoj                    | 35207  |
| Standardní dvoulůžkový pokoj           | 32248  |
| Superior dvoulůžkový pokoj           | 31393  |
| Rodina se staršími dětmi     | 26349  |
| Deluxe dvoulůžkový pokoj             | 24823  |
| Dvoulůžkový pokoj s manželskou postelí nebo dvěma oddělenými lůžky            | 22393  |
| Pobyt na 5 nocí                | 20845  |
| Standardní pokoj s manželskou postelí nebo dvěma oddělenými lůžky   | 17483  |
| Klasický dvoulůžkový pokoj            | 16989  |
| Superior pokoj s manželskou postelí nebo dvěma oddělenými lůžky   | 13570  |
| 2 pokoje                        | 12393  |

Některé běžné štítky, například `Submitted from a mobile device` nám k ničemu nejsou, takže by mohlo být rozumné je před počítáním výskytu frází odstranit. Jde však o tak rychlou operaci, že je můžete ponechat a ignorovat.

### Odebrání štítků délky pobytu

Odebrání těchto štítků je první krok a mírně snižuje celkový počet zvažovaných štítků. Všimněte si, že je z datasetu neodebíráte, pouze je vyřazujete z úvah jako hodnoty, jejichž výskyt se má počítat/a které se mají ponechat v datasetu recenzí.

| Délka pobytu   | Počet  |
| ---------------- | ------ |
| Pobyt na 1 noc   | 193645 |
| Pobyt na 2 noci | 133937 |
| Pobyt na 3 noci  | 95821  |
| Pobyt na 4 noci | 47817  |
| Pobyt na 5 nocí  | 20845  |
| Pobyt na 6 nocí | 9776   |
| Pobyt na 7 nocí  | 7399   |
| Pobyt na 8 nocí | 2502   |
| Pobyt na 9 nocí  | 1293   |
| ...              | ...    |

Existuje obrovská škála pokojů, apartmá, studií, apartmánů a podobně. Všechny znamenají zhruba totéž a pro vás nejsou důležité, proto je vyřaďte z úvah.

| Typ pokoje                  | Počet |
| ----------------------------- | ----- |
| Dvoulůžkový pokoj                   | 35207 |
| Standardní dvoulůžkový pokoj         | 32248 |
| Superior dvoulůžkový pokoj          | 31393 |
| Deluxe dvoulůžkový pokoj           | 24823 |
| Dvoulůžkový pokoj s manželskou postelí nebo dvěma oddělenými lůžky           | 22393 |
| Standardní pokoj s manželskou postelí nebo dvěma oddělenými lůžky | 17483 |
| Klasický dvoulůžkový pokoj           | 16989 |
| Superior pokoj s manželskou postelí nebo dvěma oddělenými lůžky | 13570 |

A nakonec, což je skvělé (protože zpracování zabralo jen velmi málo času), zůstanou vám následující *užitečné* štítky:

| Štítek                                           | Počet  |
| --------------------------------------------- | ------ |
| Rekreační cesta                                  | 417778 |
| Pár                                        | 252294 |
| Cestující sám                                | 108545 |
| Služební cesta                                 | 82939  |
| Skupina (v kombinaci se štítkem Cestující s přáteli) | 67535  |
| Rodina s malými dětmi                    | 61015  |
| Rodina se staršími dětmi                   | 26349  |
| Se zvířetem                                   | 1405   |

Dalo by se namítnout, že `Travellers with friends` znamená totéž co `Group` víceméně, a bylo by oprávněné tyto dvě možnosti sloučit, jak je uvedeno výše. Kód pro rozpoznání správných štítků najdete v [sešitu Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Posledním krokem je vytvořit nový sloupec pro každý z těchto štítků. Potom u každého řádku recenze přidáte hodnotu 1, pokud se `Tag` sloupec shoduje s některým z nových sloupců, a pokud ne, přidáte hodnotu 0. Výsledkem bude počet recenzentů, kteří si tento hotel vybrali (celkem) například pro služební nebo rekreační cestu či pro cestu se zvířetem. Jde o užitečné informace při doporučování hotelu.

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### Uložení souboru

Nakonec dataset uložte pod novým názvem.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operace analýzy sentimentu

V této závěrečné části použijete analýzu sentimentu na sloupce s recenzemi a výsledky uložíte do datasetu.

## Cvičení: načtení a uložení filtrovaných dat

Všimněte si, že nyní načítáte filtrovaný dataset uložený v předchozí části, **nikoli** původní dataset.

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### Odstranění stop slov

Analýza sentimentu sloupců s negativními a pozitivními recenzemi by mohla trvat dlouho. Testování na výkonném testovacím notebooku s rychlým procesorem trvalo podle použité knihovny pro analýzu sentimentu 12 až 14 minut. To je (poměrně) dlouhá doba, takže stojí za to zjistit, zda lze proces urychlit. 

Prvním krokem je odstranění stop slov neboli běžných anglických slov, která nemění sentiment věty. Po jejich odstranění by analýza sentimentu měla proběhnout rychleji, aniž by byla méně přesná (protože stop slova sentiment neovlivňují, ale analýzu zpomalují). 

Nejdelší negativní recenze měla 395 slov, ale po odstranění stop slov jich má 195.

Odstranění stop slov je také rychlé: odebrání stop slov ze 2 sloupců s recenzemi napříč 515 000 řádky trvalo na testovacím zařízení 3,3 sekundy. Podle rychlosti procesoru vašeho zařízení, velikosti paměti RAM, toho, zda máte SSD, a dalších faktorů může operace trvat o něco kratší nebo delší dobu. Vzhledem k tomu, jak je operace krátká, vyplatí se ji provést, pokud tím zkrátíte dobu analýzy sentimentu.

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### Provádění analýzy sentimentu

Nyní byste měli vypočítat analýzu sentimentu pro sloupce s negativními i pozitivními recenzemi a výsledek uložit do 2 nových sloupců. Výsledek analýzy sentimentu porovnáte se skóre, které recenzent udělil téže recenzi. Pokud například analýza vyhodnotí negativní recenzi jako sentiment o hodnotě 1, což znamená (extrémně pozitivní sentiment,) a sentiment pozitivní recenze také jako 1, ale recenzent udělil hotelu nejnižší možné skóre, pak buď text recenze neodpovídá udělenému skóre, nebo analyzátor sentimentu nedokázal sentiment správně rozpoznat. Počítejte s tím, že některá skóre sentimentu budou zcela chybná a často to půjde vysvětlit; recenze může být například velmi sarkastická: „Samozřejmě, že jsem MILOVAL spaní v pokoji bez topení“, zatímco analyzátor sentiment vyhodnotí jako pozitivní, přestože člověk by poznal, že jde o sarkasmus. 

NLTK nabízí různé analyzátory sentimentu, se kterými se můžete učit; můžete je zaměňovat a sledovat, zda je analýza sentimentu více či méně přesná. Zde se používá analýza sentimentu VADER.

> Hutto, C. J. a Gilbert, E. E. (2014). VADER: Úsporný model založený na pravidlech pro analýzu sentimentu textů na sociálních sítích. Osmá mezinárodní konference o blozích a sociálních médiích (ICWSM-14). Ann Arbor, Michigan, červen 2014.

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

Až budete v programu připraveni vypočítat sentiment, můžete ho použít na každou recenzi takto:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Na mém počítači to trvá přibližně 120 sekund, ale na každém počítači se to může lišit. Pokud chcete výsledky vypsat a zjistit, zda sentiment odpovídá recenzi:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Poslední věc, kterou musíte se souborem udělat před jeho použitím v úloze, je uložit ho! Měli byste také zvážit změnu pořadí všech nových sloupců, aby se s nimi snadno pracovalo (pro člověka jde o kosmetickou úpravu).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Měli byste spustit celý kód pro [sešit analýzy](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (poté, co spustíte [sešit filtrování](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) a vytvořit tak soubor Hotel_Reviews_Filtered.csv).

Shrnutí jednotlivých kroků:

1. Soubor s původní datovou sadou **Hotel_Reviews.csv** je prozkoumán v předchozí lekci pomocí [sešitu pro průzkum dat](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv se filtruje pomocí [sešitu filtrování](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) a výsledkem je **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv se zpracuje pomocí [sešitu analýzy sentimentu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) a výsledkem je **Hotel_Reviews_NLP.csv**
4. Použijte Hotel_Reviews_NLP.csv v níže uvedené úloze NLP

### Závěr

Na začátku jste měli datovou sadu se sloupci a daty, ale ne všechna šla ověřit nebo použít. Prozkoumali jste data, odfiltrovali nepotřebné údaje, převedli štítky do podoby, se kterou lze pracovat, vypočítali vlastní průměry, přidali několik sloupců se sentimentem a snad jste se dozvěděli něco zajímavého o zpracování přirozeného jazyka.

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Úloha

Teď, když máte datovou sadu analyzovanou z hlediska sentimentu, zkuste použít strategie, které jste se v tomto kurikulu naučili, (třeba shlukování?) a určit vzorce související se sentimentem. 

## Opakování a samostudium

Projděte si [tento modul Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) a dozvíte se víc a vyzkoušíte různé nástroje pro zkoumání sentimentu v textu.
## Zadání 

[Vyzkoušejte jinou datovou sadu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->