# Analýza sentimentu recenzí hotelů

Nyní, když jste podrobně prozkoumali datovou sadu, je čas vyfiltrovat sloupce a poté pomocí technik NLP získat z datové sady nové poznatky o hotelech.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtrování a operace analýzy sentimentu

Jak jste si pravděpodobně všimli, datová sada má několik nedostatků. Některé sloupce obsahují neužitečné informace, jiné se zdají být nesprávné. Pokud jsou správné, není jasné, jak byly vypočítány, a výsledky nelze nezávisle ověřit vlastními výpočty.

## Cvičení: další zpracování dat

Data ještě trochu vyčistěte. Přidejte sloupce, které se vám budou později hodit, upravte hodnoty v jiných sloupcích a některé sloupce úplně odstraňte.

1. Počáteční zpracování sloupců

   1. Odstraňte `lat` a `lng`

   2. Nahraďte `Hotel_Address` hodnoty následujícími hodnotami (pokud adresa obsahuje název města i země, změňte ji pouze na město a zemi).

      V datové sadě se vyskytují pouze tato města a země:

      Amsterdam, Netherlands

      Barcelona, Spain

      London, United Kingdom

      Milan, Italy

      Paris, France

      Vienna, Austria 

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

      Nyní můžete vytvářet dotazy na úrovni země:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Netherlands |    105     |
      | Barcelona, Spain       |    211     |
      | London, United Kingdom |    400     |
      | Milan, Italy           |    162     |
      | Paris, France          |    458     |
      | Vienna, Austria        |    158     |

2. Zpracování sloupců s metarecenzemi hotelů

  1. Odstraňte `Additional_Number_of_Scoring`

  1. Nahraďte `Total_Number_of_Reviews` celkovým počtem recenzí daného hotelu, které se v datové sadě skutečně nacházejí 

  1. Nahraďte `Average_Score` vlastním vypočítaným skóre

  ```python
  # Drop `Additional_Number_of_Scoring`
  df.drop(["Additional_Number_of_Scoring"], axis = 1, inplace=True)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Zpracování sloupců s recenzemi

   1. Odstraňte `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` a `days_since_review`

   2. Ponechte `Reviewer_Score`, `Negative_Review`, a `Positive_Review` tak, jak jsou,
     
   3. Ponechte `Tags` zatím

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Zpracování sloupců s údaji o recenzentech

  1. Odstraňte `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Ponechte `Reviewer_Nationality`

### Sloupce se štítky

Sloupec `Tag` je problematický, protože jde o seznam (v textové podobě) uložený ve sloupci. Pořadí a počet podsekcí v tomto sloupci bohužel nejsou vždy stejné. Pro člověka je obtížné určit, které fráze jsou důležité, protože zde máme 515 000 řádků a 1 427 hotelů a u každého si mohl recenzent vybrat z mírně odlišných možností. Právě v tom vyniká NLP. Můžete prohledat text, najít nejčastější fráze a spočítat jejich výskyty.

Bohužel nás nezajímají jednotlivá slova, ale víceslovné fráze (například *Business trip*). Spuštění algoritmu pro výpočet četnosti víceslovných frází na takovém množství dat (6 762 646 slov) by mohlo zabrat mimořádně mnoho času, ale bez prozkoumání dat by se zdálo, že se tomu nevyhneme. Právě zde se hodí průzkumná analýza dat: už jste viděli ukázku štítků, například `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , takže se můžete začít ptát, zda lze objem zpracování výrazně snížit. Naštěstí to možné je, ale nejprve je třeba provést několik kroků, abyste určili, které štítky vás zajímají.

### Filtrování štítků

Pamatujte, že cílem datové sady je doplnit sentiment a sloupce, které vám pomohou vybrat nejlepší hotel (pro sebe, případně pro klienta, který vás pověřil vytvořením bota doporučujícího hotely). Musíte se zamyslet nad tím, zda jsou štítky užitečné pro výslednou datovou sadu. Jedna možnost je tato (pokud byste datovou sadu potřebovali k jiným účelům, mohly by v ní zůstat jiné štítky/nebo být z výběru vyřazeny):

1. Typ cesty je důležitý, a proto by měl zůstat
2. Typ skupiny hostů je důležitý, a proto by měl zůstat
3. Typ pokoje, apartmá nebo studia, ve kterém host bydlel, není důležitý (všechny hotely mají v zásadě stejné pokoje)
4. Zařízení, ze kterého byla recenze odeslána, není důležité
5. Počet nocí, které recenzent v hotelu strávil *mohl* být důležitý, pokud byste delší pobyt spojovali s tím, že se hostovi hotel líbil více, ale to je přitažené za vlasy a nejspíš to důležité není

Shrnuto, **ponechte 2 druhy štítků a ostatní odstraňte**.

Nejprve nechcete počítat štítky, dokud nebudou ve vhodnějším formátu, což znamená odstranit hranaté závorky a uvozovky. Lze to provést několika způsoby, ale měli byste zvolit ten nejrychlejší, protože zpracování velkého množství dat může trvat dlouho. Naštěstí pandas nabízí snadný způsob, jak provést každý z těchto kroků.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Každý štítek bude vypadat například takto: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Dále narazíme na problém. Některé recenze neboli řádky mají 5 sloupců, jiné 3 a další 6. Je to důsledek způsobu vytvoření datové sady a těžko se to opravuje. Chcete zjistit četnost každé fráze, ale v jednotlivých recenzích se vyskytují v různém pořadí, takže výsledný počet může být nepřesný a hotel nemusí dostat štítek, který si zasloužil.

Místo toho využijete různé pořadí ve svůj prospěch, protože každý štítek obsahuje více slov a jednotlivé štítky jsou oddělené čárkou! Nejjednodušší je vytvořit 6 dočasných sloupců a vložit do každého z nich štítek podle jeho pořadí. Potom můžete těchto 6 sloupců sloučit do jednoho velkého sloupce a použít na něj `value_counts()` metodu. Když si výsledek vypíšete, uvidíte, že existuje 2 428 jedinečných štítků. Zde je malá ukázka:

| Štítek                            | Počet  |
| ------------------------------ | ------ |
| Leisure trip                   | 417778 |
| Submitted from a mobile device | 307640 |
| Couple                         | 252294 |
| Stayed 1 night                 | 193645 |
| Stayed 2 nights                | 133937 |
| Solo traveler                  | 108545 |
| Stayed 3 nights                | 95821  |
| Business trip                  | 82939  |
| Group                          | 65392  |
| Family with young children     | 61015  |
| Stayed 4 nights                | 47817  |
| Double Room                    | 35207  |
| Standard Double Room           | 32248  |
| Superior Double Room           | 31393  |
| Family with older children     | 26349  |
| Deluxe Double Room             | 24823  |
| Double or Twin Room            | 22393  |
| Stayed 5 nights                | 20845  |
| Standard Double or Twin Room   | 17483  |
| Classic Double Room            | 16989  |
| Superior Double or Twin Room   | 13570  |
| 2 rooms                        | 12393  |

Některé běžné štítky, například `Submitted from a mobile device` nám nejsou k ničemu, takže by bylo rozumné před počítáním četnosti frází je odstranit. Jde však o tak rychlou operaci, že je můžete ponechat a ignorovat.

### Odstranění štítků označujících délku pobytu

Odstranění těchto štítků je prvním krokem a mírně sníží celkový počet štítků, které je třeba zvažovat. Neodstraňujete je z datové sady, pouze je vyřazujete z počítání; v datové sadě recenzí zůstávají/zachovány.

| Délka pobytu   | Počet  |
| ---------------- | ------ |
| Stayed 1 night   | 193645 |
| Stayed  2 nights | 133937 |
| Stayed 3 nights  | 95821  |
| Stayed  4 nights | 47817  |
| Stayed 5 nights  | 20845  |
| Stayed  6 nights | 9776   |
| Stayed 7 nights  | 7399   |
| Stayed  8 nights | 2502   |
| Stayed 9 nights  | 1293   |
| ...              | ...    |

Existuje obrovské množství typů pokojů, apartmá, studií, bytů a podobně. Všechny znamenají zhruba totéž a nejsou pro vás důležité, proto je vyřaďte z výběru.

| Typ pokoje                  | Počet |
| ----------------------------- | ----- |
| Double Room                   | 35207 |
| Standard  Double Room         | 32248 |
| Superior Double Room          | 31393 |
| Deluxe  Double Room           | 24823 |
| Double or Twin Room           | 22393 |
| Standard  Double or Twin Room | 17483 |
| Classic Double Room           | 16989 |
| Superior  Double or Twin Room | 13570 |

A nakonec, což je skvělé (protože zpracování bylo velmi rychlé), zůstanou vám následující *užitečné* štítky:

| Štítek                                           | Počet  |
| --------------------------------------------- | ------ |
| Leisure trip                                  | 417778 |
| Couple                                        | 252294 |
| Solo  traveler                                | 108545 |
| Business trip                                 | 82939  |
| Group (v kombinaci se štítkem Travellers with friends) | 67535  |
| Family with young children                    | 61015  |
| Family  with older children                   | 26349  |
| With a  pet                                   | 1405   |

Dalo by se namítnout, že `Travellers with friends` znamená víceméně totéž co `Group` , a bylo by rozumné tyto dva štítky sloučit, jak je uvedeno výše. Kód pro určení správných štítků najdete v [sešitu Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Posledním krokem je vytvořit pro každý z těchto štítků nový sloupec. Potom u každého řádku recenze, pokud `Tag` sloupec odpovídá jednomu z nových sloupců, vložte hodnotu 1, jinak hodnotu 0. Výsledkem bude počet recenzentů, kteří si tento hotel vybrali (celkem) například pro pracovní cestu oproti dovolené nebo pro pobyt s domácím mazlíčkem. Jde o užitečné informace při doporučování hotelu.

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

### Uložte soubor

Nakonec uložte datovou sadu v aktuální podobě pod novým názvem.

```python
df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1, inplace=True)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operace analýzy sentimentu

V této závěrečné části použijete analýzu sentimentu na sloupce s recenzemi a výsledky uložíte do datové sady.

## Cvičení: načtení a uložení filtrovaných dat

Všimněte si, že nyní načítáte filtrovanou datovou sadu uloženou v předchozí části, **nikoli** původní datovou sadu.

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

Analýza sentimentu ve sloupcích s negativními a pozitivními recenzemi by mohla trvat dlouho. Při testování na výkonném notebooku s rychlým procesorem to podle použité knihovny pro analýzu sentimentu trvalo 12 až 14 minut. To je (poměrně) dlouhá doba, takže stojí za to zjistit, zda lze analýzu urychlit. 

Prvním krokem je odstranění stop slov neboli běžných anglických slov, která nemění sentiment věty. Jejich odstraněním by se měla analýza sentimentu zrychlit, aniž by se snížila její přesnost (protože stop slova sentiment neovlivňují, ale analýzu zpomalují). 

Nejdelší negativní recenze měla 395 slov, ale po odstranění stop slov jich má 195.

Odstranění stop slov je také rychlá operace. Odstranění stop slov ze dvou sloupců s recenzemi v 515 000 řádcích trvalo na testovacím zařízení 3,3 sekundy. V závislosti na rychlosti procesoru, velikosti paměti RAM, přítomnosti disku SSD a dalších faktorech to může trvat o něco déle nebo kratší dobu. Vzhledem k tomu, že operace trvá poměrně krátce, vyplatí se ji provést, pokud zkrátí dobu analýzy sentimentu.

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

### Provedení analýzy sentimentu

Nyní byste měli vypočítat sentiment pro sloupce s negativními i pozitivními recenzemi a výsledek uložit do 2 nových sloupců. Správnost analýzy sentimentu ověříte porovnáním s hodnocením recenzenta u téže recenze. Pokud například analýza vyhodnotí sentiment negativní recenze hodnotou 1, tedy (extrémně pozitivní sentiment) a sentiment pozitivní recenze také hodnotou 1, ale recenzent udělil hotelu nejnižší možné hodnocení, pak buď text recenze neodpovídá hodnocení, nebo analyzátor sentimentu nedokázal sentiment správně rozpoznat. Počítejte s tím, že některá skóre sentimentu budou zcela chybná; často to bude mít vysvětlení. Recenze může být například velmi sarkastická: „Samozřejmě, že jsem MILOVAL spaní v pokoji bez topení.“ Analyzátor sentimentu ji vyhodnotí jako pozitivní, přestože člověk by poznal, že jde o sarkasmus. 

NLTK nabízí různé analyzátory sentimentu, se kterými se můžete seznámit; můžete je zaměňovat a sledovat, zda je analýza sentimentu více či méně přesná. Zde se používá analýza sentimentu VADER.

> Hutto, C.J. a Gilbert, E.E. (2014). VADER: Úsporný model založený na pravidlech pro analýzu sentimentu textů ze sociálních sítí. Osmá mezinárodní konference o blozích a sociálních médiích (ICWSM-14). Ann Arbor, Michigan, červen 2014.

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

Později, až budete ve svém programu připraveni vypočítat sentiment, můžete ho použít u každé recenze takto:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Na mém počítači to trvá přibližně 120 sekund, ale na každém počítači se to bude lišit. Pokud chcete výsledky vytisknout a ověřit, zda sentiment odpovídá recenzi:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Poslední věc, kterou je třeba se souborem udělat před jeho použitím ve výzvě, je uložit ho! Měli byste také zvážit změnu pořadí všech nových sloupců, aby se s nimi snadno pracovalo (pro člověka; jde o kosmetickou změnu).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Měli byste spustit celý kód pro [analytický notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (poté, co spustíte [svůj notebook pro filtrování](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) a vytvoříte Hotel_Reviews_Filteredsoubor .csv).

Shrnutí postupu:

1. Soubor původní datové sady **Hotel_Reviews.csv** je prozkoumán v předchozí lekci pomocí [notebooku pro průzkum dat](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv je filtrován pomocí [notebooku pro filtrování](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) a výsledkem je **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv je zpracován pomocí [notebooku pro analýzu sentimentu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) a výsledkem je **Hotel_Reviews_NLP.csv**
4. Použijte Hotel_Reviews_NLP.csv v níže uvedené výzvě NLP

### Závěr

Na začátku jste měli datovou sadu se sloupci a daty, ale ne všechna data bylo možné ověřit nebo použít. Data jste prozkoumali, odfiltrovali, co nepotřebujete, převedli značky na něco užitečného, vypočítali vlastní průměry, přidali několik sloupců se sentimentem a snad jste se dozvěděli něco zajímavého o zpracování přirozeného textu.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Výzva

Teď, když máte ve své datové sadě zanalyzovaný sentiment, zkuste použít strategie, které jste se v tomto kurikulu naučili, (třeba shlukování?) a určit vzorce související se sentimentem. 

## Opakování a samostudium

Projděte si [tento modul Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) a dozvíte se více a vyzkoušíte si různé nástroje pro zkoumání sentimentu v textu.
## Úkol 

[Vyzkoušejte jinou datovou sadu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->