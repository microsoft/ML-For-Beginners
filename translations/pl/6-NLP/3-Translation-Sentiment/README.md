# Tłumaczenie i analiza sentymentu z wykorzystaniem ML

W poprzednich lekcjach nauczyłeś się, jak zbudować podstawowego bota przy użyciu `TextBlob`, biblioteki, która wykorzystuje ML w tle do wykonywania podstawowych zadań NLP, takich jak wyodrębnianie fraz rzeczownikowych. Kolejnym ważnym wyzwaniem w lingwistyce komputerowej jest dokładne _tłumaczenie_ zdania z jednego języka mówionego lub pisanego na inny.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Tłumaczenie to bardzo trudny problem, dodatkowo komplikowany przez fakt, że istnieją tysiące języków, a każdy z nich może mieć zupełnie inne reguły gramatyczne. Jedno z podejść polega na przekształceniu formalnych reguł gramatycznych jednego języka, na przykład angielskiego, w strukturę niezależną od języka, a następnie na przetłumaczeniu jej przez przekształcenie z powrotem na inny język. Podejście to obejmuje następujące kroki:

1. **Identyfikacja**. Zidentyfikuj lub oznacz słowa w języku źródłowym jako rzeczowniki, czasowniki itd.
2. **Utworzenie tłumaczenia**. Utwórz bezpośrednie tłumaczenie każdego słowa w formacie języka docelowego.

### Przykładowe zdanie: z angielskiego na irlandzki

W języku angielskim zdanie _Czuję się szczęśliwy_ składa się z trzech słów w następującej kolejności:

- **podmiot** (ja)
- **czasownik** (czuję)
- **przymiotnik** (szczęśliwy)

Jednak w języku irlandzkim to samo zdanie ma zupełnie inną strukturę gramatyczną — emocje takie jak "*szczęśliwy*" lub "*smutny*" wyraża się jako coś, co jest *na* tobie.

Angielskie wyrażenie `I feel happy` po irlandzku brzmi `Tá athas orm`. Dosłowne *dosłowne* tłumaczenie brzmiałoby `Happy is upon me`.

Osoba mówiąca po irlandzku, tłumacząc na angielski, powiedziałaby `I feel happy`, a nie `Happy is upon me`, ponieważ rozumie znaczenie zdania, nawet jeśli słowa i struktura zdania są inne.

Formalny szyk zdania w języku irlandzkim jest następujący:

- **czasownik** (Tá lub is)
- **przymiotnik** (áthas, czyli szczęśliwy)
- **podmiot** (orm, czyli na mnie)

## Tłumaczenie

Prosty program tłumaczący mógłby tłumaczyć tylko słowa, ignorując strukturę zdania.

✅ Jeśli uczyłeś się drugiego (lub trzeciego i kolejnych) języka jako osoba dorosła, być może na początku myślałeś w ojczystym języku, tłumaczyłeś sobie w myślach pojęcia słowo po słowie na drugi język, a potem wypowiadałeś tłumaczenie. Podobnie działają proste komputerowe programy tłumaczące. Aby osiągnąć płynność, trzeba wyjść poza ten etap!

Proste tłumaczenie prowadzi do błędnych (i czasem zabawnych) tłumaczeń: `I feel happy` dosłownie tłumaczy się jako `Mise bhraitheann athas` po irlandzku. Oznacza to (dosłownie) `me feel happy` i nie jest poprawnym zdaniem w języku irlandzkim. Choć angielski i irlandzki to języki używane na dwóch sąsiadujących ze sobą wyspach, bardzo się od siebie różnią i mają odmienne struktury gramatyczne.

> Możesz obejrzeć kilka filmów o irlandzkich tradycjach językowych, na przykład [ten](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Podejścia oparte na uczeniu maszynowym

Jak dotąd poznawałeś podejście do przetwarzania języka naturalnego oparte na formalnych regułach. Inne podejście polega na pominięciu znaczenia słów i _wykorzystaniu uczenia maszynowego do wykrywania wzorców_. Może się ono sprawdzić w tłumaczeniu, jeśli dysponujesz dużą ilością tekstu (— *korpusem*) lub tekstami (*— korpusami*) zarówno w języku źródłowym, jak i docelowym.

Rozważmy na przykład *Dumę i uprzedzenie*, znaną angielską powieść napisaną przez Jane Austen w 1813 roku. Porównując angielską wersję książki z jej ludzkim tłumaczeniem na *francuski*, można wykryć wyrażenia, które w jednym języku są _idiomatycznie_ tłumaczone na drugi. Za chwilę to zrobisz.

Na przykład angielskie wyrażenie takie jak `I have no money` przetłumaczone dosłownie na francuski może przyjąć postać `Je n'ai pas de monnaie`. „Monnaie” to podstępny francuski „fałszywy przyjaciel”, ponieważ „money” i „monnaie” nie są synonimami. Lepszym tłumaczeniem, którego mógłby użyć człowiek, byłoby `Je n'ai pas d'argent`, ponieważ lepiej oddaje znaczenie „nie masz pieniędzy” (zamiast „drobnych”, bo takie znaczenie ma słowo „monnaie”).

![monnaie](../../../../translated_images/pl/monnaie.606c5fa8369d5c3b.webp)

> Ilustracja autorstwa [Jen Looper](https://twitter.com/jenlooper)

Jeśli model ML ma do dyspozycji wystarczająco dużo ludzkich tłumaczeń, by zbudować na ich podstawie model, może zwiększyć dokładność tłumaczeń, rozpoznając typowe wzorce w tekstach wcześniej przetłumaczonych przez ekspertów znających oba języki.

### Ćwiczenie — tłumaczenie

`TextBlob.translate()` zostało usunięte w TextBlob 0.18.0. Zamiast tego użyj `GoogleTranslator` z biblioteki `deep-translator` do tłumaczenia zdań. Zachowaj `TextBlob` na potrzeby poniższego ćwiczenia z analizy sentymentu.

Zainstaluj biblioteki w aktywnym środowisku Python:

```bash
python -m pip install deep-translator textblob
```

Wypróbuj słynne pierwsze zdanie **Dumy i uprzedzenia**:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Tłumacz Google może wygenerować tłumaczenie takie jak: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Dokładny wynik może się zmienić wraz z aktualizacją usługi.

Można argumentować, że to tłumaczenie maszynowe jest w rzeczywistości znacznie dokładniejsze niż francuskie tłumaczenie książki z 1932 roku autorstwa V. Leconte'a i Ch. Pressoira:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

W tym przypadku tłumaczenie wspomagane przez ML wypada lepiej niż tłumaczenie człowieka, który niepotrzebnie wkłada autorowi w usta słowa mające zapewnić „jasność”.

> Co się tu dzieje? W tle `GoogleTranslator` korzysta z Tłumacza Google — zaawansowanej sztucznej inteligencji, która analizuje miliony wyrażeń, by przewidzieć najlepsze sformułowania do danego zadania. Ten przykład wymaga połączenia z internetem, ale nie wymaga klucza API. Tekst jest wysyłany do usługi zewnętrznej, więc nie używaj treści poufnych ani prywatnych. Dostępność usługi i limity zapytań mogą mieć wpływ na ćwiczenie.

✅ Wypróbuj jeszcze kilka zdań. Które tłumaczenie jest lepsze — maszynowe czy ludzkie? W jakich przypadkach?

## Analiza sentymentu

Innym obszarem, w którym uczenie maszynowe może się bardzo dobrze sprawdzić, jest analiza sentymentu. Podejście do analizy sentymentu bez ML polega na identyfikowaniu słów i wyrażeń „pozytywnych” oraz „negatywnych”. Następnie, mając nowy tekst, oblicza się łączną wartość słów pozytywnych, negatywnych i neutralnych, aby określić ogólny sentyment. 

To podejście łatwo oszukać, jak mogłeś zauważyć w ćwiczeniu z Marvinem — zdanie `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` wyraża sarkastywny, negatywny sentyment, ale prosty algorytm uznaje słowa „świetny”, „wspaniały” i „cieszę się” za pozytywne, a „strata”, „zgubiony” i „ciemny” za negatywne. Te sprzeczne słowa wpływają na ogólny wynik sentymentu.

✅ Zatrzymaj się na chwilę i zastanów, jak ludzie wyrażają sarkazm. Dużą rolę odgrywa intonacja. Spróbuj wypowiedzieć zdanie „No cóż, ten film był świetny” na różne sposoby i przekonaj się, jak głos przekazuje znaczenie.

### Podejścia oparte na ML

Podejście oparte na ML polegałoby na ręcznym zgromadzeniu negatywnych i pozytywnych tekstów — tweetów, recenzji filmów lub dowolnych innych treści, którym człowiek przypisał ocenę *oraz* napisał opinię. Następnie można zastosować do opinii i ocen techniki NLP, aby ujawniły się wzorce (na przykład pozytywne recenzje filmów częściej zawierają wyrażenie „godny Oscara” niż negatywne, a w pozytywnych recenzjach restauracji znacznie częściej pojawia się słowo „wykwintny” niż „obrzydliwy”).

> ⚖️ **Przykład**: Jeśli pracujesz w biurze polityka i omawiana jest nowa ustawa, wyborcy mogą wysyłać do biura e-maile popierające tę ustawę albo jej sprzeciwiające się. Załóżmy, że masz przeczytać wiadomości i podzielić je na dwa stosy: *za* i *przeciw*. Jeśli e-maili byłoby dużo, przeczytanie ich wszystkich mogłoby Cię przytłoczyć. Czy nie byłoby dobrze, gdyby bot mógł przeczytać je za Ciebie, zrozumieć ich treść i wskazać, do którego stosu należy każdy e-mail? 
> 
> Jednym ze sposobów osiągnięcia tego celu jest zastosowanie uczenia maszynowego. Model zostałby wytrenowany na części *wiadomości sprzeciwiających się ustawie* oraz części *wiadomości popierających ustawę* . Model miałby tendencję do kojarzenia wyrażeń i słów ze stroną przeciwną lub popierającą ustawę, *ale nie rozumiałby treści*, — wiedziałby jedynie, że pewne słowa i wzorce częściej pojawiają się w *wiadomości przeciw* lub *wiadomości za* ustawą. Możesz przetestować model na wiadomościach, których nie użyto do jego trenowania, i sprawdzić, czy wyciąga takie same wnioski jak Ty. Gdy uznasz, że model jest wystarczająco dokładny, możesz przetwarzać kolejne wiadomości bez konieczności czytania każdej z nich.

✅ Czy ten proces przypomina procesy, z których korzystałeś podczas poprzednich lekcji?

## Ćwiczenie — zdania nacechowane emocjonalnie

Sentyment mierzy się za pomocą wartości *polarności* od -1 do 1, gdzie -1 oznacza najbardziej negatywny sentyment, a 1 — najbardziej pozytywny. Sentyment mierzy się również za pomocą wyniku obiektywności w skali od 0 do 1 (0) oraz subiektywności (1).

Przyjrzyj się ponownie powieści Jane Austen *Duma i uprzedzenie*. Tekst jest dostępny tutaj, w serwisie [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Poniższy przykład przedstawia krótki program, który analizuje sentyment pierwszego i ostatniego zdania książki oraz wyświetla jego polarność i subiektywność/oraz wynik obiektywności.

Użyj `TextBlob` biblioteki (opisanej powyżej) do określenia tych wartości `sentiment` (nie musisz pisać własnego kalkulatora sentymentu) na potrzeby poniższego zadania.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Otrzymasz następujący wynik:

```output
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want # of a wife. has a sentiment of Sentiment(polarity=0.20952380952380953, subjectivity=0.27142857142857146)

Darcy, as well as Elizabeth, really loved them; and they were
     both ever sensible of the warmest gratitude towards the persons
      who, by bringing her into Derbyshire, had been the means of
      uniting them. has a sentiment of Sentiment(polarity=0.7, subjectivity=0.8)
```

## Wyzwanie — sprawdź polarność sentymentu

Twoim zadaniem jest ustalenie na podstawie polarności sentymentu, czy *Duma i uprzedzenie* zawiera więcej zdań zdecydowanie pozytywnych niż zdecydowanie negatywnych. Na potrzeby tego zadania możesz założyć, że wynik polarności równy 1 lub -1 oznacza odpowiednio zdecydowanie pozytywny lub negatywny sentyment.

**Kroki:**

1. Pobierz [kopię Dumy i uprzedzenia](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) z serwisu Project Gutenberg w postaci pliku .txt. Usuń metadane z początku i końca pliku, pozostawiając tylko oryginalny tekst
2. Otwórz plik w Pythonie i wyodrębnij jego zawartość jako ciąg znaków
3. Utwórz obiekt TextBlob z ciągu zawierającego tekst książki
4. Przeanalizuj każde zdanie w książce w pętli
   1. Jeśli polarność wynosi 1 lub -1, zapisz zdanie w tablicy lub na liście pozytywnych albo negatywnych wypowiedzi
5. Na końcu wyświetl wszystkie zdania pozytywne i negatywne (oddzielnie) oraz ich liczbę.

Oto przykładowe [rozwiązanie](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Sprawdź swoją wiedzę

1. Sentyment określa się na podstawie słów użytych w zdaniu, ale czy kod *rozumie* te słowa?
2. Czy uważasz, że polarność sentymentu jest dokładna? Innymi słowy, czy *zgadzasz się* z tymi wynikami?
   1. A w szczególności — czy zgadzasz się z tym, że poniższe zdania mają zdecydowanie **pozytywną** polarność sentymentu?
      * „Cóż za wspaniałego masz ojca, dziewczęta!” — powiedziała, gdy zamknięto drzwi.
      * „Skończyłaś już, jak sądzę, analizować pana Darcy’ego” — powiedziała panna Bingley. „I cóż, proszę, z tego wynikło?” „Jestem całkowicie przekonana, że pan Darcy nie ma żadnych wad.
      * Jakże cudownie zdarzają się takie rzeczy!
      * Nie znoszę na świecie tego rodzaju rzeczy.
      * Charlotte jest, jak sądzę, doskonałą gospodynią.
      * „To doprawdy zachwycające!
      * Jestem taka szczęśliwa!
      * Twój pomysł z kucykami jest zachwycający.
   2. Kolejne trzy zdania uzyskały wynik oznaczający zdecydowanie pozytywny sentyment, ale po uważnym przeczytaniu widać, że nie są pozytywne. Dlaczego analiza sentymentu uznała je za pozytywne?
      * Będę szczęśliwa, gdy jego pobyt w Netherfield dobiegnie końca!” „Chciałabym móc powiedzieć coś, co przyniosłoby ci pociechę” — odparła Elizabeth — „ale to zupełnie poza moimi możliwościami.
      * Gdybym tylko mogła zobaczyć, że jesteś szczęśliwa!
      * Nasze zmartwienie, droga Lizzy, jest bardzo wielkie.
   3. Czy zgadzasz się, że poniższe zdania mają zdecydowanie **negatywną** polarność sentymentu?
      - Wszyscy są zniesmaczeni jego pychą.
      - „Chciałabym wiedzieć, jak zachowuje się wśród obcych”. „Zaraz się dowiesz — ale przygotuj się na coś naprawdę strasznego”.
      - Przerwa była dla Elizabeth czymś strasznym.
      - To byłoby straszne!

✅ Każdy miłośnik Jane Austen wie, że często wykorzystywała swoje książki do krytykowania bardziej absurdalnych aspektów angielskiego społeczeństwa z epoki regencji. Elizabeth Bennet, główna bohaterka *Dumy i uprzedzenia,*, jest bystrą obserwatorką społeczeństwa (podobnie jak autorka,) a jej wypowiedzi często mają wiele niuansów. Nawet pan Darcy, (obiekt jej uczuć,) zauważa, że Elizabeth posługuje się językiem w sposób żartobliwy i uszczypliwy: „Znam panią już na tyle długo, by wiedzieć, że sprawia pani wielką przyjemność okazjonalne wygłaszanie opinii, które w rzeczywistości nie są pani własnymi”.

---

## 🚀Wyzwanie

Czy potrafisz jeszcze ulepszyć Marvina, wyodrębniając inne cechy z danych wprowadzanych przez użytkownika?

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Powtórka i samodzielna nauka

Istnieje wiele sposobów wydobywania sentymentu z tekstu. Zastanów się nad zastosowaniami biznesowymi, które mogą wykorzystywać tę technikę. Pomyśl, jak może ona zawieść. Przeczytaj więcej o zaawansowanych systemach gotowych do zastosowań korporacyjnych, które analizują sentyment, takich jak [Azure Text Analysis](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Przetestuj kilka zdań z powieści Duma i uprzedzenie powyżej i sprawdź, czy potrafi wykryć niuanse.

## Zadanie 

[Licencja poetycka](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->