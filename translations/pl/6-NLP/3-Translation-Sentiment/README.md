# Tłumaczenie i analiza sentymentu z użyciem ML

W poprzednich lekcjach nauczyłeś(-aś) się, jak zbudować podstawowego bota za pomocą `TextBlob`, biblioteki, która wykorzystuje ML w tle do wykonywania podstawowych zadań NLP, takich jak wyodrębnianie fraz rzeczownikowych. Kolejnym ważnym wyzwaniem w lingwistyce komputerowej jest dokładne _tłumaczenie_ zdania z jednego języka mówionego lub pisanego na inny.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Tłumaczenie to bardzo trudny problem, a dodatkowo istnieją tysiące języków, z których każdy może mieć zupełnie inne reguły gramatyczne. Jednym z podejść jest przekształcenie formalnych reguł gramatycznych jednego języka, na przykład angielskiego, w strukturę niezależną od języka, a następnie przetłumaczenie tekstu przez przekształcenie go z powrotem na inny język. To podejście obejmuje następujące kroki:

1. **Identyfikacja**. Zidentyfikuj lub oznacz słowa w języku źródłowym jako rzeczowniki, czasowniki itp.
2. **Utworzenie tłumaczenia**. Utwórz bezpośrednie tłumaczenie każdego słowa w formacie języka docelowego.

### Przykładowe zdanie: z angielskiego na irlandzki

W języku angielskim zdanie _Czuję się szczęśliwy(-a)_ składa się z trzech słów w następującej kolejności:

- **podmiot** (ja)
- **czasownik** (czuję)
- **przymiotnik** (szczęśliwy(-a))

Jednak w języku irlandzkim to samo zdanie ma zupełnie inną strukturę gramatyczną — emocje takie jak "*szczęśliwy(-a)*" lub "*smutny(-a)*" wyraża się tak, jakby były *na* tobie.

Angielskie wyrażenie `I feel happy` po irlandzku brzmi `Tá athas orm`. Dosłowne *dosłowne* tłumaczenie brzmiałoby `Happy is upon me`.

Osoba mówiąca po irlandzku, tłumacząc na angielski, powiedziałaby `I feel happy`, a nie `Happy is upon me`, ponieważ rozumie znaczenie zdania, nawet jeśli słowa i struktura zdania są inne.

Formalny szyk zdania w języku irlandzkim wygląda następująco:

- **czasownik** (Tá, czyli „jest”)
- **przymiotnik** (áthas, czyli „szczęśliwy”)
- **podmiot** (orm, czyli „na mnie”)

## Tłumaczenie

Prosty program tłumaczący mógłby tłumaczyć tylko słowa, ignorując strukturę zdania.

✅ Jeśli nauczyłeś(-aś) się drugiego (lub trzeciego bądź kolejnego) języka jako osoba dorosła, być może na początku myślałeś(-aś) w swoim ojczystym języku, tłumacząc sobie w myślach poszczególne słowa i pojęcia na drugi język, a następnie wypowiadając tłumaczenie. Podobnie działają proste komputerowe programy tłumaczące. Aby osiągnąć płynność, ważne jest, by wyjść poza ten etap!

Proste tłumaczenie prowadzi do błędnych (a czasem zabawnych) tłumaczeń: `I feel happy` tłumaczy się dosłownie jako `Mise bhraitheann athas` po irlandzku. To oznacza (dosłownie) `me feel happy` i nie jest poprawnym zdaniem w języku irlandzkim. Chociaż angielski i irlandzki to języki używane na dwóch sąsiadujących ze sobą wyspach, bardzo się od siebie różnią i mają odmienne struktury gramatyczne.

> Możesz obejrzeć kilka filmów o irlandzkich tradycjach językowych, na przykład [ten](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Podejścia wykorzystujące uczenie maszynowe

Do tej pory poznawałeś(-aś) podejście do przetwarzania języka naturalnego oparte na formalnych regułach. Inne podejście polega na pominięciu znaczenia słów i _zamiast tego wykorzystaniu uczenia maszynowego do wykrywania wzorców_. Może to sprawdzić się w tłumaczeniu, jeśli dysponujesz dużą ilością tekstu (— *korpusem*) lub tekstami (*— korpusami*) w języku źródłowym i docelowym.

Rozważmy na przykład *Dumę i uprzedzenie*, znaną angielską powieść napisaną przez Jane Austen w 1813 roku. Jeśli porównasz książkę po angielsku z jej ludzkim tłumaczeniem na *francuski*, możesz wykryć wyrażenia, które w jednym języku są _idiomatycznie_ tłumaczone na drugi. Za chwilę to zrobisz.

Na przykład angielskie wyrażenie takie jak `I have no money` przetłumaczone dosłownie na francuski może brzmieć `Je n'ai pas de monnaie`. „Monnaie” to podstępny francuski fałszywy przyjaciel, ponieważ „money” i „monnaie” nie są synonimami. Lepszym tłumaczeniem, które mógłby zaproponować człowiek, byłoby `Je n'ai pas d'argent`, ponieważ lepiej oddaje znaczenie „nie masz pieniędzy” (zamiast „drobnych”, co oznacza „monnaie”).

![monnaie](../../../../translated_images/pl/monnaie.606c5fa8369d5c3b.webp)

> Obraz: [Jen Looper](https://twitter.com/jenlooper)

Jeśli model ML ma wystarczająco dużo ludzkich tłumaczeń, na podstawie których może się uczyć, może poprawić dokładność tłumaczeń, wykrywając typowe wzorce w tekstach wcześniej przetłumaczonych przez ekspertów biegle posługujących się oboma językami.

### Ćwiczenie opcjonalne — tłumaczenie maszynowe

`TextBlob.translate()` zostało usunięte w TextBlob 0.18.0. W poniższych lokalnych ćwiczeniach dotyczących sentymentu używamy `TextBlob` i nie potrzebujemy usługi tłumaczeniowej. Jeśli chcesz poznać tłumaczenie maszynowe, możesz opcjonalnie użyć `GoogleTranslator` z biblioteki `deep-translator` .

Tłumaczenie na żywo jest opcjonalne. Jeśli masz dostęp do internetu i możesz korzystać z Google Translate, zainstaluj biblioteki w aktywnym środowisku Pythona:

```bash
python -m pip install deep-translator textblob
```

Wypróbuj słynne pierwsze zdanie **Dumy i uprzedzenia**. Uruchomienie tego przykładu wysyła zdanie do zewnętrznej usługi tłumaczeniowej Google, więc używaj wyłącznie opublikowanego tekstu Jane Austen, nigdy tekstów osobistych, prywatnych ani poufnych:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate może wygenerować tłumaczenie takie jak: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. To przykładowa ilustracja, a nie wynik bieżącego uruchomienia; dokładny wynik może się zmienić wraz z aktualizacją usługi.

Porównaj je z francuskim tłumaczeniem książki z 1932 roku autorstwa V. Leconte’a i Ch. Pressoira:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

Wersja z 1932 roku zawiera szczegóły, których nie ma w oryginalnym zdaniu. Zastanów się na podstawie tych przykładów, jak wybory tłumaczeniowe mogą wpływać na znaczenie i kontekst; ani tłumaczenie maszynowe, ani ludzkie nie zawsze jest lepsze.

> Co tu się dzieje? W tle `GoogleTranslator` wykorzystuje Google Translate — zaawansowaną sztuczną inteligencję, która analizuje miliony fraz, aby przewidzieć najlepsze sformułowania do danego zadania. Ten przykład wymaga połączenia z internetem, ale nie wymaga klucza API. Tekst jest wysyłany do zewnętrznej usługi, więc nie używaj tekstów poufnych ani prywatnych. Dostępność usługi i limity liczby zapytań mogą wpłynąć na wykonanie ćwiczenia.

Jeśli nie możesz uzyskać dostępu do Google Translate albo usługa jest niedostępna lub osiągnęła limit zapytań, pomiń przykład na żywo i skorzystaj z dwóch powyższych próbek. Nie musisz znać francuskiego ani instalować biblioteki: angielskie zdanie mówi, że oczekuje się, iż zamożny, nieżonaty mężczyzna będzie chciał mieć żonę. Fragment z 1932 roku rozwija tę myśl, opisując sąsiadów, którzy widzą w nim potencjalnego męża dla swoich córek. Ten kontekst pomaga omówić znaczenie, ale sama długość tekstu nie świadczy o dokładności ani tonie. Następnie zastanów się:

- Które myśli z angielskiego zdania pojawiają się w każdej próbce? Jaka dodatkowa myśl pojawia się we fragmencie z 1932 roku?
- Jak ten dodatkowy kontekst wpływa na znaczenie i dokładność?
- Co możesz zaobserwować w długości i sformułowaniach? Które oceny dokładnego znaczenia lub tonu wymagają znajomości francuskiego?
- Czy dodanie szczegółów automatycznie sprawia, że tłumaczenie jest lepsze? Dlaczego tak lub dlaczego nie?

✅ Jeśli tłumaczenie na żywo jest dostępne, wypróbuj jeszcze kilka zdań. Porównaj wyniki z podanymi próbkami i omów, kiedy różne wybory tłumaczeniowe mogą się przydać.

## Analiza sentymentu

Innym obszarem, w którym uczenie maszynowe może się bardzo dobrze sprawdzić, jest analiza sentymentu. Podejście do analizy sentymentu bez ML polega na identyfikowaniu słów i fraz „pozytywnych” i „negatywnych”. Następnie, dla nowego fragmentu tekstu, oblicza się łączną wartość słów pozytywnych, negatywnych i neutralnych, aby określić ogólny sentyment. 

To podejście łatwo oszukać, jak być może zauważyłeś(-aś) w zadaniu dotyczącym Marvina — zdanie `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` ma sarkastyczny, negatywny wydźwięk, ale prosty algorytm uznaje słowa „great”, „wonderful” i „glad” za pozytywne, a „waste”, „lost” i „dark” za negatywne. Na ogólny sentyment wpływają sprzeczne ze sobą słowa.

✅ Zatrzymaj się na chwilę i zastanów, w jaki sposób ludzie wyrażają sarkazm. Dużą rolę odgrywa intonacja. Spróbuj na różne sposoby wypowiedzieć zdanie „Cóż, ten film był świetny”, aby odkryć, jak głos przekazuje znaczenie.

### Podejścia wykorzystujące ML

Podejście wykorzystujące ML polegałoby na ręcznym zebraniu pozytywnych i negatywnych tekstów — tweetów, recenzji filmów lub dowolnych innych tekstów, którym człowiek przypisał ocenę *i* pisemną opinię. Następnie można zastosować techniki NLP do opinii i ocen, aby ujawniły się wzorce (na przykład pozytywne recenzje filmów częściej zawierają frazę „godny Oscara” niż recenzje negatywne, a w pozytywnych recenzjach restauracji znacznie częściej pojawia się słowo „wykwintny” niż „obrzydliwy”).

> ⚖️ **Przykład**: Załóżmy, że pracujesz w biurze polityka i właśnie debatuje się nad nową ustawą. Wyborcy mogą wysyłać do biura e-maile popierające tę ustawę lub sprzeciwiające się jej. Załóżmy, że masz przeczytać te wiadomości i podzielić je na dwa stosy: *za* i *przeciw*. Jeśli e-maili byłoby dużo, próba przeczytania ich wszystkich mogłaby cię przytłoczyć. Czy nie byłoby dobrze, gdyby bot mógł przeczytać je za ciebie, zrozumieć je i wskazać, do którego stosu należy każda wiadomość? 
> 
> Jednym ze sposobów osiągnięcia tego celu jest wykorzystanie uczenia maszynowego. Możesz wytrenować model na części wiadomości *sprzeciwiających się* ustawie oraz części wiadomości *popierających* ją. Model zacząłby kojarzyć frazy i słowa ze stanowiskiem przeciwnym lub popierającym, *ale nie rozumiałby treści*, — jedynie tego, że pewne słowa i wzorce częściej pojawiały się w wiadomościach *przeciwnych* lub *popierających* ustawę. Możesz przetestować go na wiadomościach, których nie użyto do trenowania modelu, i sprawdzić, czy wyciągnął ten sam wniosek co ty. Gdy uznasz, że model działa wystarczająco dokładnie, możesz przetwarzać kolejne wiadomości bez konieczności czytania każdej z nich.

✅ Czy ten proces przypomina procesy wykorzystywane w poprzednich lekcjach?

## Ćwiczenie — zdania wyrażające sentyment

Sentyment mierzy się za pomocą wartości *polaryzacji* od -1 do 1, gdzie -1 oznacza najbardziej negatywny sentyment, a 1 — najbardziej pozytywny. Obiektywność ocenia się również w skali od 0 do 1 (0) oraz subiektywność (1).

Przyjrzyj się ponownie powieści Jane Austen *Duma i uprzedzenie*. Tekst jest dostępny tutaj, w serwisie [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Poniższy przykład pokazuje krótki program, który analizuje sentyment pierwszego i ostatniego zdania książki oraz wyświetla polaryzację sentymentu i wynik dotyczący subiektywności/i obiektywności.

To ćwiczenie działa lokalnie z użyciem TextBlob, zawartego w [wymaganiach kursu](../../../../requirements.txt). Jeśli wykonujesz tylko to ćwiczenie, zainstaluj go `python -m pip install textblob` w aktywnym środowisku. Nie potrzebujesz pobierać książki ani `deep-translator` obliczać wyników dla tych dwóch zdań.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Odczytaj wartości `polarity` i `subjectivity` wydrukowane obok każdego zdania. Które zdanie TextBlob ocenia jako bardziej pozytywne? Porównaj ten wybór z własną interpretacją słów *good fortune* i *warmest gratitude*.

## Wyzwanie — sprawdź polaryzację sentymentu

Twoim zadaniem jest ustalenie na podstawie polaryzacji sentymentu, czy *Duma i uprzedzenie* zawiera więcej zdań skrajnie pozytywnych niż skrajnie negatywnych. Na potrzeby tego zadania możesz przyjąć, że wynik polaryzacji równy 1 oznacza skrajnie pozytywny sentyment, a wynik równy -1 — skrajnie negatywny.

**Kroki:**

1. Wybierz **Plain Text UTF-8** na stronie książki w serwisie [Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Zapisz plik jako `pride.txt` w tym samym folderze co notes, w którym uruchomisz program. Usuń metadane z początku i końca pliku, pozostawiając wyłącznie tekst książki. Do tego ćwiczenia obejmującego całą książkę TextBlob potrzebuje również tokenizatora zdań w języku angielskim z NLTK: uruchom `python -m nltk.downloader punkt_tab` raz w aktywnym środowisku.
2. Otwórz plik w Pythonie i wyodrębnij jego zawartość jako ciąg znaków
3. Utwórz obiekt TextBlob, przekazując mu ciąg tekstu książki
4. Przeanalizuj każde zdanie w książce w pętli
   1. Jeśli polaryzacja wynosi 1 lub -1, zapisz zdanie w tablicy lub na liście pozytywnych albo negatywnych wypowiedzi
5. Na końcu wyświetl wszystkie zdania pozytywne i negatywne (oddzielnie) oraz liczbę zdań każdego rodzaju.

Oto przykładowe [rozwiązanie](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Sprawdź swoją wiedzę

1. Sentyment zależy od słów użytych w zdaniu, ale czy kod *rozumie* te słowa?
2. Czy uważasz, że polaryzacja sentymentu jest dokładna? Innymi słowy, czy *zgadzasz się* z tymi ocenami?
   1. W szczególności, czy zgadzasz się z przypisaną tym zdaniom skrajnie **pozytywną** polaryzacją?
      * „Jakiego wspaniałego ojca macie, dziewczęta!” — powiedziała, gdy drzwi się zamknęły.
      * „Zakładam, że zakończyła pani już ocenę pana Darcy’ego” — powiedziała panna Bingley. „I cóż, proszę powiedzieć, jaki jest wynik?” „Jestem całkowicie przekonana, że pan Darcy nie ma żadnych wad”.
      * Jakże cudownie zdarzają się takie rzeczy!
      * Na świecie nie ma niczego, czego nie lubiłabym bardziej niż takich rzeczy.
      * Charlotte jest, jak sądzę, znakomitą gospodynią.
      * „To naprawdę zachwycające”!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Kolejne 3 zdania otrzymały maksymalnie pozytywną ocenę sentymentu, ale po bliższym przyjrzeniu się wcale nie są pozytywne. Dlaczego analiza sentymentu uznała je za pozytywne?
      * Będę szczęśliwa, gdy jego pobyt w Netherfield dobiegnie końca!” „Chciałabym móc powiedzieć coś, co dodałoby ci otuchy”, odparła Elizabeth, „ale to zupełnie poza moimi możliwościami.
      * Gdybym tylko mogła zobaczyć cię szczęśliwą!
      * Nasze zmartwienie, droga Lizzy, jest bardzo wielkie.
   3. Czy zgadzasz się z przypisaną za pomocą analizy **negatywną** biegunowością poniższych zdań?
      - Wszyscy są zniesmaczeni jego dumą.
      - „Chciałabym wiedzieć, jak zachowuje się wśród obcych”. „Zaraz się dowiesz — przygotuj się jednak na coś naprawdę okropnego”.
      - Ta chwila przerwy była dla Elizabeth straszna.
      - To byłoby straszne!

✅ Każdy miłośnik Jane Austen wie, że często wykorzystuje ona swoje książki do krytykowania bardziej absurdalnych aspektów angielskiego społeczeństwa w okresie regencji. Elizabeth Bennett, główna bohaterka *Dumy i uprzedzenia*, jest bystrą obserwatorką życia towarzyskiego (podobnie jak autorka) a jej język jest często pełen niuansów. Nawet pan Darcy (ukochany bohaterki) zauważa żartobliwe i zaczepne użycie języka przez Elizabeth: „Znam panią na tyle długo, by wiedzieć, że sprawia pani wielką przyjemność okazjonalne wyrażanie opinii, które w rzeczywistości nie są pani własnymi”.

---

## 🚀Wyzwanie

Czy możesz ulepszyć Marvina, wyodrębniając z danych wejściowych użytkownika inne cechy?

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Powtórka i samodzielna nauka

Istnieje wiele sposobów szacowania sentymentu tekstu. Pomyśl o zastosowaniach biznesowych, które mogłyby wykorzystywać tę technikę, i o tym, jak mogłaby zawieść. Wróć do przykładów z *Dumy i uprzedzenia* powyżej: jaki kontekst lub niuans umyka ocenie opartej na słowach?

## Zadanie 

[Licencja poetycka](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->