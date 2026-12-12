# Typowe zadania i techniki przetwarzania języka naturalnego

W przypadku większości *zadań przetwarzania języka naturalnego* tekst, który ma zostać przetworzony, należy podzielić, przeanalizować, a wyniki zapisać lub zestawić z regułami i zbiorami danych. Dzięki tym zadaniom programista może wywnioskować _znaczenie_ lub _zamiar_ albo jedynie _częstotliwość_ terminów i słów w tekście.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Poznajmy typowe techniki stosowane w przetwarzaniu tekstu. W połączeniu z uczeniem maszynowym techniki te pomagają skutecznie analizować duże ilości tekstu. Zanim jednak zastosujemy uczenie maszynowe do tych zadań, przyjrzyjmy się problemom, z którymi mierzą się specjaliści od NLP.

## Typowe zadania NLP

Istnieją różne sposoby analizowania tekstu, nad którym pracujesz. Możesz wykonać określone zadania, a dzięki nim lepiej zrozumieć tekst i wyciągnąć wnioski. Zazwyczaj wykonuje się je w określonej kolejności.

### Tokenizacja

Pierwszą rzeczą, którą musi zrobić większość algorytmów NLP, jest prawdopodobnie podział tekstu na tokeny, czyli słowa. Choć brzmi to prosto, uwzględnienie interpunkcji oraz separatorów słów i zdań używanych w różnych językach może być trudne. Do wyznaczenia granic może być konieczne zastosowanie różnych metod.

![tokenizacja](../../../../translated_images/pl/tokenization.1641a160c66cd2d9.webp)
> Tokenizacja zdania z **Dumy i uprzedzenia**. Infografika: [Jen Looper](https://twitter.com/jenlooper)

### Osadzenia

[Osadzenia słów](https://wikipedia.org/wiki/Word_embedding) to sposób numerycznej reprezentacji danych tekstowych. Tworzy się je tak, aby słowa o podobnym znaczeniu lub używane razem grupowały się ze sobą.

![osadzenia słów](../../../../translated_images/pl/embedding.2cf8953c4b3101d1.webp)
> „Mam najwyższy szacunek dla pańskich nerwów, to moi starzy przyjaciele”. — Osadzenia słów dla zdania z **Dumy i uprzedzenia**. Infografika: [Jen Looper](https://twitter.com/jenlooper)

✅ Wypróbuj [to ciekawe narzędzie](https://projector.tensorflow.org/) do eksperymentowania z osadzeniami słów. Kliknięcie słowa pokazuje grupy podobnych słów: „toy” grupuje się z „disney”, „lego”, „playstation” i „console”.

### Analiza składniowa i tagowanie części mowy

Każdemu podzielonemu na tokeny słowu można przypisać część mowy — rzeczownik, czasownik lub przymiotnik. Zdanie `the quick red fox jumped over the lazy brown dog` może zostać oznaczone tagami części mowy w następujący sposób: fox = rzeczownik, jumped = czasownik.

![analiza składniowa](../../../../translated_images/pl/parse.d0c5bbe1106eae8f.webp)

> Analiza składniowa zdania z **Dumy i uprzedzenia**. Infografika: [Jen Looper](https://twitter.com/jenlooper)

Analiza składniowa polega na rozpoznawaniu, które słowa są ze sobą powiązane w zdaniu — na przykład `the quick red fox jumped` to sekwencja przymiotnik-rzeczownik-czasownik, odrębna od sekwencji `lazy brown dog` .  

### Częstotliwość słów i fraz

Przydatnym sposobem analizy dużego zbioru tekstów jest utworzenie słownika zawierającego interesujące słowa lub frazy oraz informację o tym, jak często występują. Fraza `the quick red fox jumped over the lazy brown dog` ma częstotliwość występowania równą 2 dla słowa „the”.

Przyjrzyjmy się przykładowemu tekstowi, w którym policzymy częstotliwość słów. Wiersz Rudyarda Kiplinga „The Winners” zawiera następującą zwrotkę:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Ponieważ częstotliwość fraz może — w zależności od potrzeb — rozróżniać wielkość liter lub nie, fraza `a friend` występuje 2 razy, a fraza `the` występuje 6 razy, zaś fraza `travels` 2 razy.

### N-gramy

Tekst można podzielić na ciągi słów o określonej długości: pojedyncze słowo to (unigram), dwa słowa to (bigramy), trzy słowa to (trigramy) a dowolna liczba słów to (n-gramy).

Na przykład `the quick red fox jumped over the lazy brown dog` przy wartości n-gramu równej 2 powstają następujące n-gramy:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Łatwiej może być wyobrazić to sobie jako przesuwające się okno obejmujące zdanie. Oto przykład dla n-gramów składających się z 3 słów; n-gram w każdym zdaniu jest pogrubiony:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![Przesuwające się okno n-gramów](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Wartość n-gramu: 3. Infografika: [Jen Looper](https://twitter.com/jenlooper)

### Ekstrakcja fraz rzeczownikowych

W większości zdań rzeczownik pełni funkcję podmiotu lub dopełnienia. W języku angielskim często można go rozpoznać po poprzedzającym go przedimku „a”, „an” lub „the”. Rozpoznawanie podmiotu lub dopełnienia przez „wyodrębnianie frazy rzeczownikowej” to typowe zadanie NLP, wykonywane podczas próby zrozumienia znaczenia zdania.

✅ Czy w zdaniu „Nie potrafię sobie przypomnieć godziny, miejsca, wyglądu ani słów, które położyły podwaliny. To było tak dawno temu. Znalazłam się w samym środku wydarzeń, zanim zrozumiałam, że się zaczęły” potrafisz wskazać frazy rzeczownikowe?

W zdaniu `the quick red fox jumped over the lazy brown dog` występują 2 frazy rzeczownikowe: **quick red fox** oraz **lazy brown dog**.

### Analiza sentymentu

Zdanie lub tekst można przeanalizować pod kątem sentymentu, czyli tego, jak *pozytywny* lub *negatywny* jest. Sentyment mierzy się za pomocą *polaryzacji* oraz *obiektywności/i subiektywności*. Polaryzację mierzy się w zakresie od -1,0 do 1,0 (od negatywnej do pozytywnej) a obiektywność w zakresie od 0,0 do 1,0 (od najbardziej obiektywnej do najbardziej subiektywnej).

✅ Później dowiesz się, że istnieją różne sposoby określania sentymentu z wykorzystaniem uczenia maszynowego. Jednym z nich jest użycie listy słów i fraz, które ekspert oznaczył jako pozytywne lub negatywne, a następnie zastosowanie tego modelu do tekstu w celu obliczenia wyniku polaryzacji. Czy widzisz, w jakich sytuacjach takie podejście sprawdziłoby się dobrze, a w jakich gorzej?

### Odmiana

Odmiana pozwala uzyskać liczbę pojedynczą lub mnogą danego słowa.

### Lematyzacja

Leksem *lemma* to forma podstawowa lub hasłowa grupy wyrazów, na przykład *flew*, *flies*, *flying* mają wspólny leksem będący czasownikiem *fly*.

Badaczom NLP przydatne są również dostępne bazy danych, a zwłaszcza:

### WordNet

[WordNet](https://wordnet.princeton.edu/) to baza danych zawierająca słowa, synonimy, antonimy i wiele innych informacji o każdym słowie w wielu językach. Jest niezwykle przydatna przy tworzeniu tłumaczeń, korektorów pisowni i narzędzi językowych dowolnego rodzaju.

## Biblioteki NLP

Na szczęście nie musisz samodzielnie tworzyć wszystkich tych rozwiązań — dostępne są doskonałe biblioteki Pythona, które znacznie ułatwiają pracę programistom bez specjalizacji w przetwarzaniu języka naturalnego lub uczeniu maszynowym. W kolejnych lekcjach poznasz więcej przykładów, a tutaj dowiesz się o kilku przydatnych rozwiązaniach, które pomogą Ci w następnym zadaniu.

### Ćwiczenie — korzystanie z biblioteki `TextBlob` biblioteki

Skorzystajmy z biblioteki TextBlob, która udostępnia przydatne API do wykonywania tego typu zadań. TextBlob „stoi na barkach gigantów: [NLTK](https://nltk.org) i [pattern](https://github.com/clips/pattern), a ponadto dobrze współpracuje z obiema bibliotekami”. Jego API zawiera wiele wbudowanych rozwiązań uczenia maszynowego.

> Uwaga: Przydatny [przewodnik szybkiego startu](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) dla TextBlob jest dostępny dla doświadczonych programistów Pythona 

Przy próbie rozpoznawania *fraz rzeczownikowych*, TextBlob oferuje kilka ekstraktorów do wyszukiwania fraz rzeczownikowych. 

1. Przyjrzyj się `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Co tu się dzieje? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) to „ekstraktor fraz rzeczownikowych, który wykorzystuje analizę składników zdania, wytrenowaną na korpusie treningowym ConLL-2000”. ConLL-2000 odnosi się do konferencji Computational Natural Language Learning z 2000 roku. Co roku podczas konferencji odbywały się warsztaty poświęcone trudnemu problemowi NLP; w 2000 roku zajmowano się wyodrębnianiem fraz rzeczownikowych. Model wytrenowano na Wall Street Journal, wykorzystując „sekcje 15–18 jako dane treningowe (211727 tokenów) a sekcję 20 jako dane testowe (47377 tokenów)”. Zastosowane procedury możesz znaleźć [tutaj](https://www.clips.uantwerpen.be/conll2000/chunking/) a [wyniki](https://ifarm.nl/erikt/research/np-chunking.html).

### Wyzwanie — ulepszanie bota za pomocą NLP

W poprzedniej lekcji zbudowałeś bardzo prostego bota do pytań i odpowiedzi. Teraz sprawisz, że Marvin będzie nieco bardziej empatyczny, analizując sentyment wypowiedzi użytkownika i wyświetlając dopasowaną odpowiedź. Trzeba też rozpoznać `noun_phrase` i zapytać o niego.

Oto kroki, które należy wykonać, aby zbudować lepszego bota konwersacyjnego:

1. Wyświetl instrukcje objaśniające użytkownikowi, jak rozmawiać z botem
2. Rozpocznij pętlę 
   1. Pobierz dane wejściowe od użytkownika
   2. Jeśli użytkownik chce zakończyć, zakończ działanie
   3. Przetwórz dane wejściowe użytkownika i określ odpowiednią odpowiedź uwzględniającą sentyment
   4. Jeśli w analizowanym sentymencie zostanie wykryta fraza rzeczownikowa, utwórz jej liczbę mnogą i poproś o więcej informacji na ten temat
   5. Wyświetl odpowiedź
3. wróć do kroku 2

Oto fragment kodu do określania sentymentu za pomocą TextBlob. Zwróć uwagę, że istnieją tylko cztery *poziomy* odpowiedzi uwzględniającej sentyment (ale możesz dodać ich więcej):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Oto przykładowy wynik, który może Cię naprowadzić (wypowiedzi użytkownika znajdują się w wierszach rozpoczynających się od >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Jedno z możliwych rozwiązań zadania znajdziesz [tutaj](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Sprawdź swoją wiedzę

1. Czy uważasz, że empatyczne odpowiedzi „oszukałyby” kogoś i sprawiły, że pomyślałby, iż bot naprawdę go rozumie?
2. Czy rozpoznawanie frazy rzeczownikowej sprawia, że bot wydaje się bardziej „wiarygodny”?
3. Dlaczego wyodrębnianie „frazy rzeczownikowej” ze zdania może być przydatne?

---

Zaimplementuj bota z poprzedniego sprawdzianu wiedzy i przetestuj go na znajomym. Czy potrafi go oszukać? Czy potrafisz sprawić, by Twój bot był bardziej „wiarygodny”?

## 🚀 Wyzwanie

Wybierz zadanie z poprzedniego sprawdzianu wiedzy i spróbuj je zaimplementować. Przetestuj bota na znajomym. Czy potrafi go oszukać? Czy potrafisz sprawić, by Twój bot był bardziej „wiarygodny”?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Powtórka i samodzielna nauka

W kilku kolejnych lekcjach dowiesz się więcej o analizie sentymentu. Zapoznaj się z tą ciekawą techniką, czytając artykuły takie jak te na stronie [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Zadanie 

[Spraw, by bot odpowiadał](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->