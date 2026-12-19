# Typowe zadania i techniki przetwarzania języka naturalnego

W przypadku większości *zadań związanych z przetwarzaniem języka naturalnego* tekst, który ma zostać przetworzony, trzeba podzielić na części, przeanalizować, a wyniki zapisać lub zestawić z regułami i zbiorami danych. Dzięki tym zadaniom programista może ustalić _znaczenie_ lub _intencję_ albo jedynie _częstotliwość_ terminów i słów w tekście.

## [Quiz przed wykładem](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Poznajmy typowe techniki wykorzystywane do przetwarzania tekstu. W połączeniu z uczeniem maszynowym pomagają one skutecznie analizować duże ilości tekstu. Zanim jednak zastosujemy uczenie maszynowe do tych zadań, przyjrzyjmy się problemom, z którymi mierzą się specjaliści od przetwarzania języka naturalnego.

## Typowe zadania w NLP

Tekst, nad którym pracujesz, można analizować na różne sposoby. Możesz wykonywać różne zadania, które pozwolą ci lepiej zrozumieć tekst i wyciągnąć wnioski. Zazwyczaj wykonuje się je w określonej kolejności.

### Tokenizacja

Pierwszym krokiem większości algorytmów NLP jest prawdopodobnie podział tekstu na tokeny, czyli słowa. Choć brzmi to prosto, uwzględnienie interpunkcji oraz separatorów słów i zdań stosowanych w różnych językach może być trudne. Do wyznaczenia granic może być potrzebnych kilka różnych metod.

![tokenizacja](../../../../translated_images/pl/tokenization.1641a160c66cd2d9.webp)
> Tokenizacja zdania z powieści **Duma i uprzedzenie**. Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)

### Osadzenia

[Osadzenia słów](https://wikipedia.org/wiki/Word_embedding) to sposób numerycznej reprezentacji danych tekstowych. Tworzy się je tak, aby słowa o podobnym znaczeniu lub używane razem trafiały do tych samych skupień.

![osadzenia słów](../../../../translated_images/pl/embedding.2cf8953c4b3101d1.webp)
> „Mam najwyższy szacunek dla twoich nerwów, są moimi starymi przyjaciółmi”. — Osadzenia słów dla zdania z powieści **Duma i uprzedzenie**. Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)

✅ Wypróbuj [to ciekawe narzędzie](https://projector.tensorflow.org/) i poeksperymentuj z osadzeniami słów. Kliknięcie słowa pokazuje skupienia podobnych słów: „toy” tworzy skupienie ze słowami „disney”, „lego”, „playstation” i „console”.

### Analiza składniowa i tagowanie części mowy

Każdemu podzielonemu na tokeny słowu można przypisać część mowy — rzeczownik, czasownik lub przymiotnik. Zdanie `the quick red fox jumped over the lazy brown dog` można otagować jako POS, przypisując fox = rzeczownik, a jumped = czasownik.

![analiza składniowa](../../../../translated_images/pl/parse.d0c5bbe1106eae8f.webp)

> Analiza składniowa zdania z powieści **Duma i uprzedzenie**. Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)

Analiza składniowa polega na rozpoznawaniu powiązań między słowami w zdaniu — na przykład `the quick red fox jumped` to sekwencja przymiotnik-rzeczownik-czasownik, odrębna od sekwencji `lazy brown dog` .  

### Częstość występowania słów i fraz

Przydatną metodą analizy dużego zbioru tekstu jest utworzenie słownika wszystkich interesujących słów lub fraz i określenie, jak często występują. Fraza `the quick red fox jumped over the lazy brown dog` występuje z częstością 2 dla przedimka „the”.

Przyjrzyjmy się przykładowemu tekstowi, w którym policzymy częstość występowania słów. Wiersz Rudyarda Kiplinga „The Winners” zawiera następującą zwrotkę:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Ponieważ częstość fraz można liczyć bez rozróżniania wielkości liter lub z uwzględnieniem tego rozróżnienia, fraza `a friend` występuje z częstością 2, a fraza `the` występuje z częstością 6, natomiast fraza `travels` występuje 2 razy.

### N-gramy

Tekst można podzielić na sekwencje słów o ustalonej długości: jedno słowo to (unigram), dwa słowa to (bigramy), trzy słowa to (trigramy) a dowolna liczba słów to (n-gramy).

Na przykład `the quick red fox jumped over the lazy brown dog` przy wyniku n-gramu równym 2 powstają następujące n-gramy:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Łatwiej wyobrazić to sobie jako przesuwające się okno obejmujące kolejne fragmenty zdania. Oto przykład dla n-gramów złożonych z 3 słów; w każdym zdaniu n-gram zaznaczono pogrubieniem:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![przesuwające się okno n-gramów](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Wartość n-gramu równa 3: infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)

### Ekstrakcja fraz rzeczownikowych

W większości zdań występuje rzeczownik pełniący funkcję podmiotu lub dopełnienia. W języku angielskim często można go rozpoznać po poprzedzającym go przedimku „a”, „an” lub „the”. Rozpoznawanie podmiotu lub dopełnienia zdania przez „wyodrębnianie frazy rzeczownikowej” to typowe zadanie w NLP, stosowane przy próbie ustalenia znaczenia zdania.

✅ Czy w zdaniu „Nie potrafię ustalić godziny, miejsca, wyglądu ani słów, które położyły podwaliny. To było tak dawno. Byłem już w samym środku, zanim zorientowałem się, że zacząłem” potrafisz wskazać frazy rzeczownikowe?

W zdaniu `the quick red fox jumped over the lazy brown dog` znajdują się 2 frazy rzeczownikowe: **quick red fox** oraz **lazy brown dog**.

### Analiza nastroju

Zdanie lub tekst można analizować pod kątem nastroju, czyli tego, na ile jest *pozytywny* lub *negatywny* . Nastrój mierzy się za pomocą *polarności* oraz *obiektywności/i subiektywności*. Polarność mierzy się w zakresie od -1,0 do 1,0 (od negatywnej do pozytywnej) a obiektywność w zakresie od 0,0 do 1,0 (od najbardziej obiektywnej do najbardziej subiektywnej).

✅ Później dowiesz się, że istnieją różne sposoby określania nastroju za pomocą uczenia maszynowego. Jednym z nich jest użycie listy słów i fraz oznaczonych przez eksperta jako pozytywne lub negatywne oraz zastosowanie tego modelu do tekstu w celu obliczenia wyniku polarności. Czy widzisz, w jakich sytuacjach takie podejście może się sprawdzić, a w jakich — gorzej?

Narzędzia NLP uczą się wzorców na podstawie tekstów, na których zostały zbudowane, dlatego mogą działać inaczej w różnych językach, dialektach i kontekstach kulturowych. Wynik analizy nastroju może nie uwzględniać sarkazmu, idiomów, zaprzeczeń ani kontekstu rozmowy. Traktuj go jako wskazówkę do dalszej analizy, a nie ocenę danej osoby.

### Odmiana

Odmiana pozwala uzyskać liczbę pojedynczą lub mnogą danego słowa.

### Lematyzacja

A *lemat* to forma podstawowa, czyli hasło dla grupy słów, na przykład *flew*, *flies*, *flying* mają wspólny lemat będący czasownikiem *fly*.

Badaczom NLP przydatne są również bazy danych, w szczególności:

### WordNet

[WordNet](https://wordnet.princeton.edu/) to baza słów, synonimów, antonimów i wielu innych informacji o słowach w różnych językach. Jest niezwykle przydatna przy tworzeniu tłumaczeń, modułów sprawdzania pisowni i wszelkiego rodzaju narzędzi językowych.

## Biblioteki NLP

Na szczęście nie musisz samodzielnie tworzyć tych wszystkich technik. Dostępne są doskonałe biblioteki Pythona, dzięki którym mogą z nich korzystać również programiści niespecjalizujący się w przetwarzaniu języka naturalnego ani uczeniu maszynowym. W kolejnych lekcjach znajdziesz więcej przykładów, a tutaj poznasz kilka przydatnych rozwiązań, które pomogą ci w następnym zadaniu.

### Ćwiczenie — korzystanie z biblioteki `TextBlob` biblioteki

Skorzystajmy z biblioteki TextBlob, która udostępnia przydatne API do wykonywania tego rodzaju zadań. TextBlob „stoi na barkach gigantów: [NLTK](https://nltk.org) i [pattern](https://github.com/clips/pattern), a przy tym dobrze współpracuje z obiema”. Jej API zawiera wiele wbudowanych funkcji uczenia maszynowego.

> Uwaga: przydatny [przewodnik szybkiego startu](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) jest dostępny dla TextBlob; polecamy go doświadczonym programistom Pythona 

Przy próbie rozpoznania *fraz rzeczownikowych*, TextBlob udostępnia kilka ekstraktorów fraz rzeczownikowych. 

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

    > Co tu się dzieje? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) to „ekstraktor fraz rzeczownikowych wykorzystujący analizę składników zdania, wytrenowany na korpusie treningowym ConLL-2000”. ConLL-2000 odnosi się do konferencji Computational Natural Language Learning z 2000 roku. Co roku podczas konferencji odbywały się warsztaty poświęcone trudnemu problemowi z dziedziny NLP; w 2000 roku tematem było wyodrębnianie grup rzeczownikowych. Model wytrenowano na Wall Street Journal, wykorzystując „sekcje 15–18 jako dane treningowe (211727 tokenów) oraz sekcję 20 jako dane testowe (47377 tokenów)”. Możesz przeczytać [artykuł o wspólnym zadaniu](https://aclanthology.org/W00-0726/) oraz [wyniki](https://ifarm.nl/erikt/research/np-chunking.html).

### Wyzwanie — ulepsz swojego bota za pomocą NLP

W poprzedniej lekcji utworzyłeś bardzo prostego bota do pytań i odpowiedzi. Teraz sprawisz, że Marvin będzie nieco bardziej empatyczny: przeanalizujesz nastrój swojej wypowiedzi i wyświetlisz odpowiedź dopasowaną do nastroju. Trzeba też rozpoznać `noun_phrase` i zapytać o niego.

Oto kroki, które należy wykonać, aby stworzyć lepszego bota konwersacyjnego:

1. Wyświetl instrukcje wyjaśniające użytkownikowi, jak rozmawiać z botem
2. Rozpocznij pętlę 
   1. Pobierz dane wejściowe od użytkownika
   2. Jeśli użytkownik chce zakończyć, zakończ działanie
   3. Przetwórz dane wejściowe użytkownika i określ odpowiednią odpowiedź na podstawie nastroju
   4. Jeśli w analizie nastroju wykryto frazę rzeczownikową, zmień ją na liczbę mnogą i poproś o więcej informacji na ten temat
   5. Wyświetl odpowiedź
3. Wróć do kroku 2

Oto fragment kodu, który określa nastrój za pomocą TextBlob. Zwróć uwagę, że dostępne są tylko cztery *stopnie* nastroju odpowiedzi (ale możesz dodać więcej, jeśli chcesz):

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

Oto przykładowy wynik, który może ci pomóc (dane wejściowe użytkownika znajdują się w wierszach rozpoczynających się od >):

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

Jednym z możliwych rozwiązań zadania jest [to rozwiązanie](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Sprawdź swoją wiedzę

1. Czy uważasz, że empatyczne odpowiedzi mogłyby „zmylić” kogoś i sprawić, że pomyśli, iż bot naprawdę go rozumie?
2. Czy rozpoznawanie fraz rzeczownikowych sprawia, że bot wydaje się bardziej „wiarygodny”?
3. Dlaczego wyodrębnianie „frazy rzeczownikowej” ze zdania może być przydatne?

---

Zaimplementuj bota z poprzedniego sprawdzianu wiedzy i przetestuj go na znajomym. Czy uda mu się go zmylić? Czy potrafisz sprawić, by bot wydawał się bardziej „wiarygodny”?

## 🚀 Wyzwanie

Wybierz zadanie z poprzedniego sprawdzianu wiedzy i spróbuj je zaimplementować. Przetestuj bota na znajomym. Czy uda mu się go zmylić? Czy potrafisz sprawić, by bot wydawał się bardziej „wiarygodny”?

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Powtórka i samodzielna nauka

W kilku kolejnych lekcjach dowiesz się więcej o analizie nastroju. Poszukaj informacji o tej ciekawej technice w artykułach, takich jak te opublikowane w [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Zadanie 

[Spraw, by bot odpowiadał](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->