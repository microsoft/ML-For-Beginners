# Wprowadzenie do przetwarzania języka naturalnego

Ta lekcja obejmuje krótką historię i ważne pojęcia z zakresu *przetwarzania języka naturalnego*, poddziedzina *lingwistyki komputerowej*.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Wprowadzenie

Przetwarzanie języka naturalnego, powszechnie znane jako NLP, to jeden z najbardziej znanych obszarów, w których uczenie maszynowe znalazło zastosowanie w oprogramowaniu używanym na co dzień.

✅ Czy przychodzi Ci do głowy oprogramowanie, z którego korzystasz codziennie i które prawdopodobnie wykorzystuje NLP? A może programy do edycji tekstu lub aplikacje mobilne, których regularnie używasz?

Dowiesz się o:

- **Idei języków**. Tym, jak rozwijały się języki i jakie były główne obszary ich badań.
- **Definicjach i pojęciach**. Poznasz również definicje i pojęcia dotyczące przetwarzania tekstu przez komputery, w tym analizowania składniowego, gramatyki oraz rozpoznawania rzeczowników i czasowników. Ta lekcja zawiera kilka zadań programistycznych oraz wprowadza kilka ważnych pojęć, których kodowania nauczysz się w kolejnych lekcjach.

## Lingwistyka komputerowa

Lingwistyka komputerowa to dziedzina badań i rozwoju, która od wielu dziesięcioleci zajmuje się tym, jak komputery mogą pracować z językami, a nawet je rozumieć, tłumaczyć i się nimi komunikować. Przetwarzanie języka naturalnego (NLP) to pokrewna dziedzina skupiająca się na tym, jak komputery mogą przetwarzać języki „naturalne”, czyli ludzkie.

### Przykład — dyktowanie w telefonie

Jeśli zdarzyło Ci się dyktować coś telefonowi zamiast pisać albo zadać pytanie wirtualnemu asystentowi, Twoja wypowiedź została przekształcona w tekst, a następnie przetworzona lub *przeanalizowana składniowo* na podstawie języka, w którym mówisz. Wykryte słowa kluczowe zostały następnie przekształcone do formatu, który telefon lub asystent mógł zrozumieć i na który mógł zareagować.

![rozumienie](../../../../translated_images/pl/comprehension.619708fc5959b0f6.webp)
> Prawdziwe rozumienie języka jest trudne! Obraz autorstwa [Jen Looper](https://twitter.com/jenlooper)

### Jak powstaje ta technologia?

Jest to możliwe, ponieważ ktoś napisał program komputerowy, który to robi. Kilkadziesiąt lat temu niektórzy autorzy science fiction przewidywali, że ludzie będą głównie rozmawiać z komputerami, a komputery zawsze będą dokładnie rozumieć, co mają na myśli. Niestety okazało się, że to trudniejszy problem, niż wielu sądziło. Dziś rozumiemy go znacznie lepiej, ale osiągnięcie „doskonałego” przetwarzania języka naturalnego w zakresie rozumienia znaczenia zdania wciąż wiąże się z poważnymi wyzwaniami. Szczególnie trudno jest rozumieć humor lub rozpoznawać emocje, takie jak sarkazm, w zdaniu.

Być może pamiętasz ze szkoły lekcje, na których nauczyciel omawiał części mowy w zdaniu. W niektórych krajach gramatyka i językoznawstwo są nauczane jako osobny przedmiot, ale w wielu krajach zagadnienia te są częścią nauki języka: ojczystego, w szkole podstawowej (nauki czytania i pisania) a być może także drugiego języka, w szkole ponadpodstawowej lub średniej. Nie martw się, jeśli nie potrafisz biegle odróżniać rzeczowników od czasowników ani przysłówków od przymiotników!

Jeśli masz trudności z rozróżnieniem między *czasem teraźniejszym prostym* a *czasem teraźniejszym ciągłym*, nie jesteś w tym osamotniony. To trudne zagadnienie dla wielu osób, nawet dla rodzimych użytkowników języka. Dobra wiadomość jest taka, że komputery świetnie radzą sobie ze stosowaniem formalnych reguł. Nauczysz się pisać kod, który potrafi *analizować składniowo* zdanie równie dobrze jak człowiek. Większym wyzwaniem, które omówisz później, jest zrozumienie *znaczenia*, i *wydźwięku*, zdania.

## Wymagania wstępne

Głównym wymaganiem wstępnym do tej lekcji jest umiejętność czytania i rozumienia jej języka. Nie ma tu zadań ani równań matematycznych do rozwiązania. Pierwotny autor napisał tę lekcję po angielsku, ale została ona również przetłumaczona na inne języki, więc możesz czytać tłumaczenie. W niektórych przykładach użyto różnych języków, aby porównać ich reguły gramatyczne (i zestawić zasady gramatyki różnych języków). Nie zostały one *przetłumaczone* , ale tekst objaśniający już tak, więc znaczenie powinno być jasne.

W zadaniach programistycznych będziesz korzystać z Pythona, a przykłady przygotowano w Pythonie 3.8.

W tej sekcji będą potrzebne:

- **Podstawowa znajomość Pythona 3**.  Znajomość programowania w Pythonie 3. W tej lekcji wykorzystasz dane wejściowe, pętle, odczyt plików i tablice.
- **Visual Studio Code + rozszerzenie**. Będziemy korzystać z Visual Studio Code i jego rozszerzenia Python. Możesz też użyć wybranego przez siebie środowiska IDE dla Pythona.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) to uproszczona biblioteka do przetwarzania tekstu w Pythonie. Postępuj zgodnie z instrukcjami na stronie TextBlob, aby zainstalować ją w swoim systemie (zainstaluj również korpusy, jak pokazano poniżej):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Wskazówka: możesz uruchamiać Pythona bezpośrednio w środowiskach VS Code. Więcej informacji znajdziesz w [dokumentacji](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Rozmowa z maszynami

Historia prób nauczenia komputerów rozumienia ludzkiego języka sięga kilkudziesięciu lat wstecz. Jednym z pierwszych naukowców, którzy zajęli się przetwarzaniem języka naturalnego, był *Alan Turing*.

### „Test Turinga”

Podczas badań nad *sztuczną inteligencją* w latach 50. XX wieku Turing zastanawiał się, czy można przeprowadzić test konwersacyjny z udziałem człowieka i komputera (za pośrednictwem korespondencji tekstowej) w którym człowiek uczestniczący w rozmowie nie wiedziałby, czy rozmawia z innym człowiekiem, czy z komputerem.

Jeśli po określonym czasie rozmowy człowiek nie potrafiłby stwierdzić, czy odpowiedzi pochodzą od komputera, czy nie, czy można by powiedzieć, że komputer *myśli*?

### Inspiracja — „gra w naśladownictwo”

Pomysł ten zaczerpnięto z gry towarzyskiej o nazwie *Gra w naśladownictwo* w której osoba zadająca pytania przebywa sama w pokoju i ma ustalić, która z dwóch osób (w innym pokoju) jest odpowiednio mężczyzną, a która kobietą. Osoba zadająca pytania może wysyłać wiadomości i musi wymyślić takie pytania, by odpowiedzi na piśmie ujawniły płeć tajemniczej osoby. Oczywiście gracze w drugim pokoju próbują zmylić osobę zadającą pytania, odpowiadając w sposób, który ją wprowadzi w błąd lub zdezorientuje, a jednocześnie będzie sprawiał wrażenie szczerej odpowiedzi.

### Opracowanie Elizy

W latach 60. XX wieku naukowiec z MIT o nazwisku *Joseph Weizenbaum* stworzył [*Elizę*](https://wikipedia.org/wiki/ELIZA), komputerową „terapeutkę”, która zadawała człowiekowi pytania i sprawiała wrażenie, jakby rozumiała jego odpowiedzi. Eliza potrafiła jednak analizować składniowo zdania i rozpoznawać określone konstrukcje gramatyczne oraz słowa kluczowe, by udzielać sensownych odpowiedzi, ale nie można było powiedzieć, że *rozumie* zdanie. Jeśli Elizie przedstawiono zdanie o postaci "**Jestem** <u>smutny/smutna</u>” może przestawić i zastąpić słowa w zdaniu, tworząc odpowiedź „Jak długo już **jesteś** <u>smutny/smutna</u>". 

Sprawiało to wrażenie, że Eliza rozumie wypowiedź i zadaje pytanie uzupełniające, podczas gdy w rzeczywistości zmieniała czas gramatyczny i dodawała kilka słów. Jeśli Eliza nie rozpoznawała słowa kluczowego, na które miała przygotowaną odpowiedź, udzielała losowej odpowiedzi, pasującej do wielu różnych wypowiedzi. Elizę można było łatwo zmylić — na przykład, jeśli użytkownik napisał "**Jesteś** rowerem <u>rowerem</u>” mogłaby odpowiedzieć: „Jak długo już **jestem** jestem <u>rowerem</u>?”, zamiast udzielić bardziej przemyślanej odpowiedzi.

[![Rozmowa z Elizą](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Kliknij obraz powyżej, aby obejrzeć film o oryginalnym programie ELIZA

> Uwaga: jeśli masz konto ACM, możesz przeczytać oryginalny opis [Elizy](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) opublikowany w 1966 roku. Możesz też przeczytać o Elizie w serwisie [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Ćwiczenie — programowanie prostego bota konwersacyjnego

Bot konwersacyjny, taki jak Eliza, to program, który pobiera dane od użytkownika i sprawia wrażenie, że rozumie je oraz odpowiada w inteligentny sposób. W przeciwieństwie do Elizy nasz bot nie będzie miał wielu reguł, które sprawiałyby wrażenie inteligentnej rozmowy. Będzie miał tylko jedną umiejętność: podtrzymywanie rozmowy za pomocą losowych odpowiedzi, które mogą pasować do niemal każdej prostej rozmowy.

### Plan

Oto kolejne kroki tworzenia bota konwersacyjnego:

1. Wyświetl instrukcje wyjaśniające użytkownikowi, jak korzystać z bota
2. Rozpocznij pętlę
   1. Pobierz dane wejściowe od użytkownika
   2. Jeśli użytkownik chce zakończyć działanie, zakończ je
   3. Przetwórz dane wejściowe użytkownika i określ odpowiedź (w tym przypadku odpowiedź jest losowo wybierana z listy możliwych, ogólnych odpowiedzi)
   4. Wyświetl odpowiedź
3. wróć do kroku 2

### Tworzenie bota

Stwórzmy teraz bota. Zaczniemy od zdefiniowania kilku zwrotów.

1. Napisz samodzielnie tego bota w Pythonie, korzystając z następujących losowych odpowiedzi:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Poniżej znajdziesz przykładowy wynik, który może Ci pomóc (dane wejściowe użytkownika znajdują się w wierszach zaczynających się od `>`):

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

    Jedno z możliwych rozwiązań zadania znajdziesz [tutaj](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Wyzwanie

Wybierz jeden z powyższych punktów „Zatrzymaj się i zastanów”, a następnie spróbuj zaimplementować go w kodzie lub zapisz rozwiązanie na papierze w postaci pseudokodu.

W następnej lekcji poznasz kilka innych metod analizowania składniowego języka naturalnego oraz uczenia maszynowego.

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Powtórka i samodzielna nauka

Zapoznaj się z poniższymi materiałami źródłowymi, aby poszerzyć swoją wiedzę.

### Materiały źródłowe

1. Schubert, Lenhart, „Lingwistyka komputerowa”, *Stanfordzka encyklopedia filozofii* (wydanie wiosna 2020), Edward N. Zalta (red.), adres URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Uniwersytet Princeton, „O WordNet”. [WordNet](https://wordnet.princeton.edu/). Uniwersytet Princeton. 2010. 

## Zadanie 

[Wyszukaj bota](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->