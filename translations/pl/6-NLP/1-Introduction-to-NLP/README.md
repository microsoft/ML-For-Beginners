# Wprowadzenie do przetwarzania języka naturalnego

Ta lekcja obejmuje krótką historię i ważne pojęcia związane z *przetwarzaniem języka naturalnego*, — dziedziną będącą podobszarem *lingwistyki komputerowej*.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Wprowadzenie

NLP, jak powszechnie nazywa się tę dziedzinę, jest jednym z najbardziej znanych obszarów, w których uczenie maszynowe znalazło zastosowanie i jest wykorzystywane w oprogramowaniu produkcyjnym.

✅ Czy potrafisz wymienić używane na co dzień oprogramowanie, które prawdopodobnie wykorzystuje NLP? A co z programami do edycji tekstu lub aplikacjami mobilnymi, z których regularnie korzystasz?

Dowiesz się o:

- **Idei języków**. Tym, jak rozwijały się języki i jakie były główne obszary badań.
- **Definicjach i pojęciach**. Poznasz również definicje i pojęcia związane z przetwarzaniem tekstu przez komputery, w tym analizą składniową, gramatyką oraz rozpoznawaniem rzeczowników i czasowników. W tej lekcji znajdziesz kilka zadań programistycznych i poznasz kilka ważnych pojęć, które wykorzystasz później, pisząc kod w kolejnych lekcjach.

## Lingwistyka komputerowa

Lingwistyka komputerowa to dziedzina badań i rozwoju, która od wielu dziesięcioleci zajmuje się tym, jak komputery mogą pracować z językami, a nawet je rozumieć, tłumaczyć i się nimi komunikować. Przetwarzanie języka naturalnego (NLP) to pokrewna dziedzina skupiająca się na tym, jak komputery mogą przetwarzać „naturalne”, czyli ludzkie języki.

### Przykład — dyktowanie w telefonie

Jeśli kiedykolwiek dyktowałeś coś do telefonu zamiast pisać albo zadałeś pytanie wirtualnemu asystentowi, Twoja wypowiedź została przekształcona w tekst, a następnie przetworzona lub *przeanalizowana składniowo* na podstawie użytego przez Ciebie języka. Wykryte słowa kluczowe zostały następnie przekształcone do formatu, który telefon lub asystent mógł zrozumieć i na który mógł zareagować.

![rozumienie](../../../../translated_images/pl/comprehension.619708fc5959b0f6.webp)
> Prawdziwe rozumienie języka jest trudne! Ilustracja autorstwa [Jen Looper](https://twitter.com/jenlooper)

### Jak powstaje ta technologia?

Jest to możliwe, ponieważ ktoś napisał program komputerowy, który to robi. Kilkadziesiąt lat temu niektórzy autorzy science fiction przewidywali, że ludzie będą rozmawiać z komputerami, a komputery zawsze będą dokładnie rozumieć, co mają na myśli. Niestety, okazało się, że to problem trudniejszy, niż wielu sobie wyobrażało. Choć dziś rozumiemy go znacznie lepiej, osiągnięcie „doskonałego” przetwarzania języka naturalnego w zakresie rozumienia znaczenia zdań nadal wiąże się z poważnymi wyzwaniami. Szczególnie trudno jest zrozumieć humor lub wykryć emocje, takie jak sarkazm, w zdaniu.

Być może pamiętasz teraz lekcje w szkole, podczas których nauczyciel omawiał części mowy w zdaniu. W niektórych krajach uczniowie uczą się gramatyki i językoznawstwa jako osobnego przedmiotu, ale w wielu miejscach zagadnienia te są częścią nauki języka: ojczystego, w szkole podstawowej, podczas (nauki czytania i pisania) albo drugiego języka w szkole ponadpodstawowej czy średniej. Nie martw się, jeśli nie potrafisz odróżniać rzeczowników od czasowników ani przysłówków od przymiotników!

Jeśli masz trudności z rozróżnieniem *czasu teraźniejszego prostego* i *czasu teraźniejszego ciągłego*, nie jesteś sam. To trudne zagadnienie dla wielu osób, nawet dla rodzimych użytkowników języka. Dobra wiadomość jest taka, że komputery świetnie radzą sobie ze stosowaniem formalnych reguł, a Ty nauczysz się pisać kod, który potrafi *analizować składniowo* zdania równie dobrze jak człowiek. Większym wyzwaniem, które omówisz później, jest rozumienie *znaczenia*, i *wydźwięku emocjonalnego*, zdania.

## Wymagania wstępne

Głównym wymaganiem wstępnym do tej lekcji jest umiejętność czytania i rozumienia jej języka. Nie ma tu zadań matematycznych ani równań do rozwiązania. Choć autor napisał tę lekcję po angielsku, została ona również przetłumaczona na inne języki, więc możesz czytać jej tłumaczenie. W przykładach wykorzystano kilka różnych języków, aby (porównać zasady gramatyczne obowiązujące w różnych językach). Nie zostały one *przetłumaczone* , ale tekst objaśniający już tak, więc znaczenie powinno być jasne.

W zadaniach programistycznych będziesz korzystać z języka Python, a przykłady przygotowano w Pythonie 3.8.

W tej części będziesz potrzebować i korzystać z:

- **Znajomości Pythona 3**.  Znajomości programowania w Pythonie 3; w tej lekcji wykorzystamy dane wejściowe, pętle, odczyt plików i tablice.
- **Visual Studio Code + rozszerzenie**. Będziemy korzystać z Visual Studio Code i jego rozszerzenia Python. Możesz też użyć wybranego przez siebie środowiska IDE dla Pythona.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) to uproszczona biblioteka do przetwarzania tekstu dla Pythona. Postępuj zgodnie z instrukcjami na stronie TextBlob, aby zainstalować ją w swoim systemie (i zainstalować również korpusy, jak pokazano poniżej):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Wskazówka: możesz uruchamiać Pythona bezpośrednio w środowiskach VS Code. Więcej informacji znajdziesz w [dokumentacji](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Rozmowa z maszynami

Historia prób nakłonienia komputerów do rozumienia ludzkiego języka sięga dziesięcioleci wstecz, a jednym z pierwszych naukowców, którzy zainteresowali się przetwarzaniem języka naturalnego, był *Alan Turing*.

### „Test Turinga”

Kiedy Turing prowadził badania nad *sztuczną inteligencją* w latach 50. XX wieku, zastanawiał się, czy można przeprowadzić test konwersacyjny z udziałem człowieka i komputera (za pośrednictwem korespondencji tekstowej) tak, aby człowiek uczestniczący w rozmowie nie wiedział, czy rozmawia z drugim człowiekiem, czy z komputerem.

Jeśli po pewnym czasie rozmowy człowiek nie potrafiłby ustalić, czy odpowiedzi pochodzą od komputera, czy nie, czy można by powiedzieć, że komputer *myśli*?

### Inspiracja — „gra w naśladownictwo”

Pomysł ten zaczerpnięto z gry towarzyskiej o nazwie *Gra w naśladownictwo* w której przesłuchujący przebywa sam w pokoju i ma ustalić, która z dwóch osób (znajdujących się w innym pokoju) jest mężczyzną, a która kobietą. Przesłuchujący może wysyłać wiadomości i musi wymyślać pytania, na które pisemne odpowiedzi pozwolą ustalić płeć tajemniczej osoby. Oczywiście osoby w drugim pokoju próbują zmylić przesłuchującego, odpowiadając w sposób, który ma go wprowadzić w błąd lub zdezorientować, a jednocześnie sprawiać wrażenie szczerych odpowiedzi.

### Tworzenie Elizy

W latach 60. XX wieku naukowiec z MIT o nazwisku *Joseph Weizenbaum* stworzył [*Elizę*](https://wikipedia.org/wiki/ELIZA), komputerową „terapeutkę”, która zadawała pytania i sprawiała wrażenie, że rozumie odpowiedzi człowieka. Eliza potrafiła jednak analizować składnię zdań i rozpoznawać niektóre konstrukcje gramatyczne oraz słowa kluczowe, by udzielać sensownych odpowiedzi, ale nie można było powiedzieć, że *rozumie* zdanie. Jeśli Elizie podano zdanie w formacie "**Jestem** <u>smutny</u>”, mogła przestawić i zamienić słowa w zdaniu, tworząc odpowiedź: „Jak długo już jesteś **smutny** <u>?</u>". 

Sprawiało to wrażenie, że Eliza zrozumiała wypowiedź i zadała pytanie uzupełniające, podczas gdy w rzeczywistości zmieniała czas i dodawała kilka słów. Jeśli Eliza nie potrafiła rozpoznać słowa kluczowego, dla którego miała przygotowaną odpowiedź, udzielała losowej odpowiedzi, pasującej do wielu różnych wypowiedzi. Łatwo było ją oszukać — na przykład, gdy użytkownik napisał "**Jesteś** rowerem <u>rowerem</u>”, mogła odpowiedzieć: „Od jak dawna jestem **jestem** rowerem <u>rowerem</u>?”, zamiast udzielić bardziej przemyślanej odpowiedzi.

[![Rozmowa z Elizą](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film o oryginalnym programie ELIZA

> Uwaga: oryginalny opis [Elizy](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) opublikowany w 1966 roku możesz przeczytać, jeśli masz konto ACM. Możesz też przeczytać o Elizie w [Wikipedii](https://wikipedia.org/wiki/ELIZA)

## Ćwiczenie — programowanie prostego bota konwersacyjnego

Bot konwersacyjny, taki jak Eliza, to program, który pobiera dane od użytkownika i sprawia wrażenie, że rozumie je oraz inteligentnie na nie odpowiada. W przeciwieństwie do Elizy nasz bot nie będzie miał wielu reguł, które sprawiałyby wrażenie inteligentnej rozmowy. Będzie miał tylko jedną funkcję: podtrzymywanie rozmowy za pomocą losowych odpowiedzi, które mogą pasować do niemal każdej prostej konwersacji.

### Plan działania

Oto kolejne kroki podczas tworzenia bota konwersacyjnego:

1. Wyświetl instrukcje wyjaśniające użytkownikowi, jak korzystać z bota
2. Rozpocznij pętlę
   1. Pobierz dane od użytkownika
   2. Jeśli użytkownik chce zakończyć, zakończ działanie
   3. Przetwórz dane użytkownika i określ odpowiedź (w tym przypadku odpowiedzią jest losowy wybór z listy możliwych, ogólnych odpowiedzi)
   4. Wyświetl odpowiedź
3. wróć do kroku 2

### Tworzenie bota

Stwórzmy teraz bota. Zaczniemy od zdefiniowania kilku fraz.

1. Stwórz samodzielnie tego bota w Pythonie, korzystając z następujących losowych odpowiedzi:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Oto przykładowy wynik, który może Ci pomóc (dane wprowadzane przez użytkownika znajdują się w wierszach rozpoczynających się od `>`):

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

    Jednym z możliwych rozwiązań tego zadania jest [tutaj](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Wyzwanie

Wybierz jeden z powyższych punktów „Zatrzymaj się i zastanów”, a następnie spróbuj go zaimplementować w kodzie lub zapisać rozwiązanie na papierze w postaci pseudokodu.

W następnej lekcji poznasz kilka innych metod analizy składniowej języka naturalnego i uczenia maszynowego.

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Powtórka i samodzielna nauka

Zapoznaj się z poniższymi materiałami, aby poszerzyć swoją wiedzę.

### Materiały źródłowe

1. Schubert, Lenhart, „Lingwistyka komputerowa”, *Encyklopedia filozofii Stanforda* (wydanie wiosna 2020), Edward N. Zalta (red.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University „O WordNet”. [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Zadanie 

[Wyszukaj bota](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->