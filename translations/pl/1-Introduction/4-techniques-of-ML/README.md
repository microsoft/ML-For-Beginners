# Techniki uczenia maszynowego

Proces tworzenia, używania i utrzymywania modeli uczenia maszynowego oraz danych, na których są one oparte, znacznie różni się od wielu innych procesów programistycznych. W tej lekcji wyjaśnimy, na czym polega ten proces, i przedstawimy najważniejsze techniki, które warto znać. Nauczysz się:

- Rozumieć na ogólnym poziomie procesy leżące u podstaw uczenia maszynowego.
- Poznawać podstawowe pojęcia, takie jak „modele”, „przewidywania” i „dane treningowe”.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Uczenie maszynowe dla początkujących — techniki uczenia maszynowego](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film omawiający tę lekcję.

## Wprowadzenie

Ogólnie rzecz biorąc, proces tworzenia modeli uczenia maszynowego (ML) składa się z kilku etapów:

1. **Określenie pytania**. Większość procesów ML zaczyna się od pytania, na które nie da się odpowiedzieć za pomocą prostego programu warunkowego ani mechanizmu opartego na regułach. Pytania te często dotyczą przewidywań opartych na zbiorze danych.
2. **Zbieranie i przygotowywanie danych**. Aby odpowiedzieć na swoje pytanie, potrzebujesz danych. Jakość, a czasami także ilość danych, zdecyduje o tym, jak dobrze uda Ci się odpowiedzieć na początkowe pytanie. Wizualizacja danych jest ważnym elementem tego etapu. Obejmuje on również podział danych na zbiór treningowy i testowy, potrzebny do zbudowania modelu.
3. **Wybór metody trenowania**. W zależności od pytania i charakteru danych musisz wybrać sposób trenowania modelu, który najlepiej odzwierciedli dane i umożliwi dokładne przewidywania. Ten etap procesu ML wymaga specjalistycznej wiedzy, a często także wielu eksperymentów.
4. **Trenowanie modelu**. Za pomocą danych treningowych i różnych algorytmów wytrenujesz model, aby rozpoznawał wzorce w danych. Model może wykorzystywać wewnętrzne wagi, które można dostosowywać tak, aby przy tworzeniu lepszego modelu niektóre części danych miały większe znaczenie niż inne.
5. **Ocena modelu**. Używasz danych, których model wcześniej nie widział (swoich danych testowych) z zebranego zbioru, aby sprawdzić, jak działa model.
6. **Dostrajanie parametrów**. Na podstawie wyników modelu możesz powtórzyć proces z innymi parametrami, czyli zmiennymi kontrolującymi działanie algorytmów użytych do trenowania modelu.
7. **Przewidywanie**. Użyj nowych danych wejściowych, aby sprawdzić dokładność modelu.

## Jakie pytanie zadać

Komputery są szczególnie dobre w odkrywaniu ukrytych wzorców w danych. Ta umiejętność jest bardzo przydatna dla badaczy, którzy zadają pytania dotyczące danej dziedziny, ale nie mogą łatwo znaleźć na nie odpowiedzi, tworząc mechanizm reguł warunkowych. Na przykład w zadaniu aktuarialnym analityk danych mógłby opracować ręcznie stworzone reguły dotyczące śmiertelności palaczy i osób niepalących.

Jednak gdy uwzględni się wiele innych zmiennych, model ML może skuteczniej przewidywać przyszłe wskaźniki śmiertelności na podstawie wcześniejszej historii zdrowotnej. Bardziej optymistycznym przykładem może być prognozowanie pogody na kwiecień w danej lokalizacji na podstawie danych obejmujących szerokość i długość geograficzną, zmiany klimatu, odległość od oceanu, wzorce prądu strumieniowego i wiele innych czynników.

✅ Ta [prezentacja](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) o modelach pogodowych przedstawia historyczne spojrzenie na wykorzystanie ML w analizie pogody.  

## Zadania przed rozpoczęciem budowy

Zanim zaczniesz budować model, musisz wykonać kilka zadań. Aby sprawdzić swoje pytanie i sformułować hipotezę na podstawie przewidywań modelu, musisz określić i skonfigurować kilka elementów.

### Dane

Aby móc z pewnością odpowiedzieć na swoje pytanie, potrzebujesz odpowiedniej ilości danych właściwego rodzaju. Na tym etapie musisz zrobić dwie rzeczy:

- **Zbieranie danych**. Pamiętając o poprzedniej lekcji dotyczącej sprawiedliwości w analizie danych, zbieraj dane uważnie. Zwracaj uwagę na ich źródła i ewentualne nieodłączne uprzedzenia, a także dokumentuj ich pochodzenie.
- **Przygotowywanie danych**. Proces przygotowywania danych składa się z kilku etapów. Jeśli dane pochodzą z różnych źródeł, być może trzeba je połączyć i znormalizować. Jakość i ilość danych można poprawić na różne sposoby, na przykład zamieniając ciągi znaków na liczby (tak jak robimy to w [Klastrowanie](../../5-Clustering/1-Visualize/README.md)). Możesz też wygenerować nowe dane na podstawie oryginalnych (tak jak robimy to w [Klasyfikacji](../../4-Classification/1-Introduction/README.md)). Możesz oczyścić i edytować dane (tak jak zrobimy to przed lekcją o [Aplikacji internetowej](../../3-Web-App/README.md) lekcji). W zależności od zastosowanych technik trenowania może być też konieczne losowe przemieszanie danych.

✅ Po zebraniu i przetworzeniu danych sprawdź, czy ich struktura pozwoli Ci odpowiedzieć na założone pytanie. Może się okazać, że dane nie sprawdzą się w danym zadaniu, jak przekonamy się podczas naszych lekcji o [Klastrowaniu](../../5-Clustering/1-Visualize/README.md) lekcji!

### Cechy i zmienna docelowa

Pewna [cecha](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) jest mierzalną właściwością danych. W wielu zbiorach danych jest przedstawiana jako nagłówek kolumny, na przykład „data”, „rozmiar” lub „kolor”. Zmienna cechowa, zwykle oznaczana jako `X` w kodzie, reprezentuje zmienną wejściową używaną do trenowania modelu.

Zmienna docelowa to to, co próbujesz przewidzieć. Zmienna docelowa, zwykle oznaczana jako `y` w kodzie, reprezentuje odpowiedź na pytanie, które chcesz zadać swoim danym: jaki **kolor** dyni będzie najtańszy w grudniu? Które dzielnice San Francisco będą miały najlepszą **cenę**? Czasami zmienna docelowa jest również nazywana atrybutem etykiety.

### Wybór zmiennej cechowej

🎓 **Wybór i ekstrakcja cech** Skąd wiadomo, którą zmienną wybrać podczas tworzenia modelu? Prawdopodobnie przeprowadzisz proces wyboru cech lub ekstrakcji cech, aby wybrać zmienne, które pozwolą uzyskać najwydajniejszy model. Nie są to jednak te same rzeczy: „Ekstrakcja cech tworzy nowe cechy na podstawie funkcji cech oryginalnych, podczas gdy wybór cech zwraca podzbiór cech” ([źródło](https://wikipedia.org/wiki/Feature_selection))

### Wizualizacja danych

Ważnym elementem zestawu narzędzi analityka danych jest możliwość wizualizowania danych za pomocą świetnych bibliotek, takich jak Seaborn czy MatPlotLib. Wizualne przedstawienie danych może pomóc odkryć ukryte korelacje, które da się wykorzystać. Wizualizacje mogą również pomóc wykryć uprzedzenia lub niezrównoważone dane (jak przekonamy się podczas [Klasyfikacji](../../4-Classification/2-Classifiers-1/README.md)).

### Podział zbioru danych

Przed trenowaniem musisz podzielić zbiór danych na co najmniej dwie części o różnej wielkości, które nadal dobrze reprezentują dane.

- **Treningowy**. Ta część zbioru danych służy do trenowania modelu. Stanowi większość oryginalnego zbioru danych.
- **Testowy**. Zbiór testowy to niezależna grupa danych, często zebrana z oryginalnego zbioru, której używasz do sprawdzenia skuteczności zbudowanego modelu.
- **Walidacyjny**. Zbiór walidacyjny to mniejsza, niezależna grupa przykładów, której używasz do dostrajania hiperparametrów modelu lub jego architektury, aby poprawić jego działanie. W zależności od wielkości danych i zadanego pytania być może nie trzeba tworzyć tego trzeciego zbioru (jak wspominamy w [Prognozowaniu szeregów czasowych](../../7-TimeSeries/1-Introduction/README.md)).

## Budowanie modelu

Korzystając z danych treningowych, starasz się zbudować model, czyli statystyczną reprezentację danych, za pomocą różnych algorytmów, aby **wytrenować** go. Trenowanie modelu polega na dostarczaniu mu danych, co pozwala mu przyjmować założenia dotyczące dostrzeżonych wzorców, a następnie je weryfikować i akceptować lub odrzucać.

### Wybór metody trenowania

W zależności od pytania i charakteru danych wybierzesz metodę trenowania modelu. Przeglądając [dokumentację Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — biblioteki używanej w tym kursie — poznasz wiele sposobów trenowania modelu. W zależności od swojego doświadczenia być może trzeba będzie wypróbować kilka różnych metod, aby zbudować najlepszy model. Prawdopodobnie przejdziesz proces, w którym analitycy danych oceniają skuteczność modelu, podając mu wcześniej niewidziane dane, sprawdzając dokładność, uprzedzenia i inne problemy obniżające jakość, a następnie wybierając najodpowiedniejszą metodę trenowania do danego zadania.

### Trenowanie modelu

Mając dane treningowe, możesz je dopasować, aby utworzyć model. W wielu bibliotekach ML znajdziesz kod „model.fit” — właśnie wtedy przekazujesz zmienną cechową jako tablicę wartości (zwykle „X”) oraz zmienną docelową (zwykle „y”).

### Ocena modelu

Po zakończeniu procesu trenowania (wytrenowanie dużego modelu może wymagać wielu iteracji, czyli „epok”)możesz ocenić jakość modelu, używając danych testowych do sprawdzenia jego działania. Jest to podzbiór oryginalnych danych, którego model wcześniej nie analizował. Możesz wyświetlić tabelę z zestawem miar jakości modelu.

🎓 **Dopasowanie modelu**

W kontekście uczenia maszynowego dopasowanie modelu odnosi się do dokładności jego funkcji bazowej podczas analizowania nieznanych mu danych.

🎓 **Niedopasowanie** i **przeuczenie** to częste problemy obniżające jakość modelu. Występują, gdy model jest dopasowany zbyt słabo lub zbyt dobrze. W rezultacie przewidywania są albo zbyt ściśle, albo zbyt luźno dopasowane do danych treningowych. Model przeuczony zbyt dobrze przewiduje dane treningowe, ponieważ nauczył się szczegółów i szumu zawartych w tych danych. Model niedopasowany nie jest dokładny, ponieważ nie potrafi poprawnie analizować ani danych treningowych, ani danych, których jeszcze nie „widział”.

![model przeuczony](../../../../translated_images/pl/overfitting.1c132d92bfd93cb6.webp)
> Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)

## Dostrajanie parametrów

Po zakończeniu początkowego trenowania sprawdź jakość modelu i zastanów się, czy można ją poprawić przez dostrojenie jego „hiperparametrów”. Więcej informacji o tym procesie znajdziesz [w dokumentacji](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Przewidywanie

To moment, w którym możesz użyć zupełnie nowych danych, aby sprawdzić dokładność modelu. W przypadku „stosowanego” ML, gdy tworzysz zasoby internetowe, które wykorzystają model w środowisku produkcyjnym, proces ten może obejmować zbieranie danych od użytkowników (na przykład naciśnięcie przycisku) w celu ustawienia zmiennej i przekazania jej do modelu w celu wyciągnięcia wniosków lub oceny.

W tych lekcjach dowiesz się, jak wykorzystać te etapy do przygotowywania, budowania, testowania i oceniania modeli oraz tworzenia przewidywań — poznasz te i inne działania analityka danych, rozwijając swoje umiejętności na drodze do zostania inżynierem ML typu „full stack”.

---

## 🚀Wyzwanie

Narysuj schemat blokowy przedstawiający etapy pracy specjalisty ML. Na którym etapie jesteś teraz? Na którym przewidujesz trudności? Co wydaje Ci się łatwe?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Powtórka i samodzielna nauka

Poszukaj w internecie wywiadów z analitykami danych, którzy opowiadają o swojej codziennej pracy. Oto [jeden](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Zadanie

[Przeprowadź wywiad z analitykiem danych](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->