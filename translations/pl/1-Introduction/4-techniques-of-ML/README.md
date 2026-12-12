# Techniki uczenia maszynowego

Proces tworzenia, używania i utrzymywania modeli uczenia maszynowego oraz danych, z których korzystają, bardzo różni się od wielu innych procesów programistycznych. W tej lekcji wyjaśnimy ten proces i przedstawimy najważniejsze techniki, które warto poznać. Nauczysz się:

- Rozumieć w ogólnym zarysie procesy leżące u podstaw uczenia maszynowego.
- Poznasz podstawowe pojęcia, takie jak „modele”, „predykcje” i „dane treningowe”.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Uczenie maszynowe dla początkujących — techniki uczenia maszynowego](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film omawiający tę lekcję.

## Wprowadzenie

Ogólnie rzecz biorąc, tworzenie (uczenia maszynowego) obejmuje kilka etapów:

1. **Określenie pytania**. Większość procesów uczenia maszynowego rozpoczyna się od zadania pytania, na które nie można odpowiedzieć za pomocą prostego programu warunkowego ani silnika opartego na regułach. Pytania te często dotyczą przewidywań opartych na zbiorze danych.
2. **Zbieranie i przygotowywanie danych**. Aby odpowiedzieć na swoje pytanie, potrzebujesz danych. Ich jakość, a czasem także ilość, zdecyduje o tym, jak dobrze uda Ci się odpowiedzieć na początkowe pytanie. Wizualizacja danych jest ważną częścią tego etapu. Obejmuje on również podział danych na zbiór treningowy i testowy, które posłużą do zbudowania modelu.
3. **Wybór metody treningu**. W zależności od pytania i charakteru danych musisz wybrać sposób trenowania modelu, który najlepiej odzwierciedli dane i pozwoli na dokładne przewidywania. To etap procesu uczenia maszynowego wymagający specjalistycznej wiedzy, a często także wielu eksperymentów.
4. **Trenowanie modelu**. Korzystając z danych treningowych, użyjesz różnych algorytmów, aby wytrenować model rozpoznający wzorce w danych. Model może wykorzystywać wewnętrzne wagi, które można dostosowywać, aby nadać większe znaczenie niektórym częściom danych niż innym i w ten sposób zbudować lepszy model.
5. **Ocena modelu**. Wykorzystujesz dane, których model wcześniej nie widział (czyli dane testowe) z zebranego zbioru, aby sprawdzić działanie modelu.
6. **Dostrajanie parametrów**. Na podstawie wyników modelu możesz powtórzyć proces, używając innych parametrów lub zmiennych sterujących działaniem algorytmów zastosowanych do trenowania modelu.
7. **Przewidywanie**. Użyj nowych danych wejściowych, aby sprawdzić dokładność modelu.

## Jakie pytanie zadać

Komputery szczególnie dobrze radzą sobie z odkrywaniem ukrytych wzorców w danych. Jest to bardzo przydatne dla badaczy, którzy mają pytania dotyczące danej dziedziny, na które trudno odpowiedzieć za pomocą silnika reguł warunkowych. Na przykład w zadaniu aktuarialnym analityk danych może ręcznie opracować reguły dotyczące śmiertelności palaczy i osób niepalących.

Gdy jednak uwzględnimy wiele innych zmiennych, model uczenia maszynowego może skuteczniej przewidywać przyszłe wskaźniki śmiertelności na podstawie wcześniejszej historii zdrowia. Bardziej optymistycznym przykładem może być prognozowanie pogody na kwiecień w danej lokalizacji na podstawie danych obejmujących szerokość i długość geograficzną, zmiany klimatu, odległość od oceanu, układy prądu strumieniowego i inne czynniki.

✅ Ta [prezentacja](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) na temat modeli pogodowych przedstawia historyczny kontekst wykorzystania uczenia maszynowego w analizie pogody.  

## Zadania przed budową modelu

Zanim zaczniesz budować model, musisz wykonać kilka zadań. Aby sprawdzić swoje pytanie i sformułować hipotezę na podstawie przewidywań modelu, musisz określić i skonfigurować kilka elementów.

### Dane

Aby z odpowiednią pewnością odpowiedzieć na swoje pytanie, potrzebujesz dużej ilości danych właściwego rodzaju. Na tym etapie musisz zrobić dwie rzeczy:

- **Zbieranie danych**. Pamiętając o poprzedniej lekcji dotyczącej sprawiedliwości w analizie danych, zbieraj dane uważnie. Zwróć uwagę na ich źródła, potencjalne nieodłączne uprzedzenia oraz udokumentuj ich pochodzenie.
- **Przygotowywanie danych**. Proces przygotowywania danych składa się z kilku etapów. Jeśli dane pochodzą z różnych źródeł, może być konieczne ich zestawienie i normalizacja. Jakość i ilość danych można poprawić na różne sposoby, na przykład zamieniając ciągi znaków na liczby (tak jak robimy to w [klasteryzacji](../../5-Clustering/1-Visualize/README.md)). Możesz też wygenerować nowe dane na podstawie oryginalnych, (tak jak robimy to w [klasyfikacji](../../4-Classification/1-Introduction/README.md)). Możesz również oczyścić i edytować dane, (tak jak zrobimy to przed [aplikacji internetowej](../../3-Web-App/README.md) lekcją). W zależności od zastosowanych technik treningowych może być też konieczne losowe przetasowanie danych.

✅ Po zebraniu i przetworzeniu danych poświęć chwilę na sprawdzenie, czy ich struktura pozwoli Ci odpowiedzieć na założone pytanie. Może się okazać, że dane nie sprawdzą się dobrze w danym zadaniu, jak przekonamy się w naszych lekcjach dotyczących [klasteryzacji](../../5-Clustering/1-Visualize/README.md) .!

### Cechy i zmienna docelowa

Każda [cecha](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) jest mierzalną właściwością danych. W wielu zbiorach danych jest przedstawiana jako nagłówek kolumny, na przykład „data”, „rozmiar” lub „kolor”. Zmienna cechy, zwykle oznaczana jako `X` w kodzie, jest zmienną wejściową wykorzystywaną do trenowania modelu.

Zmienna docelowa to `y` w kodzie zwykle oznaczana jako, reprezentuje odpowiedź na pytanie, które chcesz zadać swoim danym: w grudniu, jaki **kolor** dynie będą najtańsze? W San Francisco, które dzielnice będą miały najlepsze ceny nieruchomości **ceny**? Czasami zmienna docelowa jest też nazywana atrybutem etykiety.

### Wybór zmiennej cechy

🎓 **Wybór cech i ekstrakcja cech** Skąd wiadomo, którą zmienną wybrać podczas budowania modelu? Prawdopodobnie przeprowadzisz proces wyboru cech lub ekstrakcji cech, aby wybrać odpowiednie zmienne i uzyskać jak najwydajniejszy model. Nie są to jednak te same procesy: „Ekstrakcja cech tworzy nowe cechy na podstawie funkcji oryginalnych cech, natomiast wybór cech zwraca podzbiór cech”. ([źródło](https://wikipedia.org/wiki/Feature_selection))

### Wizualizacja danych

Ważnym elementem warsztatu analityka danych jest możliwość wizualizowania danych za pomocą znakomitych bibliotek, takich jak Seaborn czy MatPlotLib. Wizualna prezentacja danych może pomóc odkryć ukryte korelacje, które można wykorzystać. Wizualizacje mogą także pomóc wykryć uprzedzenia lub brak równowagi w danych (jak przekonamy się w [klasyfikacji](../../4-Classification/2-Classifiers-1/README.md)).

### Podział zbioru danych

Przed rozpoczęciem treningu musisz podzielić zbiór danych na co najmniej dwie części o różnej wielkości, które nadal dobrze odzwierciedlają dane.

- **Treningowy**. Ta część zbioru danych służy do trenowania modelu. Stanowi większość pierwotnego zbioru danych.
- **Testowy**. Zbiór testowy to niezależna grupa danych, często zebrana z oryginalnych danych, której używasz do sprawdzenia działania zbudowanego modelu.
- **Walidacyjny**. Zbiór walidacyjny to mniejsza, niezależna grupa przykładów, której używasz do dostrajania hiperparametrów lub architektury modelu, aby go ulepszyć. W zależności od wielkości zbioru danych i zadanego pytania może nie być konieczne tworzenie tego trzeciego zbioru (jak zauważamy w [prognozowaniu szeregów czasowych](../../7-TimeSeries/1-Introduction/README.md)).

## Budowanie modelu

Korzystając z danych treningowych, starasz się zbudować model, czyli statystyczną reprezentację danych, za pomocą różnych algorytmów, aby go **wytrenować** . Trenowanie modelu polega na zapoznawaniu go z danymi i pozwala mu formułować założenia na temat dostrzeżonych wzorców, a następnie je weryfikować, akceptować lub odrzucać.

### Wybór metody treningu

W zależności od pytania i charakteru danych wybierzesz metodę treningu. Przeglądając [dokumentację Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — biblioteki używanej w tym kursie — poznasz wiele sposobów trenowania modelu. W zależności od swojego doświadczenia może być konieczne wypróbowanie kilku różnych metod, aby zbudować najlepszy model. Prawdopodobnie przejdziesz przez proces, w którym analitycy danych oceniają działanie modelu, podając mu nieznane wcześniej dane, sprawdzając dokładność, uprzedzenia i inne czynniki obniżające jakość oraz wybierając najodpowiedniejszą metodę treningu do danego zadania.

### Trenowanie modelu

Mając dane treningowe, możesz je „dopasować”, aby utworzyć model. Zauważysz, że w wielu bibliotekach uczenia maszynowego pojawia się kod „model.fit” — w tym momencie przekazujesz zmienną cechy jako tablicę wartości (zwykle „X”) oraz zmienną docelową, (zwykle „y”).

### Ocena modelu

Po zakończeniu procesu treningu (wytrenowanie dużego modelu może wymagać wielu iteracji, czyli „epok”)możesz ocenić jakość modelu, używając danych testowych do sprawdzenia jego działania. Ten podzbiór oryginalnych danych nie był wcześniej analizowany przez model. Możesz wyświetlić tabelę z miarami jakości modelu.

🎓 **Dopasowanie modelu**

W kontekście uczenia maszynowego dopasowanie modelu odnosi się do dokładności jego funkcji bazowej podczas analizy nieznanych mu danych.

🎓 **Niedouczenie** i **przeuczenie** to częste problemy obniżające jakość modelu, który dopasowuje się do danych albo zbyt słabo, albo zbyt dobrze. W efekcie model tworzy przewidywania zbyt mocno lub zbyt słabo powiązane z danymi treningowymi. Model przeuczony przewiduje wyniki dla danych treningowych zbyt dobrze, ponieważ nauczył się ich szczegółów i szumu. Model niedouczony jest niedokładny, ponieważ nie potrafi poprawnie analizować ani danych treningowych, ani danych, których jeszcze nie „widział”.

![model przeuczony](../../../../translated_images/pl/overfitting.1c132d92bfd93cb6.webp)
> Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)

## Dostrajanie parametrów

Po zakończeniu początkowego treningu sprawdź jakość modelu i zastanów się, czy można ją poprawić przez zmianę jego „hiperparametrów”. Więcej informacji o tym procesie znajdziesz [w dokumentacji](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Przewidywanie

To moment, w którym możesz użyć zupełnie nowych danych, aby sprawdzić dokładność modelu. W przypadku „stosowanego” uczenia maszynowego, gdy tworzysz aplikacje internetowe wykorzystujące model w środowisku produkcyjnym, proces ten może obejmować zbieranie danych od użytkowników (na przykład naciśnięcie przycisku) w celu ustawienia zmiennej i przekazania jej do modelu do wnioskowania lub oceny.

W tych lekcjach dowiesz się, jak wykonywać te kroki, aby przygotowywać dane, budować i testować modele, oceniać je oraz tworzyć przewidywania — poznasz wszystkie działania analityka danych i nie tylko, rozwijając się na drodze do zostania inżynierem uczenia maszynowego typu „full stack”.

---

## 🚀Wyzwanie

Narysuj schemat blokowy przedstawiający kolejne etapy pracy specjalisty od uczenia maszynowego. Na którym etapie jesteś teraz? Który etap może okazać się trudny? Co wydaje Ci się łatwe?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Powtórka i samodzielna nauka

Wyszukaj w internecie wywiady z analitykami danych, którzy opowiadają o swojej codziennej pracy. Oto [jeden](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Zadanie

[Przeprowadź wywiad z analitykiem danych](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->