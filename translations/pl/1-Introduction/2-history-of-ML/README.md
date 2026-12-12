# Historia uczenia maszynowego

![Podsumowanie historii uczenia maszynowego w formie sketchnotki](../../../../translated_images/pl/ml-history.a1bdfd4ce1f464d9.webp)
> Sketchnotka autorstwa [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/3)

---

[![Uczenie maszynowe dla początkujących — historia uczenia maszynowego](https://img.youtube.com/vi/N6wxM4wZ7V0/0.jpg)](https://youtu.be/N6wxM4wZ7V0 "ML for beginners - History of Machine Learning")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film omawiający tę lekcję.

W tej lekcji omówimy najważniejsze etapy w historii uczenia maszynowego i sztucznej inteligencji.

Historia sztucznej inteligencji (SI) jako dziedzina jest nierozerwalnie związana z historią uczenia maszynowego, ponieważ algorytmy i osiągnięcia obliczeniowe, które stanowią podstawę uczenia maszynowego, przyczyniły się do rozwoju SI. Warto pamiętać, że choć te dziedziny jako odrębne obszary badań zaczęły krystalizować się w latach 50. XX wieku, istotne [odkrycia algorytmiczne, statystyczne, matematyczne, obliczeniowe i techniczne](https://wikipedia.org/wiki/Timeline_of_machine_learning) poprzedzały tę epokę i pokrywały się z nią. W rzeczywistości ludzie rozważali te kwestie już od [setek lat](https://wikipedia.org/wiki/History_of_artificial_intelligence): ten artykuł omawia historyczne intelektualne podstawy idei „myślącej maszyny”.

---
## Ważne odkrycia

- 1763, 1812 [Twierdzenie Bayesa](https://wikipedia.org/wiki/Bayes%27_theorem) i jego poprzednicy. Twierdzenie to i jego zastosowania leżą u podstaw wnioskowania, opisując prawdopodobieństwo zajścia zdarzenia na podstawie wcześniejszej wiedzy.
- 1805 [Teoria najmniejszych kwadratów](https://wikipedia.org/wiki/Least_squares) autorstwa francuskiego matematyka Adriena-Marie Legendre’a. Ta teoria, której nauczysz się w module poświęconym regresji, pomaga dopasowywać dane.
- 1913 [Łańcuchy Markowa](https://wikipedia.org/wiki/Markov_chain), nazwane na cześć rosyjskiego matematyka Andrieja Markowa, służą do opisu sekwencji możliwych zdarzeń na podstawie poprzedniego stanu.
- 1957 [Perceptron](https://wikipedia.org/wiki/Perceptron) to rodzaj liniowego klasyfikatora wynalezionego przez amerykańskiego psychologa Franka Rosenblatta, który leży u podstaw postępów w głębokim uczeniu.

---

- 1967 [Metoda najbliższego sąsiada](https://wikipedia.org/wiki/Nearest_neighbor) to algorytm pierwotnie zaprojektowany do wyznaczania tras. W kontekście uczenia maszynowego służy do wykrywania wzorców.
- 1970 [Propagacja wsteczna](https://wikipedia.org/wiki/Backpropagation) służy do trenowania [sieci neuronowych typu feedforward](https://wikipedia.org/wiki/Feedforward_neural_network).
- 1982 [Rekurencyjne sieci neuronowe](https://wikipedia.org/wiki/Recurrent_neural_network) to sztuczne sieci neuronowe wywodzące się z sieci typu feedforward, które tworzą grafy czasowe.

✅ Poszukaj dodatkowych informacji. Jakie inne daty wyróżniają się jako przełomowe w historii uczenia maszynowego i SI?

---
## 1950: Myślące maszyny

Alan Turing, niezwykła postać, uznany w głosowaniu [przeprowadzonym wśród czytelników w 2019 roku](https://wikipedia.org/wiki/Icons:_The_Greatest_Person_of_the_20th_Century) za największego naukowca XX wieku, jest uważany za jednego z tych, którzy położyli podwaliny pod koncepcję „maszyny zdolnej do myślenia”. Zmierzył się z krytykami i własną potrzebą empirycznych dowodów na tę koncepcję, między innymi tworząc [Test Turinga](https://www.bbc.com/news/technology-18475646), który poznasz na lekcjach NLP.

---
## 1956: Letni projekt badawczy w Dartmouth

„Letni projekt badawczy dotyczący sztucznej inteligencji w Dartmouth był przełomowym wydarzeniem dla sztucznej inteligencji jako dziedziny”, a właśnie wtedy ukuto termin „sztuczna inteligencja” ([źródło](https://250.dartmouth.edu/highlights/artificial-intelligence-ai-coined-dartmouth)).

> Każdy aspekt uczenia się lub jakiejkolwiek innej cechy inteligencji można w zasadzie opisać tak precyzyjnie, że da się stworzyć maszynę, która będzie ją symulować.

---

Kierujący badaniami profesor matematyki John McCarthy miał nadzieję „oprzeć się na założeniu, że każdy aspekt uczenia się lub jakiejkolwiek innej cechy inteligencji można w zasadzie opisać tak precyzyjnie, że da się stworzyć maszynę, która będzie ją symulować”. Wśród uczestników był także inny wybitny przedstawiciel tej dziedziny, Marvin Minsky.

Warsztatom przypisuje się zainicjowanie i zainspirowanie kilku dyskusji, między innymi na temat „rozwoju metod symbolicznych, systemów skupionych na ograniczonych dziedzinach (wczesnych systemów eksperckich), a także systemów dedukcyjnych i indukcyjnych”. ([źródło](https://wikipedia.org/wiki/Dartmouth_workshop)).

---
## 1956–1974: „Złote lata”

Od lat 50. do połowy lat 70. panował optymizm i nadzieja, że SI rozwiąże wiele problemów. W 1967 roku Marvin Minsky z przekonaniem stwierdził: „W ciągu jednego pokolenia… problem stworzenia «sztucznej inteligencji» zostanie w zasadzie rozwiązany”. (Minsky, Marvin (1967), Computation: Finite and Infinite Machines, Englewood Cliffs, N.J.: Prentice-Hall)

Rozkwitały badania nad przetwarzaniem języka naturalnego, udoskonalano wyszukiwanie i zwiększano jego skuteczność, a także powstała koncepcja „mikroświatów”, w których proste zadania wykonywano za pomocą instrukcji podawanych zwykłym językiem.

---

Badania były hojnie finansowane przez agencje rządowe, dokonywano postępów w obliczeniach i algorytmach, a także budowano prototypy inteligentnych maszyn. Oto niektóre z nich:

* [robot Shakey](https://wikipedia.org/wiki/Shakey_the_robot), który potrafił się poruszać i „inteligentnie” decydować, jak wykonywać zadania.

    ![Shakey, inteligentny robot](../../../../translated_images/pl/shakey.4dc17819c447c05b.webp)
    > Shakey w 1972 roku

---

* Eliza, jeden z pierwszych „chatbotów”, potrafiła rozmawiać z ludźmi i pełnić rolę prymitywnego „terapeuty”. Więcej o Elizie dowiesz się na lekcjach NLP.

    ![Eliza, bot](../../../../translated_images/pl/eliza.84397454cda9559b.webp)
    > Jedna z wersji Elizy, chatbota

---

* „Świat klocków” był przykładem mikroświata, w którym można było układać i sortować klocki oraz testować eksperymenty z uczeniem maszyn podejmowania decyzji. Postępy osiągnięte dzięki bibliotekom takim jak [SHRDLU](https://wikipedia.org/wiki/SHRDLU) pomogły rozwinąć przetwarzanie języka.

    [![Świat klocków z SHRDLU](https://img.youtube.com/vi/QAJz4YKUwqw/0.jpg)](https://www.youtube.com/watch?v=QAJz4YKUwqw "blocks world with SHRDLU")

    > 🎥 Kliknij powyższy obraz, aby obejrzeć film: Świat klocków z SHRDLU

---
## 1974–1980: „Zima SI”

Do połowy lat 70. stało się jasne, że złożoność tworzenia „inteligentnych maszyn” była niedoszacowana, a ich możliwości — biorąc pod uwagę dostępną moc obliczeniową — przecenione. Finansowanie wyschło, a zaufanie do tej dziedziny osłabło. Wśród problemów, które podważyły to zaufanie, były:
---
- **Ograniczenia**. Moc obliczeniowa była zbyt mała.
- **Eksplozja kombinatoryczna**. Liczba parametrów wymagających wytrenowania rosła wykładniczo wraz ze wzrostem wymagań wobec komputerów, ale nie towarzyszył temu równoległy wzrost mocy obliczeniowej i możliwości.
- **Niedostatek danych**. Brakowało danych, co utrudniało testowanie, rozwijanie i udoskonalanie algorytmów.
- **Czy zadajemy właściwe pytania?**. Zaczęto kwestionować same zadawane pytania. Badacze spotykali się z krytyką swoich podejść:
  - Testy Turinga zaczęto podważać między innymi za pomocą „teorii chińskiego pokoju”, według której „programowanie komputera cyfrowego może sprawiać wrażenie, że rozumie on język, ale nie może doprowadzić do prawdziwego rozumienia”. ([źródło](https://plato.stanford.edu/entries/chinese-room/))
  - Podważano etyczność wprowadzania do społeczeństwa sztucznej inteligencji, takiej jak „terapeutka” ELIZA.

---

W tym samym czasie zaczęły kształtować się różne szkoły myślenia o SI. Ustanowił się podział między podejściami [„nieuporządkowanej” a „uporządkowaną SI”](https://wikipedia.org/wiki/Neats_and_scruffies) w praktyce. _Nieuporządkowane_ zespoły godzinami modyfikowały programy, aż uzyskały pożądane wyniki. _Uporządkowane_ zespoły „skupiały się na logice i formalnym rozwiązywaniu problemów”. ELIZA i SHRDLU były znanymi _nieuporządkowanymi_ systemami. W latach 80., gdy pojawiło się zapotrzebowanie na odtwarzalne systemy uczenia maszynowego, _uporządkowane_ podejście stopniowo zdobywało przewagę, ponieważ jego wyniki można łatwiej wyjaśnić.

---
## Lata 80.: Systemy eksperckie

W miarę rozwoju tej dziedziny coraz wyraźniejsze stawały się jej korzyści dla biznesu, a w latach 80. rozpowszechniły się „systemy eksperckie”. „Systemy eksperckie należały do pierwszych naprawdę udanych form oprogramowania sztucznej inteligencji (SI) . ([źródło](https://wikipedia.org/wiki/Expert_system)).

Taki system jest w rzeczywistości _hybrydowy_, — składa się częściowo z silnika reguł określającego wymagania biznesowe oraz silnika wnioskowania, który wykorzystuje system reguł do wyprowadzania nowych faktów.

W tej epoce wzrosło również zainteresowanie sieciami neuronowymi.

---
## 1987–1993: „Chłód SI”

Rozpowszechnienie wyspecjalizowanego sprzętu do systemów eksperckich miało niekorzystny skutek: urządzenia te stały się zbyt wyspecjalizowane. Wzrost popularności komputerów osobistych stanowił też konkurencję dla tych dużych, wyspecjalizowanych i scentralizowanych systemów. Rozpoczęła się demokratyzacja informatyki, która ostatecznie utorowała drogę do współczesnej eksplozji ilości dużych zbiorów danych.

---
## 1993 - 2011

W tej epoce rozpoczął się nowy okres, w którym uczenie maszynowe i SI mogły rozwiązać niektóre problemy spowodowane wcześniej brakiem danych i mocy obliczeniowej. Ilość danych zaczęła szybko rosnąć, a same dane stały się powszechniej dostępne — z dobrymi i złymi skutkami — zwłaszcza wraz z pojawieniem się smartfonów około 2007 roku. Moc obliczeniowa rosła wykładniczo, a algorytmy rozwijały się równolegle. Dziedzina zaczęła dojrzewać, a nieskrępowane eksperymentowanie z przeszłości stopniowo przekształciło się w prawdziwą dyscyplinę naukową.

---
## Obecnie

Uczenie maszynowe i SI wpływają dziś na niemal każdą sferę naszego życia. W tej epoce konieczne jest uważne zrozumienie ryzyka i potencjalnych skutków działania tych algorytmów dla ludzkiego życia. Jak stwierdził Brad Smith z Microsoftu: „Technologia informacyjna porusza kwestie dotyczące podstawowych gwarancji praw człowieka, takich jak prywatność i wolność wypowiedzi. Kwestie te zwiększają odpowiedzialność firm technologicznych, które tworzą te produkty. Naszym zdaniem wymagają one również przemyślanych regulacji rządowych oraz opracowania norm określających dopuszczalne zastosowania” ([źródło](https://www.technologyreview.com/2019/12/18/102365/the-future-of-ais-impact-on-society/)).

---

Nie wiadomo jeszcze, co przyniesie przyszłość, ale ważne jest, aby rozumieć te systemy komputerowe oraz uruchamiane przez nie oprogramowanie i algorytmy. Mamy nadzieję, że ten program nauczania pomoże ci lepiej je zrozumieć, tak abyś móc wyrobić sobie własne zdanie.

[![Historia głębokiego uczenia](https://img.youtube.com/vi/mTtDfKgLm54/0.jpg)](https://www.youtube.com/watch?v=mTtDfKgLm54 "The history of deep learning")
> 🎥 Kliknij powyższy obraz, aby obejrzeć wykład, w którym Yann LeCun omawia historię głębokiego uczenia

---
## 🚀Wyzwanie

Przyjrzyj się bliżej jednemu z tych momentów historycznych i poznaj osoby, które za nim stoją. To fascynujące postacie, a żadne odkrycie naukowe nie powstało w kulturowej próżni. Czego się dowiesz?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/4)

---
## Powtórka i samodzielna nauka

Materiały do obejrzenia i posłuchania:

[Ten podcast, w którym Amy Boyd omawia ewolucję SI](http://runasradio.com/Shows/Show/739)

[![Historia SI według Amy Boyd](https://img.youtube.com/vi/EJt3_bFYKss/0.jpg)](https://www.youtube.com/watch?v=EJt3_bFYKss "The history of AI by Amy Boyd")

---

## Zadanie

[Stwórz oś czasu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->