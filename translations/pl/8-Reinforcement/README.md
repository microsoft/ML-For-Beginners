# Wprowadzenie do uczenia ze wzmocnieniem

Uczenie ze wzmocnieniem (RL) jest uznawane za jeden z podstawowych paradygmatów uczenia maszynowego, obok uczenia nadzorowanego i nienadzorowanego. RL polega na podejmowaniu decyzji: podejmowaniu właściwych decyzji lub przynajmniej uczeniu się na ich podstawie.

Wyobraź sobie symulowane środowisko, takie jak giełda. Co się stanie, jeśli wprowadzisz określone regulacje? Czy przyniosą pozytywne, czy negatywne skutki? Jeśli wydarzy się coś złego, musisz potraktować to jako _negatywne wzmocnienie_, wyciągnąć z niego wnioski i zmienić kierunek. Jeśli wynik jest pozytywny, musisz wykorzystać _pozytywne wzmocnienie_.

![Piotruś i wilk](../../../translated_images/pl/peter.779730f9ba3a8a8d.webp)

> Piotruś i jego przyjaciele muszą uciec przed głodnym wilkiem! Ilustracja: [Jen Looper](https://twitter.com/jenlooper)

## Temat regionalny: Piotruś i wilk (Rosja)

[Piotruś i wilk](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) to muzyczna baśń napisana przez rosyjskiego kompozytora [Siergieja Prokofiewa](https://en.wikipedia.org/wiki/Sergei_Prokofiev). To opowieść o młodym pionierze Piotrusiu, który odważnie wychodzi z domu na leśną polanę, by przegonić wilka. W tej sekcji wytrenujemy algorytmy uczenia maszynowego, które pomogą Piotrusiowi:

- **Eksplorować** okolicę i stworzyć optymalną mapę nawigacyjną
- **Nauczyć się** jeździć na deskorolce i utrzymywać na niej równowagę, aby szybciej się przemieszczać.

[![Piotruś i wilk](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Kliknij powyższy obraz, aby posłuchać utworu Prokofiewa „Piotruś i wilk”

## Uczenie ze wzmocnieniem

W poprzednich sekcjach poznano dwa przykłady problemów z zakresu uczenia maszynowego:

- **Nadzorowane**, w którym mamy zbiory danych zawierające przykładowe rozwiązania problemu, który chcemy rozwiązać. [Klasyfikacja](../4-Classification/README.md) i [regresja](../2-Regression/README.md) to zadania z zakresu uczenia nadzorowanego.
- **Nienadzorowane**, w którym nie mamy oznaczonych danych treningowych. Głównym przykładem uczenia nienadzorowanego jest [grupowanie](../5-Clustering/README.md).

W tej sekcji przedstawimy nowy rodzaj problemu związanego z uczeniem, który nie wymaga oznaczonych danych treningowych. Istnieje kilka rodzajów takich problemów:

- **[Uczenie półnadzorowane](https://wikipedia.org/wiki/Semi-supervised_learning)**, w którym mamy wiele nieoznaczonych danych, których można użyć do wstępnego trenowania modelu.
- **[Uczenie ze wzmocnieniem](https://wikipedia.org/wiki/Reinforcement_learning)**, w którym agent uczy się zachowania, przeprowadzając eksperymenty w symulowanym środowisku.

### Przykład — gra komputerowa

Załóżmy, że chcesz nauczyć komputer grać w grę, na przykład w szachy lub [Super Mario](https://wikipedia.org/wiki/Super_Mario). Aby komputer mógł grać, musi przewidywać, jaki ruch wykonać w każdym stanie gry. Może się wydawać, że jest to problem klasyfikacji, ale tak nie jest — ponieważ nie mamy zbioru danych zawierającego stany i odpowiadające im działania. Możemy dysponować pewnymi danymi, takimi jak zapisy rozegranych partii szachów lub nagrania osób grających w Super Mario, ale prawdopodobnie nie obejmą one wystarczająco dużej liczby możliwych stanów.

Zamiast szukać istniejących danych dotyczących gier, **uczenie ze wzmocnieniem** ((RL)) opiera się na pomyśle, by *wielokrotnie kazać komputerowi grać* i obserwować wyniki. Aby zastosować uczenie ze wzmocnieniem, potrzebujemy więc dwóch rzeczy:

- **Środowiska** i **symulatora** które pozwolą nam wielokrotnie rozgrywać grę. Symulator ten określałby wszystkie reguły gry, a także możliwe stany i działania.

- **Funkcji nagrody**, która informowałaby nas, jak dobrze poradziliśmy sobie przy każdym ruchu lub w całej grze.

Główna różnica między innymi rodzajami uczenia maszynowego a RL polega na tym, że w RL zazwyczaj nie wiemy, czy wygraliśmy, czy przegraliśmy, dopóki nie skończymy gry. Nie możemy więc stwierdzić, czy dany ruch sam w sobie jest dobry — nagrodę otrzymujemy dopiero po zakończeniu gry. Naszym celem jest opracowanie algorytmów, które pozwolą nam trenować model w warunkach niepewności. Poznamy jeden z algorytmów RL, nazywany **Q-learningiem**.

## Lekcje

1. [Wprowadzenie do uczenia ze wzmocnieniem i Q-Learning](1-QLearning/README.md)
2. [Korzystanie ze środowiska symulacyjnego Gymnasium](2-Gym/README.md)

## Podziękowania

„Wprowadzenie do uczenia ze wzmocnieniem” napisał z ♥️ [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->