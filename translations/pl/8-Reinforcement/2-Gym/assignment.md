# Trenuj Mountain Car

[Gymnasium](https://gymnasium.farama.org/) zostało zaprojektowane tak, aby wszystkie środowiska udostępniały to samo API, tj. te same metody `reset`, `step` i `render`, oraz te same abstrakcje **przestrzeni akcji** i **przestrzeni obserwacji**. W szczególności, `reset()` zwraca `(observation, info)`, `step(action)` zwraca `(observation, reward, terminated, truncated, info)`, a renderowanie konfiguruje się za pomocą `render_mode` podczas wywołania `gym.make(...)`. Dzięki temu powinno być możliwe dostosowanie tych samych algorytmów uczenia ze wzmocnieniem do różnych środowisk przy minimalnych zmianach w kodzie.

## Środowisko Mountain Car

[środowisko Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) zawiera samochód uwięziony w dolinie:

<img src="../../../../translated_images/pl/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Celem jest wydostanie się z doliny i zdobycie flagi, wykonując w każdym kroku jedną z następujących czynności:

| Wartość | Znaczenie |
|---|---|
| 0 | Przyspiesz w lewo |
| 1 | Nie przyspieszaj |
| 2 | Przyspiesz w prawo |

Główna trudność tego problemu polega jednak na tym, że silnik samochodu nie jest wystarczająco mocny, aby wjechać na górę za jednym podejściem. Dlatego jedynym sposobem na osiągnięcie celu jest jeżdżenie w przód i w tył, aby nabrać rozpędu.

Przestrzeń obserwacji składa się tylko z dwóch wartości:

| Nr | Obserwacja  | Min | Maks. |
|-----|--------------|-----|-----|
|  0  | Pozycja samochodu | -1.2| 0.6 |
|  1  | Prędkość samochodu | -0.07 | 0.07 |

System nagród w Mountain Car jest dość podchwytliwy:

 * Agent otrzymuje nagrodę w wysokości `-1` w każdym kroku czasowym aż do zakończenia epizodu, co zachęca go do dotarcia do flagi w jak najmniejszej liczbie kroków (ustalony próg nagrody wynosi `-110`).

Epizod kończy się, gdy samochód osiągnie flagę na pozycji `>= 0.5` (`terminated=True`), lub po osiągnięciu limitu czasu wynoszącego 200 kroków (`truncated=True`).
## Instrukcje

Dostosuj nasz algorytm uczenia ze wzmocnieniem, aby rozwiązać problem Mountain Car. Zacznij od istniejącego [notebook.ipynb](notebook.ipynb) kodu, podmień środowisko, zmień funkcje dyskretyzacji stanu i spróbuj wytrenować istniejący algorytm przy minimalnych modyfikacjach kodu. Zoptymalizuj wynik, dostosowując hiperparametry.

> **Uwaga**: Prawdopodobnie konieczne będzie dostosowanie hiperparametrów, aby algorytm osiągnął zbieżność. 
## Kryteria oceny

| Kryteria | Wzorowo | Zadowalająco | Wymaga poprawy |
| -------- | --------- | -------- | ----------------- |
|          | Algorytm Q-Learning został skutecznie zaadaptowany z przykładu CartPole przy minimalnych modyfikacjach kodu i potrafi rozwiązać problem zdobycia flagi w mniej niż 200 krokach. | Zastosowano nowy algorytm Q-Learning znaleziony w Internecie, ale jest on dobrze udokumentowany; lub zaadaptowano istniejący algorytm, który nie osiąga oczekiwanych rezultatów | Studentowi nie udało się skutecznie zaadaptować żadnego algorytmu, ale poczynił znaczne postępy w kierunku rozwiązania (zaimplementowano dyskretyzację stanu, strukturę danych Q-Table itd.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->