# Bardziej realistyczny świat

W naszej sytuacji Peter mógł poruszać się niemal bez zmęczenia i głodu. W bardziej realistycznym świecie musi od czasu do czasu usiąść i odpocząć, a także coś zjeść. Sprawmy, by nasz świat był bardziej realistyczny, wprowadzając następujące zasady:

1. Przemieszczając się z jednego miejsca do drugiego, Peter traci **energię** i zyskuje trochę **zmęczenia**.
2. Peter może odzyskać energię, jedząc jabłka.
3. Peter może pozbyć się zmęczenia, odpoczywając pod drzewem lub na trawie (tzn. wchodząc na pole planszy z drzewem lub trawą — zielone pole)
4. Peter musi znaleźć wilka i go zabić
5. Aby zabić wilka, Peter musi mieć określony poziom energii i zmęczenia, w przeciwnym razie przegra walkę.
## Instrukcje

Użyj oryginalnego [notebook.ipynb](notebook.ipynb) notebooka jako punktu wyjścia do swojego rozwiązania.

Zmodyfikuj powyższą funkcję nagrody zgodnie z zasadami gry, uruchom algorytm uczenia ze wzmocnieniem, aby nauczyć się najlepszej strategii wygrywania, i porównaj wyniki losowego spaceru z wynikami swojego algorytmu pod względem liczby wygranych i przegranych gier.

> **Uwaga**: W nowym świecie stan jest bardziej złożony i oprócz pozycji człowieka obejmuje także poziomy zmęczenia i energii. Stan możesz reprezentować jako krotkę (Board,energy,fatigue)lub zdefiniować klasę stanu (możesz też wyprowadzić ją z `Board`)albo nawet zmodyfikować oryginalną `Board` klasę w pliku [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

W swoim rozwiązaniu pozostaw kod odpowiedzialny za strategię losowego spaceru i na końcu porównaj wyniki swojego algorytmu z losowym spacerem.

> **Uwaga**: Może być konieczne dostosowanie hiperparametrów, aby algorytm działał, zwłaszcza liczby epok. Ponieważ wygranie gry (walka z wilkiem) jest rzadkim zdarzeniem, należy liczyć się ze znacznie dłuższym czasem trenowania.
## Kryteria oceny

| Kryteria | Wzorowo                                                                                                                                                                                             | Zadowalająco                                                                                                                                                                                | Wymaga poprawy                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Przedstawiono notebook zawierający definicję nowych zasad świata, algorytm Q-Learning oraz objaśnienia tekstowe. Q-Learning pozwala znacząco poprawić wyniki w porównaniu z losowym spacerem. | Przedstawiono notebook, zaimplementowano Q-Learning, który poprawia wyniki w porównaniu z losowym spacerem, ale nieznacznie; albo notebook jest słabo udokumentowany, a kod ma nieuporządkowaną strukturę | Podjęto próbę ponownego zdefiniowania zasad świata, ale algorytm Q-Learning nie działa lub funkcja nagrody nie została w pełni zdefiniowana |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->