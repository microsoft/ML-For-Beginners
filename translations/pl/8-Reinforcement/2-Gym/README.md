# Jazda na łyżwach w CartPole

Problem, który rozwiązywaliśmy na poprzedniej lekcji, może wydawać się zabawkowy i niezbyt przydatny w rzeczywistych zastosowaniach. Tak jednak nie jest, ponieważ wiele rzeczywistych problemów ma podobną strukturę — w tym gra w szachy lub Go. Są podobne, ponieważ mamy planszę z określonymi zasadami oraz **stanem dyskretnym**.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Wprowadzenie

Na tej lekcji zastosujemy te same zasady uczenia Q do problemu o **stanie ciągłym**, czyli stanie określonym przez jedną lub więcej liczb rzeczywistych. Zajmiemy się następującym problemem:

> **Problem**: Jeśli Peter chce uciec przed wilkiem, musi umieć poruszać się szybciej. Zobaczymy, jak Peter może nauczyć się jeździć na łyżwach, a konkretnie utrzymywać równowagę, korzystając z uczenia Q.

![Wielka ucieczka!](../../../../translated_images/pl/escape.18862db9930337e3.webp)

> Peter i jego przyjaciele wpadają na pomysł, jak uciec przed wilkiem! Ilustracja autorstwa [Jen Looper](https://twitter.com/jenlooper)

Użyjemy uproszczonej wersji utrzymywania równowagi, znanej jako problem **CartPole** . W świecie CartPole mamy poziomy wózek, który może poruszać się w lewo lub w prawo, a celem jest utrzymanie pionowego drąga na wózku.

<img alt="a cartpole" src="../../../../translated_images/pl/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Wymagania wstępne

Na tej lekcji użyjemy **Gymnasium** (następcy dawnego OpenAI Gym, który jest aktywnie rozwijany) do symulowania różnych **środowisk**. Kod z tej lekcji możesz uruchomić lokalnie (na przykład w Visual Studio Code lub Jupyter Notebook), w takim przypadku utworzenie środowiska za pomocą `render_mode="human"` otworzy symulację w nowym oknie. Jeśli uruchamiasz ją w środowisku bez interfejsu graficznego lub w chmurze, pomiń `render_mode` podczas trenowania albo użyj `render_mode="rgb_array"` do przechwytywania klatek jako obrazów.

## Gymnasium

Na poprzedniej lekcji zasady gry i stan były określone przez `Board` klasę, którą zdefiniowaliśmy samodzielnie. Tutaj użyjemy specjalnego **środowiska symulacyjnego**, symulującego fizykę równoważenia drąga. Jedną z najpopularniejszych bibliotek symulacyjnych do trenowania algorytmów uczenia ze wzmocnieniem jest [Gymnasium](https://gymnasium.farama.org/), które jest utrzymywane przez [Farama Foundation](https://farama.org/). Korzystając z Gymnasium, możemy tworzyć różne **środowiska**, — od klasycznych problemów sterowania, takich jak CartPole, po gry Atari.

> **Uwaga**: Inne klasyczne środowiska sterowania można znaleźć w [dokumentacji Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Najpierw zainstalujmy Gymnasium (wraz z `classic-control` dodatkiem do renderowania CartPole) i zaimportujmy wymagane biblioteki (blok kodu 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Ćwiczenie — inicjalizacja środowiska CartPole

Aby pracować nad problemem równoważenia w CartPole, musimy zainicjalizować odpowiednie środowisko. Każde środowisko ma:

- **Przestrzeń obserwacji** określającą strukturę informacji otrzymywanych ze środowiska. W problemie CartPole otrzymujemy pozycję wózka, prędkość i kilka innych wartości.

- **Przestrzeń akcji** określającą możliwe działania. W naszym przypadku przestrzeń akcji jest dyskretna i obejmuje dwa działania — **w lewo** i **w prawo**. (blok kodu 2)

1. Aby zainicjalizować środowisko z lokalnym oknem wyświetlania, przekaż `render_mode="human"` do `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Aby zobaczyć, jak działa środowisko, uruchommy krótką, 100-krokową symulację. Na każdym kroku podajemy jedno z działań do wykonania — w tej symulacji wybieramy je losowo z `action_space`. 

1. Uruchom poniższy kod i sprawdź, co się stanie. Ponieważ środowisko utworzono za pomocą `render_mode="human"`, Gymnasium automatycznie renderuje każdy krok — nie trzeba ręcznie wywoływać `env.render()` . Zresetuj środowisko za każdym razem, gdy zakończy się epizod (`terminated or truncated`).

    ✅ Zaleca się uruchamianie tego kodu w lokalnej instalacji Pythona! (blok kodu 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Powinien pojawić się obraz podobny do tego:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Podczas symulacji musimy pobierać obserwacje, aby decydować, jak postąpić. W Gymnasium funkcja `reset()` zwraca `(observation, info)`i `step()` zwraca pięć wartości: bieżące obserwacje, nagrodę oraz `terminated` znacznik (informujący, że drąg się przewrócił lub wózek wyjechał poza granice)oraz `truncated` znacznik (informujący, że epizod osiągnął maksymalny limit kroków)i `info` słownik. Epizod kończy się, gdy `terminated` lub `truncated` ma wartość `True`: (blok kodu 4)

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"{obs} -> {rew}")

    env.close()
    ```

    Wynik w notatniku będzie wyglądał mniej więcej tak:

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    Wektor obserwacji zwracany na każdym kroku symulacji zawiera następujące wartości:
    - Pozycja wózka
    - Prędkość wózka
    - Kąt nachylenia drąga
    - Prędkość obrotowa drąga

1. Sprawdź wartości minimalne i maksymalne tych liczb: (blok kodu 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Możesz też zauważyć, że wartość nagrody na każdym kroku symulacji wynosi zawsze 1. Dzieje się tak, ponieważ naszym celem jest przetrwanie jak najdłużej, czyli utrzymanie drąga w miarę pionowo przez jak najdłuższy czas.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Dyskretyzacja stanu

W uczeniu Q musimy utworzyć tablicę Q określającą, co robić w każdym stanie. Aby to zrobić, stan musi być **dyskretny**, a dokładniej, powinien zawierać skończoną liczbę wartości dyskretnych. Musimy więc w jakiś sposób **zdyskretyzować** nasze obserwacje, odwzorowując je na skończony zbiór stanów.

Możemy to zrobić na kilka sposobów:

- **Podział na przedziały**. Jeśli znamy zakres danej wartości, możemy podzielić ten zakres na pewną liczbę **przedziałów**, a następnie zastąpić wartość numerem przedziału, do którego należy. Można to zrobić za pomocą metody numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . W takim przypadku dokładnie znamy rozmiar przestrzeni stanów, ponieważ zależy on od liczby przedziałów wybranych do dyskretyzacji.
  
✅ Możemy użyć interpolacji liniowej, aby sprowadzić wartości do pewnego skończonego przedziału (na przykład od -20 do 20), a następnie zaokrąglić liczby do liczb całkowitych. Daje nam to nieco mniejszą kontrolę nad rozmiarem przestrzeni stanów, zwłaszcza gdy nie znamy dokładnych zakresów wartości wejściowych. Na przykład w naszym przypadku 2 z 4 wartości nie mają górnych/ani dolnych ograniczeń, co może prowadzić do nieskończonej liczby stanów.

W naszym przykładzie zastosujemy drugie podejście. Jak się później przekonasz, mimo braku określonych górnych/i dolnych ograniczeń wartości te rzadko wychodzą poza pewne skończone przedziały, więc stany z wartościami skrajnymi będą bardzo rzadkie.

1. Oto funkcja, która pobiera obserwację z naszego modelu i zwraca krotkę zawierającą 4 wartości całkowite: (blok kodu 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Przyjrzyjmy się też innej metodzie dyskretyzacji z użyciem przedziałów: (blok kodu 7)

    ```python
    def create_bins(i, num):
        return np.arange(num + 1) * (i[1] - i[0]) / num + i[0]

    print("Sample bins for interval (-5,5) with 10 bins\n", create_bins((-5, 5), 10))

    ints = [(-5, 5), (-2, 2), (-0.5, 0.5), (-2, 2)]  # intervals of values for each parameter
    nbins = [20, 20, 10, 10]  # number of bins for each parameter
    bins = [create_bins(ints[i], nbins[i]) for i in range(4)]

    def discretize_bins(x):
        return tuple(int(np.digitize(x[i], bins[i])) for i in range(4))
    ```

1. Uruchommy teraz krótką symulację i przyjrzyjmy się dyskretnym wartościom środowiska. Wypróbuj obie metody: `discretize` i `discretize_bins` i sprawdź, czy widać różnicę.

    ✅ discretize_bins zwraca numer przedziału, liczony od 0. Dlatego dla wartości zmiennej wejściowej w pobliżu 0 zwraca numer ze środka przedziału (10). W funkcji discretize nie zwracaliśmy uwagi na zakres wartości wyjściowych, pozwalając im być ujemnymi. Wartości stanów nie są więc przesunięte, a 0 odpowiada 0. (blok kodu 8)

    ```python
    env = gym.make("CartPole-v1")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        # print(discretize_bins(obs))
        print(discretize(obs))

    env.close()
    ```

    ✅ Ponieważ pomijamy `render_mode`, symulacja działa w tle bez interfejsu graficznego i otwierania okna, co znacznie przyspiesza jej działanie. Przekaż `render_mode="human"` do `gym.make` jeśli chcesz obserwować jej przebieg. Tego trybu bez interfejsu graficznego użyjemy w pętli trenowania z uczeniem Q.

## Struktura tablicy Q

Na poprzedniej lekcji stan był prostą parą liczb z zakresu od 0 do 8, dlatego wygodnie było przedstawić tablicę Q jako tensor numpy o wymiarach 8x8x2. Jeśli zastosujemy dyskretyzację przez podział na przedziały, rozmiar wektora stanu również będzie znany, więc możemy użyć tego samego podejścia i przedstawić stan jako tablicę o wymiarach 20x20x10x10x2 (gdzie 2 to wymiar przestrzeni akcji, a pierwsze wymiary odpowiadają liczbie przedziałów wybranych dla każdego parametru w przestrzeni obserwacji).

Czasami jednak dokładne wymiary przestrzeni obserwacji nie są znane. W przypadku funkcji `discretize` możemy nigdy nie mieć pewności, że stan pozostanie w określonych granicach, ponieważ niektóre wartości źródłowe nie są ograniczone. Zastosujemy więc nieco inne podejście i przedstawimy tablicę Q jako słownik. 

1. Użyj pary *(stan, akcja)* jako klucza słownika, a wartość będzie odpowiadać wpisowi w tablicy Q. (blok kodu 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Definiujemy tu również funkcję `qvalues()`, która zwraca listę wartości tablicy Q dla danego stanu, odpowiadających wszystkim możliwym działaniom. Jeśli wpisu nie ma w tablicy Q, domyślnie zwrócimy 0.

## Rozpocznijmy uczenie Q

Teraz możemy nauczyć Petera utrzymywać równowagę!!

1. Najpierw ustawmy kilka hiperparametrów: (blok kodu 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Tutaj `alpha` to **współczynnik uczenia** określający, w jakim stopniu na każdym kroku powinniśmy dostosowywać bieżące wartości tablicy Q. Na poprzedniej lekcji zaczęliśmy od 1, a następnie zmniejszaliśmy `alpha` do niższych wartości w trakcie trenowania. W tym przykładzie dla uproszczenia pozostawimy go na stałym poziomie, ale później możesz poeksperymentować z dostosowaniem wartości `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Ulepszanie algorytmu

Możemy też wprowadzić dwa ulepszenia do algorytmu z poprzedniej lekcji:

- **Obliczanie średniej skumulowanej nagrody**, z wielu symulacji. Będziemy wyświetlać postępy co 5000 epizodów i obliczać średnią skumulowaną nagrodę dla każdych 5000 epizodów. W Gymnasium `CartPole-v1`epizody mogą trwać do 500 kroków, a zarejestrowany próg nagrody wynosi **475**.
  
- **Obliczanie maksymalnej średniej skumulowanej nagrody**, `Qmax`i przechowywanie kopii tablicy Q odpowiadającej temu wynikowi (`Qbest`). Podczas trenowania zauważysz, że czasami średnia skumulowana nagroda zaczyna spadać. Chcemy więc zachować wartości tablicy Q odpowiadające najlepszemu modelowi zaobserwowanemu podczas trenowania.

1. Zapisz wszystkie skumulowane nagrody z każdej symulacji w wektorze `rewards` do późniejszego przedstawienia na wykresie. (blok kodu 11)

    ```python
    def probs(v, eps=1e-4):
        v = v - v.min() + eps
        v = v / v.sum()
        return v

    env = gym.make("CartPole-v1")
    Qmax = 0
    Qbest = {}
    cum_rewards = []
    rewards = []

    for epoch in range(100000):
        obs, info = env.reset()
        terminated = False
        truncated = False
        cum_reward = 0

        # == do the simulation ==
        while not (terminated or truncated):
            s = discretize(obs)
            if random.random() < epsilon:
                # exploitation - choose an action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions, weights=v)[0]
            else:
                # exploration - choose a random action
                a = random.choice(actions)

            obs, rew, terminated, truncated, info = env.step(a)
            cum_reward += rew
            ns = discretize(obs)
            future_q = 0 if terminated else max(qvalues(ns))
            Q[(s, a)] = (1 - alpha) * Q.get((s, a), 0) + alpha * (rew + gamma * future_q)

        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)

        # == Periodically print results and calculate average reward ==
        if (epoch + 1) % 5000 == 0:
            avg_reward = np.mean(cum_rewards)
            print(f"{epoch + 1}: {avg_reward:.2f}, alpha={alpha}, epsilon={epsilon}")
            if avg_reward > Qmax:
                Qmax = avg_reward
                Qbest = Q.copy()
            cum_rewards = []

    env.close()
    ```

Z uzyskanych wyników możesz zauważyć, że:

- **Porównanie średnich z trenowania z progiem**. Podczas trenowania nadal losowo eksplorujemy przez (`1 - epsilon` część czasu) i obliczamy średnią z 5000 epizodów, więc średnie wyniki trenowania mogą być niższe niż wyniki oceny wyuczonej polityki wybierającej zachłannie. Aby sprawdzić, czy polityka osiąga `CartPole-v1`próg nagrody wynoszący **475** (z 500 maksymalnych kroków), oceń `Qbest` w 100 niezależnych epizodach bez eksploracji.
  
- **Nagroda zaczyna spadać**. Czasami nagroda zaczyna spadać, co oznacza, że możemy „zniszczyć” już wyuczone wartości w tablicy Q i zastąpić je takimi, które pogarszają sytuację.

To zjawisko jest lepiej widoczne na wykresie postępów trenowania.

## Wykres postępów trenowania

Podczas trenowania zapisywaliśmy skumulowaną nagrodę dla każdej iteracji w `rewards` wektorze. Oto jak wygląda ona na wykresie w funkcji numeru iteracji:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![surowy postęp](../../../../translated_images/pl/train_progress_raw.2adfdf2daea09c59.webp)

Na podstawie tego wykresu nie można niczego stwierdzić, ponieważ ze względu na charakter stochastycznego procesu uczenia długość sesji treningowych znacznie się różni. Aby lepiej zrozumieć ten wykres, możemy obliczyć **średnią kroczącą** dla serii eksperymentów, na przykład 100. Można to wygodnie zrobić za pomocą `np.convolve`: (bloku kodu 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![postępy w uczeniu](../../../../translated_images/pl/train_progress_runav.c71694a8fa9ab359.webp)

## Zmiana hiperparametrów

Aby uczenie było bardziej stabilne, warto dostosowywać niektóre hiperparametry podczas treningu. W szczególności:

- **W przypadku współczynnika uczenia**, `alpha`, możemy zacząć od wartości bliskich 1, a następnie stopniowo zmniejszać ten parametr. Z czasem uzyskamy dobre wartości prawdopodobieństwa w Q-Table, dlatego powinniśmy je nieznacznie dostosowywać, zamiast całkowicie nadpisywać nowymi wartościami.

- **Zwiększ epsilon**. Możemy chcieć stopniowo zwiększać `epsilon` aby mniej eksplorować, a więcej wykorzystywać zdobytą wiedzę. Prawdopodobnie warto zacząć od mniejszej wartości `epsilon`, a następnie zwiększyć ją niemal do 1.

> **Zadanie 1**: Poeksperymentuj z wartościami hiperparametrów i sprawdź, czy uda Ci się uzyskać wyższą łączną nagrodę. Jak blisko możesz się zbliżyć do `CartPole-v1` progu nagrody wynoszącego 475 (maks. 500)?

> **Zadanie 2**: Oceń wytrenowaną politykę (`Qbest`) w 100 niezależnych epizodach (przy wyłączonej eksploracji) i sprawdź, czy średnia nagroda osiąga `CartPole-v1` próg 475!

## Zobacz wynik w działaniu

Warto byłoby zobaczyć, jak zachowuje się wytrenowany model. Uruchommy symulację i zastosujmy tę samą strategię wyboru działania co podczas treningu, losując zgodnie z rozkładem prawdopodobieństwa w Q-Table: (bloku kodu 13)

```python
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    s = discretize(obs)
    v = probs(np.array(qvalues(s)))
    a = random.choices(actions, weights=v)[0]
    obs, _, terminated, truncated, info = env.step(a)

env.close()
```

Powinno pojawić się coś takiego:

![równoważący się cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Wyzwanie

> **Zadanie 3**: W tym przypadku używaliśmy końcowej kopii Q-Table, która może nie być najlepsza. Pamiętaj, że najlepszą Q-Table zapisaliśmy w `Qbest` zmiennej! Wypróbuj ten sam przykład z najlepszą Q-Table, kopiując `Qbest` do `Q` i sprawdź, czy zauważysz różnicę.

> **Zadanie 4**: W tym przypadku nie wybieraliśmy najlepszego działania na każdym kroku, lecz losowaliśmy zgodnie z odpowiednim rozkładem prawdopodobieństwa. Czy nie lepiej byłoby zawsze wybierać najlepsze działanie, czyli to z najwyższą wartością w Q-Table? Można to zrobić za pomocą `np.argmax` funkcji, która zwraca numer działania odpowiadającego najwyższej wartości w Q-Table. Zaimplementuj tę strategię i sprawdź, czy poprawi równoważenie.

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Zadanie
[Wytrenuj samochód górski](assignment.md)

## Podsumowanie

Dowiedzieliśmy się, jak trenować agentów, aby osiągali dobre wyniki, dostarczając im jedynie funkcję nagrody definiującą pożądany stan gry oraz umożliwiając im inteligentną eksplorację przestrzeni poszukiwań. Z powodzeniem zastosowaliśmy algorytm Q-Learning w środowiskach dyskretnych i ciągłych, ale z dyskretnymi działaniami.

Warto również zbadać sytuacje, w których stan działania jest ciągły, a przestrzeń obserwacji znacznie bardziej złożona, na przykład gdy obserwacją jest obraz ekranu gry Atari. W takich problemach często musimy korzystać z bardziej zaawansowanych technik uczenia maszynowego, takich jak sieci neuronowe, aby osiągnąć dobre wyniki. Te bardziej zaawansowane zagadnienia są tematem naszego przyszłego, bardziej zaawansowanego kursu AI.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->