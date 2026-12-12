# Jazda na łyżwach z CartPole

Problem, który rozwiązywaliśmy na poprzedniej lekcji, może wydawać się zabawkowym problemem, niezbyt przydatnym w rzeczywistych sytuacjach. Tak nie jest, ponieważ wiele problemów ze świata rzeczywistego również opiera się na tym scenariuszu — na przykład gra w szachy lub Go. Są podobne, ponieważ mamy także planszę z określonymi zasadami oraz **stan dyskretny**.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Wprowadzenie

Na tej lekcji zastosujemy te same zasady Q-Learning do problemu z **stanem ciągłym**, czyli stanem określanym przez jedną lub więcej liczb rzeczywistych. Zajmiemy się następującym problemem:

> **Problem**: Jeśli Peter chce uciec przed wilkiem, musi umieć poruszać się szybciej. Zobaczymy, jak Peter może nauczyć się jeździć na łyżwach, a w szczególności utrzymywać równowagę, używając Q-Learning.

![Wielka ucieczka!](../../../../translated_images/pl/escape.18862db9930337e3.webp)

> Peter i jego przyjaciele wpadają na pomysł, jak uciec przed wilkiem! Ilustracja autorstwa [Jen Looper](https://twitter.com/jenlooper)

Użyjemy uproszczonej wersji problemu utrzymywania równowagi, znanej jako problem **CartPole** . W świecie cartpole mamy poziomy wózek, który może poruszać się w lewo lub w prawo, a celem jest utrzymanie pionowego słupka na wózku.

<img alt="a cartpole" src="../../../../translated_images/pl/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Wymagania wstępne

Na tej lekcji będziemy używać biblioteki o nazwie **OpenAI Gym** do symulowania różnych **środowisk**. Kod z tej lekcji możesz uruchomić lokalnie (np. w Visual Studio Code), w takim przypadku symulacja otworzy się w nowym oknie. Podczas uruchamiania kodu online może być konieczne wprowadzenie pewnych zmian, opisanych [tutaj](https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7).

## OpenAI Gym

Na poprzedniej lekcji zasady gry i stan były określane przez `Board` klasę, którą zdefiniowaliśmy samodzielnie. Tutaj użyjemy specjalnego **środowiska symulacyjnego**, które będzie symulować fizykę stojącą za równoważeniem słupka. Jedno z najpopularniejszych środowisk symulacyjnych do trenowania algorytmów uczenia ze wzmocnieniem nosi nazwę [Gym](https://gym.openai.com/), które jest utrzymywane przez [OpenAI](https://openai.com/). Korzystając z tego gymu, możemy tworzyć różne **środowiska** — od symulacji cartpole po gry Atari.

> **Uwaga**: Inne środowiska dostępne w OpenAI Gym można znaleźć [tutaj](https://gym.openai.com/envs/#classic_control). 

Najpierw zainstalujmy gym i zaimportujmy wymagane biblioteki (blok kodu 1):

```python
import sys
!{sys.executable} -m pip install gym 

import gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Ćwiczenie — inicjalizacja środowiska cartpole

Aby pracować z problemem równoważenia cartpole, musimy zainicjalizować odpowiednie środowisko. Każde środowisko ma:

- **Przestrzeń obserwacji** która określa strukturę informacji otrzymywanych ze środowiska. W problemie cartpole otrzymujemy położenie słupka, prędkość i kilka innych wartości.

- **Przestrzeń akcji** która określa możliwe działania. W naszym przypadku przestrzeń akcji jest dyskretna i obejmuje dwa działania — **w lewo** i **w prawo**. (blok kodu 2)

1. Aby zainicjalizować środowisko, wpisz następujący kod:

    ```python
    env = gym.make("CartPole-v1")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Aby zobaczyć, jak działa środowisko, uruchommy krótką symulację obejmującą 100 kroków. Na każdym kroku podajemy jedno z działań do wykonania — w tej symulacji po prostu losowo wybieramy działanie z `action_space`. 

1. Uruchom poniższy kod i sprawdź, jaki będzie wynik.

    ✅ Pamiętaj, że najlepiej uruchamiać ten kod w lokalnej instalacji Pythona! (blok kodu 3)

    ```python
    env.reset()
    
    for i in range(100):
       env.render()
       env.step(env.action_space.sample())
    env.close()
    ```

    Powinien pojawić się obraz podobny do tego:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Podczas symulacji musimy pobierać obserwacje, aby decydować, jak działać. W rzeczywistości funkcja step zwraca bieżące obserwacje, nagrodę oraz flagę done, która wskazuje, czy warto kontynuować symulację: (blok kodu 4)

    ```python
    env.reset()
    
    done = False
    while not done:
       env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       print(f"{obs} -> {rew}")
    env.close()
    ```

    Wynik w notatniku powinien wyglądać mniej więcej tak:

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
    - Położenie wózka
    - Prędkość wózka
    - Kąt nachylenia słupka
    - Prędkość obrotowa słupka

1. Pobierz wartości minimalne i maksymalne tych liczb: (blok kodu 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Możesz również zauważyć, że wartość nagrody na każdym kroku symulacji wynosi zawsze 1. Dzieje się tak, ponieważ naszym celem jest przetrwać jak najdłużej, czyli jak najdłużej utrzymywać słupek w miarę pionowo.

    ✅ In fact, the CartPole simulation is considered solved if we manage to get the average reward of 195 over 100 consecutive trials.

## Dyskretyzacja stanu

W Q-Learning musimy utworzyć Q-Table, która określa, co robić w każdym stanie. Aby to zrobić, stan musi być **dyskretny**, a dokładniej, powinien zawierać skończoną liczbę wartości dyskretnych. Musimy więc w jakiś sposób **dyskretyzować** nasze obserwacje, przypisując je do skończonego zbioru stanów.

Możemy to zrobić na kilka sposobów:

- **Podział na przedziały**. Jeśli znamy przedział, w którym mieści się dana wartość, możemy podzielić go na określoną liczbę **przedziałów**, a następnie zastąpić wartość numerem przedziału, do którego należy. Można to zrobić za pomocą metody numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . W takim przypadku dokładnie znamy rozmiar stanu, ponieważ zależy on od liczby przedziałów wybranych do dyskretyzacji.
  
✅ Możemy zastosować interpolację liniową, aby sprowadzić wartości do pewnego skończonego przedziału (na przykład od -20 do 20), a następnie zaokrąglić liczby do liczb całkowitych. Dzięki temu mamy nieco mniejszą kontrolę nad rozmiarem stanu, zwłaszcza jeśli nie znamy dokładnych zakresów wartości wejściowych. Na przykład w naszym przypadku 2 z 4 wartości nie mają górnych/ani dolnych ograniczeń, co może skutkować nieskończoną liczbą stanów.

W naszym przykładzie wybierzemy drugie podejście. Jak się później przekonasz, mimo że niektóre wartości nie mają określonych górnych/ani dolnych ograniczeń, rzadko wychodzą poza pewne skończone przedziały, dlatego stany o skrajnych wartościach będą bardzo rzadkie.

1. Oto funkcja, która pobierze obserwację z naszego modelu i utworzy krotkę zawierającą 4 wartości całkowite: (blok kodu 6)

    ```python
    def discretize(x):
        return tuple((x/np.array([0.25, 0.25, 0.01, 0.1])).astype(np.int))
    ```

1. Przyjrzyjmy się również innej metodzie dyskretyzacji, wykorzystującej przedziały: (blok kodu 7)

    ```python
    def create_bins(i,num):
        return np.arange(num+1)*(i[1]-i[0])/num+i[0]
    
    print("Sample bins for interval (-5,5) with 10 bins\n",create_bins((-5,5),10))
    
    ints = [(-5,5),(-2,2),(-0.5,0.5),(-2,2)] # intervals of values for each parameter
    nbins = [20,20,10,10] # number of bins for each parameter
    bins = [create_bins(ints[i],nbins[i]) for i in range(4)]
    
    def discretize_bins(x):
        return tuple(np.digitize(x[i],bins[i]) for i in range(4))
    ```

1. Uruchommy teraz krótką symulację i obserwujmy dyskretne wartości środowiska. Możesz wypróbować zarówno `discretize` jak i `discretize_bins` i sprawdzić, czy jest jakaś różnica.

    ✅ discretize_bins zwraca numer przedziału, liczony od 0. Dlatego dla wartości zmiennej wejściowej w okolicy 0 zwraca numer ze środka przedziału (10). W funkcji discretize nie ograniczaliśmy zakresu wartości wyjściowych, pozwalając im przyjmować wartości ujemne, dlatego wartości stanów nie są przesunięte, a 0 odpowiada 0. (blok kodu 8)

    ```python
    env.reset()
    
    done = False
    while not done:
       #env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       #print(discretize_bins(obs))
       print(discretize(obs))
    env.close()
    ```

    ✅ Usuń komentarz z wiersza zaczynającego się od env.render, jeśli chcesz zobaczyć działanie środowiska. Możesz też uruchomić je w tle, co będzie szybsze. Podczas procesu Q-Learning użyjemy tego „niewidocznego” trybu wykonywania.

## Struktura Q-Table

Na poprzedniej lekcji stan był prostą parą liczb z zakresu od 0 do 8, dlatego wygodnie było przedstawić Q-Table jako tensor numpy o kształcie 8x8x2. Jeśli użyjemy dyskretyzacji z podziałem na przedziały, rozmiar wektora stanu również będzie znany, więc możemy zastosować to samo podejście i przedstawić stan jako tablicę o kształcie 20x20x10x10x2 (gdzie 2 to wymiar przestrzeni akcji, a pierwsze wymiary odpowiadają liczbie przedziałów wybranych dla każdego z parametrów w przestrzeni obserwacji).

Czasami jednak dokładne wymiary przestrzeni obserwacji nie są znane. W przypadku funkcji `discretize` możemy nigdy nie mieć pewności, że nasz stan mieści się w określonych granicach, ponieważ niektóre z pierwotnych wartości nie są ograniczone. Zastosujemy więc nieco inne podejście i przedstawimy Q-Table jako słownik. 

1. Użyj pary *(stan, akcja)* jako klucza słownika, a wartość będzie odpowiadać wpisowi w Q-Table. (blok kodu 9)

    ```python
    Q = {}
    actions = (0,1)
    
    def qvalues(state):
        return [Q.get((state,a),0) for a in actions]
    ```

    Definiujemy tu również funkcję `qvalues()`, która zwraca listę wartości Q-Table dla danego stanu, odpowiadających wszystkim możliwym działaniom. Jeśli danego wpisu nie ma w Q-Table, domyślnie zwrócimy 0.

## Rozpocznijmy Q-Learning

Teraz możemy nauczyć Petera utrzymywać równowagę!!

1. Najpierw ustawmy kilka hiperparametrów: (blok kodu 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Tutaj `alpha` to **współczynnik uczenia** określający, w jakim stopniu na każdym kroku powinniśmy korygować bieżące wartości Q-Table. Na poprzedniej lekcji zaczęliśmy od 1, a następnie zmniejszaliśmy `alpha` do niższych wartości w trakcie treningu. W tym przykładzie, dla uproszczenia, pozostawimy tę wartość stałą. Później możesz poeksperymentować ze zmianą wartości `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Udoskonalenie algorytmu

Możemy również wprowadzić dwa ulepszenia do algorytmu z poprzedniej lekcji:

- **Obliczanie średniej skumulowanej nagrody**, z wielu symulacji. Będziemy wyświetlać postępy co 5000 iteracji i obliczać średnią skumulowaną nagrodę z tego okresu. Oznacza to, że jeśli uzyskamy więcej niż 195 punktów, możemy uznać problem za rozwiązany, osiągając nawet wynik lepszy niż wymagany.
  
- **Obliczanie maksymalnej średniej skumulowanej nagrody**, `Qmax`, a następnie zapisanie Q-Table odpowiadającej temu wynikowi. Podczas treningu zauważysz, że średnia skumulowana nagroda czasami zaczyna spadać. Chcemy zachować wartości Q-Table odpowiadające najlepszemu modelowi zaobserwowanemu podczas treningu.

1. Zbieranie wszystkich skumulowanych nagród z każdej symulacji do `rewards` wektora, aby później utworzyć wykres. (blok kodu 11)

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    
    Qmax = 0
    cum_rewards = []
    rewards = []
    for epoch in range(100000):
        obs = env.reset()
        done = False
        cum_reward=0
        # == do the simulation ==
        while not done:
            s = discretize(obs)
            if random.random()<epsilon:
                # exploitation - chose the action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions,weights=v)[0]
            else:
                # exploration - randomly chose the action
                a = np.random.randint(env.action_space.n)
    
            obs, rew, done, info = env.step(a)
            cum_reward+=rew
            ns = discretize(obs)
            Q[(s,a)] = (1 - alpha) * Q.get((s,a),0) + alpha * (rew + gamma * max(qvalues(ns)))
        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)
        # == Periodically print results and calculate average reward ==
        if epoch%5000==0:
            print(f"{epoch}: {np.average(cum_rewards)}, alpha={alpha}, epsilon={epsilon}")
            if np.average(cum_rewards) > Qmax:
                Qmax = np.average(cum_rewards)
                Qbest = Q
            cum_rewards=[]
    ```

Oto, co możesz zauważyć na podstawie tych wyników:

- **Blisko celu**. Jesteśmy bardzo blisko osiągnięcia celu, czyli uzyskania 195 skumulowanych nagród w ponad 100 kolejnych przebiegach symulacji, a być może udało nam się go już osiągnąć! Nawet jeśli uzyskamy niższe wartości, nie będziemy tego wiedzieć, ponieważ obliczamy średnią z 5000 przebiegów, a formalne kryteria wymagają tylko 100 przebiegów.
  
- **Nagroda zaczyna spadać**. Czasami nagroda zaczyna spadać, co oznacza, że możemy „zniszczyć” już wyuczone wartości w Q-Table i zastąpić je takimi, które pogarszają sytuację.

To zjawisko jest lepiej widoczne na wykresie postępów treningu.

## Wykres postępów treningu

Podczas treningu zbieraliśmy skumulowaną wartość nagrody w każdej iteracji do `rewards` wektora. Oto jak wygląda on na wykresie względem numeru iteracji:

```python
plt.plot(rewards)
```

![surowy przebieg](../../../../translated_images/pl/train_progress_raw.2adfdf2daea09c59.webp)

Na podstawie tego wykresu nie da się niczego stwierdzić, ponieważ ze względu na stochastyczny charakter procesu treningowego długość sesji treningowych znacznie się różni. Aby wykres był bardziej czytelny, możemy obliczyć **średnią kroczącą** z serii eksperymentów, na przykład 100. Można to wygodnie zrobić za pomocą `np.convolve`: (bloku kodu 12)

```python
def running_average(x,window):
    return np.convolve(x,np.ones(window)/window,mode='valid')

plt.plot(running_average(rewards,100))
```

![postępy treningu](../../../../translated_images/pl/train_progress_runav.c71694a8fa9ab359.webp)

## Zmiana hiperparametrów

Aby ustabilizować uczenie, warto dostosowywać niektóre hiperparametry w trakcie treningu. W szczególności:

- **Współczynnik uczenia**, `alpha`, możemy zacząć od wartości bliskich 1, a następnie stopniowo zmniejszać ten parametr. Z czasem uzyskamy dobre wartości prawdopodobieństwa w Q-Table, dlatego powinniśmy nieznacznie je korygować, zamiast całkowicie zastępować nowymi wartościami.

- **Zwiększenie wartości epsilon**. Możemy chcieć powoli zwiększać `epsilon` , aby mniej eksplorować, a częściej wykorzystywać zdobytą wiedzę. Prawdopodobnie warto zacząć od niższej wartości `epsilon`i stopniowo zwiększać ją do wartości bliskiej 1.

> **Zadanie 1**: Poeksperymentuj z wartościami hiperparametrów i sprawdź, czy uda Ci się uzyskać wyższą skumulowaną nagrodę. Czy osiągasz wynik powyżej 195?

> **Zadanie 2**: Aby formalnie rozwiązać problem, musisz uzyskać średnią nagrodę równą 195 w ciągu 100 kolejnych uruchomień. Mierz ją podczas treningu i upewnij się, że problem został formalnie rozwiązany!

## Zobaczmy wynik w praktyce

Warto byłoby zobaczyć, jak zachowuje się wytrenowany model. Uruchommy symulację i zastosujmy tę samą strategię wyboru działania co podczas treningu, losując zgodnie z rozkładem prawdopodobieństwa w tabeli Q: (blok kodu 13)

```python
obs = env.reset()
done = False
while not done:
   s = discretize(obs)
   env.render()
   v = probs(np.array(qvalues(s)))
   a = random.choices(actions,weights=v)[0]
   obs,_,done,_ = env.step(a)
env.close()
```

Powinieneś zobaczyć coś takiego:

![wózek z wahadłem utrzymujący równowagę](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Wyzwanie

> **Zadanie 3**: Tutaj używaliśmy końcowej wersji tabeli Q, która może nie być najlepsza. Pamiętaj, że najlepiej działającą kopię tabeli Q zapisaliśmy w `Qbest` zmiennej!! Wypróbuj ten sam przykład z najlepiej działającą kopią tabeli Q, kopiując `Qbest` do `Q` i sprawdź, czy zauważysz różnicę.

> **Zadanie 4**: Tutaj nie wybieraliśmy najlepszego działania na każdym kroku, lecz losowaliśmy je zgodnie z odpowiadającym mu rozkładem prawdopodobieństwa. Czy nie miałoby więcej sensu zawsze wybierać najlepszego działania, o najwyższej wartości w tabeli Q? Można to zrobić, używając `np.argmax` funkcji, aby znaleźć numer działania odpowiadający najwyższej wartości w tabeli Q. Zaimplementuj tę strategię i sprawdź, czy poprawia utrzymywanie równowagi.

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Zadanie
[Wytrenuj agenta w środowisku Mountain Car](assignment.md)

## Podsumowanie

Dowiedzieliśmy się, jak trenować agentów, aby osiągali dobre wyniki, dostarczając im jedynie funkcję nagrody określającą pożądany stan gry i umożliwiając im inteligentne eksplorowanie przestrzeni poszukiwań. Z powodzeniem zastosowaliśmy algorytm Q-learning w środowiskach dyskretnych i ciągłych, ale z dyskretnymi działaniami.

Warto również badać sytuacje, w których przestrzeń działań jest ciągła, a przestrzeń obserwacji znacznie bardziej złożona, na przykład gdy obserwacją jest obraz ekranu gry Atari. W takich problemach często musimy korzystać z bardziej zaawansowanych technik uczenia maszynowego, takich jak sieci neuronowe, aby osiągnąć dobre wyniki. Te bardziej zaawansowane zagadnienia będą tematem naszego nadchodzącego, bardziej zaawansowanego kursu AI.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->