# Wprowadzenie do uczenia ze wzmocnieniem i Q-learningu

![Podsumowanie uczenia ze wzmocnieniem w uczeniu maszynowym w formie sketchnotki](../../../../translated_images/pl/ml-reinforcement.94024374d63348db.webp)
> Sketchnotka autorstwa [Tomomi Imura](https://www.twitter.com/girlie_mac)

Uczenie ze wzmocnieniem obejmuje trzy ważne pojęcia: agenta, pewne stany oraz zestaw działań dostępnych w każdym stanie. Wykonując działanie w określonym stanie, agent otrzymuje nagrodę. Wyobraźmy sobie ponownie grę komputerową Super Mario. Jesteś Mario, znajdujesz się na poziomie gry, stojąc obok krawędzi urwiska. Nad tobą jest moneta. To, że jesteś Mario, znajdujesz się na poziomie gry i w określonym miejscu... to twój stan. Przesunięcie się o jeden krok w prawo ((czynność)) spowoduje, że spadniesz z krawędzi, co da ci niski wynik liczbowy. Naciśnięcie przycisku skoku pozwoliłoby ci jednak zdobyć punkt i pozostać przy życiu. To pozytywny wynik, za który należy przyznać dodatni wynik liczbowy.

Korzystając z uczenia ze wzmocnieniem i symulatora (gry), możesz nauczyć się grać tak, by zmaksymalizować nagrodę, czyli pozostać przy życiu i zdobyć jak najwięcej punktów.

[![Wprowadzenie do uczenia ze wzmocnieniem](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kliknij powyższy obraz, aby posłuchać, jak Dmitry opowiada o uczeniu ze wzmocnieniem

## [Quiz przed wykładem](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Wymagania wstępne i konfiguracja

Podczas tej lekcji będziemy eksperymentować z kodem w języku Python. Powinieneś móc uruchomić kod z notatnika Jupyter z tej lekcji na swoim komputerze lub w chmurze.

Możesz otworzyć [notatnik z lekcją](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) i przejść przez tę lekcję, aby zbudować rozwiązanie.

> **Uwaga:** Jeśli otwierasz ten kod w chmurze, musisz również pobrać [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) plik, który jest używany w kodzie notatnika. Umieść go w tym samym katalogu co notatnik. Upewnij się, że `numpy`, `matplotlib`oraz `opencv-python` są zainstalowane (`pip install numpy matplotlib opencv-python`), ponieważ `rlboard.py` korzysta z OpenCV (`cv2`) do renderowania planszy.

## Wprowadzenie

W tej lekcji poznamy świat **[Piotrusia i wilka](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, zainspirowany muzyczną baśnią rosyjskiego kompozytora, [Siergieja Prokofiewa](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Użyjemy **uczenia ze wzmocnieniem** aby pozwolić Piotrusiowi eksplorować otoczenie, zbierać smaczne jabłka i unikać spotkania z wilkiem.

**Uczenie ze wzmocnieniem** ((RL)) to technika uczenia, która pozwala nam poznać optymalne zachowanie **agenta** w pewnym **środowisku** poprzez przeprowadzanie wielu eksperymentów. Agent w tym środowisku powinien mieć **cel**, określony przez **funkcję nagrody**.

## Środowisko

Dla uproszczenia załóżmy, że świat Piotrusia to kwadratowa plansza o rozmiarze `width` na `height`, jak tutaj:

![Środowisko Piotrusia](../../../../translated_images/pl/environment.40ba3cb66256c93f.webp)

Każde pole na tej planszy może być:

* **ziemią**, po której Piotruś i inne stworzenia mogą chodzić.
* **wodą**, po której, rzecz jasna, nie można chodzić.
* drzewem **drzewo** lub **trawą**, miejscem, w którym można odpocząć.
* jabłkiem **jabłko**, które oznacza coś, co Piotruś chętnie by znalazł, aby się pożywić.
* wilkiem **wilk**, który jest niebezpieczny i którego należy unikać.

Istnieje osobny moduł Pythona, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), zawierający kod do obsługi tego środowiska. Ponieważ ten kod nie jest istotny dla zrozumienia omawianych pojęć, zaimportujemy moduł i użyjemy go do utworzenia przykładowej planszy (blok kodu 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Ten kod powinien wyświetlić obraz środowiska podobny do powyższego.

## Działania i polityka

W naszym przykładzie celem Piotrusia byłoby znalezienie jabłka przy jednoczesnym unikaniu wilka i innych przeszkód. Aby to osiągnąć, może po prostu chodzić, aż znajdzie jabłko.

Dlatego w każdej pozycji może wybrać jedno z następujących działań: góra, dół, lewo i prawo.

Zdefiniujemy te działania jako słownik i przypiszemy im pary odpowiadających im zmian współrzędnych. Na przykład ruch w prawo (`R`) odpowiadałby parze `(1,0)`. (blok kodu 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Podsumowując, strategia i cel w tym scenariuszu są następujące:

- **Strategia**, naszego agenta (Piotrusia) jest określona przez tak zwaną **politykę**. Polityka to funkcja, która zwraca działanie dla danego stanu. W naszym przypadku stan problemu jest reprezentowany przez planszę, wraz z bieżącą pozycją gracza.

- **Celem**, uczenia ze wzmocnieniem jest ostateczne nauczenie się dobrej polityki, która pozwoli nam skutecznie rozwiązać problem. Jako punkt odniesienia rozważmy jednak najprostszą politykę, zwaną **losowym spacerem**.

## Losowy spacer

Najpierw rozwiążmy nasz problem, implementując strategię losowego spaceru. W przypadku losowego spaceru losowo wybieramy kolejne działanie spośród dozwolonych, aż dotrzemy do jabłka (blok kodu 3).

1. Zaimplementuj losowy spacer za pomocą poniższego kodu:

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    Wywołanie `walk` powinno zwrócić długość odpowiedniej ścieżki, która może się różnić w kolejnych uruchomieniach. 

1. Wykonaj eksperyment ze spacerem kilka razy (na przykład 100), a następnie wyświetl uzyskane statystyki (blok kodu 4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    Zwróć uwagę, że średnia długość ścieżki wynosi około 30–40 kroków, czyli całkiem dużo, biorąc pod uwagę, że średnia odległość do najbliższego jabłka to około 5–6 kroków.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Funkcja nagrody

Aby nasza polityka działała inteligentniej, musimy zrozumieć, które ruchy są „lepsze” od innych. W tym celu musimy określić nasz cel.

Cel można zdefiniować za pomocą **funkcji nagrody**, która zwróci wartość punktową dla każdego stanu. Im wyższa liczba, tym lepsza jest wartość funkcji nagrody. (blok kodu 5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

Ciekawą cechą funkcji nagrody jest to, że w większości przypadków *znaczącą nagrodę otrzymujemy dopiero na końcu gry*. Oznacza to, że nasz algorytm powinien w jakiś sposób zapamiętywać „dobre” kroki prowadzące do pozytywnej nagrody na końcu i zwiększać ich znaczenie. Podobnie należy zniechęcać do wszystkich ruchów prowadzących do złych wyników.

## Q-learning

Algorytm, który tu omówimy, nazywa się **Q-learningiem**. W tym algorytmie polityka jest zdefiniowana przez funkcję (lub strukturę danych) zwaną **tablicą Q**. Zapisuje ona „wartość” każdego z działań w danym stanie.

Nazywa się ją tablicą Q, ponieważ często wygodnie jest reprezentować ją jako tabelę lub wielowymiarową tablicę. Ponieważ nasza plansza ma wymiary `width` na `height`, tablicę Q możemy przedstawić za pomocą tablicy numpy o kształcie `width` na `height` na `len(actions)`: (blok kodu 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Zauważ, że wszystkie wartości tablicy Q inicjalizujemy tą samą liczbą — w naszym przypadku 0,25. Odpowiada to polityce „losowego spaceru”, ponieważ wszystkie ruchy w każdym stanie są równie dobre. Możemy przekazać tablicę Q do `plot` funkcji, aby zwizualizować ją na planszy: `m.plot(Q)`.

![Środowisko Piotrusia](../../../../translated_images/pl/env_init.04e8f26d2d60089e.webp)

Na środku każdego pola znajduje się „strzałka” wskazująca preferowany kierunek ruchu. Ponieważ wszystkie kierunki są równoważne, wyświetlana jest kropka.

Teraz musimy uruchomić symulację, eksplorować środowisko i nauczyć się lepszego rozkładu wartości w tablicy Q, co pozwoli nam znacznie szybciej znaleźć drogę do jabłka.

## Istota Q-learningu: równanie Bellmana

Gdy zaczniemy się poruszać, każde działanie będzie miało odpowiadającą mu nagrodę; teoretycznie możemy więc wybrać kolejne działanie na podstawie najwyższej nagrody bezpośredniej. Jednak w większości stanów ruch nie pozwoli nam osiągnąć celu, jakim jest dotarcie do jabłka, dlatego nie możemy od razu zdecydować, który kierunek jest lepszy.

> Pamiętaj, że liczy się nie wynik bezpośredni, lecz wynik końcowy, który uzyskamy po zakończeniu symulacji.

Aby uwzględnić tę opóźnioną nagrodę, musimy zastosować zasady **[programowania dynamicznego](https://en.wikipedia.org/wiki/Dynamic_programming)**, które pozwalają nam myśleć o naszym problemie rekurencyjnie.

Załóżmy, że znajdujemy się teraz w stanie *s*, i chcemy przejść do następnego stanu *s'*. W ten sposób otrzymamy bezpośrednią nagrodę *r(s,a)*, określoną przez funkcję nagrody, oraz pewną przyszłą nagrodę. Jeśli założymy, że nasza tablica Q prawidłowo odzwierciedla „atrakcyjność” każdego działania, to w stanie *s'* wybierzemy działanie *a* odpowiadające maksymalnej wartości *Q(s',a')*. Zatem najlepsza możliwa przyszła nagroda, którą możemy uzyskać w stanie *s* będzie określona jako `max`<sub>a'</sub>*Q(s',a')* (maksimum jest tutaj obliczane dla wszystkich możliwych działań *a'* w stanie *s'*).

Otrzymujemy w ten sposób **wzór Bellmana** służący do obliczania wartości tablicy Q w stanie *s*, dla działania *a*:

<img src="../../../../translated_images/pl/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Tutaj γ to tak zwany **współczynnik dyskontujący** określający, w jakim stopniu należy przedkładać obecną nagrodę nad przyszłą i odwrotnie.

## Algorytm uczenia

Korzystając z powyższego równania, możemy teraz zapisać pseudokod naszego algorytmu uczenia:

* Zainicjalizuj tablicę Q wartościami jednakowymi dla wszystkich stanów i działań
* Ustaw współczynnik uczenia α ← 1
* Wielokrotnie powtarzaj symulację
   1. Rozpocznij w losowej pozycji
   1. Powtarzaj
        1. Wybierz działanie *a* w stanie *s*
        2. Wykonaj działanie, przechodząc do nowego stanu *s'*
        3. Jeśli napotkamy warunek końca gry lub całkowita nagroda jest zbyt mała, zakończ symulację  
        4. Oblicz nagrodę *r* w nowym stanie
        5. Zaktualizuj funkcję Q zgodnie z równaniem Bellmana: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Zaktualizuj całkowitą nagrodę i zmniejsz α.

## Eksploatacja a eksploracja

W powyższym algorytmie nie określiliśmy dokładnie, jak wybrać działanie w kroku 2.1. Jeśli wybierzemy działanie losowo, będziemy losowo **eksplorować** środowisko i całkiem prawdopodobne jest, że często będziemy ginąć, a także eksplorować obszary, do których normalnie byśmy nie trafili. Alternatywnym podejściem byłoby **wykorzystywanie** wartości z tablicy Q, które już znamy, a tym samym wybór najlepszego działania (o wyższej wartości w tablicy Q) w stanie *s*. To jednak uniemożliwi nam eksplorację innych stanów i istnieje ryzyko, że nie znajdziemy optymalnego rozwiązania.

Najlepszym podejściem jest więc znalezienie równowagi między eksploracją a wykorzystaniem. Można to osiągnąć, wybierając działanie w stanie *s* z prawdopodobieństwami proporcjonalnymi do wartości w tablicy Q. Na początku, gdy wszystkie wartości w tablicy Q są jednakowe, odpowiada to losowemu wyborowi. W miarę poznawania środowiska będziemy jednak częściej podążać optymalną trasą, jednocześnie od czasu do czasu pozwalając agentowi wybrać niezbadany szlak.

## Implementacja w Pythonie

Możemy już zaimplementować algorytm uczenia. Zanim to zrobimy, potrzebujemy jeszcze funkcji, która przekształci dowolne liczby w tablicy Q w wektor prawdopodobieństw odpowiadających poszczególnym działaniom.

1. Utwórz funkcję `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Dodajemy kilka `eps` do oryginalnego wektora, aby uniknąć dzielenia przez 0 w początkowym przypadku, gdy wszystkie składowe wektora są identyczne.

Uruchom algorytm uczenia w 5000 eksperymentów, nazywanych również **epokami**: (blok kodu 8)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

Po wykonaniu tego algorytmu tablica Q powinna zostać zaktualizowana wartościami określającymi atrakcyjność różnych działań na każdym kroku. Możemy spróbować zwizualizować tablicę Q, rysując w każdym polu wektor wskazujący pożądany kierunek ruchu. Dla uproszczenia zamiast grotu strzałki rysujemy małe kółko.

<img src="../../../../translated_images/pl/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Sprawdzanie polityki

Ponieważ tabela Q-Table zawiera informacje o „atrakcyjności” każdej akcji w każdym stanie, można jej łatwo użyć do określenia efektywnej nawigacji w naszym świecie. W najprostszym przypadku możemy wybrać akcję odpowiadającą najwyższej wartości w tabeli Q-Table: (blok kodu 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Jeśli kilka razy uruchomisz powyższy kod, możesz zauważyć, że czasami się „zawiesza” i trzeba nacisnąć przycisk STOP w notatniku, aby go przerwać. Dzieje się tak, ponieważ mogą wystąpić sytuacje, w których dwa stany „wskazują” na siebie nawzajem pod względem optymalnej wartości Q, a agent w rezultacie bez końca porusza się między tymi stanami.

## 🚀Wyzwanie

> **Zadanie 1:** Zmodyfikuj `walk` funkcję, aby ograniczyć maksymalną długość ścieżki do określonej liczby kroków (na przykład 100), i obserwuj, jak powyższy kod od czasu do czasu zwraca tę wartość.

> **Zadanie 2:** Zmodyfikuj `walk` funkcję tak, aby nie wracała do miejsc, w których już wcześniej była. Zapobiegnie to zapętlaniu się `walk` , jednak agent nadal może zostać „uwięziony” w miejscu, z którego nie potrafi się wydostać.

## Nawigacja

Lepsza strategia nawigacji polegałaby na zastosowaniu tej, której używaliśmy podczas treningu i która łączy eksploatację z eksploracją. W tej strategii każdą akcję wybieramy z określonym prawdopodobieństwem, proporcjonalnym do wartości w tabeli Q-Table. Ta strategia nadal może sprawić, że agent wróci do pozycji, którą już zbadał, ale, jak widać w poniższym kodzie, skutkuje bardzo krótką średnią ścieżką do żądanego miejsca (pamiętaj, że `print_statistics` uruchamia symulację 100 razy): (blok kodu 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Po uruchomieniu tego kodu średnia długość ścieżki powinna być znacznie mniejsza niż wcześniej i wynosić od 3 do 6.

## Analiza procesu uczenia się

Jak wspomnieliśmy, proces uczenia się polega na zachowaniu równowagi między eksploracją a wykorzystywaniem zdobytej wiedzy o strukturze przestrzeni problemu. Widzieliśmy, że wyniki uczenia się (zdolność do pomagania agentowi w znajdowaniu krótkiej ścieżki do celu) uległy poprawie, ale warto też zaobserwować, jak zmienia się średnia długość ścieżki w trakcie procesu uczenia się:

<img src="../../../../translated_images/pl/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Wnioski można podsumować następująco:

- **Średnia długość ścieżki rośnie**. Widzimy tutaj, że początkowo średnia długość ścieżki rośnie. Prawdopodobnie wynika to z faktu, że gdy nic nie wiemy o środowisku, łatwo możemy utknąć w niekorzystnych stanach, takich jak woda lub wilk. Gdy zdobywamy więcej wiedzy i zaczynamy z niej korzystać, możemy dłużej eksplorować środowisko, ale nadal nie wiemy zbyt dobrze, gdzie znajdują się jabłka.

- **Długość ścieżki maleje w miarę zdobywania wiedzy**. Gdy dowiemy się wystarczająco dużo, agentowi łatwiej osiągnąć cel, a długość ścieżki zaczyna się zmniejszać. Nadal jednak eksplorujemy, więc często zbaczamy z najlepszej ścieżki i sprawdzamy nowe możliwości, przez co ścieżka jest dłuższa niż optymalna.

- **Długość gwałtownie rośnie**. Na wykresie widać również, że w pewnym momencie długość gwałtownie wzrosła. Wskazuje to na stochastyczny charakter procesu i na to, że możemy czasem „zepsuć” współczynniki tabeli Q-Table, nadpisując je nowymi wartościami. W idealnym przypadku należy ograniczyć to zjawisko, zmniejszając tempo uczenia się (na przykład pod koniec treningu dostosowujemy wartości tabeli Q-Table jedynie o niewielką wartość).

Ogólnie rzecz biorąc, warto pamiętać, że powodzenie i jakość procesu uczenia się w dużej mierze zależą od parametrów, takich jak tempo uczenia się, spadek tempa uczenia się i współczynnik dyskontowania. Parametry te często nazywa się **hiperparametrami**, aby odróżnić je od **parametrów**, optymalizowanych podczas treningu (na przykład współczynników tabeli Q-Table). Proces znajdowania najlepszych wartości hiperparametrów nazywa się **optymalizacją hiperparametrów**, i zasługuje na osobne omówienie.

## [Test po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Zadanie 
[Bardziej realistyczny świat](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->