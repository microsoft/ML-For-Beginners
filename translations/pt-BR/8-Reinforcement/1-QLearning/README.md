# Introdução ao aprendizado por reforço e Q-Learning

![Resumo do aprendizado por reforço em uma ilustração de anotações](../../../../translated_images/pt-BR/ml-reinforcement.94024374d63348db.webp)
> Ilustração de anotações por [Tomomi Imura](https://www.twitter.com/girlie_mac)

O aprendizado por reforço envolve três conceitos importantes: o agente, alguns estados e um conjunto de ações para cada estado. Ao executar uma ação em um estado específico, o agente recebe uma recompensa. Pense novamente no jogo de computador Super Mario. Você é o Mario, está em uma fase do jogo, ao lado da beira de um precipício. Acima de você há uma moeda. Você ser o Mario, em uma fase do jogo, em uma posição específica... esse é o seu estado. Mover-se um passo para a direita (uma ação) fará você cair do precipício, e isso lhe dará uma pontuação numérica baixa. No entanto, pressionar o botão de pulo permitiria que você ganhasse um ponto e continuasse vivo. Esse é um resultado positivo e deveria conceder uma pontuação numérica positiva.

Usando aprendizado por reforço e um simulador (o jogo), você pode aprender a jogar para maximizar a recompensa, que consiste em permanecer vivo e marcar o máximo de pontos possível.

[![Introdução ao aprendizado por reforço](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Clique na imagem acima para ouvir Dmitry falar sobre aprendizado por reforço

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Pré-requisitos e configuração

Nesta lição, vamos fazer alguns experimentos com código em Python. Você deve conseguir executar o código do Jupyter Notebook desta lição, seja no seu computador ou na nuvem.

Você pode abrir [o notebook da lição](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) e acompanhar esta lição para construir.

> **Observação:** Se você estiver abrindo este código na nuvem, também precisará baixar o [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) arquivo, que é usado no código do notebook. Adicione-o ao mesmo diretório do notebook. Certifique-se de que `numpy`, `matplotlib`e `opencv-python` estejam instalados (`pip install numpy matplotlib opencv-python`), pois `rlboard.py` usa o OpenCV (`cv2`) para renderizar o tabuleiro.

## Introdução

Nesta lição, vamos explorar o mundo de **[Pedro e o Lobo](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, inspirado em um conto de fadas musical de um compositor russo, [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Vamos usar **aprendizado por reforço** para deixar Peter explorar o ambiente, coletar maçãs saborosas e evitar encontrar o lobo.

**Aprendizado por reforço** (AR) é uma técnica de aprendizado que nos permite aprender o comportamento ideal de um **agente** em um determinado **ambiente** por meio da realização de muitos experimentos. Um agente nesse ambiente deve ter algum **objetivo**, definido por uma **função de recompensa**.

## O ambiente

Para simplificar, vamos considerar que o mundo de Peter é um tabuleiro quadrado de tamanho `width` x `height`, como este:

![O ambiente de Peter](../../../../translated_images/pt-BR/environment.40ba3cb66256c93f.webp)

Cada célula deste tabuleiro pode ser:

* **terreno**, sobre o qual Peter e outras criaturas podem caminhar.
* **água**, sobre a qual, obviamente, não é possível caminhar.
* uma **árvore** ou **grama**, um lugar onde você pode descansar.
* uma **maçã**, que representa algo que Peter ficaria feliz em encontrar para se alimentar.
* um **lobo**, que é perigoso e deve ser evitado.

Há um módulo Python separado, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), que contém o código para trabalhar com esse ambiente. Como esse código não é importante para entender nossos conceitos, vamos importar o módulo e usá-lo para criar o tabuleiro de exemplo (bloco de código 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Este código deve exibir uma imagem do ambiente semelhante à mostrada acima.

## Ações e política

No nosso exemplo, o objetivo de Peter seria encontrar uma maçã, evitando o lobo e outros obstáculos. Para isso, ele pode simplesmente andar até encontrar uma maçã.

Portanto, em qualquer posição, ele pode escolher uma das seguintes ações: cima, baixo, esquerda e direita.

Vamos definir essas ações como um dicionário e associá-las a pares das mudanças de coordenadas correspondentes. Por exemplo, mover-se para a direita (`R`) corresponderia a um par `(1,0)`. (bloco de código 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Em resumo, a estratégia e o objetivo deste cenário são os seguintes:

- **A estratégia**, do nosso agente (Peter) é definida por uma chamada **política**. Uma política é uma função que retorna a ação para qualquer estado. No nosso caso, o estado do problema é representado pelo tabuleiro, incluindo a posição atual do jogador.

- **O objetivo**, do aprendizado por reforço é, por fim, aprender uma boa política que nos permita resolver o problema com eficiência. No entanto, como ponto de partida, vamos considerar a política mais simples, chamada **caminhada aleatória**.

## Caminhada aleatória

Vamos primeiro resolver nosso problema implementando uma estratégia de caminhada aleatória. Com essa estratégia, escolheremos aleatoriamente a próxima ação entre as ações permitidas, até chegarmos à maçã (bloco de código 3).

1. Implemente a caminhada aleatória com o código abaixo:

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

    A chamada de `walk` deve retornar o comprimento do caminho correspondente, que pode variar de uma execução para outra. 

1. Execute o experimento de caminhada várias vezes (por exemplo, 100), e exiba as estatísticas resultantes (bloco de código 4):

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

    Observe que o comprimento médio de um caminho é de cerca de 30 a 40 passos, o que é bastante, considerando que a distância média até a maçã mais próxima é de cerca de 5 a 6 passos.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Função de recompensa

Para tornar nossa política mais inteligente, precisamos entender quais movimentos são “melhores” do que outros. Para isso, precisamos definir nosso objetivo.

O objetivo pode ser definido em termos de uma **função de recompensa**, que retornará um valor de pontuação para cada estado. Quanto maior o número, melhor a função de recompensa. (bloco de código 5)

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

Um aspecto interessante das funções de recompensa é que, na maioria dos casos, *só recebemos uma recompensa significativa no final do jogo*. Isso significa que nosso algoritmo deve, de alguma forma, memorizar os passos “bons” que levam a uma recompensa positiva no final e aumentar sua importância. Da mesma forma, todos os movimentos que levam a resultados ruins devem ser desencorajados.

## Q-Learning

Um algoritmo que discutiremos aqui é chamado **Q-Learning**. Nesse algoritmo, a política é definida por uma função (ou uma estrutura de dados) chamada **tabela Q**. Ela registra o quanto cada ação em um determinado estado é “boa”.

Ela é chamada de tabela Q porque geralmente é conveniente representá-la como uma tabela ou matriz multidimensional. Como nosso tabuleiro tem dimensões `width` x `height`, podemos representar a tabela Q usando um array do NumPy com formato `width` x `height` x `len(actions)`: (bloco de código 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Observe que inicializamos todos os valores da tabela Q com o mesmo valor, neste caso, 0,25 negativo. Isso corresponde à política de “caminhada aleatória”, pois todos os movimentos em cada estado são igualmente bons. Podemos passar a tabela Q para a `plot` função para visualizar a tabela no tabuleiro: `m.plot(Q)`.

![O ambiente de Peter](../../../../translated_images/pt-BR/env_init.04e8f26d2d60089e.webp)

No centro de cada célula há uma “seta” que indica a direção de movimento preferida. Como todas as direções são iguais, um ponto é exibido.

Agora precisamos executar a simulação, explorar nosso ambiente e aprender uma distribuição melhor dos valores da tabela Q, o que nos permitirá encontrar o caminho até a maçã muito mais rapidamente.

## A essência do Q-Learning: equação de Bellman

Quando começarmos a nos mover, cada ação terá uma recompensa correspondente; ou seja, teoricamente, podemos selecionar a próxima ação com base na maior recompensa imediata. No entanto, na maioria dos estados, o movimento não nos levará a alcançar o objetivo de chegar à maçã e, portanto, não poderemos decidir imediatamente qual direção é melhor.

> Lembre-se de que não é o resultado imediato que importa, mas sim o resultado final, que obteremos ao término da simulação.

Para levar em conta essa recompensa atrasada, precisamos usar os princípios da **[programação dinâmica](https://en.wikipedia.org/wiki/Dynamic_programming)**, que nos permitem pensar no nosso problema de forma recursiva.

Suponha que agora estamos no estado *s*, e queremos passar para o próximo estado *s'*. Ao fazer isso, receberemos a recompensa imediata *r(s,a)*, definida pela função de recompensa, além de alguma recompensa futura. Se supusermos que nossa tabela Q reflete corretamente a “atratividade” de cada ação, então, no estado *s'* escolheremos uma ação *a* que corresponde ao valor máximo de *Q(s',a')*. Assim, a melhor recompensa futura possível que poderíamos obter no estado *s* será definida como `max`<sub>a'</sub>*Q(s',a')* (o máximo aqui é calculado considerando todas as ações possíveis *a'* no estado *s'*).

Isso nos dá a **fórmula de Bellman** para calcular o valor da tabela Q no estado *s*, dada a ação *a*:

<img src="../../../../translated_images/pt-BR/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Aqui, γ é o chamado **fator de desconto** que determina até que ponto você deve preferir a recompensa atual em vez da recompensa futura, e vice-versa.

## Algoritmo de aprendizado

Dada a equação acima, agora podemos escrever o pseudocódigo do nosso algoritmo de aprendizado:

* Inicialize a tabela Q com valores iguais para todos os estados e ações
* Defina a taxa de aprendizado α ← 1
* Repita a simulação muitas vezes
   1. Comece em uma posição aleatória
   1. Repita
        1. Selecione uma ação *a* no estado *s*
        2. Execute a ação movendo-se para um novo estado *s'*
        3. Se encontrarmos a condição de fim de jogo ou a recompensa total for muito baixa, encerre a simulação  
        4. Calcule a recompensa *r* no novo estado
        5. Atualize a função Q de acordo com a equação de Bellman: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Atualize a recompensa total e diminua α.

## Explorar versus aproveitar

No algoritmo acima, não especificamos exatamente como devemos escolher uma ação na etapa 2.1. Se escolhermos a ação aleatoriamente, vamos explorar **aleatoriamente** o ambiente e também é bem provável que morramos com frequência, além de explorar áreas às quais normalmente não iríamos. Uma abordagem alternativa seria **aproveitar** os valores da tabela Q que já conhecemos e, assim, escolher a melhor ação (com o maior valor na tabela Q) no estado *s*. Isso, porém, nos impediria de explorar outros estados, e provavelmente não encontraríamos a solução ideal.

Assim, a melhor abordagem é equilibrar exploração e aproveitamento. Isso pode ser feito escolhendo a ação no estado *s* com probabilidades proporcionais aos valores da tabela Q. No início, quando todos os valores da tabela Q são iguais, isso corresponderia a uma escolha aleatória; mas, à medida que aprendemos mais sobre o ambiente, teríamos mais chances de seguir a rota ideal, permitindo que o agente escolha de vez em quando um caminho ainda não explorado.

## Implementação em Python

Agora estamos prontos para implementar o algoritmo de aprendizado. Antes disso, também precisamos de uma função que converta números arbitrários da tabela Q em um vetor de probabilidades para as ações correspondentes.

1. Crie uma função `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Adicionamos alguns `eps` ao vetor original para evitar a divisão por zero no caso inicial, quando todos os componentes do vetor são idênticos.

Execute o algoritmo de aprendizado em 5.000 experimentos, também chamados de **épocas**: (bloco de código 8)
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

Depois de executar esse algoritmo, a tabela Q deve ser atualizada com valores que definem a atratividade das diferentes ações em cada etapa. Podemos tentar visualizar a tabela Q desenhando, em cada célula, um vetor que aponta na direção desejada do movimento. Para simplificar, desenhamos um pequeno círculo em vez da ponta de uma seta.

<img src="../../../../translated_images/pt-BR/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Verificando a política

Como a Q-Table lista a "atratividade" de cada ação em cada estado, é muito fácil usá-la para definir uma navegação eficiente pelo nosso mundo. No caso mais simples, podemos selecionar a ação correspondente ao maior valor da Q-Table: (bloco de código 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Se você executar o código acima várias vezes, poderá notar que às vezes ele "trava", e será necessário pressionar o botão STOP no notebook para interrompê-lo. Isso acontece porque pode haver situações em que dois estados "apontam" um para o outro em termos de Q-Value ideal; nesse caso, o agente acaba se movendo indefinidamente entre esses estados.

## 🚀Desafio

> **Tarefa 1:** Modifique a `walk` função para limitar o comprimento máximo do caminho a um determinado número de etapas (por exemplo, 100), e observe o código acima retornar esse valor de vez em quando.

> **Tarefa 2:** Modifique a `walk` função para que ela não volte aos lugares por onde já passou. Isso impedirá que `walk` entre em um ciclo, porém, o agente ainda poderá acabar "preso" em um local do qual não consiga escapar.

## Navegação

Uma política de navegação melhor seria aquela que usamos durante o treinamento, que combina aproveitamento e exploração. Nessa política, selecionaremos cada ação com uma certa probabilidade, proporcional aos valores na Q-Table. Essa estratégia ainda pode fazer com que o agente volte a uma posição que já explorou, mas, como você pode ver no código abaixo, ela resulta em um caminho médio muito curto até o local desejado ((lembre-se de que `print_statistics` executa a simulação 100 vezes): (bloco de código 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Depois de executar este código, você deverá obter um comprimento médio do caminho muito menor do que antes, na faixa de 3 a 6.

## Investigando o processo de aprendizado

Como mencionamos, o processo de aprendizado é um equilíbrio entre a exploração e o aproveitamento do conhecimento adquirido sobre a estrutura do espaço do problema. Vimos que os resultados do aprendizado (a capacidade de ajudar um agente a encontrar um caminho curto até o objetivo) melhoraram, mas também é interessante observar como o comprimento médio do caminho se comporta durante o processo de aprendizado:

<img src="../../../../translated_images/pt-BR/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

O aprendizado pode ser resumido assim:

- **O comprimento médio do caminho aumenta**. O que vemos aqui é que, a princípio, o comprimento médio do caminho aumenta. Isso provavelmente se deve ao fato de que, quando não sabemos nada sobre o ambiente, é provável que fiquemos presos em estados ruins, como água ou lobo. À medida que aprendemos mais e começamos a usar esse conhecimento, podemos explorar o ambiente por mais tempo, mas ainda não sabemos muito bem onde estão as maçãs.

- **O comprimento do caminho diminui à medida que aprendemos mais**. Depois que aprendemos o suficiente, fica mais fácil para o agente atingir o objetivo, e o comprimento do caminho começa a diminuir. No entanto, continuamos abertos à exploração, então muitas vezes nos desviamos do melhor caminho e exploramos novas opções, tornando o caminho mais longo do que o ideal.

- **O comprimento aumenta abruptamente**. O que também observamos neste gráfico é que, em determinado momento, o comprimento aumentou abruptamente. Isso indica a natureza estocástica do processo e que, em algum momento, podemos "estragar" os coeficientes da Q-Table ao sobrescrevê-los com novos valores. Idealmente, isso deve ser minimizado diminuindo a taxa de aprendizado (por exemplo, perto do fim do treinamento, ajustamos os valores da Q-Table apenas em uma pequena quantidade).

De modo geral, é importante lembrar que o sucesso e a qualidade do processo de aprendizado dependem significativamente de parâmetros como a taxa de aprendizado, o decaimento da taxa de aprendizado e o fator de desconto. Eles costumam ser chamados de **hiperparâmetros**, para distingui-los dos **parâmetros**, que otimizamos durante o treinamento (por exemplo, os coeficientes da Q-Table). O processo de encontrar os melhores valores de hiperparâmetros é chamado de **otimização de hiperparâmetros**, e merece um tópico à parte.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Tarefa 
[Um mundo mais realista](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->