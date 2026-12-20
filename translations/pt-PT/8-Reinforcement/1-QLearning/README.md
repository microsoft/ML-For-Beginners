# Introdução à aprendizagem por reforço e Q-Learning

![Resumo da aprendizagem por reforço automática numa ilustração esquemática](../../../../translated_images/pt-PT/ml-reinforcement.94024374d63348db.webp)
> Ilustração esquemática de [Tomomi Imura](https://www.twitter.com/girlie_mac)

A aprendizagem por reforço envolve três conceitos importantes: o agente, alguns estados e um conjunto de ações por estado. Ao executar uma ação num estado específico, o agente recebe uma recompensa. Pense novamente no jogo de computador Super Mario. Você é o Mario, está num nível do jogo, junto à beira de um precipício. Por cima de si há uma moeda. Você, enquanto Mario, num nível do jogo, numa posição específica... esse é o seu estado. Dar um passo para a direita (uma ação) vai fazê-lo cair pelo precipício, o que lhe daria uma pontuação numérica baixa. No entanto, se premir o botão de salto, poderá ganhar um ponto e continuará vivo. Esse é um resultado positivo e deverá valer-lhe uma pontuação numérica positiva.

Utilizando a aprendizagem por reforço e um simulador (do jogo), pode aprender a jogar para maximizar a recompensa, que consiste em continuar vivo e ganhar o maior número possível de pontos.

[![Introdução à aprendizagem por reforço](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Clique na imagem acima para ouvir Dmitry falar sobre aprendizagem por reforço

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Pré-requisitos e configuração

Nesta aula, vamos experimentar algum código em Python. Deverá conseguir executar o código do Jupyter Notebook desta aula, no seu computador ou na nuvem.

Pode abrir [o notebook da aula](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) e acompanhar esta aula para construir.

> **Nota:** Se estiver a abrir este código a partir da nuvem, também terá de obter o [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) ficheiro, que é utilizado no código do notebook. Coloque-o no mesmo diretório que o notebook. Certifique-se de que `numpy`, `matplotlib`e `opencv-python` estão instalados (`pip install numpy matplotlib opencv-python`), uma vez que `rlboard.py` utiliza o OpenCV (`cv2`) para apresentar o tabuleiro.

## Introdução

Nesta aula, vamos explorar o mundo de **[Pedro e o Lobo](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, inspirado num conto de fadas musical de um compositor russo, [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Vamos utilizar a **aprendizagem por reforço** para permitir que Pedro explore o seu ambiente, apanhe maçãs saborosas e evite encontrar o lobo.

**A aprendizagem por reforço** (AR) é uma técnica de aprendizagem que nos permite aprender o comportamento ideal de um **agente** num determinado **ambiente** através da realização de muitas experiências. Um agente neste ambiente deverá ter um **objetivo**, definido por uma **função de recompensa**.

## O ambiente

Por simplicidade, consideremos que o mundo de Pedro é um tabuleiro quadrado com dimensão `width` x `height`, como este:

![O ambiente de Pedro](../../../../translated_images/pt-PT/environment.40ba3cb66256c93f.webp)

Cada célula deste tabuleiro pode ser:

* **terra**, onde Pedro e as outras criaturas podem andar.
* **água**, onde, obviamente, não se pode andar.
* uma **árvore** ou **relva**, um lugar onde se pode descansar.
* uma **maçã**, que representa algo que Pedro ficaria contente por encontrar para se alimentar.
* um **lobo**, que é perigoso e deve ser evitado.

Existe um módulo Python separado, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), que contém o código para trabalhar com este ambiente. Como este código não é importante para compreender os nossos conceitos, vamos importar o módulo e utilizá-lo para criar o tabuleiro de exemplo (bloco de código 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Este código deverá apresentar uma imagem do ambiente semelhante à imagem acima.

## Ações e política

No nosso exemplo, o objetivo de Pedro seria encontrar uma maçã, evitando o lobo e outros obstáculos. Para isso, pode simplesmente andar até encontrar uma maçã.

Assim, em qualquer posição, pode escolher uma das seguintes ações: cima, baixo, esquerda e direita.

Vamos definir essas ações como um dicionário e associá-las a pares das alterações de coordenadas correspondentes. Por exemplo, mover-se para a direita (`R`) corresponderia a um par `(1,0)`. (bloco de código 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Em resumo, a estratégia e o objetivo deste cenário são os seguintes:

- **A estratégia**, do nosso agente (Pedro) é definida por aquilo a que se chama **política**. Uma política é uma função que devolve a ação correspondente a qualquer estado. No nosso caso, o estado do problema é representado pelo tabuleiro, incluindo a posição atual do jogador.

- **O objetivo**, da aprendizagem por reforço é, por fim, aprender uma boa política que nos permita resolver o problema de forma eficiente. No entanto, como ponto de partida, consideremos a política mais simples, chamada **passeio aleatório**.

## Passeio aleatório

Vamos primeiro resolver o nosso problema implementando uma estratégia de passeio aleatório. Com o passeio aleatório, escolhemos aleatoriamente a próxima ação entre as ações permitidas, até chegarmos à maçã (bloco de código 3).

1. Implemente o passeio aleatório com o código abaixo:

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

    A chamada a `walk` deverá devolver o comprimento do percurso correspondente, que pode variar de uma execução para outra. 

1. Execute a experiência do percurso várias vezes (por exemplo, 100), e apresente as estatísticas resultantes (bloco de código 4):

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

    Tenha em atenção que o comprimento médio de um percurso é de cerca de 30 a 40 passos, o que é bastante, considerando que a distância média até à maçã mais próxima é de cerca de 5 a 6 passos.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Função de recompensa

Para tornar a nossa política mais inteligente, temos de perceber que movimentos são «melhores» do que outros. Para isso, temos de definir o nosso objetivo.

O objetivo pode ser definido através de uma **função de recompensa**, que devolverá um valor de pontuação para cada estado. Quanto maior for o número, melhor será a recompensa. (bloco de código 5)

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

Um aspeto interessante das funções de recompensa é que, na maioria dos casos, *só recebemos uma recompensa significativa no fim do jogo*. Isto significa que o nosso algoritmo deve, de alguma forma, recordar os passos «bons» que conduzem a uma recompensa positiva no final e aumentar a sua importância. Do mesmo modo, todos os movimentos que conduzem a maus resultados devem ser desencorajados.

## Q-Learning

Um algoritmo que vamos abordar aqui chama-se **Q-Learning**. Neste algoritmo, a política é definida por uma função (ou estrutura de dados) chamada **Q-Table**. Esta regista o «valor» de cada uma das ações num determinado estado.

Chama-se Q-Table porque, muitas vezes, é conveniente representá-la como uma tabela ou um vetor multidimensional. Como o nosso tabuleiro tem dimensões `width` x `height`, podemos representar a Q-Table utilizando um vetor numpy com a forma `width` x `height` x `len(actions)`: (bloco de código 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Repare que inicializamos todos os valores da Q-Table com o mesmo valor, neste caso - 0.25. Isto corresponde à política de «passeio aleatório», porque todos os movimentos em cada estado são igualmente bons. Podemos passar a Q-Table à `plot` função para visualizar a tabela no tabuleiro: `m.plot(Q)`.

![O ambiente de Pedro](../../../../translated_images/pt-PT/env_init.04e8f26d2d60089e.webp)

No centro de cada célula há uma «seta» que indica a direção de movimento preferida. Como todas as direções são equivalentes, é apresentado um ponto.

Agora temos de executar a simulação, explorar o nosso ambiente e aprender uma melhor distribuição dos valores da Q-Table, que nos permitirá encontrar o caminho até à maçã muito mais rapidamente.

## A essência do Q-Learning: equação de Bellman

Quando começarmos a mover-nos, cada ação terá uma recompensa correspondente; teoricamente, poderemos selecionar a ação seguinte com base na recompensa imediata mais elevada. No entanto, na maioria dos estados, o movimento não nos permitirá atingir o objetivo de chegar à maçã e, por isso, não podemos decidir de imediato qual é a melhor direção.

> Lembre-se de que o resultado imediato não é o que importa, mas sim o resultado final, que obteremos no fim da simulação.

Para contabilizar esta recompensa diferida, temos de utilizar os princípios da **[programação dinâmica](https://en.wikipedia.org/wiki/Dynamic_programming)**, que nos permitem pensar no nosso problema de forma recursiva.

Suponhamos que estamos agora no estado *s*, e queremos passar para o estado seguinte *s'*. Ao fazê-lo, receberemos a recompensa imediata *r(s,a)*, definida pela função de recompensa, mais alguma recompensa futura. Se supusermos que a nossa Q-Table representa corretamente o «grau de atratividade» de cada ação, então, no estado *s'* escolheremos uma ação *a* que corresponde ao valor máximo de *Q(s',a')*. Assim, a melhor recompensa futura possível que poderíamos obter no estado *s* será definida como `max`<sub>a'</sub>*Q(s',a')* (o máximo é calculado aqui para todas as ações possíveis *a'* no estado *s'*).

Isto dá-nos a **fórmula de Bellman** para calcular o valor da Q-Table no estado *s*, para a ação *a*:

<img src="../../../../translated_images/pt-PT/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Aqui, γ é o chamado **fator de desconto** que determina até que ponto devemos preferir a recompensa atual à recompensa futura e vice-versa.

## Algoritmo de aprendizagem

Com base na equação acima, podemos agora escrever o pseudocódigo do nosso algoritmo de aprendizagem:

* Inicializar a Q-Table Q com números iguais para todos os estados e ações
* Definir a taxa de aprendizagem α ← 1
* Repetir a simulação muitas vezes
   1. Começar numa posição aleatória
   1. Repetir
        1. Selecionar uma ação *a* no estado *s*
        2. Executar a ação, movendo-se para um novo estado *s'*
        3. Se encontrarmos uma condição de fim de jogo ou a recompensa total for demasiado baixa, sair da simulação  
        4. Calcular a recompensa *r* no novo estado
        5. Atualizar a função Q de acordo com a equação de Bellman: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Atualizar a recompensa total e diminuir α.

## Explorar vs. aproveitar

No algoritmo acima, não especificámos exatamente como devemos escolher uma ação no passo 2.1. Se escolhermos a ação aleatoriamente, iremos **explorar** o ambiente de forma aleatória, sendo bastante provável que morramos muitas vezes e exploremos também áreas onde normalmente não iríamos. Uma abordagem alternativa seria **aproveitar** os valores da Q-Table que já conhecemos e, assim, escolher a melhor ação (com o valor mais elevado na Q-Table) no estado *s*. No entanto, isto impedir-nos-á de explorar outros estados e é provável que não encontremos a solução ideal.

Assim, a melhor abordagem é encontrar um equilíbrio entre exploração e aproveitamento. Isto pode ser feito escolhendo a ação no estado *s* com probabilidades proporcionais aos valores da Q-Table. No início, quando todos os valores da Q-Table são iguais, isso corresponderia a uma seleção aleatória. Porém, à medida que aprendemos mais sobre o nosso ambiente, será mais provável seguirmos o percurso ideal, permitindo ainda que o agente escolha ocasionalmente um caminho por explorar.

## Implementação em Python

Estamos agora prontos para implementar o algoritmo de aprendizagem. Antes disso, também precisamos de uma função que converta números arbitrários na Q-Table num vetor de probabilidades para as ações correspondentes.

1. Criar uma função `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Adicionamos alguns `eps` ao vetor original para evitar a divisão por 0 no caso inicial, quando todos os componentes do vetor são idênticos.

Executar o algoritmo de aprendizagem ao longo de 5000 experiências, também chamadas **épocas**: (bloco de código 8)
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

Depois de executar este algoritmo, a Q-Table deverá ser atualizada com valores que definem a atratividade das diferentes ações em cada passo. Podemos tentar visualizar a Q-Table desenhando um vetor em cada célula, que apontará na direção de movimento pretendida. Por simplicidade, desenhamos um pequeno círculo em vez da ponta de uma seta.

<img src="../../../../translated_images/pt-PT/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Verificação da política

Uma vez que a Q-Table indica a «atratividade» de cada ação em cada estado, é bastante fácil utilizá-la para definir uma navegação eficiente no nosso mundo. No caso mais simples, podemos selecionar a ação correspondente ao valor mais elevado da Q-Table: (bloco de código 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Se executar o código acima várias vezes, poderá notar que, por vezes, «fica bloqueado» e terá de premir o botão STOP no bloco de notas para o interromper. Isto acontece porque podem existir situações em que dois estados «apontam» um para o outro em termos do valor Q ideal, caso em que o agente acaba por se deslocar indefinidamente entre esses estados.

## 🚀Desafio

> **Tarefa 1:** Modifique a `walk` função para limitar o comprimento máximo do percurso a um determinado número de passos (por exemplo, 100), e veja o código acima devolver este valor de vez em quando.

> **Tarefa 2:** Modifique a `walk` função para que não regresse aos locais por onde já passou. Isto impedirá que `walk` entre num ciclo; no entanto, o agente ainda pode acabar «preso» num local de onde não consiga escapar.

## Navegação

Uma política de navegação melhor seria a que utilizámos durante o treino, que combina exploração e aproveitamento. Nesta política, selecionaremos cada ação com uma determinada probabilidade, proporcional aos valores da Q-Table. Esta estratégia ainda pode levar o agente a regressar a uma posição que já explorou, mas, como pode ver no código abaixo, resulta num percurso médio muito curto até ao local pretendido (lembre-se de que `print_statistics` executa a simulação 100 vezes): (bloco de código 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Depois de executar este código, deverá obter um comprimento médio do percurso muito inferior ao anterior, entre 3 e 6.

## Analisar o processo de aprendizagem

Como referimos, o processo de aprendizagem é um equilíbrio entre a exploração e o aproveitamento do conhecimento adquirido sobre a estrutura do espaço do problema. Vimos que os resultados da aprendizagem (a capacidade de ajudar um agente a encontrar um percurso curto até ao objetivo) melhoraram, mas também é interessante observar como varia o comprimento médio do percurso durante o processo de aprendizagem:

<img src="../../../../translated_images/pt-PT/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

A aprendizagem pode ser resumida da seguinte forma:

- **O comprimento médio do percurso aumenta**. O que vemos aqui é que, inicialmente, o comprimento médio do percurso aumenta. Isto deve-se provavelmente ao facto de, quando não sabemos nada sobre o ambiente, ser provável ficarmos presos em estados desfavoráveis, como água ou um lobo. À medida que aprendemos mais e começamos a utilizar esse conhecimento, conseguimos explorar o ambiente durante mais tempo, mas ainda não sabemos muito bem onde estão as maçãs.

- **O comprimento do percurso diminui à medida que aprendemos mais**. Quando aprendemos o suficiente, torna-se mais fácil para o agente atingir o objetivo e o comprimento do percurso começa a diminuir. No entanto, continuamos disponíveis para explorar, pelo que muitas vezes nos desviamos do melhor percurso e exploramos novas opções, tornando o percurso mais longo do que o ideal.

- **O comprimento aumenta abruptamente**. O que também observamos neste gráfico é que, a dada altura, o comprimento aumentou abruptamente. Isto indica a natureza estocástica do processo e mostra que, a dada altura, podemos «estragar» os coeficientes da Q-Table ao substituí-los por novos valores. Idealmente, isto deve ser minimizado reduzindo a taxa de aprendizagem (por exemplo, perto do fim do treino, ajustamos os valores da Q-Table apenas por uma pequena quantidade).

De um modo geral, é importante lembrar que o sucesso e a qualidade do processo de aprendizagem dependem significativamente de parâmetros como a taxa de aprendizagem, o decaimento da taxa de aprendizagem e o fator de desconto. Estes são frequentemente designados por **hiperparâmetros**, para os distinguir dos **parâmetros**, que otimizamos durante o treino (por exemplo, os coeficientes da Q-Table). O processo de encontrar os melhores valores para os hiperparâmetros chama-se **otimização de hiperparâmetros**, e merece um tópico à parte.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Trabalho 
[Um mundo mais realista](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->