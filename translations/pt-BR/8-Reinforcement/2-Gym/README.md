# Patinação no CartPole

O problema que resolvemos na aula anterior pode parecer um problema de brinquedo, sem muita aplicação em situações do mundo real. Mas não é o caso, pois muitos problemas do mundo real também compartilham esse cenário — incluindo jogar xadrez ou Go. Eles são semelhantes porque também temos um tabuleiro com regras definidas e um **estado discreto**.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introdução

Nesta aula, aplicaremos os mesmos princípios do Q-Learning a um problema com **estado contínuo**, ou seja, um estado definido por um ou mais números reais. Vamos lidar com o seguinte problema:

> **Problema**: Se Peter quiser escapar do lobo, ele precisa conseguir se mover mais rápido. Veremos como Peter pode aprender a patinar e, em particular, a manter o equilíbrio usando Q-Learning.

![A grande fuga!](../../../../translated_images/pt-BR/escape.18862db9930337e3.webp)

> Peter e seus amigos usam a criatividade para escapar do lobo! Imagem de [Jen Looper](https://twitter.com/jenlooper)

Usaremos uma versão simplificada do equilíbrio conhecida como problema do **CartPole** . No mundo do cartpole, temos um carrinho horizontal que pode se mover para a esquerda ou para a direita, e o objetivo é equilibrar uma haste vertical sobre ele.

<img alt="a cartpole" src="../../../../translated_images/pt-BR/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Pré-requisitos

Nesta aula, usaremos o **Gymnasium** (sucessor mantido do antigo OpenAI Gym) para simular diferentes **ambientes**. Você pode executar o código desta aula localmente (por exemplo, no Visual Studio Code ou no Jupyter Notebook), caso em que criar um ambiente com `render_mode="human"` abre a simulação em uma nova janela. Ao executar em um ambiente sem interface gráfica ou na nuvem, sem uma tela, omita `render_mode` durante o treinamento ou use `render_mode="rgb_array"` para capturar quadros como imagens.

## Gymnasium

Na aula anterior, as regras do jogo e o estado eram definidos pela classe `Board` que definimos. Aqui, usaremos um **ambiente de simulação**, que simulará a física por trás da haste em equilíbrio. Uma das bibliotecas de simulação mais populares para treinar algoritmos de aprendizado por reforço é o [Gymnasium](https://gymnasium.farama.org/), mantido pela [Farama Foundation](https://farama.org/). Usando o Gymnasium, podemos criar diferentes **ambientes**, de problemas clássicos de controle, como CartPole, a jogos de Atari.

> **Observação**: Você pode explorar outros ambientes clássicos de controle na [documentação do Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Primeiro, vamos instalar o Gymnasium (incluindo o `classic-control` extra para renderização do CartPole) e importar as bibliotecas necessárias (bloco de código 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Exercício — inicializar um ambiente cartpole

Para trabalhar com um problema de equilíbrio do cartpole, precisamos inicializar o ambiente correspondente. Cada ambiente está associado a um:

- **Espaço de observação** que define a estrutura das informações que recebemos do ambiente. No problema do cartpole, recebemos a posição da haste, a velocidade e alguns outros valores.

- **Espaço de ação** que define as ações possíveis. No nosso caso, o espaço de ação é discreto e consiste em duas ações: **esquerda** e **direita**. (bloco de código 2)

1. Para inicializar o ambiente com uma janela de exibição local, passe `render_mode="human"` para `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Para ver como o ambiente funciona, vamos executar uma simulação curta de 100 passos. Em cada passo, fornecemos uma das ações a serem realizadas — nesta simulação, apenas selecionamos uma ação aleatoriamente de `action_space`. 

1. Execute o código abaixo e veja o resultado. Como o ambiente foi criado com `render_mode="human"`, o Gymnasium renderiza cada passo automaticamente — não é necessário chamar `env.render()` manualmente. Reinicialize o ambiente sempre que um episódio terminar (`terminated or truncated`).

    ✅ Lembre-se de que é preferível executar este código em uma instalação local do Python! (bloco de código 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Você deverá ver algo parecido com esta imagem:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Durante a simulação, precisamos obter observações para decidir como agir. No Gymnasium, `reset()` retorna `(observation, info)`e `step()` retorna cinco valores: observações atuais, uma recompensa, uma `terminated` flag (a haste caiu ou o carrinho saiu dos limites), uma `truncated` flag (o episódio atingiu o limite máximo de passos)e um `info` dicionário. Um episódio termina quando `terminated` ou `truncated` é `True`: (bloco de código 4)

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

    Você deverá ver algo parecido com isto na saída do notebook:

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

    O vetor de observação retornado em cada passo da simulação contém os seguintes valores:
    - Posição do carrinho
    - Velocidade do carrinho
    - Ângulo da haste
    - Taxa de rotação da haste

1. Obtenha os valores mínimo e máximo desses números: (bloco de código 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Você também pode notar que o valor da recompensa em cada passo da simulação é sempre 1. Isso acontece porque nosso objetivo é sobreviver pelo maior tempo possível, ou seja, manter a haste em uma posição razoavelmente vertical pelo maior período possível.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Discretização do estado

No Q-Learning, precisamos criar uma Q-Table que defina o que fazer em cada estado. Para isso, o estado precisa ser **discreto**, mais precisamente, deve conter um número finito de valores discretos. Portanto, precisamos de alguma forma **discretizar** nossas observações, mapeando-as para um conjunto finito de estados.

Há algumas maneiras de fazer isso:

- **Dividir em intervalos**. Se soubermos o intervalo de determinado valor, podemos dividi-lo em vários **intervalos**, e substituir o valor pelo número do intervalo ao qual ele pertence. Isso pode ser feito usando o numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) método. Nesse caso, saberemos exatamente o tamanho do estado, pois ele dependerá do número de intervalos que escolhermos para a discretização.
  
✅ Podemos usar interpolação linear para levar os valores a algum intervalo finito (por exemplo, de -20 a 20), e depois converter os números em inteiros arredondando-os. Isso nos dá um pouco menos de controle sobre o tamanho do estado, especialmente se não conhecermos os intervalos exatos dos valores de entrada. Por exemplo, no nosso caso, 2 dos 4 valores não têm limites/inferiores para seus valores, o que pode resultar em um número infinito de estados.

No nosso exemplo, usaremos a segunda abordagem. Como você poderá notar mais adiante, apesar de não haver limites superiores/nem inferiores definidos, esses valores raramente ficam fora de determinados intervalos finitos; assim, os estados com valores extremos serão muito raros.

1. Aqui está a função que obterá a observação do nosso modelo e produzirá uma tupla com 4 valores inteiros: (bloco de código 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Vamos também explorar outro método de discretização usando intervalos: (bloco de código 7)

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

1. Agora vamos executar uma simulação curta e observar esses valores discretos do ambiente. Experimente usar ambos `discretize` e `discretize_bins` e veja se há alguma diferença.

    ✅ discretize_bins retorna o número do intervalo, que começa em 0. Assim, para valores da variável de entrada próximos de 0, retorna o número do meio do intervalo (10). Em discretize, não nos preocupamos com o intervalo dos valores de saída, permitindo que sejam negativos; assim, os valores do estado não são deslocados, e 0 corresponde a 0. (bloco de código 8)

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

    ✅ Como omitimos `render_mode`, esta simulação é executada em segundo plano, sem interface gráfica e sem abrir uma janela, o que é muito mais rápido. Passe `render_mode="human"` para `gym.make` se quiser observar a execução. Usaremos esse modo sem interface gráfica durante o loop de treinamento do Q-Learning.

## A estrutura da Q-Table

Na aula anterior, o estado era um par simples de números de 0 a 8 e, portanto, era conveniente representar a Q-Table por um tensor numpy com formato 8x8x2. Se usarmos a discretização em intervalos, o tamanho do vetor de estado também será conhecido; assim, podemos usar a mesma abordagem e representar o estado por um array com formato 20x20x10x10x2 (aqui, 2 é a dimensão do espaço de ação, e as primeiras dimensões correspondem ao número de intervalos que escolhemos usar para cada um dos parâmetros no espaço de observação).

No entanto, às vezes as dimensões exatas do espaço de observação não são conhecidas. No caso da função `discretize` , talvez nunca tenhamos certeza de que nosso estado permanecerá dentro de certos limites, pois alguns dos valores originais não têm limites definidos. Portanto, usaremos uma abordagem um pouco diferente e representaremos a Q-Table por um dicionário. 

1. Use o par *(state,action)* como chave do dicionário, e o valor corresponderá ao valor da entrada na Q-Table. (bloco de código 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Aqui também definimos uma função `qvalues()`, que retorna uma lista de valores da Q-Table para um determinado estado, correspondente a todas as ações possíveis. Se a entrada não estiver presente na Q-Table, retornaremos 0 como valor padrão.

## Vamos começar o Q-Learning

Agora estamos prontos para ensinar Peter a se equilibrar!

1. Primeiro, vamos definir alguns hiperparâmetros: (bloco de código 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Aqui, `alpha` é a **taxa de aprendizado** que define até que ponto devemos ajustar os valores atuais da Q-Table em cada passo. Na aula anterior, começamos com 1 e depois reduzimos `alpha` para valores menores durante o treinamento. Neste exemplo, vamos mantê-la constante por simplicidade, mas você pode experimentar ajustar os valores de `alpha` mais tarde.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Aprimorando o algoritmo

Também podemos fazer duas melhorias no algoritmo da aula anterior:

- **Calcular a recompensa cumulativa média**, ao longo de várias simulações. Imprimiremos o progresso a cada 5000 episódios e calcularemos a recompensa cumulativa média em cada janela de 5000 episódios. No `CartPole-v1`do Gymnasium, os episódios podem chegar a 500 passos, e o limite de recompensa registrado é **475**.
  
- **Calcular o resultado cumulativo médio máximo**, `Qmax`e armazenaremos uma cópia da Q-Table correspondente a esse resultado (`Qbest`). Ao executar o treinamento, você notará que, às vezes, o resultado cumulativo médio começa a cair, e queremos manter os valores da Q-Table correspondentes ao melhor modelo observado durante o treinamento.

1. Armazene todas as recompensas cumulativas de cada simulação no vetor `rewards` para plotagem posterior. (bloco de código 11)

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

O que você pode notar nesses resultados:

- **Comparação das médias de treinamento com o limite**. Durante o treinamento, ainda exploramos aleatoriamente (`1 - epsilon` do tempo) e calculamos a média ao longo de 5000 episódios; portanto, as médias de treinamento podem ser menores do que as obtidas ao avaliar a política aprendida de forma gulosa. Para verificar se a política atinge o limite de recompensa do `CartPole-v1`de **475** (dos 500 passos máximos), avalie `Qbest` ao longo de 100 episódios independentes, sem exploração.
  
- **A recompensa começa a cair**. Às vezes, a recompensa começa a cair, o que significa que podemos "destruir" valores já aprendidos na Q-Table e substituí-los por valores que pioram a situação.

Essa observação fica mais clara quando plotamos o progresso do treinamento.

## Plotando o progresso do treinamento

Durante o treinamento, coletamos o valor da recompensa cumulativa em cada iteração no vetor `rewards` . Veja como ele fica quando o plotamos em relação ao número da iteração:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![progresso bruto](../../../../translated_images/pt-BR/train_progress_raw.2adfdf2daea09c59.webp)

A partir deste gráfico, não é possível concluir nada, pois, devido à natureza estocástica do processo de treinamento, a duração das sessões de treinamento varia muito. Para interpretar melhor este gráfico, podemos calcular a **média móvel** ao longo de uma série de experimentos, digamos 100. Isso pode ser feito facilmente usando `np.convolve`: (bloco de código 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![progresso do treinamento](../../../../translated_images/pt-BR/train_progress_runav.c71694a8fa9ab359.webp)

## Variando os hiperparâmetros

Para tornar o aprendizado mais estável, faz sentido ajustar alguns dos nossos hiperparâmetros durante o treinamento. Em particular:

- **Para a taxa de aprendizado**, `alpha`, podemos começar com valores próximos de 1 e, em seguida, continuar diminuindo o parâmetro. Com o tempo, teremos bons valores de probabilidade na Q-Table e, assim, devemos ajustá-los ligeiramente, em vez de sobrescrevê-los completamente com novos valores.

- **Aumentar o epsilon**. Podemos querer aumentar o `epsilon` gradualmente, para explorar menos e aproveitar mais. Provavelmente faz sentido começar com um valor menor de `epsilon`, e chegar a quase 1.

> **Tarefa 1**: Experimente diferentes valores de hiperparâmetros e veja se consegue obter uma recompensa cumulativa maior. Quão perto você consegue chegar do `CartPole-v1` limite de recompensa de 475 (máximo de 500)?

> **Tarefa 2**: Avalie sua política treinada (`Qbest`) ao longo de 100 episódios independentes (com a exploração desativada) e verifique se a recompensa média atinge o `CartPole-v1` limite de 475!

## Vendo o resultado em ação

Seria interessante ver como o modelo treinado se comporta na prática. Vamos executar a simulação e seguir a mesma estratégia de seleção de ações usada durante o treinamento, fazendo amostragens de acordo com a distribuição de probabilidade na Q-Table: (bloco de código 13)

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

Você deverá ver algo parecido com isto:

![um CartPole equilibrado](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Desafio

> **Tarefa 3**: Aqui, usamos a cópia final da Q-Table, que talvez não seja a melhor. Lembre-se de que armazenamos a Q-Table com melhor desempenho na `Qbest` variável! Experimente o mesmo exemplo com a Q-Table com melhor desempenho, copiando `Qbest` para `Q` e veja se percebe a diferença.

> **Tarefa 4**: Aqui, não selecionamos a melhor ação em cada etapa; em vez disso, fizemos amostragens de acordo com a distribuição de probabilidade correspondente. Faria mais sentido sempre selecionar a melhor ação, com o maior valor na Q-Table? Isso pode ser feito usando a `np.argmax` função para descobrir o número da ação correspondente ao maior valor na Q-Table. Implemente essa estratégia e veja se ela melhora o equilíbrio.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Tarefa
[Treine um Mountain Car](assignment.md)

## Conclusão

Agora aprendemos a treinar agentes para obter bons resultados simplesmente fornecendo a eles uma função de recompensa que define o estado desejado do jogo e dando-lhes a oportunidade de explorar o espaço de busca de forma inteligente. Aplicamos com sucesso o algoritmo Q-Learning em ambientes discretos e contínuos, mas com ações discretas.

Também é importante estudar situações em que o estado da ação é contínuo e o espaço de observação é muito mais complexo, como a imagem da tela de um jogo de Atari. Nesses problemas, muitas vezes precisamos usar técnicas de aprendizado de máquina mais poderosas, como redes neurais, para obter bons resultados. Esses tópicos mais avançados são o tema do nosso próximo curso avançado de IA.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->