# Patinagem com CartPole

O problema que resolvemos na lição anterior pode parecer um problema de brinquedo, sem aplicação real. Não é esse o caso, porque muitos problemas do mundo real também seguem este cenário — incluindo jogar xadrez ou Go. São semelhantes, porque também temos um tabuleiro com regras definidas e um **estado discreto**.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introdução

Nesta lição, aplicaremos os mesmos princípios de Q-Learning a um problema com **estado contínuo**, ou seja, um estado definido por um ou mais números reais. Vamos abordar o seguinte problema:

> **Problema**: Se Peter quiser escapar do lobo, tem de conseguir mover-se mais depressa. Vamos ver como Peter pode aprender a patinar e, em particular, a manter o equilíbrio, utilizando Q-Learning.

![A grande fuga!](../../../../translated_images/pt-PT/escape.18862db9930337e3.webp)

> Peter e os amigos improvisam para escapar do lobo! Imagem de [Jen Looper](https://twitter.com/jenlooper)

Vamos utilizar uma versão simplificada do problema do equilíbrio, conhecida como **CartPole** problema. No mundo do cartpole, temos um carrinho horizontal que se pode mover para a esquerda ou para a direita, e o objetivo é equilibrar um poste vertical em cima do carrinho.

<img alt="a cartpole" src="../../../../translated_images/pt-PT/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Pré-requisitos

Nesta lição, vamos utilizar **Gymnasium** (o sucessor mantido do antigo OpenAI Gym) para simular diferentes **ambientes**. Pode executar localmente o código desta lição (por exemplo, no Visual Studio Code ou no Jupyter Notebook), caso em que a criação de um ambiente com `render_mode="human"` abre a simulação numa nova janela. Se estiver a executar num ambiente sem interface gráfica ou na cloud, omita `render_mode` durante o treino ou utilize `render_mode="rgb_array"` para capturar fotogramas como imagens.

## Gymnasium

Na lição anterior, as regras do jogo e o estado eram definidos pela `Board` classe, que definimos nós próprios. Aqui, vamos utilizar um **ambiente de simulação**, que simula a física subjacente ao poste em equilíbrio. Uma das bibliotecas de simulação mais populares para treinar algoritmos de aprendizagem por reforço é o [Gymnasium](https://gymnasium.farama.org/), mantido pela [Farama Foundation](https://farama.org/). Com o Gymnasium, podemos criar diferentes **ambientes**, que vão desde problemas de controlo clássico, como CartPole, até jogos Atari.

> **Nota**: Pode explorar outros ambientes de controlo clássico na [documentação do Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Primeiro, vamos instalar o Gymnasium (incluindo o extra para `classic-control` a renderização de CartPole) e importar as bibliotecas necessárias (bloco de código 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Exercício — inicializar um ambiente cartpole

Para trabalhar com um problema de equilíbrio cartpole, temos de inicializar o ambiente correspondente. Cada ambiente está associado a um:

- **Espaço de observações** que define a estrutura da informação que recebemos do ambiente. No problema cartpole, recebemos a posição do poste, a velocidade e alguns outros valores.

- **Espaço de ações** que define as ações possíveis. No nosso caso, o espaço de ações é discreto e consiste em duas ações — **esquerda** e **direita**. (bloco de código 2)

1. Para inicializar o ambiente com uma janela de visualização local, passe `render_mode="human"` a `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Para ver como funciona o ambiente, vamos executar uma simulação curta de 100 passos. Em cada passo, indicamos uma das ações a realizar — nesta simulação, escolhemos uma ação aleatória de `action_space`. 

1. Execute o código abaixo e veja o resultado. Como o ambiente foi criado com `render_mode="human"`, o Gymnasium apresenta automaticamente cada passo — não é necessário chamar `env.render()` manualmente. Reinicialize o ambiente sempre que um episódio terminar (`terminated or truncated`).

    ✅ Lembre-se de que é preferível executar este código numa instalação local do Python! (bloco de código 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Deverá ver algo semelhante a esta imagem:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Durante a simulação, temos de obter observações para decidir como agir. No Gymnasium, `reset()` devolve `(observation, info)`e `step()` devolve cinco valores: as observações atuais, uma recompensa, um `terminated` indicador (de que o poste caiu ou o carrinho saiu dos limites), um `truncated` indicador (de que o episódio atingiu o limite máximo de passos)e um `info` dicionário. Um episódio termina quando `terminated` ou `truncated` é `True`: (bloco de código 4)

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

    O resultado deverá ser semelhante a este no bloco de saída do notebook:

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

    O vetor de observações devolvido em cada passo da simulação contém os seguintes valores:
    - Posição do carrinho
    - Velocidade do carrinho
    - Ângulo do poste
    - Velocidade de rotação do poste

1. Obtenha os valores mínimo e máximo desses números: (bloco de código 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Poderá também notar que o valor da recompensa em cada passo da simulação é sempre 1. Isto acontece porque o nosso objetivo é sobreviver o máximo de tempo possível, ou seja, manter o poste numa posição razoavelmente vertical durante o maior período de tempo possível.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Discretização do estado

Em Q-Learning, temos de criar uma Q-Table que define o que fazer em cada estado. Para o conseguir, o estado tem de ser **discreto**, mais precisamente, deve conter um número finito de valores discretos. Assim, temos de **discretizar** as nossas observações, mapeando-as para um conjunto finito de estados.

Há várias formas de o fazer:

- **Dividir em intervalos**. Se conhecermos o intervalo de um determinado valor, podemos dividi-lo num certo número de **intervalos**, e substituir o valor pelo número do intervalo a que pertence. Isto pode ser feito com o método do numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . Neste caso, conheceremos precisamente o tamanho do estado, pois dependerá do número de intervalos que escolhermos para a discretização.
  
✅ Podemos utilizar interpolação linear para limitar os valores a um intervalo finito (por exemplo, de -20 a 20), e depois converter os números em inteiros, arredondando-os. Isto dá-nos um pouco menos de controlo sobre o tamanho do estado, sobretudo se não conhecermos os intervalos exatos dos valores de entrada. Por exemplo, no nosso caso, 2 dos 4 valores não têm limites superiores nem/inferiores, o que pode resultar num número infinito de estados.

No nosso exemplo, vamos optar pela segunda abordagem. Como poderá notar mais adiante, apesar de não haver limites superiores nem/inferiores definidos, esses valores raramente ultrapassam determinados intervalos finitos; por isso, os estados com valores extremos serão muito raros.

1. Eis a função que recebe a observação do nosso modelo e produz um tuplo de 4 valores inteiros: (bloco de código 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Vamos também explorar outro método de discretização utilizando intervalos: (bloco de código 7)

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

1. Vamos agora executar uma simulação curta e observar os valores discretos do ambiente. Experimente tanto `discretize` como `discretize_bins` e veja se há alguma diferença.

    ✅ discretize_bins devolve o número do intervalo, começando em 0. Assim, para valores da variável de entrada próximos de 0, devolve o número correspondente ao meio do intervalo (10). Em discretize, não nos preocupámos com o intervalo dos valores de saída, permitindo que fossem negativos; por isso, os valores do estado não são deslocados e 0 corresponde a 0. (bloco de código 8)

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

    ✅ Como omitimos `render_mode`, esta simulação é executada em segundo plano, sem interface gráfica nem janela, o que a torna muito mais rápida. Passe `render_mode="human"` a `gym.make` se quiser observar a execução. Vamos utilizar este modo sem interface gráfica durante o ciclo de treino de Q-Learning.

## Estrutura da Q-Table

Na lição anterior, o estado era um par simples de números entre 0 e 8; por isso, era conveniente representar a Q-Table com um tensor numpy de forma 8x8x2. Se utilizarmos a discretização em intervalos, o tamanho do vetor de estado também é conhecido, pelo que podemos utilizar a mesma abordagem e representar o estado por um array com a forma 20x20x10x10x2 (aqui, 2 é a dimensão do espaço de ações, e as primeiras dimensões correspondem ao número de intervalos que escolhemos utilizar para cada um dos parâmetros do espaço de observações).

No entanto, por vezes, as dimensões exatas do espaço de observações não são conhecidas. No caso da função `discretize` , talvez nunca possamos ter a certeza de que o nosso estado se mantém dentro de determinados limites, porque alguns dos valores originais não têm limites definidos. Por isso, vamos utilizar uma abordagem ligeiramente diferente e representar a Q-Table com um dicionário. 

1. Utilize o par *(estado,ação)* como chave do dicionário, e o valor corresponderá ao valor da entrada da Q-Table. (bloco de código 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Aqui também definimos uma função `qvalues()`, que devolve uma lista dos valores da Q-Table para um dado estado, correspondente a todas as ações possíveis. Se a entrada não estiver presente na Q-Table, devolveremos 0 por predefinição.

## Vamos começar o Q-Learning

Agora estamos prontos para ensinar Peter a manter o equilíbrio!

1. Primeiro, vamos definir alguns hiperparâmetros: (bloco de código 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Aqui, `alpha` é a **taxa de aprendizagem** que define em que medida devemos ajustar os valores atuais da Q-Table em cada passo. Na lição anterior, começámos com 1 e depois reduzimos `alpha` para valores mais baixos durante o treino. Neste exemplo, vamos mantê-la constante, por simplicidade. Mais tarde, pode experimentar ajustar os valores de `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Melhorar o algoritmo

Também podemos introduzir duas melhorias no algoritmo da lição anterior:

- **Calcular a recompensa cumulativa média**, ao longo de várias simulações. Apresentaremos o progresso a cada 5000 episódios e calcularemos a recompensa cumulativa média em cada período de 5000 episódios. No `CartPole-v1`do Gymnasium, os episódios podem durar até 500 passos e o limiar de recompensa registado é **475**.
  
- **Calcular o resultado cumulativo médio máximo**, `Qmax`e guardar uma cópia da Q-Table correspondente a esse resultado (`Qbest`). Ao executar o treino, irá reparar que, por vezes, o resultado cumulativo médio começa a diminuir. Queremos manter os valores da Q-Table correspondentes ao melhor modelo observado durante o treino.

1. Recolher as recompensas cumulativas de cada simulação no `rewards` vetor para as representar graficamente mais tarde. (bloco de código 11)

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

Eis alguns aspetos que poderá notar nos resultados:

- **Comparar as médias do treino com o limiar**. Durante o treino, continuamos a explorar aleatoriamente (`1 - epsilon` do tempo) e a calcular a média ao longo de 5000 episódios, pelo que as médias do treino podem ser inferiores às obtidas ao avaliar a política aprendida de forma gulosa. Para verificar se a política atinge o limiar de recompensa `CartPole-v1`do Gymnasium, de **475** (de um máximo de 500 passos), avalie `Qbest` em 100 episódios independentes, sem exploração.
  
- **A recompensa começa a diminuir**. Por vezes, a recompensa começa a diminuir, o que significa que podemos «destruir» valores já aprendidos na Q-Table, substituindo-os por valores que pioram a situação.

Esta observação torna-se mais evidente quando representamos graficamente o progresso do treino.

## Representar graficamente o progresso do treino

Durante o treino, recolhemos o valor da recompensa cumulativa em cada iteração para o `rewards` vetor. Eis o aspeto que tem quando o representamos em função do número da iteração:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![progresso em bruto](../../../../translated_images/pt-PT/train_progress_raw.2adfdf2daea09c59.webp)

A partir deste gráfico, não é possível perceber nada, porque, devido à natureza estocástica do processo de treino, a duração das sessões de treino varia muito. Para tornar este gráfico mais informativo, podemos calcular a **média móvel** ao longo de uma série de experiências, digamos, 100. Isto pode ser feito convenientemente utilizando `np.convolve`: (bloco de código 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![progresso do treino](../../../../translated_images/pt-PT/train_progress_runav.c71694a8fa9ab359.webp)

## Variação dos hiperparâmetros

Para tornar a aprendizagem mais estável, faz sentido ajustar alguns dos nossos hiperparâmetros durante o treino. Em particular:

- **Para a taxa de aprendizagem**, `alpha`, podemos começar com valores próximos de 1 e, depois, continuar a diminuir o parâmetro. Com o tempo, obteremos bons valores de probabilidade na Q-Table e, por isso, devemos ajustá-los ligeiramente, em vez de os substituir completamente por valores novos.

- **Aumentar o epsilon**. Podemos querer aumentar o `epsilon` gradualmente, para explorar menos e tirar mais partido. Provavelmente, faz sentido começar com um valor mais baixo de `epsilon`, e aumentá-lo até quase 1.

> **Tarefa 1**: Experimente diferentes valores para os hiperparâmetros e veja se consegue obter uma recompensa cumulativa mais elevada. Quão perto consegue chegar do `CartPole-v1` limiar de recompensa de 475 (máximo de 500)?

> **Tarefa 2**: Avalie a sua política treinada (`Qbest`) ao longo de 100 episódios independentes (com a exploração desativada) e verifique se a recompensa média atinge o `CartPole-v1` limiar de 475!

## Ver o resultado em ação

Seria interessante ver como o modelo treinado se comporta. Vamos executar a simulação e seguir a mesma estratégia de seleção de ações utilizada durante o treino, amostrando de acordo com a distribuição de probabilidades na Q-Table: (bloco de código 13)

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

Deverá ver algo semelhante a isto:

![um sistema cartpole equilibrado](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Desafio

> **Tarefa 3**: Aqui, estávamos a utilizar a cópia final da Q-Table, que pode não ser a melhor. Lembre-se de que guardámos a Q-Table com melhor desempenho na `Qbest` variável! Experimente o mesmo exemplo com a Q-Table com melhor desempenho, copiando `Qbest` para `Q` e veja se nota a diferença.

> **Tarefa 4**: Aqui, não selecionávamos a melhor ação em cada passo; em vez disso, amostrávamos de acordo com a distribuição de probabilidades correspondente. Faria mais sentido selecionar sempre a melhor ação, com o valor mais elevado na Q-Table? Isto pode ser feito utilizando `np.argmax` a função para descobrir o número da ação correspondente ao valor mais elevado da Q-Table. Implemente esta estratégia e veja se melhora o equilíbrio.

## [Questionário após a aula](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Trabalho prático
[Treine um Mountain Car](assignment.md)

## Conclusão

Aprendemos agora a treinar agentes para obter bons resultados, bastando para isso fornecer-lhes uma função de recompensa que define o estado pretendido do jogo e dar-lhes a oportunidade de explorar o espaço de pesquisa de forma inteligente. Aplicámos com sucesso o algoritmo Q-Learning em ambientes discretos e contínuos, mas com ações discretas.

Também é importante estudar situações em que o estado da ação é contínuo e o espaço de observação é muito mais complexo, como a imagem do ecrã de um jogo Atari. Nestes problemas, precisamos frequentemente de utilizar técnicas de aprendizagem automática mais poderosas, como redes neuronais, para obter bons resultados. Estes tópicos mais avançados serão abordados no nosso próximo curso avançado de IA.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->