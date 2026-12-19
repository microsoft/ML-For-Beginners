# Treinar Mountain Car

[Gymnasium](https://gymnasium.farama.org/) foi concebido de modo a que todos os ambientes disponibilizem a mesma API, ou seja, os mesmos métodos `reset`, `step` e `render`, bem como as mesmas abstrações de **espaço de ações** e **espaço de observações**. Mais especificamente, `reset()` devolve `(observation, info)`, `step(action)` devolve `(observation, reward, terminated, truncated, info)`, e a renderização é configurada através de `render_mode` ao chamar `gym.make(...)`. Assim, deverá ser possível adaptar os mesmos algoritmos de aprendizagem por reforço a diferentes ambientes com alterações mínimas no código.

## Um ambiente Mountain Car

[O ambiente Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) contém um carro preso num vale:

<img src="../../../../translated_images/pt-PT/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

O objetivo é sair do vale e alcançar a bandeira, realizando uma das seguintes ações em cada passo:

| Valor | Significado |
|---|---|
| 0 | Acelerar para a esquerda |
| 1 | Não acelerar |
| 2 | Acelerar para a direita |

No entanto, o principal desafio deste problema é que o motor do carro não tem potência suficiente para subir a montanha numa única tentativa. Por isso, a única forma de conseguir fazê-lo é conduzir para trás e para a frente para ganhar balanço.

O espaço de observações é composto apenas por dois valores:

| N.º | Observação  | Mín. | Máx. |
|-----|--------------|-----|-----|
|  0  | Posição do carro | -1.2| 0.6 |
|  1  | Velocidade do carro | -0.07 | 0.07 |

O sistema de recompensas do Mountain Car é bastante peculiar:

 * O agente recebe uma recompensa de `-1` em cada passo temporal até ao fim do episódio, o que o incentiva a alcançar a bandeira no menor número de passos possível (o limiar de recompensa registado é `-110`).

O episódio termina quando o carro alcança a bandeira na posição `>= 0.5` (`terminated=True`), ou quando se atinge o limite de 200 passos (`truncated=True`).
## Instruções

Adapte o nosso algoritmo de aprendizagem por reforço para resolver o problema do Mountain Car. Comece com o código existente em [notebook.ipynb](notebook.ipynb) , substitua o ambiente, altere as funções de discretização do estado e tente treinar o algoritmo existente com o mínimo de alterações ao código. Otimize o resultado ajustando os hiperparâmetros.

> **Nota**: É provável que seja necessário ajustar os hiperparâmetros para que o algoritmo convirja. 
## Critérios de avaliação

| Critérios | Excelente | Adequado | A melhorar |
| -------- | --------- | -------- | ----------------- |
|          | O algoritmo Q-Learning foi adaptado com sucesso a partir do exemplo CartPole, com alterações mínimas ao código, e consegue resolver o problema de alcançar a bandeira em menos de 200 passos. | Foi adotado um novo algoritmo Q-Learning da Internet, mas este está bem documentado; ou foi adaptado um algoritmo existente, mas não alcança os resultados pretendidos | O aluno não conseguiu adotar qualquer algoritmo com sucesso, mas fez progressos substanciais na direção de uma solução (implementou a discretização do estado, a estrutura de dados Q-Table, etc.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->