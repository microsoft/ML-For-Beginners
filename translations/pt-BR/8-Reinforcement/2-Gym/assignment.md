# Treinar Mountain Car

[Gymnasium](https://gymnasium.farama.org/) foi projetado de modo que todos os ambientes forneçam a mesma API, ou seja, os mesmos métodos `reset`, `step` e `render`, e as mesmas abstrações de **espaço de ações** e **espaço de observações**. Especificamente, `reset()` retorna `(observation, info)`, `step(action)` retorna `(observation, reward, terminated, truncated, info)`, e a renderização é configurada por meio de `render_mode` ao chamar `gym.make(...)`. Assim, deve ser possível adaptar os mesmos algoritmos de aprendizado por reforço a diferentes ambientes com alterações mínimas no código.

## Um ambiente Mountain Car

[ambiente Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) contém um carro preso em um vale:

<img src="../../../../translated_images/pt-BR/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

O objetivo é sair do vale e capturar a bandeira, realizando uma das seguintes ações em cada etapa:

| Valor | Significado |
|---|---|
| 0 | Acelerar para a esquerda |
| 1 | Não acelerar |
| 2 | Acelerar para a direita |

O principal desafio desse problema, porém, é que o motor do carro não é potente o suficiente para subir a montanha de uma só vez. Portanto, a única maneira de ter sucesso é ir e voltar para ganhar impulso.

O espaço de observação consiste em apenas dois valores:

| Nº | Observação  | Mín. | Máx. |
|-----|--------------|-----|-----|
|  0  | Posição do carro | -1.2| 0.6 |
|  1  | Velocidade do carro | -0.07 | 0.07 |

O sistema de recompensas do Mountain Car é bastante complicado:

 * O agente recebe uma recompensa de `-1` em cada etapa de tempo até o episódio terminar, incentivando-o a alcançar a bandeira no menor número possível de etapas (o limite de recompensa registrado é `-110`).

O episódio termina quando o carro alcança a bandeira na posição `>= 0.5` (`terminated=True`), ou quando o limite de 200 etapas é atingido (`truncated=True`).
## Instruções

Adapte nosso algoritmo de aprendizado por reforço para resolver o problema do Mountain Car. Comece com o arquivo [notebook.ipynb](notebook.ipynb) e adapte o código, substitua o ambiente, altere as funções de discretização de estados e tente fazer o algoritmo existente treinar com modificações mínimas no código. Otimize o resultado ajustando os hiperparâmetros.

> **Observação**: Provavelmente será necessário ajustar os hiperparâmetros para fazer o algoritmo convergir. 
## Rubrica

| Critérios | Exemplar | Adequado | Precisa melhorar |
| -------- | --------- | -------- | ----------------- |
|          | O algoritmo Q-Learning foi adaptado com sucesso do exemplo CartPole, com modificações mínimas no código, e é capaz de resolver o problema de capturar a bandeira em menos de 200 etapas. | Um novo algoritmo Q-Learning foi adotado da Internet, mas está bem documentado; ou o algoritmo existente foi adotado, mas não alcança os resultados desejados | O aluno não conseguiu adotar nenhum algoritmo com sucesso, mas deu passos substanciais em direção à solução ((implementou a discretização de estados, a estrutura de dados da tabela Q etc.)) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->