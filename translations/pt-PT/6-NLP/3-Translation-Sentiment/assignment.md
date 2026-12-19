# Licença poética

## Instruções

Utilize [os poemas de Emily Dickinson da PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) para explorar até que ponto uma pontuação de sentimento capta o tom de um poema. A resposta contém o título e os versos de cada poema. Guarde o ficheiro JSON ligado como `dickinson.json` na mesma pasta do seu notebook e carregue-o com a biblioteca padrão do Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Depois desta transferência única, pode concluir os passos numerados abaixo sem ligação à Internet. O TextBlob, instalado com os [requisitos do curso](../../../../requirements.txt), analisa localmente os poemas sem transferir dados adicionais.

1. Escolha três poemas. Antes de os analisar, leia cada um e registe se considera o seu tom positivo, negativo, misto ou neutro. Cite um verso que apoie a sua interpretação.
2. Junte os versos de cada poema numa cadeia de caracteres e utilize o `TextBlob(text).sentiment` da lição para obter a respetiva polaridade e subjetividade. Registe as duas pontuações juntamente com o título e a sua interpretação.
3. Compare as suas interpretações com as pontuações. Que palavras poderão explicar uma pontuação? Em que casos o significado do poema depende de um contexto que a pontuação não capta?

Se tiver acesso à análise de sentimentos do Azure, também pode enviar os mesmos poemas e comparar as etiquetas previstas com as suas interpretações e a polaridade do TextBlob. Este passo é opcional e envia os poemas para um serviço externo; por isso, envie apenas estes poemas publicados, nunca texto pessoal, privado ou sensível.

## Grelha de avaliação

| Critérios | Excelente                                                                  | Adequado                                                | Precisa de melhorar        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | É apresentado um notebook com uma análise sólida de um resultado de exemplo do autor | O notebook está incompleto ou não realiza qualquer análise | Não é apresentado nenhum notebook |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->