# Licença poética

## Instruções

Use [os poemas de Emily Dickinson do PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) para explorar até que ponto uma pontuação de sentimento captura o tom de um poema. A resposta contém o título e os versos de cada poema. Salve o JSON vinculado como `dickinson.json` ao lado do seu notebook e carregue-o com a biblioteca padrão do Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Após esse download único, você pode concluir offline as etapas numeradas abaixo. O TextBlob, instalado com os [requisitos do curso](../../../../requirements.txt), pontua os poemas localmente, sem downloads adicionais de dados.

1. Escolha três poemas. Antes de pontuá-los, leia cada um e anote se você considera seu tom positivo, negativo, misto ou neutro. Cite um verso que justifique sua interpretação.
2. Junte os versos de cada poema em uma string e use o método da lição `TextBlob(text).sentiment` para obter sua polaridade e subjetividade. Anote as duas pontuações junto com o título e sua interpretação.
3. Compare suas interpretações com as pontuações. Que palavras poderiam explicar uma pontuação? Em que situações o significado do poema depende de um contexto que a pontuação não capta?

Se você tiver acesso à análise de sentimento do Azure, também poderá enviar os mesmos poemas e comparar os rótulos previstos com suas interpretações e a polaridade do TextBlob. Esta etapa opcional envia os poemas a um serviço externo; portanto, envie apenas estes poemas publicados, nunca textos pessoais, privados ou confidenciais.

## Critérios de avaliação

| Critérios | Excelente                                                                  | Adequado                                                | Precisa melhorar        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Um notebook é apresentado com uma análise sólida de uma amostra de saída de um autor | O notebook está incompleto ou não realiza uma análise | Nenhum notebook é apresentado |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->