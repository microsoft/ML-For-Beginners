# Regressão logística para prever categorias

![Infográfico sobre regressão logística e linear](../../../../translated_images/pt-BR/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Esta lição está disponível em R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Introdução

Nesta última lição sobre regressão, uma das técnicas básicas e _clássicas_ de aprendizado de máquina, vamos conhecer a regressão logística. Você pode usar essa técnica para descobrir padrões e prever categorias binárias. Este doce é de chocolate ou não? Esta doença é contagiosa ou não? Este cliente vai escolher este produto ou não? 

Nesta lição, você vai aprender:

- Uma nova biblioteca para visualização de dados
- Técnicas de regressão logística

✅ Aprofunde seus conhecimentos sobre como trabalhar com esse tipo de regressão neste [módulo de aprendizado](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Pré-requisito

Depois de trabalhar com os dados das abóboras, já estamos familiarizados o suficiente para perceber que há uma categoria binária com a qual podemos trabalhar: `Color`.

Vamos criar um modelo de regressão logística para prever, com base em algumas variáveis, _qual será provavelmente a cor de uma determinada abóbora_ (laranja 🎃 ou branca 👻).

> Por que estamos falando de classificação binária em uma lição sobre regressão? Apenas por conveniência linguística, já que a regressão logística é [na verdade, um método de classificação](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), embora baseado em uma abordagem linear. Saiba mais sobre outras formas de classificar dados no próximo grupo de lições.

## Defina a pergunta

Para nossos propósitos, vamos expressar isso como uma variável binária: “Branca” ou “Não branca”. Também há uma categoria “listrada” no nosso conjunto de dados, mas existem poucos exemplos dela, então não vamos usá-la. De qualquer forma, ela desaparece quando removemos os valores nulos do conjunto de dados.

> 🎃 Curiosidade: às vezes chamamos as abóboras brancas de abóboras “fantasma”. Elas não são muito fáceis de entalhar, então não são tão populares quanto as laranjas, mas têm uma aparência interessante! Assim, também poderíamos reformular nossa pergunta como: “Fantasma” ou “Não fantasma”. 👻

## Sobre regressão logística

A regressão logística difere da regressão linear, que você conheceu anteriormente, em alguns aspectos importantes.

[![ML para iniciantes — Entendendo a regressão logística para classificação em aprendizado de máquina](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Clique na imagem acima para assistir a uma breve apresentação em vídeo sobre regressão logística.

### Classificação binária

A regressão logística não oferece os mesmos recursos que a regressão linear. A primeira prevê uma categoria binária (“branca ou não branca”) enquanto a segunda é capaz de prever valores contínuos; por exemplo, com base na origem de uma abóbora e na época da colheita, _quanto o preço dela vai subir_.

![Modelo de classificação de abóboras](../../../../translated_images/pt-BR/pumpkin-classifier.562771f104ad5436.webp)
> Infográfico de [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Outros tipos de classificação

Há outros tipos de regressão logística, incluindo a multinomial e a ordinal:

- **Multinomial**, que envolve ter mais de uma categoria — “Laranja, Branca e Listrada”.
- **Ordinal**, que envolve categorias ordenadas e é útil se quisermos ordenar os resultados de forma lógica, como no caso das abóboras, ordenadas por um número finito de tamanhos (mini,sm,med,lg,xl,xxl).

![Regressão multinomial e ordinal](../../../../translated_images/pt-BR/multinomial-vs-ordinal.36701b4850e37d86.webp)

### As variáveis NÃO precisam estar correlacionadas

Lembra que a regressão linear funcionava melhor com variáveis mais correlacionadas? Com a regressão logística, ocorre o oposto: as variáveis não precisam estar alinhadas. Isso funciona bem com estes dados, que têm correlações relativamente fracas.

### Você precisa de muitos dados limpos

A regressão logística produz resultados mais precisos quando você usa mais dados. Nosso pequeno conjunto de dados não é ideal para essa tarefa, então tenha isso em mente.

[![ML para iniciantes — Análise e preparação de dados para regressão logística](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Clique na imagem acima para assistir a uma breve apresentação em vídeo sobre a preparação de dados para regressão linear

✅ Pense nos tipos de dados que seriam adequados para a regressão logística

## Exercício — organize os dados

Primeiro, limpe um pouco os dados, removendo os valores nulos e selecionando apenas algumas colunas:

1. Adicione o seguinte código:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Você sempre pode dar uma olhada no seu novo dataframe:

    ```python
    pumpkins.info
    ```

### Visualização — gráfico categórico

A esta altura, você já carregou o [notebook inicial](./notebook.ipynb) com os dados das abóboras novamente e os limpou para manter um conjunto de dados com algumas variáveis, incluindo `Color`. Vamos visualizar o dataframe no notebook usando outra biblioteca: [Seaborn](https://seaborn.pydata.org/index.html), que é baseada no Matplotlib, usado anteriormente. 

O Seaborn oferece algumas maneiras interessantes de visualizar seus dados. Por exemplo, você pode comparar as distribuições dos dados para cada `Variety` e `Color` em um gráfico categórico.

1. Crie esse tipo de gráfico usando a função `catplot` , com os dados das abóboras `pumpkins`, e especificando um mapeamento de cores para cada categoria de abóbora (laranja ou branca):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Uma grade de dados visualizados](../../../../translated_images/pt-BR/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Pré-processamento de dados: codificação de atributos e rótulos
Nosso conjunto de dados de abóboras contém valores de texto em todas as colunas. Trabalhar com dados categóricos é intuitivo para as pessoas, mas não para as máquinas. Os algoritmos de aprendizado de máquina funcionam bem com números. Por isso, a codificação é uma etapa muito importante do pré-processamento de dados, pois permite transformar dados categóricos em dados numéricos sem perder nenhuma informação. Uma boa codificação contribui para a criação de um bom modelo.

Há dois tipos principais de codificadores para codificar atributos:

1. Codificador ordinal: é adequado para variáveis ordinais, que são variáveis categóricas cujos dados seguem uma ordem lógica, como a coluna `Item Size` do nosso conjunto de dados. Ele cria um mapeamento em que cada categoria é representada por um número, correspondente à posição da categoria na coluna.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Codificador categórico: é adequado para variáveis nominais, que são variáveis categóricas cujos dados não seguem uma ordem lógica, como todos os atributos diferentes de `Item Size` no nosso conjunto de dados. Trata-se de uma codificação one-hot, o que significa que cada categoria é representada por uma coluna binária: a variável codificada é igual a 1 se a abóbora pertence a essa variedade e a 0 caso contrário.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Em seguida, `ColumnTransformer` é usado para combinar vários codificadores em uma única etapa e aplicá-los às colunas apropriadas.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Por outro lado, para codificar o rótulo, usamos a classe `LabelEncoder` do scikit-learn, que é uma classe utilitária que ajuda a normalizar os rótulos para que contenham apenas valores entre 0 e n_classes-1 (aqui, 0 e 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Depois de codificar os atributos e o rótulo, podemos combiná-los em um novo dataframe `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Quais são as vantagens de usar um codificador ordinal para a coluna `Item Size` ?

### Analise as relações entre as variáveis

Agora que pré-processamos nossos dados, podemos analisar as relações entre os atributos e o rótulo para ter uma ideia de quão bem o modelo conseguirá prever o rótulo com base nos atributos.
A melhor maneira de fazer esse tipo de análise é representar os dados em um gráfico. Vamos usar novamente a função `catplot` do Seaborn para visualizar as relações entre `Item Size`,  `Variety` e `Color` em um gráfico categórico. Para representar melhor os dados, usaremos a coluna codificada `Item Size` e a coluna não codificada `Variety` .

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Um catplot com os dados visualizados](../../../../translated_images/pt-BR/pumpkins_catplot_2.87a354447880b388.webp)

### Use um gráfico de enxame

Como Color é uma categoria binária (Branca ou não), é necessário usar uma “abordagem [especializada](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) de visualização”. Há outras maneiras de visualizar a relação dessa categoria com outras variáveis. 

Você pode visualizar variáveis lado a lado usando os gráficos do Seaborn.

1. Experimente um gráfico de “enxame” para mostrar a distribuição dos valores:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Um enxame de dados visualizados](../../../../translated_images/pt-BR/swarm_2.efeacfca536c2b57.webp)

**Atenção**: o código acima pode gerar um aviso, pois o seaborn não consegue representar tantos pontos de dados em um gráfico de enxame. Uma possível solução é diminuir o tamanho dos marcadores usando o parâmetro 'size'. No entanto, tenha em mente que isso afeta a legibilidade do gráfico.


> **🧮 Vamos à matemática**
>
> A regressão logística depende do conceito de “máxima verossimilhança”, usando [funções sigmoides](https://wikipedia.org/wiki/Sigmoid_function). Uma “função sigmoide” tem o formato da letra “S” em um gráfico. Ela recebe um valor e o mapeia para um valor entre 0 e 1. Sua curva também é chamada de “curva logística”. Sua fórmula é assim:
>
> ![função logística](../../../../translated_images/pt-BR/sigmoid.8b7ba9d095c789cf.webp)
>
> em que o ponto médio da sigmoide fica em x = 0, L é o valor máximo da curva e k representa sua inclinação. Se o resultado da função for maior que 0,5, a categoria “1” será atribuída ao rótulo em questão, entre as duas opções binárias. Caso contrário, ele será classificado como “0”.

## Crie seu modelo

Criar um modelo para encontrar essas classificações binárias é surpreendentemente simples no Scikit-learn.

[![ML para iniciantes — Regressão logística para classificação de dados](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Clique na imagem acima para assistir a uma breve apresentação em vídeo sobre a criação de um modelo de regressão linear

1. Selecione as variáveis que deseja usar no modelo de classificação e divida os conjuntos de treinamento e teste chamando `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Agora você pode treinar seu modelo chamando `fit()` com os dados de treinamento e exibir o resultado:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Confira o placar do seu modelo. Não está nada mal, considerando que você tem apenas cerca de 1.000 linhas de dados:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Entenda melhor com uma matriz de confusão

Embora você possa obter um relatório do placar [dos termos](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) imprimindo os itens acima, talvez seja mais fácil entender seu modelo usando uma [matriz de confusão](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) para nos ajudar a entender o desempenho do modelo.

> 🎓 Uma “[matriz de confusão](https://wikipedia.org/wiki/Confusion_matrix)' (ou “matriz de erros”) é uma tabela que mostra os verdadeiros e falsos positivos e negativos do modelo, permitindo avaliar a precisão das previsões.

1. Para usar uma matriz de confusão, chame `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Confira a matriz de confusão do seu modelo:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

No Scikit-learn, as linhas das matrizes de confusão (do eixo 0) são os rótulos reais, e as colunas do (eixo 1) são os rótulos previstos.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

O que está acontecendo aqui? Digamos que nosso modelo precise classificar abóboras em duas categorias binárias: “branca” e “não branca”.

- Se o modelo prevê que uma abóbora não é branca e, na realidade, ela pertence à categoria “não branca”, chamamos isso de verdadeiro negativo, indicado pelo número no canto superior esquerdo.
- Se o modelo prevê que uma abóbora é branca e, na realidade, ela pertence à categoria “não branca”, chamamos isso de falso negativo, indicado pelo número no canto inferior esquerdo. 
- Se o modelo prevê que uma abóbora não é branca e, na realidade, ela pertence à categoria “branca”, chamamos isso de falso positivo, indicado pelo número no canto superior direito. 
- Se o modelo prevê que uma abóbora é branca e, na realidade, ela pertence à categoria “branca”, chamamos isso de verdadeiro positivo, indicado pelo número no canto inferior direito.

Como você deve ter imaginado, é preferível ter números maiores de verdadeiros positivos e verdadeiros negativos, e números menores de falsos positivos e falsos negativos, o que significa que o modelo tem um desempenho melhor.

Como a matriz de confusão se relaciona com precisão e revocação? Lembre-se: o relatório de classificação exibido acima mostrou a precisão (0.85) e a revocação (0.67).

Precisão = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Revocação = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ P: De acordo com a matriz de confusão, como o modelo se saiu? R: Nada mal; há um bom número de verdadeiros negativos, mas também alguns falsos negativos. 

Vamos rever os termos que vimos anteriormente com a ajuda do mapeamento da matriz de confusão de VP/VN e FP/FN:

🎓 Precisão: VP/(VP + FP) A fração de instâncias relevantes entre as instâncias recuperadas (por exemplo, quais rótulos foram classificados corretamente)

🎓 Revocação: VP/(VP + FN) A fração de instâncias relevantes que foram recuperadas, tenham sido classificadas corretamente ou não

🎓 pontuação f1: (2 * precisão * revocação)/(precisão + revocação) Uma média ponderada da precisão e da revocação, em que o melhor resultado é 1 e o pior é 0

🎓 Suporte: o número de ocorrências de cada rótulo recuperado

🎓 Acurácia: (VP + VN)/(VP + VN + FP + FN) A porcentagem de rótulos previstos corretamente para uma amostra.

🎓 Média macro: o cálculo da média não ponderada das métricas de cada rótulo, sem levar em conta o desequilíbrio entre os rótulos.

🎓 Média ponderada: o cálculo da média das métricas de cada rótulo, levando em conta o desequilíbrio entre os rótulos ao ponderá-las pelo suporte (o número de instâncias verdadeiras de cada rótulo).

✅ Você consegue pensar em qual métrica deve acompanhar se quiser que seu modelo reduza o número de falsos negativos?

## Visualize a curva ROC deste modelo

[![Aprendizado de máquina para iniciantes - Análise do desempenho da regressão logística com curvas ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Clique na imagem acima para ver uma breve apresentação em vídeo das curvas ROC

Vamos fazer mais uma visualização para ver a chamada curva “ROC”:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Usando o Matplotlib, trace a curva [Característica de Operação do Receptor](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) do modelo, ou ROC. As curvas ROC costumam ser usadas para visualizar a saída de um classificador em termos de verdadeiros positivos e falsos positivos. “As curvas ROC normalmente apresentam a taxa de verdadeiros positivos no eixo Y e a taxa de falsos positivos no eixo X.” Assim, a inclinação da curva e o espaço entre a linha central e a curva são importantes: queremos uma curva que suba rapidamente e ultrapasse a linha. No nosso caso, há falsos positivos no início, e então a linha sobe e ultrapassa a linha corretamente:

![ROC](../../../../translated_images/pt-BR/ROC_2.777f20cdfc4988ca.webp)

Por fim, use a [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) do Scikit-learn para calcular a área real sob a curva (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
O resultado é `0.9749908725812341`. Como a AUC varia de 0 a 1, queremos uma pontuação alta, pois um modelo que acerta 100% das previsões terá uma AUC de 1; neste caso, o modelo é _muito bom_. 

Nas próximas lições sobre classificação, você aprenderá a iterar para melhorar as pontuações do seu modelo. Mas, por enquanto, parabéns! Você concluiu estas lições sobre regressão!

---
## 🚀Desafio

Há muito mais a explorar sobre regressão logística! Mas a melhor maneira de aprender é experimentando. Encontre um conjunto de dados adequado a esse tipo de análise e crie um modelo com ele. O que você aprende? Dica: experimente [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) para encontrar conjuntos de dados interessantes.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Revisão e estudo individual

Leia as primeiras páginas [deste artigo de Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) sobre alguns usos práticos da regressão logística. Pense em tarefas mais adequadas a um ou outro tipo de regressão que estudamos até agora. O que funcionaria melhor?

## Tarefa 

[Repetição desta regressão](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->