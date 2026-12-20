# Regressão logística para prever categorias

![Infográfico sobre regressão logística vs. regressão linear](../../../../translated_images/pt-PT/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Esta lição está disponível em R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Introdução

Nesta última lição sobre regressão, uma das técnicas básicas _clássicas_ de ML, vamos analisar a regressão logística. Esta técnica permite descobrir padrões para prever categorias binárias. Este doce é de chocolate ou não? Esta doença é contagiosa ou não? Este cliente vai escolher este produto ou não? 

Nesta lição, vai aprender:

- Uma nova biblioteca para visualização de dados
- Técnicas de regressão logística

✅ Aprofunde os seus conhecimentos sobre como trabalhar com este tipo de regressão neste [módulo de aprendizagem](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Pré-requisitos

Depois de trabalharmos com os dados das abóboras, já os conhecemos suficientemente bem para perceber que existe uma categoria binária com que podemos trabalhar: `Color`.

Vamos criar um modelo de regressão logística para prever, com base em algumas variáveis, _qual será provavelmente a cor de uma determinada abóbora_ (laranja 🎃 ou branca 👻).

> Porque estamos a falar de classificação binária numa lição agrupada com outras sobre regressão? Apenas por conveniência linguística, pois a regressão logística é [na realidade um método de classificação](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), embora baseado numa abordagem linear. Na próxima secção de lições, ficará a conhecer outras formas de classificar dados.

## Definir a pergunta

Para os nossos fins, vamos expressá-la como uma variável binária: «Branca» ou «Não branca». O nosso conjunto de dados também inclui uma categoria «às riscas», mas há poucas ocorrências, pelo que não a vamos utilizar. De qualquer forma, desaparece quando removemos os valores nulos do conjunto de dados.

> 🎃 Curiosidade: por vezes, chamamos às abóboras brancas abóboras «fantasma». Não são muito fáceis de esculpir, por isso não são tão populares como as laranjas, mas têm um aspeto interessante! Assim, também poderíamos reformular a pergunta como: «Fantasma» ou «Não fantasma». 👻

## Sobre a regressão logística

A regressão logística difere da regressão linear, que aprendeu anteriormente, em alguns aspetos importantes.

[![ML para principiantes — Compreender a regressão logística para a classificação em aprendizagem automática](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Clique na imagem acima para ver uma breve apresentação em vídeo da regressão logística.

### Classificação binária

A regressão logística não oferece as mesmas funcionalidades que a regressão linear. A primeira permite fazer uma previsão sobre uma categoria binária, («branca ou não branca») enquanto a segunda permite prever valores contínuos. Por exemplo, com base na origem de uma abóbora e na época da colheita, _quanto irá aumentar o seu preço_.

![Modelo de classificação de abóboras](../../../../translated_images/pt-PT/pumpkin-classifier.562771f104ad5436.webp)
> Infográfico de [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Outros tipos de classificação

Existem outros tipos de regressão logística, incluindo a multinomial e a ordinal:

- **Multinomial**, que envolve a existência de mais do que uma categoria — «Laranja, Branca e às riscas».
- **Ordinal**, que envolve categorias ordenadas, útil se quiséssemos ordenar os resultados de forma lógica, como as abóboras, ordenadas por um número finito de tamanhos (mini, pequena, média, grande, extragrande, extra-extragrande).

![Regressão multinomial vs. ordinal](../../../../translated_images/pt-PT/multinomial-vs-ordinal.36701b4850e37d86.webp)

### As variáveis NÃO têm de estar correlacionadas

Lembra-se de como a regressão linear funcionava melhor com variáveis mais correlacionadas? Na regressão logística acontece o contrário: as variáveis não têm de estar alinhadas. Isso é vantajoso para estes dados, que apresentam correlações relativamente fracas.

### Precisa de muitos dados limpos

A regressão logística produz resultados mais precisos se utilizar mais dados; o nosso pequeno conjunto de dados não é ideal para esta tarefa, por isso, tenha isso em conta.

[![ML para principiantes — Análise e preparação de dados para regressão logística](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Clique na imagem acima para ver uma breve apresentação em vídeo sobre a preparação de dados para a regressão linear

✅ Pense nos tipos de dados que seriam adequados para a regressão logística

## Exercício — organizar os dados

Primeiro, limpe um pouco os dados, removendo os valores nulos e selecionando apenas algumas colunas:

1. Adicione o seguinte código:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Pode sempre espreitar o seu novo dataframe:

    ```python
    pumpkins.info
    ```

### Visualização — gráfico categórico

Até agora, já carregou o [bloco de notas inicial](./notebook.ipynb) com os dados das abóboras mais uma vez e limpou-os de modo a conservar um conjunto de dados que contém algumas variáveis, incluindo `Color`. Vamos visualizar o dataframe no bloco de notas com uma biblioteca diferente: [Seaborn](https://seaborn.pydata.org/index.html), que se baseia no Matplotlib, utilizado anteriormente. 

O Seaborn oferece formas interessantes de visualizar os seus dados. Por exemplo, pode comparar as distribuições dos dados para cada `Variety` e `Color` num gráfico categórico.

1. Crie um gráfico deste tipo utilizando a `catplot` função, com os nossos dados das abóboras `pumpkins`, e especificando um mapeamento de cores para cada categoria de abóbora (laranja ou branca):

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

    ![Grelha de dados visualizados](../../../../translated_images/pt-PT/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Pré-processamento de dados: codificação de características e rótulos
O nosso conjunto de dados das abóboras contém valores de texto em todas as colunas. Trabalhar com dados categóricos é intuitivo para as pessoas, mas não para as máquinas. Os algoritmos de aprendizagem automática funcionam bem com números. Por isso, a codificação é uma etapa muito importante na fase de pré-processamento dos dados, pois permite transformar dados categóricos em dados numéricos sem perder informação. Uma boa codificação contribui para a criação de um bom modelo.

Para codificar características, existem dois tipos principais de codificadores:

1. Codificador ordinal: é adequado para variáveis ordinais, que são variáveis categóricas cujos dados seguem uma ordem lógica, como a coluna `Item Size` do nosso conjunto de dados. Cria um mapeamento em que cada categoria é representada por um número, correspondente à posição da categoria na coluna.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Codificador categórico: é adequado para variáveis nominais, que são variáveis categóricas cujos dados não seguem uma ordem lógica, como todas as características diferentes de `Item Size` no nosso conjunto de dados. Trata-se de uma codificação one-hot, o que significa que cada categoria é representada por uma coluna binária: a variável codificada é igual a 1 se a abóbora pertencer a essa variedade e a 0 caso contrário.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Em seguida, `ColumnTransformer` é utilizado para combinar vários codificadores numa única etapa e aplicá-los às colunas adequadas.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Por outro lado, para codificar o rótulo, utilizamos a classe `LabelEncoder` do scikit-learn, uma classe utilitária que ajuda a normalizar os rótulos para que contenham apenas valores entre 0 e n_classes-1 (neste caso, 0 e 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Depois de codificarmos as características e o rótulo, podemos combiná-los num novo dataframe `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Quais são as vantagens de utilizar um codificador ordinal para a coluna `Item Size` ?

### Analisar as relações entre variáveis

Agora que já pré-processámos os dados, podemos analisar as relações entre as características e o rótulo para perceber melhor até que ponto o modelo conseguirá prever o rótulo com base nas características.
A melhor forma de fazer este tipo de análise é representar os dados graficamente. Vamos voltar a utilizar a função `catplot` do Seaborn para visualizar as relações entre `Item Size`,  `Variety` e `Color` num gráfico categórico. Para representar melhor os dados, vamos utilizar a coluna codificada `Item Size` e a coluna não codificada `Variety` .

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
![Gráfico catplot de dados visualizados](../../../../translated_images/pt-PT/pumpkins_catplot_2.87a354447880b388.webp)

### Utilizar um gráfico de enxame

Como Color é uma categoria binária (Branca ou Não branca), é necessário adotar «uma [abordagem especializada](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) para a visualização». Existem outras formas de visualizar a relação desta categoria com outras variáveis. 

Pode visualizar variáveis lado a lado com os gráficos do Seaborn.

1. Experimente um gráfico de enxame para mostrar a distribuição dos valores:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Enxame de dados visualizados](../../../../translated_images/pt-PT/swarm_2.efeacfca536c2b57.webp)

**Atenção**: o código acima pode gerar um aviso, uma vez que o Seaborn não consegue representar tantos pontos de dados num gráfico de enxame. Uma possível solução é reduzir o tamanho dos marcadores através do parâmetro «size». No entanto, tenha em conta que isso afeta a legibilidade do gráfico.


> **🧮 A matemática por detrás**
>
> A regressão logística baseia-se no conceito de «máxima verosimilhança», utilizando [funções sigmoides](https://wikipedia.org/wiki/Sigmoid_function). Num gráfico, uma «função sigmoide» tem a forma de um «S». Recebe um valor e mapeia-o para um valor entre 0 e 1. A sua curva também é chamada «curva logística». A fórmula é a seguinte:
>
> ![função logística](../../../../translated_images/pt-PT/sigmoid.8b7ba9d095c789cf.webp)
>
> em que o ponto médio da sigmoide se encontra em x = 0, L é o valor máximo da curva e k representa a inclinação da curva. Se o resultado da função for superior a 0,5, o rótulo em questão receberá a classe «1» da escolha binária. Caso contrário, será classificado como «0».

## Criar o modelo

Criar um modelo para encontrar estas classificações binárias é surpreendentemente simples no Scikit-learn.

[![ML para principiantes — Regressão logística para a classificação de dados](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Clique na imagem acima para ver uma breve apresentação em vídeo sobre a criação de um modelo de regressão linear

1. Selecione as variáveis que pretende utilizar no modelo de classificação e divida os conjuntos de treino e de teste chamando `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Agora, pode treinar o modelo chamando `fit()` com os dados de treino e apresentar o resultado:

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

    Consulte o quadro de resultados do modelo. Não está nada mal, tendo em conta que só tem cerca de 1000 linhas de dados:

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

## Compreender melhor através de uma matriz de confusão

Embora possa obter um relatório de resultados [detalhado](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) ao imprimir os elementos acima, talvez consiga compreender melhor o modelo utilizando uma [matriz de confusão](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) para perceber como está a funcionar.

> 🎓 Uma «[matriz de confusão](https://wikipedia.org/wiki/Confusion_matrix)' (ou «matriz de erros») é uma tabela que apresenta os verdadeiros e falsos positivos e negativos do modelo, permitindo avaliar a precisão das previsões.

1. Para utilizar uma matriz de confusão, chame `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Consulte a matriz de confusão do modelo:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

No Scikit-learn, as linhas das matrizes de confusão (do eixo 0) correspondem aos rótulos reais e as colunas do (eixo 1) correspondem aos rótulos previstos.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  VN   |  FP   |
|   1   |  FN   |  VP   |

O que se passa aqui? Imaginemos que pedimos ao nosso modelo para classificar abóboras em duas categorias binárias: «branca» e «não branca».

- Se o modelo prever que uma abóbora não é branca e, na realidade, ela pertencer à categoria «não branca», chamamos a isso um verdadeiro negativo, representado pelo número no canto superior esquerdo.
- Se o modelo prever que uma abóbora é branca e, na realidade, ela pertencer à categoria «não branca», chamamos a isso um falso negativo, representado pelo número no canto inferior esquerdo. 
- Se o modelo prever que uma abóbora não é branca e, na realidade, ela pertencer à categoria «branca», chamamos a isso um falso positivo, representado pelo número no canto superior direito. 
- Se o modelo prever que uma abóbora é branca e, na realidade, ela pertencer à categoria «branca», chamamos a isso um verdadeiro positivo, representado pelo número no canto inferior direito.

Como já deve ter imaginado, é preferível ter um número maior de verdadeiros positivos e verdadeiros negativos e um número menor de falsos positivos e falsos negativos, o que indica que o modelo tem um melhor desempenho.

Como se relaciona a matriz de confusão com a precisão e a cobertura? Lembre-se de que o relatório de classificação apresentado acima indicava uma precisão de (0.85) e uma cobertura de (0.67).

Precisão = VP / (VP + FP) = 22 / (22 + 4) = 0.8461538461538461

Cobertura = VP / (VP + FN) = 22 / (22 + 11) = 0.6666666666666666

✅ P: De acordo com a matriz de confusão, qual foi o desempenho do modelo? R: Nada mau; há um bom número de verdadeiros negativos, mas também alguns falsos negativos. 

Vamos rever os termos que vimos anteriormente com a ajuda do mapeamento da matriz de confusão de TP/TN e FP/FN:

🎓 Precisão: TP/(TP + FP) A fração de instâncias relevantes entre as instâncias recuperadas (por exemplo, que rótulos foram corretamente classificados)

🎓 Revocação: TP/(TP + FN) A fração de instâncias relevantes que foram recuperadas, independentemente de terem sido corretamente classificadas ou não

🎓 Pontuação F1: (2 * precisão * revocação)/(precisão + revocação) Uma média ponderada da precisão e da revocação, em que o melhor resultado é 1 e o pior é 0

🎓 Suporte: o número de ocorrências de cada rótulo recuperado

🎓 Exatidão: (TP + TN)/(TP + TN + FP + FN) A percentagem de rótulos previstos corretamente para uma amostra.

🎓 Média macro: o cálculo da média não ponderada das métricas de cada rótulo, sem ter em conta o desequilíbrio entre rótulos.

🎓 Média ponderada: o cálculo da média das métricas de cada rótulo, tendo em conta o desequilíbrio entre rótulos ao ponderá-las pelo respetivo suporte (o número de instâncias verdadeiras de cada rótulo).

✅ Consegues pensar em que métrica deves acompanhar se quiseres que o teu modelo reduza o número de falsos negativos?

## Visualiza a curva ROC deste modelo

[![Aprendizagem automática para principiantes - Análise do desempenho da regressão logística com curvas ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Clica na imagem acima para veres uma breve apresentação em vídeo das curvas ROC

Vamos fazer mais uma visualização para ver a chamada curva «ROC»:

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

Usando Matplotlib, traça a [Característica de Operação do Recetor](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) ou ROC. As curvas ROC são frequentemente usadas para obter uma perspetiva dos resultados de um classificador em termos de verdadeiros e falsos positivos. «As curvas ROC apresentam normalmente a taxa de verdadeiros positivos no eixo Y e a taxa de falsos positivos no eixo X.» Assim, a inclinação da curva e o espaço entre a linha do ponto médio e a curva são importantes: pretende-se uma curva que suba rapidamente e ultrapasse a linha. No nosso caso, há falsos positivos no início e, depois, a linha sobe e ultrapassa a linha corretamente:

![ROC](../../../../translated_images/pt-PT/ROC_2.777f20cdfc4988ca.webp)

Por fim, usa a [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) do Scikit-learn para calcular a «Área sob a curva» real (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
O resultado é `0.9749908725812341`. Dado que a AUC varia entre 0 e 1, pretende-se uma pontuação elevada, uma vez que um modelo cujas previsões estão 100% corretas terá uma AUC de 1; neste caso, o modelo é _bastante bom_. 

Nas próximas aulas sobre classificação, vais aprender a iterar para melhorar as pontuações do teu modelo. Mas, por agora, parabéns! Concluíste estas aulas sobre regressão!

---
## 🚀 Desafio

Há muito mais para explorar sobre a regressão logística! Mas a melhor forma de aprender é experimentar. Encontra um conjunto de dados adequado a este tipo de análise e cria um modelo com ele. O que aprendes? Dica: experimenta [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) para encontrares conjuntos de dados interessantes.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Revisão e estudo autónomo

Lê as primeiras páginas de [deste artigo de Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) sobre algumas utilizações práticas da regressão logística. Pensa em tarefas mais adequadas a um ou a outro tipo de regressão que estudámos até agora. Qual seria a melhor opção?

## Trabalho 

[Repetir esta regressão](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->