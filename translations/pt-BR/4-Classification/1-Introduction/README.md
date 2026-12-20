# Introdução à classificação

Nestas quatro lições, você vai explorar um foco fundamental do aprendizado de máquina clássico: _classificação_. Vamos mostrar como usar vários algoritmos de classificação com um conjunto de dados sobre as brilhantes culinárias da Ásia e da Índia. Esperamos que você esteja com fome!

![só uma pitada!](../../../../translated_images/pt-BR/pinch.1b035ec9ba7e0d40.webp)

> Celebre as culinárias pan-asiáticas nestas lições! Imagem de [Jen Looper](https://twitter.com/jenlooper)

A classificação é uma forma de [aprendizado supervisionado](https://wikipedia.org/wiki/Supervised_learning) que tem muito em comum com as técnicas de regressão. Se o aprendizado de máquina consiste em prever valores ou nomes de coisas usando conjuntos de dados, a classificação geralmente se divide em dois grupos: _classificação binária_ e _classificação multiclasse_.

[![Introdução à classificação](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Clique na imagem acima para assistir a um vídeo: John Guttag, do MIT, apresenta a classificação

Lembre-se:

- **A regressão linear** ajudou você a prever relações entre variáveis e fazer previsões precisas sobre onde um novo ponto de dados ficaria em relação a essa linha. Assim, por exemplo, você poderia prever _qual seria o preço de uma abóbora em setembro em comparação com dezembro_, por exemplo.
- **A regressão logística** ajudou você a descobrir “categorias binárias”: neste preço, _esta abóbora é laranja ou não é laranja_?

A classificação usa vários algoritmos para determinar outras maneiras de identificar o rótulo ou a classe de um ponto de dados. Vamos trabalhar com estes dados sobre culinárias para descobrir se, observando um conjunto de ingredientes, conseguimos determinar sua culinária de origem.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Esta lição está disponível em R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introdução

A classificação é uma das atividades fundamentais de quem pesquisa aprendizado de máquina e ciência de dados. Da classificação básica de um valor binário (“este e-mail é spam ou não?”), à classificação e segmentação complexas de imagens usando visão computacional, é sempre útil conseguir organizar dados em classes e fazer perguntas sobre eles.

Em termos mais científicos, seu método de classificação cria um modelo preditivo que permite mapear a relação entre variáveis de entrada e variáveis de saída.

![classificação binária vs. multiclasse](../../../../translated_images/pt-BR/binary-multiclass.b56d0c86c81105a6.webp)

> Problemas binários e multiclasse para algoritmos de classificação resolverem. Infográfico de [Jen Looper](https://twitter.com/jenlooper)

Antes de começar a limpar nossos dados, visualizá-los e prepará-los para nossas tarefas de aprendizado de máquina, vamos aprender um pouco sobre as várias maneiras de usar o aprendizado de máquina para classificar dados.

Derivada da [estatística](https://wikipedia.org/wiki/Statistical_classification), a classificação com aprendizado de máquina clássico usa características, como `smoker`, `weight`, e `age` para determinar a _probabilidade de desenvolver a doença X_. Como técnica de aprendizado supervisionado, semelhante aos exercícios de regressão que você fez anteriormente, seus dados são rotulados, e os algoritmos de aprendizado de máquina usam esses rótulos para classificar e prever classes (ou “características”) de um conjunto de dados e atribuí-las a um grupo ou resultado.

✅ Imagine por um momento um conjunto de dados sobre culinárias. A que perguntas um modelo multiclasse poderia responder? E um modelo binário? E se você quisesse determinar se uma determinada culinária provavelmente usa feno-grego? E se quisesse saber se, recebendo uma sacola de compras cheia de anis-estrelado, alcachofras, couve-flor e raiz-forte, conseguiria preparar um prato típico indiano?

[![Cestas misteriosas malucas](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Clique na imagem acima para assistir a um vídeo. A premissa do programa “Chopped” é a “cesta misteriosa”, na qual chefs precisam preparar um prato com uma seleção aleatória de ingredientes. Com certeza, um modelo de aprendizado de máquina teria ajudado!

## Olá, “classificador”

A pergunta que queremos fazer sobre este conjunto de dados de culinárias é, na verdade, uma pergunta **multiclasse**, pois temos várias culinárias nacionais possíveis para trabalhar. Dado um conjunto de ingredientes, a qual dessas várias classes os dados pertencem?

O Scikit-learn oferece vários algoritmos diferentes para classificar dados, dependendo do tipo de problema que você quer resolver. Nas próximas duas lições, você vai aprender sobre alguns desses algoritmos.

## Exercício — limpar e equilibrar seus dados

A primeira tarefa, antes de começar este projeto, é limpar seus dados e explorar como **equilibrá-los** . Comece com o arquivo em branco _notebook.ipynb_ na raiz desta pasta.

A primeira coisa a instalar é o [imblearn](https://imbalanced-learn.org/stable/). Este é um pacote do Scikit-learn que permitirá equilibrar melhor os dados (você vai aprender mais sobre essa tarefa daqui a pouco).

1. Para instalar `imblearn`, execute `pip install`, assim:

    ```python
    pip install imblearn
    ```

1. Importe os pacotes necessários para importar e visualizar seus dados; importe também `SMOTE` de `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Agora, tudo está pronto para importar e ler os dados.

1. A próxima tarefa é importar os dados:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Usando `read_csv()` você lerá o conteúdo do arquivo CSV _cusines.csv_ e o colocará na variável `df`.

1. Confira as dimensões dos dados:

    ```python
    df.head()
    ```

   As cinco primeiras linhas ficam assim:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Obtenha informações sobre esses dados chamando `info()`:

    ```python
    df.info()
    ```

    Sua saída será semelhante a:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Exercício — aprendendo sobre culinárias

Agora o trabalho começa a ficar mais interessante. Vamos descobrir a distribuição dos dados por culinária 

1. Exiba os dados em barras chamando `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![distribuição dos dados por culinária](../../../../translated_images/pt-BR/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Descubra quantos dados estão disponíveis para cada culinária e mostre-os:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    a saída será semelhante a:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Descobrindo os ingredientes

Agora você pode analisar os dados mais a fundo e descobrir quais são os ingredientes típicos de cada culinária. Você deve remover os dados recorrentes que confundem as culinárias; então, vamos entender esse problema.

1. Crie uma função `create_ingredient()` em Python para criar um dataframe de ingredientes. Essa função começará removendo uma coluna pouco útil e organizando os ingredientes por contagem:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Agora você pode usar essa função para ter uma ideia dos dez ingredientes mais populares de cada culinária.

1. Chame `create_ingredient()` e gere o gráfico chamando `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![tailandesa](../../../../translated_images/pt-BR/thai.0269dbab2e78bd38.webp)

1. Faça o mesmo com os dados japoneses:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japonesa](../../../../translated_images/pt-BR/japanese.30260486f2a05c46.webp)

1. Agora, os ingredientes chineses:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![chinesa](../../../../translated_images/pt-BR/chinese.e62cafa5309f111a.webp)

1. Gere o gráfico dos ingredientes indianos:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indiana](../../../../translated_images/pt-BR/indian.2c4292002af1a1f9.webp)

1. Por fim, gere o gráfico dos ingredientes coreanos:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![coreana](../../../../translated_images/pt-BR/korean.4a4f0274f3d9805a.webp)

1. Agora, remova os ingredientes mais comuns que causam confusão entre culinárias distintas, chamando `drop()`: 

   Todo mundo adora arroz, alho e gengibre!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Equilibre o conjunto de dados

Agora que você limpou os dados, use [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) — “Técnica de Sobreamostragem de Minorias Sintéticas” — para equilibrá-los.

Esta é apenas uma demonstração: vamos salvar os dados originais limpos, não estas amostras sintéticas. Nas próximas lições, primeiro divida os dados e aplique o SMOTE somente ao conjunto de treinamento. Reamostrar antes da divisão causa vazamento de informações entre as amostras de treinamento e teste e pode inflar as pontuações de avaliação. O conjunto de teste deve conter apenas amostras originais com sua distribuição natural de classes. Para validação cruzada, use um `imblearn` pipeline para que o SMOTE seja executado somente em cada partição de treinamento.

1. Chame `fit_resample()`, essa estratégia gera novas amostras por interpolação.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Ao equilibrar seus dados, você obterá melhores resultados ao classificá-los. Pense em uma classificação binária. Se a maioria dos seus dados pertencer a uma classe, um modelo de aprendizado de máquina vai prever essa classe com mais frequência, simplesmente porque há mais dados dela. Equilibrar os dados corrige qualquer distorção e ajuda a remover esse desequilíbrio. 

1. Agora você pode conferir a quantidade de rótulos por ingrediente:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Sua saída será semelhante a:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Os dados estão bem limpos e equilibrados — e são muito saborosos! 

1. A última etapa é combinar os rótulos originais e as características limpas, preservando os dados não equilibrados para as próximas lições:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Você pode dar mais uma olhada nos dados usando `cleaned_df.head()` e `cleaned_df.info()`. Salve uma cópia desses dados para usar nas próximas lições:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Este novo arquivo CSV agora está na pasta data raiz.

---

## 🚀Desafio

Este currículo contém vários conjuntos de dados interessantes. Explore as `data` pastas e veja se alguma delas contém conjuntos de dados adequados para classificação binária ou multiclasse. Que perguntas você faria sobre esses dados?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Revisão e estudo individual

Explore a API do SMOTE. Para quais casos de uso ela é mais adequada? Que problemas ela resolve?

## Tarefa 

[Explore métodos de classificação](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->