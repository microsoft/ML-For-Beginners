# Introdução à classificação

Nestas quatro lições, irá explorar um dos temas fundamentais da aprendizagem automática clássica: a _classificação_. Vamos percorrer a utilização de vários algoritmos de classificação com um conjunto de dados sobre as brilhantes cozinhas da Ásia e da Índia. Esperamos que tenha apetite!

![só uma pitada!](../../../../translated_images/pt-PT/pinch.1b035ec9ba7e0d40.webp)

> Celebre as cozinhas pan-asiáticas nestas lições! Imagem de [Jen Looper](https://twitter.com/jenlooper)

A classificação é uma forma de [aprendizagem supervisionada](https://wikipedia.org/wiki/Supervised_learning) que tem muito em comum com as técnicas de regressão. Se a aprendizagem automática consiste em prever valores ou nomes de elementos com recurso a conjuntos de dados, a classificação divide-se geralmente em dois grupos: _classificação binária_ e _classificação multiclasse_.

[![Introdução à classificação](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Clique na imagem acima para ver um vídeo: John Guttag, do MIT, apresenta a classificação

Lembre-se:

- **A regressão linear** ajudou-o a prever relações entre variáveis e a fazer previsões precisas sobre a posição de um novo ponto de dados em relação a essa linha. Por exemplo, podia prever _qual seria o preço de uma abóbora em setembro, comparado com dezembro_, por exemplo.
- **A regressão logística** ajudou-o a descobrir «categorias binárias»: a este preço, _esta abóbora é cor de laranja ou não_?

A classificação utiliza vários algoritmos para encontrar outras formas de determinar o rótulo ou a classe de um ponto de dados. Vamos trabalhar com estes dados sobre cozinhas para perceber se, observando um conjunto de ingredientes, conseguimos determinar a cozinha de origem.

## [Questionário prévio à lição](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Esta lição está disponível em R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introdução

A classificação é uma das atividades fundamentais dos investigadores de aprendizagem automática e dos cientistas de dados. Desde a classificação básica de um valor binário («este e-mail é spam ou não?»), até à classificação e segmentação complexas de imagens com visão por computador, é sempre útil conseguir organizar os dados em classes e fazer perguntas sobre eles.

Em termos mais científicos, o seu método de classificação cria um modelo preditivo que lhe permite mapear a relação entre as variáveis de entrada e as variáveis de saída.

![classificação binária vs. multiclasse](../../../../translated_images/pt-PT/binary-multiclass.b56d0c86c81105a6.webp)

> Problemas binários vs. multiclasse que os algoritmos de classificação têm de resolver. Infografia de [Jen Looper](https://twitter.com/jenlooper)

Antes de começarmos a limpar os dados, a visualizá-los e a prepará-los para as nossas tarefas de aprendizagem automática, vamos conhecer um pouco melhor as várias formas de utilizar a aprendizagem automática para classificar dados.

Derivada da [estatística](https://wikipedia.org/wiki/Statistical_classification), a classificação com aprendizagem automática clássica utiliza características, como `smoker`, `weight`, e `age` para determinar a _probabilidade de desenvolver a doença X_. Enquanto técnica de aprendizagem supervisionada, semelhante aos exercícios de regressão que realizou anteriormente, os seus dados estão rotulados e os algoritmos de aprendizagem automática utilizam esses rótulos para classificar e prever classes (ou «características») de um conjunto de dados e atribuí-las a um grupo ou resultado.

✅ Imagine por um momento um conjunto de dados sobre cozinhas. A que perguntas poderia responder um modelo multiclasse? E um modelo binário? E se quisesse determinar se é provável que uma dada cozinha utilize feno-grego? E se quisesse saber se, tendo recebido um saco de compras cheio de anis-estrelado, alcachofras, couve-flor e rábano, conseguiria preparar um prato típico indiano?

[![Cestos misteriosos e insólitos](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Clique na imagem acima para ver um vídeo. A premissa do programa «Chopped» é a «cesta mistério», na qual os chefs têm de preparar um prato com uma seleção aleatória de ingredientes. Um modelo de aprendizagem automática teria certamente ajudado!

## Olá, «classificador»

A pergunta que queremos fazer sobre este conjunto de dados de cozinhas é, na verdade, uma pergunta **multiclasse**, porque temos várias cozinhas nacionais possíveis para considerar. Dado um conjunto de ingredientes, a que destas classes pertencerão os dados?

O Scikit-learn disponibiliza vários algoritmos diferentes para classificar dados, consoante o tipo de problema que pretende resolver. Nas duas lições seguintes, irá conhecer alguns destes algoritmos.

## Exercício — limpar e equilibrar os dados

A primeira tarefa, antes de começar este projeto, é limpar os dados e explorar como os pode **equilibrar** . Comece pelo ficheiro em branco _notebook.ipynb_ na raiz desta pasta.

A primeira coisa a instalar é o [imblearn](https://imbalanced-learn.org/stable/). Este é um pacote do Scikit-learn que lhe permitirá equilibrar melhor os dados (irá aprender mais sobre esta tarefa daqui a pouco).

1. Para instalar `imblearn`, execute `pip install`, assim:

    ```python
    pip install imblearn
    ```

1. Importe os pacotes de que precisa para importar e visualizar os dados; importe também `SMOTE` de `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Agora está tudo preparado para ler e importar os dados.

1. A tarefa seguinte é importar os dados:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Utilizar `read_csv()` irá ler o conteúdo do ficheiro csv _cusines.csv_ e colocá-lo na variável `df`.

1. Verifique a forma dos dados:

    ```python
    df.head()
    ```

   As cinco primeiras linhas são semelhantes a estas:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Obtenha informações sobre estes dados chamando `info()`:

    ```python
    df.info()
    ```

    O resultado será semelhante a este:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Exercício — conhecer os dados sobre cozinhas

Agora começa a parte mais interessante. Vamos descobrir a distribuição dos dados por cozinha 

1. Represente os dados num gráfico de barras chamando `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![distribuição dos dados por cozinha](../../../../translated_images/pt-PT/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Descubra a quantidade de dados disponível por cozinha e apresente-a:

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

    o resultado será semelhante a este:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Descobrir os ingredientes

Agora pode explorar os dados em maior profundidade e descobrir quais são os ingredientes típicos de cada cozinha. Deve remover os dados recorrentes que criam confusão entre cozinhas; vamos, por isso, conhecer melhor este problema.

1. Crie uma função `create_ingredient()` em Python para criar um dataframe de ingredientes. Esta função começa por eliminar uma coluna pouco útil e ordenar os ingredientes pela respetiva contagem:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Agora pode utilizar essa função para ter uma ideia dos dez ingredientes mais populares de cada cozinha.

1. Chame `create_ingredient()` e represente os dados num gráfico chamando `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![tailandesa](../../../../translated_images/pt-PT/thai.0269dbab2e78bd38.webp)

1. Faça o mesmo para os dados japoneses:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japonesa](../../../../translated_images/pt-PT/japanese.30260486f2a05c46.webp)

1. Agora, os ingredientes chineses:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![chinesa](../../../../translated_images/pt-PT/chinese.e62cafa5309f111a.webp)

1. Represente os ingredientes indianos num gráfico:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indiana](../../../../translated_images/pt-PT/indian.2c4292002af1a1f9.webp)

1. Por fim, represente os ingredientes coreanos num gráfico:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![coreana](../../../../translated_images/pt-PT/korean.4a4f0274f3d9805a.webp)

1. Agora, elimine os ingredientes mais comuns que criam confusão entre cozinhas distintas, chamando `drop()`: 

   Toda a gente gosta de arroz, alho e gengibre!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Equilibrar o conjunto de dados

Agora que limpou os dados, utilize o [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) — «Synthetic Minority Over-sampling Technique» — para os equilibrar.

Esta é apenas uma demonstração: vamos guardar os dados originais limpos, não estas amostras sintéticas. Nas lições seguintes, divida primeiro os dados e aplique o SMOTE apenas ao conjunto de treino. A reamostragem antes da divisão causa fuga de informação entre as amostras de treino e de teste e pode inflacionar as pontuações de avaliação. O conjunto de teste deve conter apenas amostras originais com a distribuição natural das classes. Para a validação cruzada, utilize um `imblearn` pipeline para que o SMOTE seja executado apenas dentro de cada partição de treino.

1. Chame `fit_resample()`, esta estratégia gera novas amostras por interpolação.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Ao equilibrar os dados, obterá melhores resultados na sua classificação. Pense numa classificação binária. Se a maioria dos seus dados pertencer a uma classe, um modelo de aprendizagem automática irá prever essa classe com maior frequência, simplesmente porque existem mais dados para ela. Equilibrar os dados corrige eventuais enviesamentos e ajuda a eliminar este desequilíbrio. 

1. Agora pode verificar o número de rótulos por ingrediente:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    O resultado será semelhante a este:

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

    Os dados estão impecavelmente limpos, equilibrados e são muito deliciosos! 

1. O último passo consiste em combinar os rótulos originais com as características limpas, preservando os dados não equilibrados para as lições futuras:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Pode voltar a observar os dados utilizando `cleaned_df.head()` e `cleaned_df.info()`. Guarde uma cópia destes dados para utilizar nas lições futuras:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Este ficheiro CSV atualizado está agora disponível na pasta de dados da raiz.

---

## 🚀Desafio

Este currículo inclui vários conjuntos de dados interessantes. Explore as `data` pastas e veja se alguma contém conjuntos de dados adequados à classificação binária ou multiclasse. Que perguntas faria sobre estes dados?

## [Questionário após a lição](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Revisão e estudo autónomo

Explore a API do SMOTE. Para que casos de utilização é mais adequado? Que problemas resolve?

## Trabalho prático 

[Explore os métodos de classificação](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->