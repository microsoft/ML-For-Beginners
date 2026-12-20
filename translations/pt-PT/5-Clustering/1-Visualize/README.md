# Introdução ao agrupamento

O agrupamento é um tipo de [Aprendizagem não supervisionada](https://wikipedia.org/wiki/Unsupervised_learning) que pressupõe que um conjunto de dados não está rotulado ou que as suas entradas não estão associadas a resultados predefinidos. Utiliza vários algoritmos para analisar dados não rotulados e formar grupos de acordo com os padrões que deteta nos dados. 

[![No One Like You, dos PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Clique na imagem acima para ver um vídeo. Enquanto estuda a aprendizagem automática com agrupamento, desfrute de algumas faixas de dancehall nigeriano — esta é uma canção dos PSquare muito bem classificada, de 2014.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Introdução

[O agrupamento](https://doi.org/10.1007/978-0-387-30164-8_124) é muito útil para explorar dados. Vamos ver se nos pode ajudar a descobrir tendências e padrões na forma como o público nigeriano consome música.

✅ Pare um minuto para pensar nas utilizações do agrupamento. Na vida real, o agrupamento acontece sempre que tem uma pilha de roupa para lavar e precisa de separar a roupa dos vários membros da família 🧦👕👖🩲. Na ciência de dados, o agrupamento acontece quando se tenta analisar as preferências de um utilizador ou determinar as características de um conjunto de dados não rotulado. De certa forma, o agrupamento ajuda a dar sentido ao caos, como uma gaveta de meias.

[![Introdução à aprendizagem automática](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Clique na imagem acima para ver um vídeo: John Guttag, do MIT, apresenta o agrupamento

Num contexto profissional, o agrupamento pode ser utilizado para determinar, por exemplo, segmentos de mercado ou os grupos etários que compram determinados artigos. Outra utilização possível é a deteção de anomalias, talvez para detetar fraudes num conjunto de dados de transações com cartões de crédito. Também pode utilizar o agrupamento para identificar tumores num conjunto de exames médicos. 

✅ Pense um minuto em como poderá ter encontrado o agrupamento «na prática», num contexto bancário, de comércio eletrónico ou empresarial.

> 🎓 Curiosamente, a análise de agrupamentos teve origem nas áreas da Antropologia e da Psicologia, na década de 1930. Consegue imaginar como poderá ter sido utilizada?

Em alternativa, pode utilizá-lo para agrupar resultados de pesquisa — por exemplo, ligações para lojas, imagens ou críticas. O agrupamento é útil quando tem um conjunto de dados de grandes dimensões que pretende reduzir e analisar com maior detalhe. Assim, esta técnica pode ser utilizada para conhecer os dados antes de construir outros modelos.

✅ Depois de organizar os dados em agrupamentos, atribui-lhes um ID de agrupamento. Esta técnica pode ser útil para preservar a privacidade de um conjunto de dados: em vez de se referir a um ponto de dados através de dados de identificação mais reveladores, pode referir-se ao respetivo ID de agrupamento. Consegue pensar noutras razões para se referir a um ID de agrupamento, em vez de a outros elementos do agrupamento, para o identificar?

Aprofunde os seus conhecimentos sobre técnicas de agrupamento neste [módulo de aprendizagem](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Introdução ao agrupamento

[O Scikit-learn oferece uma vasta gama](https://scikit-learn.org/stable/modules/clustering.html) de métodos para realizar agrupamentos. O tipo que escolher dependerá do seu caso de utilização. De acordo com a documentação, cada método tem várias vantagens. Segue-se uma tabela simplificada dos métodos suportados pelo Scikit-learn e dos respetivos casos de utilização:

| Nome do método                  | Caso de utilização                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | uso geral, indutivo                                             |
| Propagação de afinidade         | muitos agrupamentos irregulares, indutivo                                       |
| Deslocamento da média                   | muitos agrupamentos irregulares, indutivo                                       |
| Agrupamento espectral          | poucos agrupamentos regulares, transdutivo                                       |
| Agrupamento hierárquico de Ward | muitos agrupamentos com restrições, transdutivo                               |
| Agrupamento aglomerativo     | muitos agrupamentos com restrições, distâncias não euclidianas, transdutivo               |
| DBSCAN                       | geometria não plana, agrupamentos irregulares, transdutivo                       |
| OPTICS                       | geometria não plana, agrupamentos irregulares com densidade variável, transdutivo |
| Misturas gaussianas            | geometria plana, indutivo                                               |
| BIRCH                        | conjunto de dados de grandes dimensões com valores atípicos, indutivo                                 |

> 🎓 A forma como criamos agrupamentos está muito relacionada com a forma como reunimos os pontos de dados em grupos. Vamos esclarecer alguns termos:
>
> 🎓 [«Transdutivo» vs. «indutivo»](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> A inferência transdutiva deriva de casos de treino observados que correspondem a casos de teste específicos. A inferência indutiva deriva de casos de treino que permitem estabelecer regras gerais, as quais só depois são aplicadas aos casos de teste. 
> 
> Um exemplo: imagine que tem um conjunto de dados parcialmente rotulado. Alguns elementos são «discos», outros são «CDs» e alguns não têm rótulo. A sua tarefa é atribuir rótulos aos elementos sem rótulo. Se optar por uma abordagem indutiva, treinará um modelo para identificar «discos» e «CDs» e aplicará esses rótulos aos dados não rotulados. Esta abordagem terá dificuldade em classificar elementos que, na verdade, são «cassetes». Por outro lado, uma abordagem transdutiva lida melhor com estes dados desconhecidos, pois procura agrupar elementos semelhantes e atribui depois um rótulo ao grupo. Neste caso, os agrupamentos podem representar «objetos musicais redondos» e «objetos musicais quadrados». 
> 
> 🎓 [Geometria «não plana» vs. «plana»](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Derivada da terminologia matemática, a geometria não plana vs. plana refere-se à medição das distâncias entre pontos através de métodos «planos» ([euclidianos](https://wikipedia.org/wiki/Euclidean_geometry)) ou «não planos» (não euclidianos) geométricos. 
>
>«Plana», neste contexto, refere-se à geometria euclidiana (cujas bases são ensinadas como geometria «plana»), e não plana refere-se à geometria não euclidiana. O que tem a geometria que ver com a aprendizagem automática? Bem, como ambas as áreas têm raízes na matemática, têm necessariamente uma forma comum de medir distâncias entre pontos em agrupamentos, o que pode ser feito de forma «plana» ou «não plana», consoante a natureza dos dados. [As distâncias euclidianas](https://wikipedia.org/wiki/Euclidean_distance) são medidas pelo comprimento do segmento de reta entre dois pontos. [As distâncias não euclidianas](https://wikipedia.org/wiki/Non-Euclidean_geometry) são medidas ao longo de uma curva. Se, ao visualizar os seus dados, parecer que estes não se encontram num plano, poderá precisar de utilizar um algoritmo especializado para os processar.
>
![Infografia sobre geometria plana e não plana](../../../../translated_images/pt-PT/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografia de [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [«Distâncias»](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Os agrupamentos são definidos pela respetiva matriz de distâncias, por exemplo, pelas distâncias entre pontos. Estas distâncias podem ser medidas de várias formas. Os agrupamentos euclidianos são definidos pela média dos valores dos pontos e contêm um «centroide», ou ponto central. Assim, as distâncias são medidas em relação a esse centroide. As distâncias não euclidianas referem-se aos «clustroides», os pontos mais próximos dos outros pontos. Os clustroides, por sua vez, podem ser definidos de várias formas.
> 
> 🎓 [«Com restrições»](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [O agrupamento com restrições](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) introduz a aprendizagem «semissupervisionada» neste método não supervisionado. As relações entre os pontos são assinaladas como «não podem estar ligados» ou «têm de estar ligados», impondo algumas regras ao conjunto de dados.
>
>Um exemplo: se deixar um algoritmo atuar livremente sobre um conjunto de dados não rotulados ou parcialmente rotulados, os agrupamentos que produzir poderão ser de má qualidade. No exemplo acima, os agrupamentos poderão reunir «objetos musicais redondos», «objetos musicais quadrados», «objetos triangulares» e «bolachas». Se forem impostas algumas restrições ou regras a seguir («o objeto tem de ser feito de plástico», «o objeto tem de ser capaz de produzir música») isso pode ajudar a «restringir» o algoritmo e a levá-lo a fazer melhores escolhas.
> 
> 🎓 «Densidade»
> 
> Os dados com «ruído» são considerados «densos». Ao analisar as distâncias entre os pontos de cada agrupamento, pode verificar-se que são mais ou menos densas, ou «concentradas». Por isso, estes dados têm de ser analisados com o método de agrupamento adequado. [Este artigo](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) demonstra a diferença entre utilizar os algoritmos de agrupamento K-Means e HDBSCAN para explorar um conjunto de dados com ruído e densidades de agrupamento irregulares.

## Algoritmos de agrupamento

Existem mais de 100 algoritmos de agrupamento, cuja utilização depende da natureza dos dados em questão. Vamos abordar alguns dos principais:

- **Agrupamento hierárquico**. Se um objeto for classificado pela sua proximidade a um objeto próximo, em vez de a outro mais distante, os agrupamentos são formados com base na distância entre os seus elementos e os outros objetos. O agrupamento aglomerativo do Scikit-learn é hierárquico.

   ![Infografia sobre agrupamento hierárquico](../../../../translated_images/pt-PT/hierarchical.bf59403aa43c8c47.webp)
   > Infografia de [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Agrupamento por centroide**. Este algoritmo popular exige que se escolha «k», ou seja, o número de agrupamentos a formar. Em seguida, o algoritmo determina o ponto central de um agrupamento e reúne dados em torno desse ponto. [O agrupamento K-means](https://wikipedia.org/wiki/K-means_clustering) é uma versão popular do agrupamento por centroide. O centro é determinado pela média mais próxima, daí o nome. A distância quadrática ao agrupamento é minimizada.

   ![Infografia sobre agrupamento por centroide](../../../../translated_images/pt-PT/centroid.097fde836cf6c918.webp)
   > Infografia de [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Agrupamento baseado na distribuição**. Baseado na modelação estatística, o agrupamento baseado na distribuição centra-se em determinar a probabilidade de um ponto de dados pertencer a um agrupamento e atribuí-lo em conformidade. Os métodos de mistura gaussiana pertencem a este tipo.

- **Agrupamento baseado na densidade**. Os pontos de dados são atribuídos a agrupamentos com base na sua densidade, ou na forma como se agrupam entre si. Os pontos de dados distantes do grupo são considerados valores atípicos ou ruído. DBSCAN, Mean-shift e OPTICS pertencem a este tipo de agrupamento.

- **Agrupamento baseado em grelha**. Para conjuntos de dados multidimensionais, cria-se uma grelha e os dados são distribuídos pelas células da grelha, formando assim agrupamentos.

## Exercício — agrupe os seus dados

O agrupamento como técnica beneficia muito de uma visualização adequada. Por isso, vamos começar por visualizar os nossos dados musicais. Este exercício ajudar-nos-á a decidir quais os métodos de agrupamento mais adequados à natureza destes dados.

1. Abra o [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) nesta pasta.

1. Importe o `Seaborn` pacote para uma boa visualização de dados.

    ```python
    !pip install seaborn
    ```

1. Acrescente os dados das canções de [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Carregue um dataframe com alguns dados sobre as canções. Prepare-se para explorar estes dados importando as bibliotecas e apresentando os dados:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Verifique as primeiras linhas dos dados:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Obtenha algumas informações sobre o dataframe, chamando `info()`:

    ```python
    df.info()
    ```

   O resultado é semelhante a:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 530 entries, 0 to 529
    Data columns (total 16 columns):
     #   Column            Non-Null Count  Dtype  
    ---  ------            --------------  -----  
     0   name              530 non-null    object 
     1   album             530 non-null    object 
     2   artist            530 non-null    object 
     3   artist_top_genre  530 non-null    object 
     4   release_date      530 non-null    int64  
     5   length            530 non-null    int64  
     6   popularity        530 non-null    int64  
     7   danceability      530 non-null    float64
     8   acousticness      530 non-null    float64
     9   energy            530 non-null    float64
     10  instrumentalness  530 non-null    float64
     11  liveness          530 non-null    float64
     12  loudness          530 non-null    float64
     13  speechiness       530 non-null    float64
     14  tempo             530 non-null    float64
     15  time_signature    530 non-null    int64  
    dtypes: float64(8), int64(4), object(4)
    memory usage: 66.4+ KB
    ```

1. Confirme que não existem valores nulos, chamando `isnull()` e verificando que a soma é 0:

    ```python
    df.isnull().sum()
    ```

    Tudo bem:

    ```output
    name                0
    album               0
    artist              0
    artist_top_genre    0
    release_date        0
    length              0
    popularity          0
    danceability        0
    acousticness        0
    energy              0
    instrumentalness    0
    liveness            0
    loudness            0
    speechiness         0
    tempo               0
    time_signature      0
    dtype: int64
    ```

1. Descreva os dados:

    ```python
    df.describe()
    ```

    |       | release_date | length      | popularity | danceability | acousticness | energy   | instrumentalness | liveness | loudness  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | count | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | mean  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | std   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | max   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Se estamos a trabalhar com clustering, um método não supervisionado que não requer dados etiquetados, porque estamos a apresentar estes dados com etiquetas? Na fase de exploração dos dados, são úteis, mas não são necessários para os algoritmos de clustering funcionarem. Poderia simplesmente remover os cabeçalhos das colunas e referir-se aos dados pelo número da coluna. 

Observe os valores gerais dos dados. Repare que a popularidade pode ser «0», o que indica músicas sem classificação. Vamos removê-las dentro de instantes.

1. Utilize um gráfico de barras para descobrir os géneros mais populares:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![mais populares](../../../../translated_images/pt-PT/popular.9c48d84b3386705f.webp)

✅ Se quiser ver mais valores principais, altere o valor de top `[:5]` para um valor maior, ou remova-o para ver todos.

Repare que, quando o género principal aparece como «Missing», isso significa que o Spotify não o classificou. Vamos removê-lo.

1. Remova os dados em falta, filtrando-os

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Agora volte a verificar os géneros:

    ![most popular](../../../../translated_images/pt-PT/all-genres.1d56ef06cefbfcd6.webp)

1. De longe, os três géneros principais dominam este conjunto de dados. Vamos concentrar-nos em `afro dancehall`, `afropop`e `nigerian pop`, filtrando também o conjunto de dados para remover tudo o que tenha um valor de popularidade igual a 0 (ou seja, não foi classificado em termos de popularidade no conjunto de dados e pode ser considerado ruído para os nossos objetivos):

    ```python
    # value_counts() lists genres from most to least common; keep the names of the top three
    top_genres = df['artist_top_genre'].value_counts().index[:3]
    # Keep rows in one of those genres (isin) that also have a popularity above 0
    df = df[df['artist_top_genre'].isin(top_genres) & (df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. Faça um teste rápido para ver se os dados apresentam alguma correlação particularmente forte:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![correlações](../../../../translated_images/pt-PT/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Existe alguma convergência neste conjunto de dados em torno da popularidade e da capacidade de dançar associadas a uma música? Um FacetGrid mostra círculos concêntricos alinhados, independentemente do género. Será que os gostos nigerianos convergem para um determinado nível de capacidade de dançar neste género?  

✅ Experimente diferentes pontos de dados (energy, loudness, speechiness) e mais géneros musicais, ou géneros diferentes. O que consegue descobrir? Consulte a `df.describe()` tabela para ver a distribuição geral dos pontos de dados.

### Exercício - distribuição dos dados

Estes três géneros são significativamente diferentes na perceção da capacidade de dançar, com base na sua popularidade?

1. Examine a distribuição dos dados dos nossos três géneros principais em termos de popularidade e capacidade de dançar, ao longo dos eixos x e y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    É possível descobrir círculos concêntricos em torno de um ponto geral de convergência, que mostram a distribuição dos pontos.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/pt-PT/distribution.9be11df42356ca95.webp)

1. Crie um gráfico de dispersão:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Um gráfico de dispersão com os mesmos eixos mostra um padrão de convergência semelhante

    ![Facetgrid](../../../../translated_images/pt-PT/facetgrid.9b2e65ce707eba1f.webp)

Em geral, no clustering, pode utilizar gráficos de dispersão para mostrar agrupamentos de dados, pelo que dominar este tipo de visualização é muito útil. Na próxima lição, vamos utilizar estes dados filtrados e aplicar o clustering k-means para descobrir grupos de dados que parecem sobrepor-se de formas interessantes.

---

## 🚀Desafio

Para se preparar para a próxima lição, crie um gráfico sobre os vários algoritmos de clustering que poderá encontrar e utilizar num ambiente de produção. Que tipos de problemas procura resolver o clustering?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Revisão e estudo autónomo

Antes de aplicar algoritmos de clustering, como aprendemos, é boa ideia compreender a natureza do conjunto de dados. Leia mais sobre este tema [aqui](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Este artigo útil](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) explica as diferentes formas como os vários algoritmos de clustering se comportam perante diferentes formatos de dados.

## Trabalho

[Pesquise outras visualizações para clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->