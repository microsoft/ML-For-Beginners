# Introdução ao agrupamento

O agrupamento é um tipo de [aprendizado não supervisionado](https://wikipedia.org/wiki/Unsupervised_learning) que pressupõe que um conjunto de dados não tenha rótulos ou que suas entradas não estejam associadas a resultados predefinidos. Ele usa vários algoritmos para examinar dados sem rótulos e agrupá-los de acordo com os padrões identificados nos dados. 

[![No One Like You, do PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Clique na imagem acima para assistir a um vídeo. Enquanto estuda aprendizado de máquina com agrupamento, curta algumas faixas de dancehall nigeriano — esta é uma música muito bem avaliada, lançada em 2014 pelo PSquare.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Introdução

[O agrupamento](https://doi.org/10.1007/978-0-387-30164-8_124) é muito útil para explorar dados. Vamos ver se ele pode ajudar a descobrir tendências e padrões no modo como o público nigeriano consome música.

✅ Reserve um minuto para pensar nos usos do agrupamento. Na vida real, fazemos agrupamentos sempre que temos uma pilha de roupas para lavar e precisamos separar as roupas dos membros da família 🧦👕👖🩲. Na ciência de dados, fazemos agrupamentos ao tentar analisar as preferências de um usuário ou determinar as características de qualquer conjunto de dados sem rótulos. De certa forma, o agrupamento ajuda a dar sentido ao caos, como uma gaveta de meias.

[![Introdução ao aprendizado de máquina](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Clique na imagem acima para assistir a um vídeo: John Guttag, do MIT, apresenta o agrupamento

Em um contexto profissional, o agrupamento pode ser usado para determinar, por exemplo, a segmentação de mercado ou quais faixas etárias compram quais produtos. Outro uso seria a detecção de anomalias, talvez para detectar fraudes em um conjunto de dados de transações com cartão de crédito. Ou você pode usar o agrupamento para identificar tumores em um lote de exames médicos. 

✅ Pense por um minuto em como você pode ter encontrado o agrupamento “na prática”, em um contexto bancário, de comércio eletrônico ou empresarial.

> 🎓 Curiosamente, a análise de agrupamentos surgiu nos campos da Antropologia e da Psicologia, na década de 1930. Você consegue imaginar como ela poderia ter sido usada?

Outra possibilidade é usá-lo para agrupar resultados de pesquisa — por links de compras, imagens ou avaliações, por exemplo. O agrupamento é útil quando você tem um conjunto de dados grande que deseja reduzir e no qual quer fazer uma análise mais detalhada. Assim, essa técnica pode ser usada para aprender sobre os dados antes de criar outros modelos.

✅ Depois que seus dados estiverem organizados em grupos, atribua um ID de grupo a cada um. Essa técnica pode ser útil para preservar a privacidade de um conjunto de dados: você pode se referir a um ponto de dados pelo ID do grupo, em vez de usar dados de identificação mais reveladores. Você consegue pensar em outros motivos para se referir a um ID de grupo, em vez de a outros elementos do grupo, para identificá-lo?

Aprofunde seus conhecimentos sobre técnicas de agrupamento neste [módulo de aprendizagem](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Primeiros passos com agrupamento

[O Scikit-learn oferece uma grande variedade](https://scikit-learn.org/stable/modules/clustering.html) de métodos para realizar agrupamentos. O tipo escolhido dependerá do seu caso de uso. Segundo a documentação, cada método tem vários benefícios. Veja uma tabela simplificada dos métodos compatíveis com o Scikit-learn e seus casos de uso apropriados:

| Nome do método                  | Caso de uso                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | uso geral, indutivo                                             |
| Propagação de afinidade         | muitos grupos desiguais, indutivo                                       |
| Mean-shift                   | muitos grupos desiguais, indutivo                                       |
| Agrupamento espectral          | poucos grupos iguais, transdutivo                                       |
| Agrupamento hierárquico de Ward | muitos grupos com restrições, transdutivo                               |
| Agrupamento aglomerativo     | muitos grupos com restrições, distâncias não euclidianas, transdutivo               |
| DBSCAN                       | geometria não plana, grupos desiguais, transdutivo                       |
| OPTICS                       | geometria não plana, grupos desiguais com densidade variável, transdutivo |
| Misturas gaussianas            | geometria plana, indutivo                                               |
| BIRCH                        | conjunto de dados grande com valores atípicos, indutivo                                 |

> 🎓 A maneira como criamos grupos tem muito a ver com a forma como reunimos os pontos de dados. Vamos entender alguns termos:
>
> 🎓 [“Transdutivo” vs. “indutivo”](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> A inferência transdutiva é derivada de exemplos de treinamento observados que correspondem a exemplos de teste específicos. A inferência indutiva é derivada de exemplos de treinamento que levam a regras gerais, aplicadas somente depois aos exemplos de teste. 
> 
> Um exemplo: imagine que você tenha um conjunto de dados com rótulos apenas parciais. Alguns itens são “discos de vinil”, outros são “CDs” e alguns estão em branco. Sua tarefa é atribuir rótulos aos itens em branco. Se escolher uma abordagem indutiva, você treinará um modelo para identificar “discos de vinil” e “CDs” e aplicará esses rótulos aos dados sem rótulos. Essa abordagem terá dificuldade para classificar itens que na verdade são “fitas cassete”. Já uma abordagem transdutiva lida melhor com esses dados desconhecidos, pois agrupa itens semelhantes e depois atribui um rótulo a cada grupo. Nesse caso, os grupos poderiam representar “objetos musicais redondos” e “objetos musicais quadrados”. 
> 
> 🎓 [Geometria “não plana” vs. “plana”](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Derivada da terminologia matemática, a distinção entre geometria não plana e plana se refere à medição de distâncias entre pontos por métodos “planos” ([euclidianos](https://wikipedia.org/wiki/Euclidean_geometry)) ou “não planos” (não euclidianos) de geometria. 
>
>“Plana”, nesse contexto, refere-se à geometria euclidiana (cujas partes são ensinadas como geometria “plana”), e não plana refere-se à geometria não euclidiana. O que a geometria tem a ver com aprendizado de máquina? Como os dois campos têm raízes na matemática, deve haver uma maneira comum de medir distâncias entre pontos em grupos. Isso pode ser feito de forma “plana” ou “não plana”, dependendo da natureza dos dados. [As distâncias euclidianas](https://wikipedia.org/wiki/Euclidean_distance) são medidas pelo comprimento do segmento de reta entre dois pontos. [As distâncias não euclidianas](https://wikipedia.org/wiki/Non-Euclidean_geometry) são medidas ao longo de uma curva. Se, ao visualizar seus dados, parecer que eles não estão em um plano, talvez seja necessário usar um algoritmo especializado para lidar com eles.
>
![Infográfico sobre geometria plana e não plana](../../../../translated_images/pt-BR/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infográfico de [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [“Distâncias”](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Os grupos são definidos por sua matriz de distâncias, ou seja, pelas distâncias entre os pontos. Essa distância pode ser medida de algumas maneiras. Os grupos euclidianos são definidos pela média dos valores dos pontos e contêm um “centroide”, ou ponto central. Assim, as distâncias são medidas até esse centroide. As distâncias não euclidianas referem-se a “clustroides”, os pontos mais próximos dos demais pontos. Os clustroides, por sua vez, podem ser definidos de várias maneiras.
> 
> 🎓 [“Com restrições”](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [O agrupamento com restrições](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) introduz o aprendizado “semissupervisionado” nesse método não supervisionado. As relações entre os pontos são marcadas como “não podem ser vinculados” ou “devem ser vinculados”, impondo algumas regras ao conjunto de dados.
>
>Um exemplo: se um algoritmo for aplicado livremente a um lote de dados sem rótulos ou com rótulos parciais, os grupos produzidos podem ser de baixa qualidade. No exemplo acima, os grupos poderiam reunir “objetos musicais redondos”, “objetos musicais quadrados”, “objetos triangulares” e “biscoitos”. Se forem definidas algumas restrições ou regras a seguir (“o item precisa ser feito de plástico”, “o item precisa ser capaz de produzir música”) isso pode ajudar a “restringir” o algoritmo para que ele faça escolhas melhores.
> 
> 🎓 “Densidade”
> 
> Dados com “ruído” são considerados “densos”. Ao examinar as distâncias entre os pontos de cada grupo, pode-se constatar que eles têm densidades variadas, ou são mais ou menos “aglomerados”. Por isso, esses dados precisam ser analisados com o método de agrupamento apropriado. [Este artigo](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) demonstra a diferença entre usar os algoritmos de agrupamento K-Means e HDBSCAN para explorar um conjunto de dados ruidoso com densidades desiguais entre os grupos.

## Algoritmos de agrupamento

Existem mais de 100 algoritmos de agrupamento, e seu uso depende da natureza dos dados disponíveis. Vamos falar sobre alguns dos principais:

- **Agrupamento hierárquico**. Quando um objeto é classificado pela proximidade a outro objeto próximo, em vez de a um objeto mais distante, os grupos são formados com base nas distâncias entre seus membros e os outros objetos. O agrupamento aglomerativo do Scikit-learn é hierárquico.

   ![Infográfico sobre agrupamento hierárquico](../../../../translated_images/pt-BR/hierarchical.bf59403aa43c8c47.webp)
   > Infográfico de [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Agrupamento por centroide**. Esse algoritmo popular exige que se escolha “k”, ou seja, o número de grupos a formar. Em seguida, o algoritmo determina o ponto central de um grupo e reúne os dados em torno desse ponto. [O agrupamento K-means](https://wikipedia.org/wiki/K-means_clustering) é uma versão popular do agrupamento por centroide. O centro é determinado pela média mais próxima — daí o nome. A distância quadrática do grupo é minimizada.

   ![Infográfico sobre agrupamento por centroide](../../../../translated_images/pt-BR/centroid.097fde836cf6c918.webp)
   > Infográfico de [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Agrupamento baseado em distribuição**. Com base em modelagem estatística, o agrupamento baseado em distribuição determina a probabilidade de um ponto de dados pertencer a um grupo e o atribui de acordo com essa probabilidade. Os métodos de mistura gaussiana pertencem a esse tipo.

- **Agrupamento baseado em densidade**. Os pontos de dados são atribuídos a grupos com base em sua densidade, ou seja, em como se agrupam uns em torno dos outros. Pontos de dados distantes do grupo são considerados valores atípicos ou ruído. DBSCAN, Mean-shift e OPTICS pertencem a esse tipo de agrupamento.

- **Agrupamento baseado em grade**. Para conjuntos de dados multidimensionais, cria-se uma grade e os dados são distribuídos pelas células da grade, formando assim os grupos.

## Exercício — agrupe seus dados

O agrupamento se beneficia muito de uma visualização adequada. Então, vamos começar visualizando nossos dados musicais. Este exercício nos ajudará a decidir quais métodos de agrupamento são mais adequados à natureza desses dados.

1. Abra o [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) arquivo nesta pasta.

1. Importe o `Seaborn` pacote para visualizar dados de forma eficiente.

    ```python
    !pip install seaborn
    ```

1. Acrescente os dados das músicas de [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Carregue em um dataframe alguns dados sobre as músicas. Prepare-se para explorar esses dados importando as bibliotecas e exibindo os dados:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Confira as primeiras linhas dos dados:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Obtenha algumas informações sobre o dataframe chamando `info()`:

    ```python
    df.info()
    ```

   A saída será semelhante a esta:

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

1. Confira se há valores nulos chamando `isnull()` e verificando se a soma é 0:

    ```python
    df.isnull().sum()
    ```

    Tudo certo:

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

    |       | release_date | comprimento      | popularidade | dançabilidade | acústica | energia   | instrumentalidade | vivacidade | intensidade sonora  | conteúdo de fala | andamento      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | contagem | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | média  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | desvio padrão   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | mínimo   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | máximo   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Se estamos trabalhando com clustering, um método não supervisionado que não exige dados rotulados, por que estamos exibindo estes dados com rótulos? Na fase de exploração dos dados, eles são úteis, mas não são necessários para que os algoritmos de clustering funcionem. Você poderia simplesmente remover os cabeçalhos das colunas e se referir aos dados pelo número da coluna. 

Observe os valores gerais dos dados. Note que a popularidade pode ser '0', o que indica músicas sem classificação. Vamos removê-las em breve.

1. Use um gráfico de barras para descobrir os gêneros mais populares:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![mais populares](../../../../translated_images/pt-BR/popular.9c48d84b3386705f.webp)

✅ Se quiser ver mais valores entre os principais, altere o `[:5]` para um valor maior ou remova-o para ver todos.

Observe que, quando o gênero principal aparece como 'Missing', isso significa que o Spotify não o classificou. Então, vamos removê-lo.

1. Remova os dados ausentes filtrando-os

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Agora confira novamente os gêneros:

    ![most popular](../../../../translated_images/pt-BR/all-genres.1d56ef06cefbfcd6.webp)

1. De longe, os três principais gêneros dominam este conjunto de dados. Vamos nos concentrar em `afro dancehall`, `afropop`e `nigerian pop`e também filtrar o conjunto de dados para remover tudo o que tiver valor de popularidade igual a 0 (ou seja, não recebeu uma classificação de popularidade no conjunto de dados e pode ser considerado ruído para os nossos propósitos):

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

    ![correlações](../../../../translated_images/pt-BR/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Há alguma convergência neste conjunto de dados entre a popularidade percebida de uma música e sua dançabilidade? Um FacetGrid mostra círculos concêntricos alinhados, independentemente do gênero. Será que as preferências nigerianas convergem para um determinado nível de dançabilidade nesse gênero?  

✅ Experimente diferentes pontos de dados (energia, intensidade sonora, conteúdo de fala) e outros ou diferentes gêneros musicais. O que você consegue descobrir? Consulte a `df.describe()` tabela para ver a distribuição geral dos pontos de dados.

### Exercício - distribuição dos dados

Esses três gêneros são significativamente diferentes quanto à percepção de sua dançabilidade, com base na popularidade?

1. Examine a distribuição de popularidade e dançabilidade dos dados dos nossos três principais gêneros, considerando determinados eixos x e y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Você pode identificar círculos concêntricos em torno de um ponto geral de convergência, que mostram a distribuição dos pontos.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/pt-BR/distribution.9be11df42356ca95.webp)

1. Crie um gráfico de dispersão:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Um gráfico de dispersão com os mesmos eixos mostra um padrão de convergência semelhante

    ![Facetgrid](../../../../translated_images/pt-BR/facetgrid.9b2e65ce707eba1f.webp)

Em geral, no clustering, você pode usar gráficos de dispersão para mostrar grupos de dados; por isso, dominar esse tipo de visualização é muito útil. Na próxima lição, usaremos esses dados filtrados e o clustering k-means para descobrir grupos que parecem se sobrepor de maneiras interessantes.

---

## 🚀Desafio

Para se preparar para a próxima lição, crie um gráfico sobre os vários algoritmos de clustering que você poderá encontrar e usar em um ambiente de produção. Que tipos de problemas o clustering busca resolver?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Revisão e estudo individual

Como aprendemos, antes de aplicar algoritmos de clustering, é uma boa ideia entender a natureza do seu conjunto de dados. Leia mais sobre esse tema [aqui](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Este artigo útil](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) apresenta diferentes maneiras como vários algoritmos de clustering se comportam diante de diferentes formatos de dados.

## Tarefa

[Pesquise outras visualizações para clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->