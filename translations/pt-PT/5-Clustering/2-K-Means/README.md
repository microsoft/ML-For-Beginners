# Agrupamento K-Means

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Nesta lição, vais aprender a criar agrupamentos com o Scikit-learn e o conjunto de dados sobre música nigeriana que importaste anteriormente. Vamos abordar os conceitos básicos do K-Means para agrupamento. Tem em conta que, como aprendeste na lição anterior, existem muitas formas de trabalhar com agrupamentos e o método que utilizas depende dos teus dados. Vamos experimentar o K-Means, por ser a técnica de agrupamento mais comum. Vamos começar!

Termos que vais aprender:

- Pontuação de silhueta
- Método do cotovelo
- Inércia
- Variância

## Introdução

[Agrupamento K-Means](https://wikipedia.org/wiki/K-means_clustering) é um método derivado da área do processamento de sinais. É utilizado para dividir e agrupar conjuntos de dados em «k» agrupamentos através de uma série de observações. Cada observação serve para agrupar um determinado ponto de dados com a média mais próxima, ou seja, o ponto central de um agrupamento.

Os agrupamentos podem ser visualizados como [diagramas de Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), que incluem um ponto (ou «semente») e a região correspondente. 

![diagrama de Voronoi](../../../../translated_images/pt-PT/voronoi.1dc1613fb0439b95.webp)

> infografia de [Jen Looper](https://twitter.com/jenlooper)

O processo de agrupamento K-Means [executa-se em três etapas](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. O algoritmo seleciona k pontos centrais através de uma amostragem do conjunto de dados. Depois, repete o seguinte processo:
    1. Atribui cada amostra ao centroide mais próximo.
    2. Cria novos centroides calculando a média de todas as amostras atribuídas aos centroides anteriores.
    3. Em seguida, calcula a diferença entre os centroides novos e os antigos e repete o processo até que os centroides se estabilizem.

Uma desvantagem do K-Means é que tens de definir «k», ou seja, o número de centroides. Felizmente, o «método do cotovelo» ajuda a estimar um bom valor inicial para «k». Vais experimentá-lo dentro de instantes.

## Pré-requisitos

Nesta lição, vais trabalhar no ficheiro [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) que inclui a importação dos dados e a limpeza preliminar que fizeste na lição anterior.

## Exercício — preparação

Começa por voltar a analisar os dados das músicas.

1. Cria um diagrama de caixa, chamando `boxplot()` para cada coluna:

    ```python
    plt.figure(figsize=(20,20), dpi=200)
    
    plt.subplot(4,3,1)
    sns.boxplot(x = 'popularity', data = df)
    
    plt.subplot(4,3,2)
    sns.boxplot(x = 'acousticness', data = df)
    
    plt.subplot(4,3,3)
    sns.boxplot(x = 'energy', data = df)
    
    plt.subplot(4,3,4)
    sns.boxplot(x = 'instrumentalness', data = df)
    
    plt.subplot(4,3,5)
    sns.boxplot(x = 'liveness', data = df)
    
    plt.subplot(4,3,6)
    sns.boxplot(x = 'loudness', data = df)
    
    plt.subplot(4,3,7)
    sns.boxplot(x = 'speechiness', data = df)
    
    plt.subplot(4,3,8)
    sns.boxplot(x = 'tempo', data = df)
    
    plt.subplot(4,3,9)
    sns.boxplot(x = 'time_signature', data = df)
    
    plt.subplot(4,3,10)
    sns.boxplot(x = 'danceability', data = df)
    
    plt.subplot(4,3,11)
    sns.boxplot(x = 'length', data = df)
    
    plt.subplot(4,3,12)
    sns.boxplot(x = 'release_date', data = df)
    ```

    Estes dados são um pouco ruidosos: ao observar cada coluna num diagrama de caixa, consegues ver os valores atípicos.

    ![outliers](../../../../translated_images/pt-PT/boxplots.8228c29dabd0f292.webp)

Poderias percorrer o conjunto de dados e remover estes valores atípicos, mas isso reduziria bastante a quantidade de dados.

1. Por agora, escolhe as colunas que vais utilizar no exercício de agrupamento. Escolhe colunas com intervalos semelhantes e codifica a `artist_top_genre` coluna como dados numéricos:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Agora tens de escolher quantos agrupamentos pretendes obter. Sabes que definimos 3 géneros musicais a partir do conjunto de dados, por isso vamos experimentar 3:

    ```python
    from sklearn.cluster import KMeans
    
    nclusters = 3 
    seed = 0
    
    km = KMeans(n_clusters=nclusters, random_state=seed)
    km.fit(X)
    
    # Predict the cluster for each data point
    
    y_cluster_kmeans = km.predict(X)
    y_cluster_kmeans
    ```

Vais ver uma matriz impressa com os agrupamentos previstos (0, 1 ou 2) para cada linha do dataframe.

1. Utiliza esta matriz para calcular uma «pontuação de silhueta»:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Pontuação de silhueta

Procura uma pontuação de silhueta próxima de 1. Esta pontuação varia entre -1 e 1; se for 1, o agrupamento é denso e está bem separado dos outros agrupamentos. Um valor próximo de 0 representa agrupamentos sobrepostos, com amostras muito próximas do limite de decisão dos agrupamentos vizinhos. [(Fonte)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

A nossa pontuação é **.53**, por isso, está mesmo a meio. Isto indica que os nossos dados não são particularmente adequados a este tipo de agrupamento, mas vamos continuar.

### Exercício — criar um modelo

1. Importa `KMeans` e inicia o processo de agrupamento.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Há aqui algumas partes que merecem uma explicação.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Método do cotovelo

Anteriormente, deduziste que, por teres escolhido 3 géneros musicais, devias escolher 3 agrupamentos. Mas será mesmo assim?

1. Utiliza o «método do cotovelo» para confirmar.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Utiliza a `wcss` variável que criaste na etapa anterior para gerar um gráfico que mostre onde está a «curva» do cotovelo, que indica o número ideal de agrupamentos. Talvez **seja** 3!

    ![elbow method](../../../../translated_images/pt-PT/elbow.72676169eed744ff.webp)

## 3!

1. Experimenta novamente o processo, desta vez definindo três agrupamentos, e apresenta-os num gráfico de dispersão:

    ```python
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters = 3)
    kmeans.fit(X)
    labels = kmeans.predict(X)
    plt.scatter(df['popularity'],df['danceability'],c = labels)
    plt.xlabel('popularity')
    plt.ylabel('danceability')
    plt.show()
    ```

1. Verifica a precisão do modelo:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    A precisão deste modelo não é muito boa, e a forma dos agrupamentos dá-te uma pista sobre o motivo. 

    ![clusters](../../../../translated_images/pt-PT/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/pt-PT/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Variância

A variância é definida como «a média dos quadrados das diferenças em relação à média» [(Fonte)](https://www.mathsisfun.com/data/standard-deviation.html). No contexto deste problema de agrupamento, refere-se a dados cujos valores tendem a afastar-se demasiado da média do conjunto de dados. 

✅ Este é um ótimo momento para pensar em todas as formas de corrigir este problema. Ajustar um pouco mais os dados? Utilizar colunas diferentes? Utilizar outro algoritmo? Sugestão: experimenta [escalar os teus dados](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) para os normalizar e testar outras colunas.

> Experimenta esta «[calculadora de variância](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)» para compreenderes um pouco melhor o conceito.

---

## 🚀Desafio

Dedica algum tempo a explorar este notebook e a ajustar os parâmetros. Consegues melhorar a precisão do modelo limpando melhor os dados (por exemplo, removendo valores atípicos)? Podes utilizar pesos para atribuir maior importância a determinadas amostras de dados. Que mais podes fazer para criar melhores agrupamentos?

Sugestão: experimenta escalar os teus dados. O notebook contém código comentado que aplica uma escala padrão, para aproximar os intervalos das colunas de dados. Vais notar que, embora a pontuação de silhueta diminua, a «curva» no gráfico do cotovelo fica mais suave. Isto acontece porque, ao deixar os dados sem escala, os dados com menor variância acabam por ter mais peso. Lê mais sobre este problema [aqui](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Revisão e estudo autónomo

Experimenta um simulador de K-Means [como este](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Podes utilizar esta ferramenta para visualizar pontos de dados de amostra e determinar os respetivos centroides. Podes editar a aleatoriedade dos dados, o número de agrupamentos e o número de centroides. Isto ajuda-te a perceber como os dados podem ser agrupados?

Além disso, consulta [este guia sobre K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) de Stanford.

## Trabalho

[Experimenta diferentes métodos de agrupamento](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->