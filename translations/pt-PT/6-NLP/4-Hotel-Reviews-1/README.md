# Análise de sentimentos com avaliações de hotéis — processamento dos dados

Nesta secção, irá utilizar as técnicas das lições anteriores para fazer uma análise exploratória de dados de um grande conjunto de dados. Depois de compreender bem a utilidade das várias colunas, irá aprender: 

- como remover as colunas desnecessárias
- como calcular novos dados com base nas colunas existentes
- como guardar o conjunto de dados resultante para utilizar no desafio final

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introdução

Até agora, aprendeu que os dados de texto são bastante diferentes dos dados numéricos. Se forem textos escritos ou falados por uma pessoa, podem ser analisados para encontrar padrões e frequências, sentimentos e significados. Nesta lição, irá trabalhar com um conjunto de dados real e um desafio real: **[515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** e inclui uma licença [CC0: Domínio Público](https://creativecommons.org/publicdomain/zero/1.0/). Foi recolhido de fontes públicas do Booking.com. O criador do conjunto de dados foi Jiashen Liu.

### Preparação

Vai precisar de:

* capacidade de executar notebooks .ipynb com Python 3
* pandas
* NLTK, [que deve instalar localmente](https://www.nltk.org/install.html)
* o conjunto de dados disponível no Kaggle [515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Tem cerca de 230 MB depois de descomprimido. Transfira-o para a pasta raiz `/data` associada a estas lições de PLN.

## Análise exploratória de dados

Este desafio parte do princípio de que está a criar um bot de recomendação de hotéis com base na análise de sentimentos e nas pontuações das avaliações dos hóspedes. O conjunto de dados que irá utilizar inclui avaliações de 1493 hotéis diferentes em 6 cidades. 

Com Python, um conjunto de dados de avaliações de hotéis e a análise de sentimentos do NLTK, poderia descobrir:

* Quais são as palavras e expressões mais utilizadas nas avaliações?
* As *etiquetas* oficiais que descrevem um hotel estão correlacionadas com as pontuações das avaliações (por exemplo, as avaliações mais negativas de um determinado hotel são de  *Famílias com crianças pequenas* do que de *Viajantes individuais*, o que poderá indicar que é mais adequado a *Viajantes individuais*?)
* As pontuações de sentimentos do NLTK «concordam» com a pontuação numérica dada pelo avaliador do hotel?

#### Conjunto de dados

Vamos explorar o conjunto de dados que transferiu e guardou localmente. Abra o ficheiro num editor como o VS Code ou mesmo no Excel.

Os cabeçalhos do conjunto de dados são os seguintes:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Aqui estão agrupados de uma forma que poderá facilitar a análise: 
##### Colunas do hotel

* `Hotel_Name`, `Hotel_Address`, `lat` (latitude), `lng` (longitude)
  * Com *lat* e *lng* poderia criar um mapa com Python que mostrasse a localização dos hotéis (talvez com cores diferentes para avaliações positivas e negativas)
  * Hotel_Address não nos parece obviamente útil e provavelmente iremos substituí-la por um país, para facilitar a ordenação e a pesquisa

**Colunas de metadados das avaliações dos hotéis**

* `Average_Score`
  * Segundo o criador do conjunto de dados, esta coluna contém a *pontuação média do hotel, calculada com base no comentário mais recente do último ano*. Esta parece ser uma forma invulgar de calcular a pontuação, mas estes são os dados recolhidos, por isso, por agora, podemos aceitá-los tal como estão. 
  
  ✅ Com base nas outras colunas destes dados, consegue pensar noutra forma de calcular a pontuação média?

* `Total_Number_of_Reviews`
  * O número total de avaliações recebidas por este hotel — não é claro (sem escrever algum código) se isto se refere às avaliações presentes no conjunto de dados.
* `Additional_Number_of_Scoring`
  * Isto significa que foi atribuída uma pontuação à avaliação, mas o avaliador não escreveu nenhuma avaliação positiva nem negativa

**Colunas das avaliações**

- `Reviewer_Score`
  - É um valor numérico com, no máximo, uma casa decimal, entre os valores mínimo e máximo de 2,5 e 10
  - Não é explicado por que motivo 2,5 é a pontuação mínima possível
- `Negative_Review`
  - Se o avaliador não tiver escrito nada, este campo terá o valor "**Sem aspetos negativos**"
  - Tenha em atenção que um avaliador pode escrever uma avaliação positiva na coluna de avaliações negativas (por exemplo, «não há nada de mau neste hotel»)
- `Review_Total_Negative_Word_Counts`
  - Uma contagem mais elevada de palavras negativas indica uma pontuação mais baixa (sem verificar o sentimento)
- `Positive_Review`
  - Se o avaliador não tiver escrito nada, este campo terá o valor "**Sem aspetos positivos**"
  - Tenha em atenção que um avaliador pode escrever uma avaliação negativa na coluna de avaliações positivas (por exemplo, «não há mesmo nada de bom neste hotel»)
- `Review_Total_Positive_Word_Counts`
  - Uma contagem mais elevada de palavras positivas indica uma pontuação mais alta (sem verificar o sentimento)
- `Review_Date` e `days_since_review`
  - Poderia aplicar-se a uma avaliação uma medida de atualidade ou desatualização (as avaliações mais antigas poderão ser menos precisas do que as mais recentes, porque a gestão do hotel mudou, foram feitas renovações, foi acrescentada uma piscina, etc.)
- `Tags`
  - São descritores curtos que um avaliador pode selecionar para descrever o tipo de hóspede que era (por exemplo, viajante individual ou família), o tipo de quarto em que ficou, a duração da estadia e a forma como a avaliação foi submetida. 
  - Infelizmente, é problemático utilizar estas etiquetas. Consulte a secção abaixo, que aborda a sua utilidade

**Colunas do avaliador**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Isto poderá ser um fator num modelo de recomendação, por exemplo, se pudesse determinar que os avaliadores mais prolíficos, com centenas de avaliações, tinham maior probabilidade de serem negativos do que positivos. No entanto, o autor de cada avaliação não é identificado por um código único e, por isso, não é possível associá-lo a um conjunto de avaliações. Há 30 avaliadores com 100 ou mais avaliações, mas não é fácil perceber como é que isto pode ajudar o modelo de recomendação.
- `Reviewer_Nationality`
  - Algumas pessoas poderão pensar que certas nacionalidades têm maior probabilidade de fazer uma avaliação positiva ou negativa devido a uma tendência nacional. Tenha cuidado ao incorporar este tipo de opiniões anedóticas nos seus modelos. Estes são estereótipos nacionais (e, por vezes, raciais) , e cada avaliador era um indivíduo que escreveu uma avaliação com base na sua experiência. Esta poderá ter sido influenciada por muitos fatores, como as estadias anteriores em hotéis, a distância percorrida e o temperamento pessoal. É difícil justificar a ideia de que a nacionalidade foi a razão da pontuação de uma avaliação.

##### Exemplos

| Pontuação média | Número total de avaliações | Pontuação do avaliador | Avaliação negativa <br />Avaliação                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Avaliação positiva                 | Etiquetas                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Atualmente, isto não é um hotel, mas sim um estaleiro de obras. Fui aterrorizado desde o início da manhã e durante todo o dia com ruído de construção inaceitável, enquanto descansava após uma longa viagem e trabalhava no quarto. As pessoas trabalharam o dia todo, por exemplo, com martelos pneumáticos nos quartos adjacentes. Pedi para mudar de quarto, mas não havia nenhum quarto silencioso disponível. Para piorar as coisas, cobraram-me em excesso. Fiz o check-out à noite, pois tinha de apanhar um voo muito cedo, e recebi uma fatura correta. Um dia depois, o hotel fez outra cobrança sem o meu consentimento, acima do preço reservado. É um sítio terrível. Não se castigue a si próprio ao reservar aqui | Nada. Sítio terrível. Evite-o | Viagem de negócios Casal Quarto duplo standard Estadia de 2 noites |

Como pode ver, este hóspede não teve uma estadia agradável neste hotel. O hotel tem uma boa pontuação média de 7,8 e 1945 avaliações, mas este avaliador deu-lhe 2,5 e escreveu 115 palavras sobre o quão negativa foi a sua estadia. Se não tivesse escrito nada na coluna Positive_Review Positive_Review, poderia deduzir que não houve nada de positivo, mas, infelizmente, escreveu 7 palavras de aviso. Se contássemos apenas as palavras, em vez do seu significado ou sentimento, poderíamos ter uma ideia distorcida da intenção do avaliador. Curiosamente, a pontuação de 2,5 é confusa, porque, se a estadia naquele hotel foi tão má, por que motivo atribuiu pontos? Ao investigar o conjunto de dados com atenção, verá que a pontuação mínima possível é 2,5, não 0. A pontuação máxima possível é 10.

##### Etiquetas

Como referido acima, à primeira vista, a ideia de utilizar `Tags` para categorizar os dados faz sentido. Infelizmente, estas etiquetas não são padronizadas, o que significa que, num determinado hotel, as opções poderão ser *Quarto individual*, *Quarto twin*, e *Quarto duplo*, mas, no hotel seguinte, poderão ser *Quarto individual deluxe*, *Quarto queen clássico*, e *Quarto king executivo*. Poderão ser a mesma coisa, mas há tantas variações que as opções passam a ser:

1. Tentar alterar todos os termos para um único padrão, o que é muito difícil, porque não é claro qual seria o processo de conversão em cada caso (por exemplo, *quarto individual clássico* corresponde a *quarto individual* mas *Quarto queen superior com vista para o jardim interior ou para a cidade* é muito mais difícil de associar)

1. Podemos recorrer a uma abordagem de PLN e medir a frequência de determinados termos, como *Viajante individual*, *Viajante em negócios*, ou *Família com crianças pequenas* à medida que se aplicam a cada hotel, e incluir isso na recomendação  

As etiquetas são normalmente (mas nem sempre) um único campo que contém uma lista de 5 a 6 valores separados por vírgulas, correspondentes a *Tipo de viagem*, *Tipo de hóspedes*, *Tipo de quarto*, *Número de noites*, e *Tipo de dispositivo utilizado para submeter a avaliação*. No entanto, como alguns avaliadores não preenchem todos os campos (podem deixar um deles em branco), os valores nem sempre estão pela mesma ordem.

Por exemplo, considere *Tipo de grupo*. Há 1025 possibilidades únicas neste campo na coluna `Tags` e, infelizmente, só algumas delas se referem a um grupo (algumas referem-se ao tipo de quarto, etc.). Se filtrar apenas as que mencionam família, os resultados incluem muitos resultados do tipo *Quarto familiar* . Se incluir o termo *com*, isto é, contar os valores *Família com* , os resultados são melhores: mais de 80 000 dos 515 000 resultados contêm a expressão «Família com crianças pequenas» ou «Família com crianças mais velhas».

Isto significa que a coluna de etiquetas não é totalmente inútil para nós, mas será necessário algum trabalho para a tornar útil.

##### Pontuação média do hotel

Há várias peculiaridades ou discrepâncias no conjunto de dados que não consigo explicar, mas que são aqui ilustradas para que esteja a par delas ao criar os seus modelos. Se conseguir perceber o que se passa, diga-nos na secção de discussão!

O conjunto de dados tem as seguintes colunas relativas à pontuação média e ao número de avaliações: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

O hotel com mais avaliações neste conjunto de dados é o *Britannia International Hotel Canary Wharf* com 4789 avaliações de um total de 515 000. Mas, se observarmos o valor de `Total_Number_of_Reviews` , este hotel tem 9086. Poderá deduzir que há muitas mais pontuações sem avaliações, por isso talvez devêssemos adicionar o valor da coluna `Additional_Number_of_Scoring` . Esse valor é 2682 e, somado a 4789, dá 7471, ainda 1615 abaixo do `Total_Number_of_Reviews`. 

Se observar as colunas `Average_Score` , poderá deduzir que se trata da média das avaliações presentes no conjunto de dados, mas a descrição no Kaggle é "*Pontuação média do hotel, calculada com base no comentário mais recente do último ano*". Isto não parece muito útil, mas podemos calcular a nossa própria média com base nas pontuações das avaliações do conjunto de dados. Usando o mesmo hotel como exemplo, a pontuação média do hotel é apresentada como 7,1, mas a pontuação calculada (pontuação média dos avaliadores *no* conjunto de dados) é 6,8. É um valor próximo, mas não é igual, e só podemos supor que as pontuações dadas nas avaliações `Additional_Number_of_Scoring` aumentaram a média para 7,1. Infelizmente, sem forma de testar ou provar essa afirmação, é difícil utilizar ou confiar `Average_Score`, `Additional_Number_of_Scoring` e `Total_Number_of_Reviews` quando se baseiam em dados que não temos, ou se referem a esses dados.

Para complicar ainda mais as coisas, o hotel com o segundo maior número de avaliações tem uma pontuação média calculada de 8,12 e, no conjunto de dados, `Average_Score` é 8,1. Esta pontuação correta é uma coincidência ou o primeiro hotel apresenta uma discrepância? 

Considerando a possibilidade de estes hotéis serem casos atípicos e de talvez a maioria dos valores coincidir (mas alguns não coincidirem por algum motivo) vamos escrever um pequeno programa a seguir para explorar os valores do conjunto de dados e determinar a forma correta de os utilizar (ou de não os utilizar) .

> 🚨 Uma nota de cautela
>
> Ao trabalhar com este conjunto de dados, irá escrever código que calcula algo a partir do texto sem ter de ler ou analisar o próprio texto. Esta é a essência do PLN: interpretar o significado ou o sentimento sem precisar de recorrer a uma pessoa. No entanto, é possível que leia algumas das críticas negativas. Recomendo que não o faça, porque não é necessário. Algumas são críticas negativas disparatadas ou irrelevantes sobre hotéis, como «O tempo não esteve grande coisa», algo que está fora do controlo do hotel ou, na verdade, de qualquer pessoa. Mas algumas críticas também têm um lado sombrio. Por vezes, as críticas negativas são racistas, sexistas ou discriminatórias em relação à idade. É lamentável, mas expectável num conjunto de dados recolhido de um site público. Alguns autores deixam críticas que poderá considerar de mau gosto, desconfortáveis ou perturbadoras. É preferível deixar que o código avalie o sentimento a lê-las e ficar perturbado. Dito isto, são uma minoria os que escrevem estas coisas, mas existem. 

## Exercício - Exploração de dados
### Carregar os dados

Já chega de examinar visualmente os dados; agora vai escrever algum código e obter algumas respostas! Esta secção utiliza a biblioteca pandas. A sua primeira tarefa é garantir que consegue carregar e ler os dados CSV. A biblioteca pandas tem um carregador de CSV rápido e o resultado é colocado num DataFrame, tal como nas lições anteriores. O CSV que vamos carregar tem mais de meio milhão de linhas, mas apenas 17 colunas. O pandas oferece muitas formas poderosas de interagir com um DataFrame, incluindo a possibilidade de realizar operações em todas as linhas. 

A partir daqui, nesta lição, haverá excertos de código, algumas explicações sobre o código e uma discussão sobre o significado dos resultados. Utilize o _notebook.ipynb_ incluído para o seu código.

Vamos começar por carregar o ficheiro de dados que irá utilizar:

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

Agora que os dados estão carregados, podemos realizar algumas operações. Mantenha este código no início do seu programa para a próxima parte.

## Explorar os dados

Neste caso, os dados já estão *limpos*, ou seja, estão prontos a utilizar e não contêm caracteres noutras línguas que possam confundir algoritmos que esperam apenas caracteres ingleses. 

✅ Poderá ter de trabalhar com dados que precisem de algum processamento inicial para serem formatados antes de aplicar técnicas de PLN, mas não desta vez. Se tivesse de o fazer, como lidaria com caracteres não ingleses?

Dedique algum tempo a garantir que, depois de os dados serem carregados, consegue explorá-los com código. É muito fácil querer concentrar-se nas `Negative_Review` e `Positive_Review` colunas. Estas contêm texto natural para os seus algoritmos de PLN processarem. Mas espere! Antes de avançar para o PLN e a análise de sentimento, deve seguir o código abaixo para verificar se os valores fornecidos no conjunto de dados correspondem aos valores que calcula com pandas.

## Operações com DataFrames

A primeira tarefa desta lição é verificar se as seguintes afirmações são corretas, escrevendo código que examine o DataFrame (sem o alterar).

> Tal como acontece com muitas tarefas de programação, existem várias formas de o fazer, mas é aconselhável escolher a forma mais simples e fácil possível, especialmente se for mais fácil de compreender quando voltar a este código no futuro. No caso dos DataFrames, existe uma API abrangente que muitas vezes inclui uma forma eficiente de fazer o que pretende.

Considere as seguintes perguntas como tarefas de programação e tente respondê-las sem consultar a solução. 

1. Apresente a *forma* do DataFrame que acabou de carregar (a forma corresponde ao número de linhas e colunas)
2. Calcule a frequência das nacionalidades dos autores das críticas:
   1. Quantos valores distintos existem na coluna `Reviewer_Nationality` e quais são?
   2. Qual é a nacionalidade de autor de críticas mais comum no conjunto de dados (apresente o país e o número de críticas)?
   3. Quais são as 10 nacionalidades seguintes mais frequentes e qual é a respetiva frequência?
3. Qual foi o hotel com mais críticas para cada uma das 10 nacionalidades de autores de críticas mais comuns?
4. Quantas críticas existem por hotel (frequência de críticas por hotel) no conjunto de dados?
5. Embora exista uma coluna `Average_Score` para cada hotel no conjunto de dados, também pode calcular uma pontuação média (calculando a média de todas as pontuações atribuídas pelos autores das críticas a cada hotel no conjunto de dados). Adicione uma nova coluna ao seu DataFrame com o cabeçalho `Calc_Average_Score` que contenha essa média calculada. 
6. Há hotéis com a mesma (arredondada a 1 casa decimal) `Average_Score` e `Calc_Average_Score`?
   1. Experimente escrever uma função Python que aceite uma Series (linha) como argumento e compare os valores, apresentando uma mensagem quando estes não forem iguais. Depois, utilize o método `.apply()` para processar todas as linhas com a função.
7. Calcule e apresente o número de linhas cuja coluna `Negative_Review` tem o valor «No Negative» 
8. Calcule e apresente o número de linhas cuja coluna `Positive_Review` tem o valor «No Positive»
9. Calcule e apresente o número de linhas cuja coluna `Positive_Review` tem o valor «No Positive» **e** `Negative_Review` tem o valor «No Negative»
### Respostas com código

1. Apresente a *forma* do DataFrame que acabou de carregar (a forma corresponde ao número de linhas e colunas)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Calcule a frequência das nacionalidades dos autores das críticas:

   1. Quantos valores distintos existem na coluna `Reviewer_Nationality` e quais são?
   2. Qual é a nacionalidade de autor de críticas mais comum no conjunto de dados (apresente o país e o número de críticas)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. Quais são as 10 nacionalidades seguintes mais frequentes e qual é a respetiva frequência?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. Qual foi o hotel com mais críticas para cada uma das 10 nacionalidades de autores de críticas mais comuns?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. Quantas críticas existem por hotel (frequência de críticas por hotel) no conjunto de dados?

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   Poderá reparar que o número de críticas *contabilizadas no conjunto de dados* não corresponde ao valor em `Total_Number_of_Reviews`. Não é claro se este valor do conjunto de dados representa o número total de críticas do hotel, das quais nem todas foram recolhidas, ou se resulta de algum outro cálculo. `Total_Number_of_Reviews` não é utilizada no modelo devido a esta incerteza.

5. Embora exista uma coluna `Average_Score` para cada hotel no conjunto de dados, também pode calcular uma pontuação média (calculando a média de todas as pontuações atribuídas pelos autores das críticas a cada hotel no conjunto de dados). Adicione uma nova coluna ao seu DataFrame com o cabeçalho `Calc_Average_Score` que contenha essa média calculada. Apresente as colunas `Hotel_Name`, `Average_Score`, e `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   Também poderá perguntar-se sobre o valor `Average_Score` e por que motivo, por vezes, difere da pontuação média calculada. Como não podemos saber por que motivo alguns valores coincidem, mas outros apresentam uma diferença, neste caso, o mais seguro é utilizar as pontuações das críticas de que dispomos para calcularmos nós próprios a média. Ainda assim, as diferenças são geralmente muito pequenas. Seguem-se os hotéis com os maiores desvios entre a média do conjunto de dados e a média calculada:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   Como apenas um hotel apresenta uma diferença de pontuação superior a 1, provavelmente podemos ignorar a diferença e utilizar a pontuação média calculada.

6. Calcule e apresente o número de linhas cuja coluna `Negative_Review` tem o valor «No Negative» 

7. Calcule e apresente o número de linhas cuja coluna `Positive_Review` tem o valor «No Positive»

8. Calcule e apresente o número de linhas cuja coluna `Positive_Review` tem o valor «No Positive» **e** `Negative_Review` tem o valor «No Negative»

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## Outra forma

Outra forma de contar elementos sem lambdas é utilizar sum para contar as linhas:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   Poderá ter reparado que há 127 linhas com os valores «No Negative» e «No Positive» nas colunas `Negative_Review` e `Positive_Review` respetivamente. Isto significa que o autor atribuiu ao hotel uma pontuação numérica, mas não escreveu uma crítica positiva nem negativa. Felizmente, trata-se de poucas linhas (127 em 515738, ou 0,02%), pelo que provavelmente não irá distorcer o nosso modelo nem os resultados numa direção específica. Ainda assim, talvez não esperasse que um conjunto de dados de críticas contivesse linhas sem críticas, por isso vale a pena explorar os dados para encontrar casos como este.

Agora que explorou o conjunto de dados, na próxima lição irá filtrar os dados e adicionar alguma análise de sentimento.

---
## 🚀Desafio

Esta lição demonstra, tal como vimos nas lições anteriores, como é fundamental compreender os dados e as suas particularidades antes de realizar operações sobre eles. Os dados baseados em texto, em particular, exigem uma análise cuidadosa. Explore vários conjuntos de dados com muito texto e veja se consegue descobrir aspetos que possam introduzir enviesamento ou distorcer o sentimento de um modelo. 

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Revisão e estudo autónomo

Faça [este percurso de aprendizagem sobre PLN](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) para descobrir ferramentas que pode experimentar ao criar modelos com muito texto e fala.

## Trabalho 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->