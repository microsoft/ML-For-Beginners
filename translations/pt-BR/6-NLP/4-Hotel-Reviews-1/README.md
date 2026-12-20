# Análise de sentimento de avaliações de hotéis — processamento dos dados

Nesta seção, você usará as técnicas das aulas anteriores para fazer uma análise exploratória de dados de um grande conjunto de dados. Depois de entender bem a utilidade das várias colunas, você aprenderá: 

- como remover as colunas desnecessárias
- como calcular novos dados com base nas colunas existentes
- como salvar o conjunto de dados resultante para usá-lo no desafio final

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introdução

Até agora, você aprendeu que dados de texto são bem diferentes de dados numéricos. Se o texto foi escrito ou falado por uma pessoa, ele pode ser analisado para encontrar padrões e frequências, sentimento e significado. Nesta aula, você conhecerá um conjunto de dados real com um desafio real: **[Dados de 515 mil avaliações de hotéis na Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** e inclui uma licença [CC0: Domínio Público](https://creativecommons.org/publicdomain/zero/1.0/). Os dados foram extraídos de fontes públicas do Booking.com. O criador do conjunto de dados foi Jiashen Liu.

### Preparação

Você precisará de:

* Capacidade de executar notebooks .ipynb com Python 3
* pandas
* NLTK, [que você deve instalar localmente](https://www.nltk.org/install.html)
* O conjunto de dados disponível no Kaggle [Dados de 515 mil avaliações de hotéis na Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Ele tem cerca de 230 MB descompactado. Baixe-o para a pasta raiz `/data` associada a estas aulas de PLN.

## Análise exploratória de dados

Este desafio pressupõe que você está criando um bot de recomendação de hotéis usando análise de sentimento e as pontuações das avaliações dos hóspedes. O conjunto de dados que você usará inclui avaliações de 1.493 hotéis diferentes em 6 cidades. 

Usando Python, um conjunto de dados de avaliações de hotéis e a análise de sentimento do NLTK, você poderia descobrir:

* Quais são as palavras e expressões mais usadas nas avaliações?
* As *tags* oficiais que descrevem um hotel têm correlação com as pontuações das avaliações (por exemplo, as avaliações mais negativas de um hotel específico são de  *Famílias com crianças pequenas* em vez de *Viajantes individuais*, talvez indicando que ele seja melhor para *Viajantes individuais*?)
* As pontuações de sentimento do NLTK “concordam” com a pontuação numérica dada pelo avaliador do hotel?

#### Conjunto de dados

Vamos explorar o conjunto de dados que você baixou e salvou localmente. Abra o arquivo em um editor como o VS Code ou até mesmo o Excel.

Os cabeçalhos do conjunto de dados são os seguintes:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Aqui eles estão agrupados de uma forma que talvez seja mais fácil de examinar: 
##### Colunas do hotel

* `Hotel_Name`, `Hotel_Address`, `lat` (latitude), `lng` (longitude)
  * Usando *lat* e *lng* você poderia criar um mapa com Python mostrando a localização dos hotéis (talvez usando cores diferentes para avaliações positivas e negativas)
  * Hotel_Address não parece obviamente útil para nós, e provavelmente vamos substituí-lo por um país para facilitar a classificação e a pesquisa

**Colunas de metadados das avaliações do hotel**

* `Average_Score`
  * De acordo com o criador do conjunto de dados, esta coluna contém a *pontuação média do hotel, calculada com base no comentário mais recente do último ano*. Essa parece uma forma incomum de calcular a pontuação, mas esses são os dados extraídos, então, por enquanto, podemos aceitá-los como estão. 
  
  ✅ Com base nas outras colunas desses dados, você consegue pensar em outra maneira de calcular a pontuação média?

* `Total_Number_of_Reviews`
  * O número total de avaliações recebidas por este hotel — não está claro (sem escrever algum código) se isso se refere às avaliações do conjunto de dados.
* `Additional_Number_of_Scoring`
  * Isso significa que foi dada uma pontuação, mas o avaliador não escreveu uma avaliação positiva nem negativa

**Colunas das avaliações**

- `Reviewer_Score`
  - Este é um valor numérico com, no máximo, uma casa decimal, entre os valores mínimo e máximo de 2,5 e 10
  - Não há explicação para 2,5 ser a menor pontuação possível
- `Negative_Review`
  - Se o avaliador não escreveu nada, este campo terá o valor "**Nenhum comentário negativo**"
  - Observe que um avaliador pode escrever uma avaliação positiva na coluna de avaliação negativa (por exemplo, “não há nada de ruim neste hotel”)
- `Review_Total_Negative_Word_Counts`
  - Contagens maiores de palavras negativas indicam uma pontuação menor (sem verificar o sentimento)
- `Positive_Review`
  - Se o avaliador não escreveu nada, este campo terá o valor "**Nenhum comentário positivo**"
  - Observe que um avaliador pode escrever uma avaliação negativa na coluna de avaliação positiva (por exemplo, “não há absolutamente nada de bom neste hotel”)
- `Review_Total_Positive_Word_Counts`
  - Contagens maiores de palavras positivas indicam uma pontuação maior (sem verificar o sentimento)
- `Review_Date` e `days_since_review`
  - Uma medida de atualidade ou desatualização pode ser aplicada a uma avaliação (avaliações mais antigas talvez não sejam tão precisas quanto as mais recentes porque a administração do hotel pode ter mudado, reformas podem ter sido feitas, uma piscina pode ter sido adicionada etc.)
- `Tags`
  - São descrições curtas que um avaliador pode selecionar para descrever o tipo de hóspede que foi (por exemplo, viajante individual ou família), o tipo de quarto em que ficou, a duração da estadia e como a avaliação foi enviada. 
  - Infelizmente, é problemático usar essas tags; confira a seção abaixo, que discute sua utilidade

**Colunas dos avaliadores**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Isso pode ser um fator em um modelo de recomendação, por exemplo, se fosse possível determinar que avaliadores mais assíduos, com centenas de avaliações, tinham mais probabilidade de serem negativos do que positivos. No entanto, o autor de cada avaliação específica não é identificado por um código único e, portanto, não pode ser associado a um conjunto de avaliações. Há 30 avaliadores com 100 avaliações ou mais, mas é difícil perceber como isso pode ajudar o modelo de recomendação.
- `Reviewer_Nationality`
  - Algumas pessoas podem pensar que certas nacionalidades têm mais probabilidade de fazer uma avaliação positiva ou negativa por causa de uma inclinação nacional. Tenha cuidado ao incorporar essas opiniões anedóticas aos seus modelos. Esses são estereótipos nacionais (e, às vezes, raciais) , e cada avaliador era uma pessoa que escreveu uma avaliação com base na própria experiência. Essa experiência pode ter sido influenciada por muitos fatores, como estadias anteriores em hotéis, distância percorrida e temperamento pessoal. É difícil justificar a ideia de que a nacionalidade foi o motivo da pontuação de uma avaliação.

##### Exemplos

| Pontuação média | Número total de avaliações | Pontuação do avaliador | Avaliação <br />negativa                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Avaliação positiva                 | Tags                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Atualmente, isso não é um hotel, mas um canteiro de obras. Fui aterrorizado desde o início da manhã e durante todo o dia por ruídos de construção inaceitáveis enquanto descansava após uma longa viagem e trabalhava no quarto. As pessoas trabalharam o dia todo, por exemplo, com britadeiras nos quartos adjacentes. Pedi para trocar de quarto, mas não havia nenhum quarto silencioso disponível. Para piorar, cobraram a mais. Fiz o check-out à noite, já que precisava sair muito cedo para pegar um voo, e recebi uma conta correta. Um dia depois, o hotel fez outra cobrança sem meu consentimento, acima do preço reservado. É um lugar terrível. Não se castigue reservando aqui | Nada. Lugar terrível. Fique longe | Viagem de negócios                                Casal Quarto Duplo Standard  Estadia de 2 noites |

Como você pode ver, este hóspede não teve uma estadia agradável neste hotel. O hotel tem uma boa pontuação média de 7,8 e 1.945 avaliações, mas este avaliador deu nota 2,5 e escreveu 115 palavras sobre o quanto sua estadia foi ruim. Se não tivesse escrito nada na coluna Positive_Review Positive_Review, você poderia supor que não houve nada de positivo, mas, infelizmente, ele escreveu 7 palavras de alerta. Se apenas contássemos as palavras, em vez de considerar o significado ou o sentimento expresso por elas, poderíamos ter uma visão distorcida da intenção do avaliador. Curiosamente, a pontuação 2,5 causa estranheza, porque, se a estadia no hotel foi tão ruim, por que dar algum ponto? Ao investigar o conjunto de dados com atenção, você verá que a menor pontuação possível é 2,5, não 0. A maior pontuação possível é 10.

##### Tags

Como mencionado acima, à primeira vista, a ideia de usar `Tags` para categorizar os dados faz sentido. Infelizmente, essas tags não são padronizadas, o que significa que em um hotel podem existir opções como *Quarto individual*, *Quarto twin*, e *Quarto duplo*, mas, no hotel seguinte, elas podem ser *Quarto individual Deluxe*, *Quarto Queen Clássico*, e *Quarto King Executivo*. Podem ser a mesma coisa, mas há tantas variações que as opções são:

1. Tentar converter todos os termos para um único padrão, o que é muito difícil, porque não está claro qual seria o caminho de conversão em cada caso (por exemplo, *quarto individual clássico* corresponde a *quarto individual* mas *Quarto Queen Superior com vista para o jardim interno ou para a cidade* é muito mais difícil de mapear)

1. Podemos usar uma abordagem de PLN e medir a frequência de certos termos, como *Viaja sozinho*, *Viajante a negócios*, ou *Família com crianças pequenas* conforme aparecem em cada hotel, e levar isso em conta na recomendação  

As tags geralmente são (mas nem sempre) um único campo contendo uma lista de 5 a 6 valores separados por vírgulas, correspondentes a *Tipo de viagem*, *Tipo de hóspedes*, *Tipo de quarto*, *Número de noites*, e *Tipo de dispositivo usado para enviar a avaliação*. No entanto, como alguns avaliadores não preenchem todos os campos (podem deixar algum em branco), os valores nem sempre estão na mesma ordem.

Como exemplo, considere *Tipo de grupo*. Há 1.025 possibilidades únicas neste campo na coluna `Tags` , e, infelizmente, apenas algumas delas se referem a um grupo (algumas indicam o tipo de quarto etc.). Se você filtrar apenas as que mencionam família, os resultados contêm muitos casos de *Quarto familiar* . Se incluir o termo *com*, ou seja, contar os valores *Família com* , os resultados são melhores: mais de 80.000 dos 515.000 resultados contêm a expressão “Família com crianças pequenas” ou “Família com crianças mais velhas”.

Isso significa que a coluna de tags não é completamente inútil para nós, mas será preciso algum trabalho para torná-la útil.

##### Pontuação média do hotel

Há diversas peculiaridades ou discrepâncias no conjunto de dados que não consigo explicar, mas que estão ilustradas aqui para que você fique ciente delas ao criar seus modelos. Se descobrir o motivo, conte para nós na seção de discussão!

O conjunto de dados tem as seguintes colunas relacionadas à pontuação média e ao número de avaliações: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

O hotel com mais avaliações neste conjunto de dados é *Britannia International Hotel Canary Wharf* com 4.789 avaliações de um total de 515.000. Mas, se olharmos o valor de `Total_Number_of_Reviews` para este hotel, ele é 9.086. Você poderia supor que há muitas outras pontuações sem avaliações e, portanto, talvez devêssemos somar o valor da coluna `Additional_Number_of_Scoring` . Esse valor é 2.682 e, somado às 4.789 avaliações, chega a 7.471, ainda 1.615 abaixo do `Total_Number_of_Reviews`. 

Se você considerar as colunas `Average_Score` , poderia supor que essa é a média das avaliações do conjunto de dados, mas a descrição no Kaggle é "*Pontuação média do hotel, calculada com base no comentário mais recente do último ano*". Isso não parece muito útil, mas podemos calcular nossa própria média com base nas pontuações das avaliações do conjunto de dados. Usando o mesmo hotel como exemplo, a pontuação média do hotel é indicada como 7,1, mas a pontuação calculada (média das pontuações dos avaliadores *no* conjunto de dados) é 6,8. É um valor próximo, mas não igual, e só podemos supor que as pontuações dadas nas avaliações `Additional_Number_of_Scoring` aumentaram a média para 7,1. Infelizmente, sem uma forma de testar ou provar essa afirmação, é difícil usar ou confiar nos valores `Average_Score`, `Additional_Number_of_Scoring` e `Total_Number_of_Reviews` quando são baseados em dados que não temos ou se referem a eles.

Para complicar ainda mais, o hotel com o segundo maior número de avaliações tem uma pontuação média calculada de 8,12, e o conjunto de dados `Average_Score` indica 8,1. Essa pontuação correta é uma coincidência ou o primeiro hotel apresenta uma discrepância? 

Diante da possibilidade de que esse hotel seja um caso atípico e de que talvez a maioria dos valores coincida (mas alguns não, por algum motivo) vamos escrever um pequeno programa a seguir para explorar os valores do conjunto de dados e determinar o uso correto (ou o não uso) dos valores.

> 🚨 Um aviso de cautela
>
> Ao trabalhar com este conjunto de dados, você escreverá código que calcula algo a partir do texto sem precisar ler ou analisar o texto por conta própria. Essa é a essência do PLN: interpretar significado ou sentimento sem precisar que uma pessoa faça isso. No entanto, é possível que você leia algumas das avaliações negativas. Eu recomendo que não faça isso, pois não é necessário. Algumas são bobas ou avaliações negativas irrelevantes sobre hotéis, como “O tempo não estava bom”, algo que está fora do controle do hotel ou, na verdade, de qualquer pessoa. Mas algumas avaliações também têm um lado sombrio. Às vezes, as avaliações negativas são racistas, sexistas ou etaristas. Isso é lamentável, mas esperado em um conjunto de dados extraído de um site público. Alguns avaliadores escrevem coisas que você consideraria desagradáveis, desconfortáveis ou perturbadoras. É melhor deixar o código medir o sentimento do que ler essas avaliações e ficar chateado. Dito isso, essa é uma minoria de pessoas, mas elas existem. 

## Exercício - Exploração de dados
### Carregar os dados

Já chega de examinar os dados visualmente; agora você vai escrever um código e obter algumas respostas! Esta seção usa a biblioteca pandas. Sua primeira tarefa é garantir que você consiga carregar e ler os dados CSV. A biblioteca pandas tem um carregador rápido de CSV, e o resultado é colocado em um dataframe, como nas lições anteriores. O CSV que estamos carregando tem mais de meio milhão de linhas, mas apenas 17 colunas. O pandas oferece muitas maneiras poderosas de interagir com um dataframe, incluindo a possibilidade de realizar operações em todas as linhas. 

A partir daqui, nesta lição, haverá trechos de código, algumas explicações sobre o código e uma discussão sobre o significado dos resultados. Use o arquivo _notebook.ipynb_ incluído para escrever seu código.

Vamos começar carregando o arquivo de dados que você usará:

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

Agora que os dados foram carregados, podemos realizar algumas operações com eles. Mantenha este código no início do seu programa para a próxima parte.

## Explorar os dados

Neste caso, os dados já estão *limpos*, ; isso significa que estão prontos para serem usados e não contêm caracteres de outros idiomas que possam confundir algoritmos que esperam apenas caracteres do inglês. 

✅ Talvez você precise trabalhar com dados que exigem algum processamento inicial para serem formatados antes da aplicação de técnicas de PLN, mas não desta vez. Se precisasse, como lidaria com caracteres que não fossem do inglês?

Dedique um momento para garantir que, depois de carregar os dados, você consiga explorá-los com código. É muito fácil querer se concentrar nas `Negative_Review` e `Positive_Review` colunas. Elas estão preenchidas com texto natural para seus algoritmos de PLN processarem. Mas espere! Antes de partir para o PLN e a análise de sentimentos, siga o código abaixo para verificar se os valores fornecidos no conjunto de dados correspondem aos valores que você calcula com pandas.

## Operações com dataframes

A primeira tarefa desta lição é verificar se as afirmações a seguir estão corretas, escrevendo um código que examine o dataframe (sem alterá-lo).

> Como em muitas tarefas de programação, existem várias maneiras de fazer isso, mas uma boa recomendação é escolher a maneira mais simples e fácil possível, especialmente se assim for mais fácil entender o código quando você voltar a ele no futuro. Com dataframes, há uma API abrangente que muitas vezes oferece uma maneira eficiente de fazer o que você precisa.

Considere as perguntas a seguir como tarefas de programação e tente respondê-las sem consultar a solução. 

1. Exiba a *forma* do dataframe que você acabou de carregar (a forma corresponde ao número de linhas e colunas)
2. Calcule a contagem de frequência das nacionalidades dos avaliadores:
   1. Quantos valores distintos existem na coluna `Reviewer_Nationality` e quais são eles?
   2. Qual nacionalidade de avaliador é a mais comum no conjunto de dados (exiba o país e o número de avaliações)?
   3. Quais são as próximas 10 nacionalidades mais frequentes e suas respectivas contagens?
3. Qual foi o hotel mais avaliado para cada uma das 10 nacionalidades de avaliadores mais comuns?
4. Quantas avaliações há por hotel (contagem de frequência do hotel) no conjunto de dados?
5. Embora haja uma `Average_Score` coluna para cada hotel no conjunto de dados, você também pode calcular uma pontuação média (obtendo a média de todas as pontuações dos avaliadores no conjunto de dados para cada hotel). Adicione uma nova coluna ao dataframe com o cabeçalho `Calc_Average_Score` que contém essa média calculada. 
6. Algum hotel tem a mesma (arredondada para uma casa decimal) `Average_Score` e `Calc_Average_Score`?
   1. Tente escrever uma função Python que receba uma Series (linha) como argumento e compare os valores, exibindo uma mensagem quando eles não forem iguais. Depois, use o método `.apply()` para processar cada linha com a função.
7. Calcule e exiba quantas linhas têm valores `Negative_Review` na coluna iguais a "No Negative" 
8. Calcule e exiba quantas linhas têm valores `Positive_Review` na coluna iguais a "No Positive"
9. Calcule e exiba quantas linhas têm valores `Positive_Review` na coluna iguais a "No Positive" **e** `Negative_Review` valores iguais a "No Negative"
### Respostas do código

1. Exiba a *forma* do dataframe que você acabou de carregar (a forma corresponde ao número de linhas e colunas)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Calcule a contagem de frequência das nacionalidades dos avaliadores:

   1. Quantos valores distintos existem na coluna `Reviewer_Nationality` e quais são eles?
   2. Qual nacionalidade de avaliador é a mais comum no conjunto de dados (exiba o país e o número de avaliações)?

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

   3. Quais são as próximas 10 nacionalidades mais frequentes e suas respectivas contagens?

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

3. Qual foi o hotel mais avaliado para cada uma das 10 nacionalidades de avaliadores mais comuns?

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

4. Quantas avaliações há por hotel (contagem de frequência do hotel) no conjunto de dados?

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
   
   Você pode notar que a *contagem no conjunto de dados* dos resultados não corresponde ao valor em `Total_Number_of_Reviews`. Não está claro se esse valor no conjunto de dados representa o número total de avaliações que o hotel recebeu, mas nem todas foram extraídas, ou se resulta de algum outro cálculo. `Total_Number_of_Reviews` não é usado no modelo devido a essa falta de clareza.

5. Embora haja uma `Average_Score` coluna para cada hotel no conjunto de dados, você também pode calcular uma pontuação média (obtendo a média de todas as pontuações dos avaliadores no conjunto de dados para cada hotel). Adicione uma nova coluna ao dataframe com o cabeçalho `Calc_Average_Score` que contém essa média calculada. Exiba as colunas `Hotel_Name`, `Average_Score`e `Calc_Average_Score`.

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

   Você também pode se perguntar sobre o valor de `Average_Score` e por que ele às vezes difere da pontuação média calculada. Como não sabemos por que alguns valores coincidem e outros apresentam diferenças, neste caso é mais seguro usar as pontuações das avaliações disponíveis para calcularmos a média. Ainda assim, as diferenças costumam ser muito pequenas. Veja aqui os hotéis com os maiores desvios entre a média do conjunto de dados e a média calculada:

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

   Como apenas 1 hotel apresenta uma diferença na pontuação maior que 1, provavelmente podemos ignorar essa diferença e usar a pontuação média calculada.

6. Calcule e exiba quantas linhas têm valores `Negative_Review` na coluna iguais a "No Negative" 

7. Calcule e exiba quantas linhas têm valores `Positive_Review` na coluna iguais a "No Positive"

8. Calcule e exiba quantas linhas têm valores `Positive_Review` na coluna iguais a "No Positive" **e** `Negative_Review` valores iguais a "No Negative"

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

## Outra maneira

Outra maneira de contar itens sem lambdas e usar sum para contar as linhas:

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

   Talvez você tenha notado que há 127 linhas com valores "No Negative" e "No Positive" nas colunas `Negative_Review` e `Positive_Review` respectivamente. Isso significa que o avaliador deu ao hotel uma pontuação numérica, mas não escreveu uma avaliação positiva nem negativa. Felizmente, são poucas linhas (127 de 515738, ou 0,02%), então provavelmente isso não vai distorcer nosso modelo nem os resultados em nenhuma direção específica. Ainda assim, talvez você não esperasse que um conjunto de dados de avaliações tivesse linhas sem avaliações, por isso vale a pena explorar os dados e encontrar linhas como essas.

Agora que você explorou o conjunto de dados, na próxima lição você vai filtrar os dados e adicionar uma análise de sentimentos.

---
## 🚀Desafio

Como vimos nas lições anteriores, esta lição demonstra como é fundamental compreender os dados e suas particularidades antes de realizar operações com eles. Dados baseados em texto, em particular, exigem uma análise cuidadosa. Explore vários conjuntos de dados com muito conteúdo textual e veja se consegue descobrir aspectos que possam introduzir viés ou distorcer o sentimento em um modelo. 

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Revisão e estudo individual

Faça [esta trilha de aprendizagem sobre PLN](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) para descobrir ferramentas que você pode experimentar ao criar modelos com muito conteúdo de fala e texto.

## Atividade 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->