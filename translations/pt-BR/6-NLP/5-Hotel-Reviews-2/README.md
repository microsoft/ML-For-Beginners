# Análise de sentimentos com avaliações de hotéis

Agora que você explorou o conjunto de dados em detalhes, é hora de filtrar as colunas e, em seguida, usar técnicas de PLN no conjunto de dados para obter novos insights sobre os hotéis.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operações de filtragem e análise de sentimentos

Como você provavelmente percebeu, o conjunto de dados tem alguns problemas. Algumas colunas estão preenchidas com informações inúteis, outras parecem incorretas. Se estiverem corretas, não está claro como foram calculadas, e não é possível verificar as respostas de forma independente com seus próprios cálculos.

## Exercício: um pouco mais de processamento de dados

Limpe os dados um pouco mais. Adicione colunas que serão úteis mais tarde, altere os valores de outras colunas e remova algumas colunas completamente.

1. Processamento inicial das colunas

   1. Remova `lat` e `lng`

   2. Substitua `Hotel_Address` os valores pelos seguintes valores (se o endereço contiver o nome da cidade e do país, altere-o para conter apenas a cidade e o país).

      Estas são as únicas cidades e países no conjunto de dados:

      Amsterdã, Países Baixos

      Barcelona, Espanha

      Londres, Reino Unido

      Milão, Itália

      Paris, França

      Viena, Áustria 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      Agora você pode consultar os dados por país:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdã, Países Baixos |    105     |
      | Barcelona, Espanha       |    211     |
      | Londres, Reino Unido |    400     |
      | Milão, Itália           |    162     |
      | Paris, França          |    458     |
      | Viena, Áustria        |    158     |

2. Processe as colunas de metadados das avaliações dos hotéis

  1. Remova `Additional_Number_of_Scoring`

  1. Substitua `Total_Number_of_Reviews` pelo número total de avaliações daquele hotel que realmente estão no conjunto de dados 

  1. Substitua `Average_Score` pela pontuação calculada por nós

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Processe as colunas de avaliações

   1. Remova `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` e `days_since_review`

   2. Mantenha `Reviewer_Score`, `Negative_Review`, e `Positive_Review` como estão,
     
   3. Mantenha `Tags` por enquanto

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Processe as colunas dos avaliadores

  1. Remova `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Mantenha `Reviewer_Nationality`

### Colunas de tags

A `Tag` coluna é problemática, pois é uma lista (em formato de texto) armazenada na coluna. Infelizmente, a ordem e o número de subseções nessa coluna nem sempre são iguais. É difícil para uma pessoa identificar as frases corretas de interesse, porque há 515.000 linhas e 1.427 hotéis, e cada um tem opções ligeiramente diferentes que um avaliador poderia escolher. É aí que o PLN se destaca. Você pode examinar o texto, encontrar as frases mais comuns e contá-las.

Infelizmente, não nos interessam palavras isoladas, mas frases com várias palavras (por exemplo, *Viagem a negócios*). Executar um algoritmo de distribuição de frequência de frases com várias palavras em tantos dados (6.762.646 palavras) poderia levar muito tempo, mas, sem analisar os dados, pareceria um gasto necessário. É aqui que a análise exploratória de dados se torna útil, porque você viu uma amostra das tags, como `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , e pode começar a se perguntar se é possível reduzir bastante o processamento necessário. Felizmente, é possível, mas primeiro você precisa seguir algumas etapas para determinar quais tags são relevantes.

### Filtragem de tags

Lembre-se de que o objetivo do conjunto de dados é adicionar sentimentos e colunas que ajudem você a escolher o melhor hotel (para si mesmo ou, talvez, para uma tarefa de um cliente que pediu que você criasse um bot de recomendação de hotéis). Você precisa se perguntar se as tags são úteis ou não no conjunto de dados final. Aqui está uma interpretação (se você precisasse do conjunto de dados por outros motivos, tags diferentes poderiam ser mantidas/entre as selecionadas):

1. O tipo de viagem é relevante e deve ser mantido
2. O tipo de grupo de hóspedes é importante e deve ser mantido
3. O tipo de quarto, suíte ou estúdio em que o hóspede ficou é irrelevante (todos os hotéis têm basicamente os mesmos quartos)
4. O dispositivo usado para enviar a avaliação é irrelevante
5. O número de noites que o avaliador ficou *poderia* ser relevante se você associasse estadias mais longas a hóspedes que gostaram mais do hotel, mas é uma suposição forçada e provavelmente irrelevante

Em resumo, **mantenha 2 tipos de tags e remova as demais**.

Primeiro, você não quer contar as tags até que estejam em um formato melhor, o que significa remover os colchetes e as aspas. Há várias maneiras de fazer isso, mas você quer usar a mais rápida, pois o processamento de muitos dados pode levar bastante tempo. Felizmente, o pandas tem uma maneira fácil de realizar cada uma dessas etapas.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Cada tag se torna algo como: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Em seguida, encontramos um problema. Algumas avaliações, ou linhas, têm 5 colunas, outras 3 e outras 6. Isso é resultado da forma como o conjunto de dados foi criado e é difícil de corrigir. Você quer contar a frequência de cada frase, mas elas aparecem em ordens diferentes em cada avaliação, então a contagem pode ficar incorreta e um hotel talvez não receba uma tag que merecia.

Em vez disso, você usará a ordem diferente a seu favor, pois cada tag tem várias palavras, mas também é separada por uma vírgula! A maneira mais simples de fazer isso é criar 6 colunas temporárias e inserir cada tag na coluna correspondente à sua ordem na tag. Depois, você pode mesclar as 6 colunas em uma única coluna grande e executar o método `value_counts()` na coluna resultante. Ao imprimir o resultado, você verá que havia 2.428 tags exclusivas. Veja uma pequena amostra:

| Tag                            | Contagem  |
| ------------------------------ | ------ |
| Viagem a lazer                   | 417778 |
| Enviado de um dispositivo móvel | 307640 |
| Casal                         | 252294 |
| Estadia de 1 noite                 | 193645 |
| Estadia de 2 noites                | 133937 |
| Viajante individual                  | 108545 |
| Estadia de 3 noites                | 95821  |
| Viagem a negócios                  | 82939  |
| Grupo                          | 65392  |
| Família com crianças pequenas     | 61015  |
| Estadia de 4 noites                | 47817  |
| Quarto Duplo                    | 35207  |
| Quarto Duplo Standard           | 32248  |
| Quarto Duplo Superior           | 31393  |
| Família com crianças mais velhas     | 26349  |
| Quarto Duplo Deluxe             | 24823  |
| Quarto Duplo ou Twin            | 22393  |
| Estadia de 5 noites                | 20845  |
| Quarto Duplo ou Twin Standard   | 17483  |
| Quarto Duplo Clássico            | 16989  |
| Quarto Duplo ou Twin Superior   | 13570  |
| 2 quartos                        | 12393  |

Algumas das tags comuns, como `Submitted from a mobile device` não nos são úteis, então talvez seja uma boa ideia removê-las antes de contar a ocorrência das frases, mas a operação é tão rápida que você pode mantê-las e ignorá-las.

### Remoção das tags de duração da estadia

A remoção dessas tags é a etapa 1 e reduz um pouco o número total de tags a considerar. Observe que você não as remove do conjunto de dados; apenas escolhe não considerá-las como valores a contar/no conjunto de dados de avaliações.

| Duração da estadia   | Contagem  |
| ---------------- | ------ |
| Estadia de 1 noite   | 193645 |
| Estadia de 2 noites | 133937 |
| Estadia de 3 noites  | 95821  |
| Estadia de 4 noites | 47817  |
| Estadia de 5 noites  | 20845  |
| Estadia de 6 noites | 9776   |
| Estadia de 7 noites  | 7399   |
| Estadia de 8 noites | 2502   |
| Estadia de 9 noites  | 1293   |
| ...              | ...    |

Há uma grande variedade de quartos, suítes, estúdios, apartamentos e assim por diante. Todos significam praticamente a mesma coisa e não são relevantes para você, então deixe de considerá-los.

| Tipo de quarto                  | Contagem |
| ----------------------------- | ----- |
| Quarto Duplo                   | 35207 |
| Quarto Duplo Standard         | 32248 |
| Quarto Duplo Superior          | 31393 |
| Quarto Duplo Deluxe           | 24823 |
| Quarto Duplo ou Twin           | 22393 |
| Quarto Duplo ou Twin Standard | 17483 |
| Quarto Duplo Clássico           | 16989 |
| Quarto Duplo ou Twin Superior | 13570 |

Por fim, e isso é ótimo, (porque não exigiu muito processamento), você ficará com as seguintes *úteis* tags:

| Tag                                           | Contagem  |
| --------------------------------------------- | ------ |
| Viagem a lazer                                  | 417778 |
| Casal                                        | 252294 |
| Viajante individual                                | 108545 |
| Viagem a negócios                                 | 82939  |
| Grupo (combinado com Viajantes com amigos) | 67535  |
| Família com crianças pequenas                    | 61015  |
| Família com crianças mais velhas                   | 26349  |
| Com um animal de estimação                                   | 1405   |

Você poderia argumentar que `Travellers with friends` é igual a `Group` mais ou menos, e seria justo combinar as duas, como acima. O código para identificar as tags corretas está no [notebook Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

A etapa final é criar novas colunas para cada uma dessas tags. Então, para cada linha de avaliação, se a `Tag` coluna corresponder a uma das novas colunas, adicione 1; caso contrário, adicione 0. O resultado final será uma contagem de quantos avaliadores escolheram esse hotel (no total) para, por exemplo, negócios ou lazer, ou para levar um animal de estimação. Essas são informações úteis ao recomendar um hotel.

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### Salve seu arquivo

Por fim, salve o conjunto de dados como está agora, com um novo nome.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operações de análise de sentimentos

Nesta seção final, você aplicará a análise de sentimentos às colunas de avaliações e salvará os resultados em um conjunto de dados.

## Exercício: carregar e salvar os dados filtrados

Observe que agora você está carregando o conjunto de dados filtrado que foi salvo na seção anterior, **não** o conjunto de dados original.

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### Remoção de palavras irrelevantes

Executar a análise de sentimentos nas colunas de avaliações negativas e positivas poderia levar muito tempo. Em um laptop de teste potente, com uma CPU rápida, foram necessários de 12 a 14 minutos, dependendo da biblioteca de análise de sentimentos usada. Isso é um tempo (relativamente) longo, então vale a pena investigar se é possível acelerar o processo. 

Remover palavras irrelevantes, ou palavras comuns do inglês que não alteram o sentimento de uma frase, é a primeira etapa. Ao removê-las, a análise de sentimentos deve ser executada mais rapidamente, sem perder precisão (pois as palavras irrelevantes não afetam o sentimento, mas tornam a análise mais lenta). 

A avaliação negativa mais longa tinha 395 palavras, mas, após remover as palavras irrelevantes, ficou com 195 palavras.

A remoção das palavras irrelevantes também é uma operação rápida: remover essas palavras de 2 colunas de avaliações em 515.000 linhas levou 3,3 segundos no dispositivo de teste. Pode levar um pouco mais ou menos tempo para você, dependendo da velocidade da CPU do dispositivo, da RAM, de haver ou não um SSD e de outros fatores. Como a operação é relativamente rápida, vale a pena realizá-la se ela reduzir o tempo da análise de sentimentos.

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### Realização da análise de sentimentos

Agora você deve calcular a análise de sentimentos para as colunas de avaliações negativas e positivas e armazenar o resultado em 2 novas colunas. O teste de sentimento consistirá em compará-lo à pontuação do avaliador para a mesma avaliação. Por exemplo, se a análise de sentimentos considerar que a avaliação negativa tem sentimento 1 (sentimento extremamente positivo) e a avaliação positiva tiver sentimento 1, mas o avaliador der ao hotel a menor pontuação possível, então ou o texto da avaliação não corresponde à pontuação, ou o analisador de sentimentos não conseguiu reconhecer o sentimento corretamente. Você deve esperar que algumas pontuações de sentimento estejam completamente erradas, e muitas vezes isso terá uma explicação. Por exemplo, a avaliação pode ser extremamente sarcástica: "É claro que ADOREI dormir em um quarto sem aquecimento", e o analisador de sentimentos pode considerar isso positivo, embora uma pessoa que leia o texto perceba o sarcasmo. 

O NLTK oferece diferentes analisadores de sentimentos para você aprender a usar, e você pode substituí-los e verificar se a análise de sentimentos fica mais ou menos precisa. Aqui usamos a análise de sentimentos VADER.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: um modelo parcimonioso baseado em regras para análise de sentimentos em textos de mídias sociais. Oitava Conferência Internacional sobre Weblogs e Mídias Sociais (ICWSM-14). Ann Arbor, MI, junho de 2014.

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

Mais adiante no programa, quando estiver pronto para calcular o sentimento, você poderá aplicá-lo a cada avaliação da seguinte forma:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Isso leva aproximadamente 120 segundos no meu computador, mas o tempo varia de um computador para outro. Se quiser imprimir os resultados e verificar se o sentimento corresponde à avaliação:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

A última coisa a fazer com o arquivo antes de usá-lo no desafio é salvá-lo! Você também deve considerar reordenar todas as novas colunas para que seja fácil trabalhar com elas (para uma pessoa; é uma mudança cosmética).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Você deve executar todo o código do [notebook de análise](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (depois de executar [seu notebook de filtragem](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) para gerar o arquivo Hotel_Reviews_Filtered.csv).

Relembrando, as etapas são:

1. Arquivo do conjunto de dados original **Hotel_Reviews.csv** é explorado na aula anterior com [o notebook de exploração](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv é filtrado pelo [notebook de filtragem](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) resultando em **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv é processado pelo [notebook de análise de sentimentos](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) resultando em **Hotel_Reviews_NLP.csv**
4. Use Hotel_Reviews_NLP.csv no Desafio de NLP abaixo

### Conclusão

No início, você tinha um conjunto de dados com colunas e dados, mas nem tudo podia ser verificado ou usado. Você explorou os dados, filtrou o que não precisava, converteu as tags em algo útil, calculou suas próprias médias, adicionou algumas colunas de sentimento e, esperamos, aprendeu coisas interessantes sobre o processamento de texto natural.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Desafio

Agora que seu conjunto de dados foi analisado quanto ao sentimento, veja se consegue usar as estratégias que aprendeu neste currículo (agrupamento, talvez?) para identificar padrões relacionados ao sentimento. 

## Revisão e estudo individual

Faça [este módulo do Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) para aprender mais e usar diferentes ferramentas para explorar sentimentos em textos.
## Tarefa 

[Experimente um conjunto de dados diferente](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->