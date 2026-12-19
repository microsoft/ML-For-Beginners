# Análise de sentimentos com avaliações de hotéis

Agora que explorou o conjunto de dados em detalhe, está na altura de filtrar as colunas e, em seguida, utilizar técnicas de PLN no conjunto de dados para obter novas informações sobre os hotéis.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operações de filtragem e análise de sentimentos

Como provavelmente já reparou, o conjunto de dados tem alguns problemas. Algumas colunas estão preenchidas com informações inúteis, outras parecem incorretas. Se estiverem corretas, não é claro como foram calculadas e não é possível verificar as respostas de forma independente através dos seus próprios cálculos.

## Exercício: mais algum processamento de dados

Limpe os dados um pouco mais. Adicione colunas que serão úteis mais tarde, altere os valores de outras colunas e elimine completamente algumas colunas.

1. Processamento inicial das colunas

   1. Eliminar `lat` e `lng`

   2. Substituir `Hotel_Address` os valores pelos seguintes valores (se o endereço contiver o nome da cidade e do país, altere-o para incluir apenas a cidade e o país).

      Estas são as únicas cidades e países do conjunto de dados:

      Amesterdão, Países Baixos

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

      Agora pode consultar os dados ao nível do país:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amesterdão, Países Baixos |    105     |
      | Barcelona, Espanha       |    211     |
      | Londres, Reino Unido |    400     |
      | Milão, Itália           |    162     |
      | Paris, França          |    458     |
      | Viena, Áustria        |    158     |

2. Processar as colunas de meta-avaliação dos hotéis

  1. Eliminar `Additional_Number_of_Scoring`

  1. Substituir `Total_Number_of_Reviews` pelo número total de avaliações desse hotel que estão efetivamente no conjunto de dados 

  1. Substituir `Average_Score` pela pontuação calculada por nós

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Processar as colunas das avaliações

   1. Eliminar `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` e `days_since_review`

   2. Manter `Reviewer_Score`, `Negative_Review`, e `Positive_Review` tal como estão,
     
   3. Manter `Tags` por agora

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Processar as colunas dos avaliadores

  1. Eliminar `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Manter `Reviewer_Nationality`

### Colunas de etiquetas

A `Tag` coluna é problemática, pois é uma lista (em formato de texto) guardada na coluna. Infelizmente, a ordem e o número de subsecções nesta coluna nem sempre são iguais. É difícil para uma pessoa identificar as expressões certas que lhe interessam, porque existem 515 000 linhas e 1427 hotéis, cada um com opções ligeiramente diferentes que um avaliador poderia escolher. É aqui que o PLN se destaca. Pode analisar o texto, encontrar as expressões mais comuns e contá-las.

Infelizmente, não nos interessam palavras isoladas, mas expressões com várias palavras (por exemplo, *Viagem de negócios*). A execução de um algoritmo de distribuição de frequências para expressões com várias palavras sobre tantos dados (6 762 646 palavras) poderia demorar um tempo extraordinário, mas, sem analisar os dados, pareceria uma despesa necessária. É aqui que a análise exploratória de dados é útil, porque já viu uma amostra das etiquetas, como `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , e pode começar a perguntar-se se é possível reduzir bastante o processamento necessário. Felizmente, é possível — mas primeiro tem de seguir alguns passos para determinar quais são as etiquetas relevantes.

### Filtrar as etiquetas

Lembre-se de que o objetivo do conjunto de dados é acrescentar a análise de sentimentos e colunas que o ajudem a escolher o melhor hotel (para si ou, talvez, para um cliente que lhe peça para criar um bot de recomendação de hotéis). Tem de se perguntar se as etiquetas são ou não úteis no conjunto de dados final. Eis uma interpretação (se precisasse do conjunto de dados por outros motivos, poderiam ser mantidas etiquetas diferentes/na seleção):

1. O tipo de viagem é relevante e deve ser mantido
2. O tipo de grupo de hóspedes é importante e deve ser mantido
3. O tipo de quarto, suíte ou estúdio em que o hóspede ficou é irrelevante (todos os hotéis têm quartos essencialmente iguais)
4. O dispositivo utilizado para enviar a avaliação é irrelevante
5. O número de noites de estadia do avaliador *poderia* ser relevante se associássemos estadias mais longas a uma maior satisfação com o hotel, mas é uma suposição forçada e provavelmente irrelevante

Em suma, **mantenha 2 tipos de etiquetas e remova as restantes**.

Em primeiro lugar, não quer contar as etiquetas até estarem num formato melhor; isso significa remover os parênteses retos e as aspas. Pode fazê-lo de várias formas, mas convém escolher a mais rápida, pois o processamento de muitos dados pode demorar bastante. Felizmente, o pandas permite executar cada um destes passos facilmente.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Cada etiqueta passa a ser algo como: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

A seguir, encontramos um problema. Algumas avaliações, ou linhas, têm 5 colunas, outras 3 e outras 6. Isto resulta da forma como o conjunto de dados foi criado e é difícil de corrigir. Quer obter uma contagem de frequências de cada expressão, mas estas surgem em ordens diferentes em cada avaliação, pelo que a contagem pode ficar incorreta e um hotel pode não receber uma etiqueta que merecia.

Em vez disso, vai aproveitar a ordem variável, porque cada etiqueta é composta por várias palavras e também está separada por uma vírgula! A forma mais simples de o fazer é criar 6 colunas temporárias e inserir cada etiqueta na coluna correspondente à sua ordem. Depois, pode combinar as 6 colunas numa única coluna grande e executar o `value_counts()` método na coluna resultante. Ao apresentar o resultado, verá que havia 2428 etiquetas únicas. Eis uma pequena amostra:

| Etiqueta                            | Contagem  |
| ------------------------------ | ------ |
| Viagem de lazer                   | 417778 |
| Enviada a partir de um dispositivo móvel | 307640 |
| Casal                         | 252294 |
| Estadia de 1 noite                 | 193645 |
| Estadia de 2 noites                | 133937 |
| Viajante sozinho                  | 108545 |
| Estadia de 3 noites                | 95821  |
| Viagem de negócios                  | 82939  |
| Grupo                          | 65392  |
| Família com crianças pequenas     | 61015  |
| Estadia de 4 noites                | 47817  |
| Quarto Duplo                    | 35207  |
| Quarto Duplo Standard           | 32248  |
| Quarto Duplo Superior           | 31393  |
| Família com filhos mais velhos     | 26349  |
| Quarto Duplo Deluxe             | 24823  |
| Quarto Duplo ou Twin            | 22393  |
| Estadia de 5 noites                | 20845  |
| Quarto Duplo ou Twin Standard   | 17483  |
| Quarto Duplo Clássico            | 16989  |
| Quarto Duplo ou Twin Superior   | 13570  |
| 2 quartos                        | 12393  |

Algumas etiquetas comuns, como `Submitted from a mobile device` não nos são úteis, pelo que talvez seja boa ideia removê-las antes de contar a ocorrência das expressões, mas a operação é tão rápida que pode deixá-las e ignorá-las.

### Remover as etiquetas relativas à duração da estadia

A remoção destas etiquetas é o primeiro passo e reduz ligeiramente o número total de etiquetas a considerar. Note que não as remove do conjunto de dados; apenas opta por não as considerar como valores a contar/manter no conjunto de dados das avaliações.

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

Existe uma enorme variedade de quartos, suítes, estúdios, apartamentos, entre outros. Todos significam aproximadamente o mesmo e não são relevantes para si, pelo que deve excluí-los da análise.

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

Por fim, e isto é excelente (porque não exigiu muito processamento), ficará com as seguintes *úteis* etiquetas:

| Etiqueta                                           | Contagem  |
| --------------------------------------------- | ------ |
| Viagem de lazer                                  | 417778 |
| Casal                                        | 252294 |
| Viajante sozinho                                | 108545 |
| Viagem de negócios                                 | 82939  |
| Grupo (combinado com Viajantes com amigos) | 67535  |
| Família com crianças pequenas                    | 61015  |
| Família com filhos mais velhos                   | 26349  |
| Com um animal de estimação                                   | 1405   |

Poderia argumentar que `Travellers with friends` é o mesmo que `Group` mais ou menos, e seria razoável combinar as duas etiquetas como acima. O código para identificar as etiquetas corretas está no [bloco de notas Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

O último passo é criar novas colunas para cada uma destas etiquetas. Depois, em cada linha de avaliação, se a coluna `Tag` corresponder a uma das novas colunas, adicione 1; caso contrário, adicione 0. O resultado final será uma contagem de quantos avaliadores escolheram este hotel (no total) por exemplo, para viagens de negócios ou de lazer, ou para levar um animal de estimação, o que constitui informação útil ao recomendar um hotel.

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

### Guarde o ficheiro

Por fim, guarde o conjunto de dados tal como está agora, com um novo nome.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operações de análise de sentimentos

Nesta secção final, vai aplicar a análise de sentimentos às colunas das avaliações e guardar os resultados num conjunto de dados.

## Exercício: carregar e guardar os dados filtrados

Note que agora está a carregar o conjunto de dados filtrado que foi guardado na secção anterior, **não** o conjunto de dados original.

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

### Remover palavras irrelevantes

A análise de sentimentos das colunas de avaliações negativas e positivas poderia demorar bastante. Num portátil de teste potente, com um processador rápido, demorou 12 a 14 minutos, consoante a biblioteca de análise de sentimentos utilizada. É um tempo (relativamente) longo, pelo que vale a pena investigar se é possível acelerá-la. 

A remoção de palavras irrelevantes, ou seja, palavras comuns em inglês que não alteram o sentimento de uma frase, é o primeiro passo. Ao removê-las, a análise de sentimentos deverá ser mais rápida, sem perder precisão (uma vez que essas palavras não afetam o sentimento, mas tornam a análise mais lenta). 

A avaliação negativa mais longa tinha 395 palavras, mas, após remover as palavras irrelevantes, passou a ter 195 palavras.

A remoção das palavras irrelevantes também é rápida: removê-las de 2 colunas de avaliações ao longo de 515 000 linhas demorou 3,3 segundos no dispositivo de teste. No seu caso, poderá demorar um pouco mais ou menos, consoante a velocidade do processador, a memória RAM, a existência ou não de um SSD e outros fatores. Como a operação é relativamente rápida, vale a pena executá-la se melhorar o tempo da análise de sentimentos.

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

### Executar a análise de sentimentos

Agora deve calcular a análise de sentimentos para as colunas de avaliações negativas e positivas e guardar o resultado em 2 novas colunas. O teste da análise de sentimentos consistirá em compará-la com a pontuação atribuída pelo avaliador à mesma avaliação. Por exemplo, se a análise de sentimentos considerar que a avaliação negativa tem um sentimento de 1 (sentimento extremamente positivo) e a avaliação positiva tiver um sentimento de 1, mas o avaliador tiver atribuído ao hotel a pontuação mais baixa possível, então o texto da avaliação não corresponde à pontuação ou o analisador de sentimentos não conseguiu identificar corretamente o sentimento. É de esperar que algumas pontuações de sentimento estejam completamente erradas, e muitas vezes isso terá uma explicação; por exemplo, a avaliação poderá ser extremamente sarcástica: «Claro que ADOREI dormir num quarto sem aquecimento», e o analisador de sentimentos poderá interpretá-la como positiva, embora uma pessoa perceba que se trata de sarcasmo. 

O NLTK disponibiliza diferentes analisadores de sentimentos para experimentar; pode substituí-los e verificar se a análise de sentimentos é mais ou menos precisa. Aqui é utilizada a análise de sentimentos VADER.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: Um modelo parcimonioso baseado em regras para a análise de sentimentos em textos das redes sociais. Oitava Conferência Internacional sobre Weblogs e Redes Sociais (ICWSM-14). Ann Arbor, MI, junho de 2014.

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

Mais à frente no programa, quando estiver pronto para calcular o sentimento, pode aplicá-lo a cada avaliação da seguinte forma:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Isto demora cerca de 120 segundos no meu computador, mas o tempo varia consoante o computador. Se quiser imprimir os resultados e verificar se o sentimento corresponde à avaliação:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

A última coisa a fazer com o ficheiro antes de o utilizar no desafio é guardá-lo! Também deve considerar reordenar todas as novas colunas para que sejam fáceis de utilizar (por uma pessoa; é uma alteração meramente estética).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Deve executar todo o código do [bloco de notas de análise](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (depois de executar [o seu bloco de notas de filtragem](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) para gerar o ficheiro Hotel_Reviews_Filtered.csv).

Em resumo, os passos são:

1. Ficheiro do conjunto de dados original **Hotel_Reviews.csv** é explorado na lição anterior com o [bloco de notas de exploração](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv é filtrado pelo [bloco de notas de filtragem](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) dando origem a **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv é processado pelo [bloco de notas de análise de sentimentos](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) dando origem a **Hotel_Reviews_NLP.csv**
4. Utilize o ficheiro Hotel_Reviews_NLP.csv no desafio de PLN abaixo

### Conclusão

No início, tinha um conjunto de dados com colunas e dados, mas nem tudo podia ser verificado ou utilizado. Explorou os dados, filtrou aquilo de que não precisava, converteu etiquetas em algo útil, calculou as suas próprias médias, adicionou algumas colunas de análise de sentimentos e, esperamos, aprendeu algumas coisas interessantes sobre o processamento de texto em linguagem natural.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Desafio

Agora que analisou o sentimento do seu conjunto de dados, veja se consegue utilizar as estratégias que aprendeu neste currículo (talvez agrupamento?) para identificar padrões relacionados com o sentimento. 

## Revisão e estudo autónomo

Consulte [este módulo Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) para saber mais e utilizar diferentes ferramentas para explorar o sentimento em textos.
## Trabalho 

[Experimente um conjunto de dados diferente](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->