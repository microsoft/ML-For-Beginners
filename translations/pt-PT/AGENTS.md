# AGENTS.md

Instruções para agentes de programação que trabalham em **Machine Learning for Beginners**. Para a introdução destinada a pessoas, leia [README.md](README.md). As regras para pessoas estão em [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) e [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## As traduções estão fora dos limites

`translations/`, `translated_images/` e qualquer pasta aninhada com o nome `translations` ou `translated_images` são geradas automaticamente pelo Co-op Translator.

- Nunca edite, valide, execute, verifique, valide ligações, mude o nome, mova ou elimine ficheiros nestes caminhos.
- Nunca traduza conteúdo manualmente. Edite apenas o código-fonte em inglês; o processo de tradução irá tratá-lo.
- Mantenha estes caminhos fora de todos os scripts, pesquisas, filtros de caminhos de fluxos de trabalho e relatórios que adicionar.
- Deve pedir que uma pull request que edite ficheiros traduzidos manualmente os remova.
- Esta regra também se aplica a pastas aninhadas utilizadas por aplicações, incluindo `quiz-app/src/assets/translations/`. Não inspecione nem execute comandos que leiam ficheiros nestas pastas; trate-as como indisponíveis e informe quando isso impedir uma verificação solicitada.

## Visão geral do projeto

Um curso gratuito de aprendizagem automática clássica, com a duração de 12 semanas e 26 aulas, para principiantes. Cada aula utiliza dados reais de culturas de todo o mundo, por isso mantenha o tema de «viajar pelo mundo», a ordem das aulas e o tom acolhedor.

| Pasta | Tema |
| --- | --- |
| `1-Introduction/` | Fundamentos de aprendizagem automática, história, equidade, técnicas |
| `2-Regression/` | Regressão com Python e R |
| `3-Web-App/` | Aplicação Flask que disponibiliza um modelo serializado com pickle |
| `4-Classification/` | Classificadores, além da aplicação ONNX em `4-Applied/` |
| `5-Clustering/` | Agrupamento |
| `6-NLP/` | Processamento de linguagem natural |
| `7-TimeSeries/` | Previsão com ARIMA e SVR |
| `8-Reinforcement/` | Q-learning e Gymnasium |
| `9-Real-World/` | Aplicações e IA responsável |
| `quiz-app/` | Aplicação de questionários com Vue 3 e Vite (52 questionários) |
| `index.html` | Site Docsify (sem etapa de compilação) |

Uma pasta de aula contém normalmente `README.md`, `notebook.ipynb`, `solution/` (um notebook Python e `solution/R/*.rmd`), `assignment.md` e `images/`. Mantenha o scikit-learn como biblioteca principal. A aprendizagem profunda pertence ao AI-for-Beginners, não aqui.

## Comandos de configuração

Obter apenas o código-fonte em inglês ((checkout esparso, executar uma vez após a clonagem)):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Ambiente Python (Python 3.11 ou posterior):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Ambiente R (abra os `.rmd` ficheiros no RStudio ou no VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Aplicação de questionários (Node.js 22.12 ou posterior). Devido à exclusão de traduções, não inicie a aplicação nem execute os testes do questionário ou a compilação/de compilação: estes carregam a pasta aninhada `quiz-app/src/assets/translations/` . A integração contínua instala as dependências e valida apenas os ficheiros-fonte que não sejam de tradução.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Site Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Exportação para PDF (Node.js 22 ou posterior, além do Google Chrome ou Microsoft Edge). `export-pdf.mjs` converte as aulas indicadas em `docs/_sidebar.md` em `pdf/readme.pdf`. Nunca lê, cria ligações para nem solicita pastas de tradução, e o navegador pode carregar apenas imagens locais em inglês. O HTML das aulas é analisado e limpo de scripts e outros conteúdos ativos, e a página é apresentada com JavaScript desativado. Configure `PDF_BROWSER_PATH` para utilizar outro navegador baseado no Chromium. `pdf/readme.pdf` é a cópia publicada, por isso não submeta um PDF regenerado com alterações não relacionadas.

```bash
npm ci
npm run convert
```

Codespaces e contentores de desenvolvimento: abra o repositório num Codespace. `.devcontainer/` disponibiliza Python e Node. Execute os comandos Python acima assim que iniciar.

## Comandos de compilação e teste

Antes de terminar, execute os comandos adequados às suas alterações. A integração contínua utiliza os mesmos comandos.

```bash
# Run every English notebook and check stored outputs
python .github/scripts/run_notebooks.py --timeout 300
# Fast check of stored outputs only (no execution)
python .github/scripts/run_notebooks.py --check-only

# Flask app: trains the model, then tests the home page and a prediction
python -m unittest discover -s 3-Web-App/1-Web-App/solution/web-app -p test_app.py -v

# ONNX app: model loads and makes one prediction
python -m pip install -r requirements-onnx.txt
python .github/scripts/smoke_onnx.py

# Quiz-app source lint only; do not run tests/build because they load excluded locale data
cd quiz-app && npm ci && npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'

# PDF export: sidebar order, link and image rewriting, and translation exclusions (run from the root)
npm ci && node --test .github/tests/pdf-export.test.mjs
```

- **Aulas de R:** instale os pacotes de `r-packages.txt` com `pak`, e depois renderize um com `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Ligações:** `lychee` valida o Markdown em inglês. O fluxo de trabalho em `.github/workflows/validate-content.yml` mostra os argumentos e as exclusões exatos. Corrija ou substitua as ligações inativas. Adicione um URL exato a `.lycheeignore` apenas depois de confirmar que a página está ativa, mas bloqueia verificadores automatizados. Associe cada exceção a uma âncora, para que as outras páginas no mesmo anfitrião continuem a ser verificadas.
- **Exclusões de notebooks:** `.github/scripts/run_notebooks.py` lista exemplos que não podem ser executados sem supervisão por serem exemplos iniciais ou exigirem conjuntos de dados ou pacotes externos. As falhas em qualquer bloco de notebook executado fazem falhar a validação; remova uma exclusão quando o respetivo pré-requisito estiver resolvido. A sua `LONG_RUNNING` tabela indica um tempo limite por célula mais longo para a solução Gymnasium, que demora cerca de 5 a 7 minutos a treinar.

## Estilo de código e convenções de conteúdo

- Escreva Python de acordo com a PEP 8, utilizando nomes claros e comentários curtos para os passos complexos.
- Utilize as APIs atuais: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` em vez de `append`, atribuição em vez de `inplace=True`, `gymnasium` em vez de `gym`, e não utilize aliases NumPy removidos, como `np.float` ou `np.int`.
- Nos notebooks, limpe ou volte a executar os resultados para que não contenham rastos de pilha nem avisos de descontinuação. Defina `random_state` para qualquer elemento aleatório, de modo a que os resultados sejam reproduzíveis. Nunca guarde segredos, tokens ou caminhos pessoais.
- Escrita: acessível a principiantes, acolhedora e encorajadora. Defina cada termo quando aparecer pela primeira vez e desenvolva o código do simples para o complexo.
- Mantenha a estrutura das aulas: README, notebook, solução, exercício e questionários. Mantenha estáveis os números das aulas, os IDs dos questionários, os nomes dos conjuntos de dados e as ligações. Se tiver de mudar o nome de algo, atualize todas as referências em inglês.
- Acessibilidade: texto alternativo significativo, texto descritivo para ligações (nunca «aqui»), e níveis de títulos pela ordem correta.
- Mantenha os excertos de código do README idênticos ao código do notebook ou da solução que descrevem.

## Dependências e segurança

- Os pacotes Python estão em `requirements.txt` (para os alunos), `requirements-dev.txt` (para os responsáveis pela manutenção), e `requirements-onnx.txt` (a dependência opcional do ONNX Runtime para testes rápidos). A aula de Flask também inclui `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Os pacotes Node estão em `package.json` (na raiz, para a exportação para PDF: `marked`, `parse5`, que analisa o HTML das aulas para que o conteúdo ativo possa ser removido, e `playwright-core`, que controla um navegador instalado e não transfere quaisquer) e `quiz-app/package.json`, cada um com um `package-lock.json`. Os ficheiros de bloqueio devem utilizar URLs de registos públicos.
- Consulte as versões atuais no PyPI, no npm e nas notas de lançamento do projeto no momento da execução. Não confie em versões de que se recorda e registe a fonte quando alterar uma versão mínima ou fixada.
- Atualize uma categoria de cada vez, execute os comandos correspondentes acima e mantenha `npm audit` sem vulnerabilidades de gravidade alta ou crítica.
- Nunca submeta segredos, chaves de API, tokens ou URLs privadas.
- Os fluxos de trabalho utilizam `permissions: contents: read` a menos que um trabalho necessite de mais, e fixam as ações a um SHA de commit completo, com a versão num comentário.
- O Dependabot abre atualizações semanais agrupadas para pip, npm, contentores de desenvolvimento, Docker e GitHub Actions (`.github/dependabot.yml`). Integre uma pull request do Dependabot apenas quando as verificações forem aprovadas e a alteração for uma atualização minor ou patch. Sinalize as atualizações major a um responsável pela manutenção.
- O pickle não é seguro para ficheiros não fidedignos. Carregue apenas modelos que tenha treinado e mantenha as aplicações Web como demonstrações de aprendizagem locais.

## Instruções para pull requests

- Crie um ramo a partir de `main` com um nome curto, como `fix/regression-lesson-3-typo`. Nunca force o envio para `main` nem contorne a proteção de ramos.
- Formato do título: `[Section] Brief description`, por exemplo `[Regression] Fix typo in lesson 5`.
- Mantenha cada pull request pequena e centrada num tema.
- Na descrição, indique o que foi alterado e porquê. Faça referência a issues com `Fixes #123`. Dê crédito aos colaboradores cujo trabalho utiliza como base.
- Antes de a abrir: execute os comandos relevantes acima, verifique se as ligações e imagens funcionam e confirme que nenhum caminho de tradução foi alterado.
- Assine o Microsoft Contributor License Agreement e siga o [Código de Conduta](CODE_OF_CONDUCT.md).
- As alterações a `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` e `CONTRIBUTING.md` exigem a revisão de um responsável humano pela manutenção.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->