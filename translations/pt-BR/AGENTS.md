# AGENTS.md

Instruções para agentes de programação que trabalham em **Machine Learning for Beginners**. Para a apresentação destinada a pessoas, leia [README.md](README.md). As regras para colaboradores estão em [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) e [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## As traduções estão fora do escopo

`translations/`, `translated_images/` e qualquer pasta aninhada chamada `translations` ou `translated_images` são geradas automaticamente pelo Co-op Translator.

- Nunca edite, execute lint, execute, valide, verifique links, renomeie, mova ou exclua arquivos nesses caminhos.
- Nunca traduza conteúdo manualmente. Edite apenas o código-fonte em inglês; o pipeline de tradução cuidará dele.
- Não inclua esses caminhos em nenhum script, pesquisa, filtro de caminho de workflow ou relatório que adicionar.
- Peça que uma solicitação de pull request que edite arquivos traduzidos manualmente os remova.
- Esta regra também se aplica a pastas aninhadas usadas por aplicativos, incluindo `quiz-app/src/assets/translations/`. Não inspecione arquivos nessas pastas nem execute comandos que os leiam; trate-os como indisponíveis e informe quando isso impedir uma verificação solicitada.

## Visão geral do projeto

Um curso gratuito e clássico de aprendizado de máquina para iniciantes, com duração de 12 semanas e 26 aulas. Cada aula usa dados reais de culturas de todo o mundo, então mantenha o tema de “viajar pelo mundo”, a ordem das aulas e o tom acolhedor.

| Pasta | Tópico |
| --- | --- |
| `1-Introduction/` | Fundamentos de ML, história, imparcialidade, técnicas |
| `2-Regression/` | Regressão com Python e R |
| `3-Web-App/` | Aplicativo Flask que disponibiliza um modelo serializado com pickle |
| `4-Classification/` | Classificadores, além do aplicativo ONNX em `4-Applied/` |
| `5-Clustering/` | Agrupamento |
| `6-NLP/` | Processamento de linguagem natural |
| `7-TimeSeries/` | Previsão com ARIMA e SVR |
| `8-Reinforcement/` | Q-learning e Gymnasium |
| `9-Real-World/` | Aplicações e IA responsável |
| `quiz-app/` | Aplicativo de questionários com Vue 3 e Vite (52 questionários) |
| `index.html` | Site Docsify (sem etapa de compilação) |

Uma pasta de aula normalmente contém `README.md`, `notebook.ipynb`, `solution/` (notebook Python e `solution/R/*.rmd`), `assignment.md` e `images/`. Mantenha o scikit-learn como biblioteca principal. O aprendizado profundo pertence ao AI-for-Beginners, não a este projeto.

## Comandos de configuração

Confira apenas o código-fonte em inglês (checkout esparso, execute uma vez após clonar):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Ambiente Python (Python 3.11 ou mais recente):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Ambiente R (abra os `.rmd` arquivos no RStudio ou no VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Aplicativo de questionários (Node.js 22.12 ou mais recente). Devido à exclusão de traduções, não inicie o aplicativo nem execute os testes de questionários/compilação: eles carregam a pasta aninhada `quiz-app/src/assets/translations/` . A CI instala dependências e executa lint apenas nos arquivos-fonte que não são de tradução.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Site Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Exportação para PDF (Node.js 22 ou mais recente, além do Google Chrome ou Microsoft Edge). `export-pdf.mjs` converte as aulas listadas em `docs/_sidebar.md` em `pdf/readme.pdf`. Ele nunca lê, vincula nem solicita pastas de tradução, e o navegador pode carregar apenas imagens locais em inglês. O HTML das aulas é analisado e tem scripts e outros conteúdos ativos removidos, e a página é renderizada com JavaScript desativado. Defina `PDF_BROWSER_PATH` para usar outro navegador baseado em Chromium. `pdf/readme.pdf` é a versão publicada, portanto não envie um PDF regenerado com alterações não relacionadas.

```bash
npm ci
npm run convert
```

Codespaces e contêineres de desenvolvimento: abra o repositório em um Codespace. `.devcontainer/` fornece Python e Node. Execute os comandos Python acima quando ele iniciar.

## Comandos de compilação e teste

Execute os comandos adequados às suas alterações antes de concluir. A CI usa os mesmos comandos.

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

- **Aulas de R:** instale os pacotes de `r-packages.txt` com `pak`, depois renderize um com `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Links:** `lychee` verifica o Markdown em inglês. O workflow em `.github/workflows/validate-content.yml` mostra os argumentos e as exclusões exatos. Corrija ou substitua links quebrados. Adicione uma URL exata a `.lycheeignore` somente depois de confirmar que a página está ativa, mas bloqueia verificadores automatizados. Ancore cada exceção para que outras páginas no mesmo host continuem sendo verificadas.
- **Exclusões de notebooks:** `.github/scripts/run_notebooks.py` lista exemplos que não podem ser executados sem supervisão por serem modelos iniciais ou exigirem conjuntos de dados ou pacotes externos. Falhas em qualquer bloco de notebook executado invalidam a validação; remova uma exclusão quando o pré-requisito for atendido. A tabela apresenta, para a solução do Gymnasium, que leva cerca de 5 a 7 minutos para treinar, um tempo limite maior por célula. `LONG_RUNNING` A tabela apresenta, para a solução do Gymnasium, que leva cerca de 5 a 7 minutos para treinar, um tempo limite maior por célula.

## Estilo de código e convenções de conteúdo

- Escreva Python seguindo a PEP 8, com nomes claros e comentários curtos para etapas complexas.
- Use APIs atuais: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` em vez de `append`atribuição em vez de `inplace=True`, `gymnasium` em vez de `gym`e não use aliases removidos do NumPy, como `np.float` ou `np.int`.
- Notebooks: limpe ou execute novamente as saídas para que nenhuma contenha rastreamentos de erro ou avisos de descontinuação. Defina `random_state` para qualquer elemento aleatório, para que os resultados sejam reproduzíveis. Nunca armazene segredos, tokens ou caminhos pessoais.
- Redação: acessível, acolhedora e encorajadora para iniciantes. Defina cada termo quando aparecer pela primeira vez e desenvolva o código do simples ao complexo.
- Mantenha a estrutura das aulas: README, notebook, solução, tarefa e questionários. Mantenha estáveis os números das aulas, os IDs dos questionários, os nomes dos conjuntos de dados e os links. Se precisar renomear algo, atualize todas as referências em inglês.
- Acessibilidade: texto alternativo significativo, texto descritivo para links (nunca “aqui”)e níveis de títulos em ordem.
- Mantenha os trechos de código do README idênticos ao código do notebook ou da solução que eles descrevem.

## Dependências e segurança

- Os pacotes Python ficam em `requirements.txt` (alunos), `requirements-dev.txt` (mantenedores), e `requirements-onnx.txt` (a dependência opcional do ONNX Runtime para teste de integridade). A aula de Flask também tem `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Os pacotes Node ficam em `package.json` (raiz, para a exportação de PDF: `marked`, `parse5`, que analisa o HTML das aulas para que o conteúdo ativo possa ser removido, e `playwright-core`, que controla um navegador instalado e não baixa nenhum) e `quiz-app/package.json`, cada um com um `package-lock.json`. Os arquivos de lock devem usar URLs de registros públicos.
- Consulte as versões atuais no PyPI, no npm e nas notas de versão do projeto no momento da execução. Não confie em versões de memória e registre a fonte ao alterar uma versão mínima ou fixa.
- Atualize um tema por vez, execute os comandos correspondentes acima e mantenha `npm audit` sem vulnerabilidades de gravidade alta ou crítica.
- Nunca envie segredos, chaves de API, tokens ou URLs privadas.
- Os workflows usam `permissions: contents: read` a menos que um job precise de mais, e fixam as actions em um SHA de commit completo, com a versão em um comentário.
- O Dependabot abre atualizações semanais agrupadas para pip, npm, devcontainers, Docker e GitHub Actions (`.github/dependabot.yml`). Mescle uma solicitação de pull request do Dependabot somente quando as verificações forem aprovadas e a alteração for uma atualização menor ou de correção. Sinalize atualizações principais para um mantenedor.
- Pickle não é seguro para arquivos não confiáveis. Carregue apenas modelos que você mesmo treinou e mantenha os aplicativos web como demonstrações locais de aprendizado.

## Instruções para solicitações de pull request

- Crie um branch a partir de `main` com um nome curto, como `fix/regression-lesson-3-typo`. Nunca force o envio para `main` nem ignore a proteção do branch.
- Formato do título: `[Section] Brief description`, por exemplo `[Regression] Fix typo in lesson 5`.
- Mantenha cada solicitação de pull request pequena e focada em um único tema.
- Na descrição, diga o que mudou e por quê. Vincule os problemas com `Fixes #123`. Dê crédito aos colaboradores cujo trabalho serviu de base para o seu.
- Antes de abrir a solicitação: execute os comandos relevantes acima, verifique se os links e as imagens funcionam e confirme que nenhum caminho de tradução foi alterado.
- Assine o Contrato de Licença de Contribuidor da Microsoft e siga o [Código de Conduta](CODE_OF_CONDUCT.md).
- Alterações em `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` e `CONTRIBUTING.md` precisam ser revisadas por um mantenedor humano.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->