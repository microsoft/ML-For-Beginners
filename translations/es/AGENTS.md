# AGENTS.md

Instrucciones para agentes de programación que trabajan en **Machine Learning for Beginners**. Para la introducción para personas, lee [README.md](README.md). Las normas para las personas están en [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) y [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Las traducciones están fuera de los límites

`translations/`, `translated_images/` y cualquier carpeta anidada llamada `translations` o `translated_images` se generan automáticamente con Co-op Translator.

- Nunca edites, analices, ejecutes, valides, compruebes enlaces, cambies de nombre, muevas ni elimines archivos en estas rutas.
- Nunca traduzcas contenido manualmente. Edita únicamente el texto fuente en inglés; el flujo de traducción lo procesará.
- Excluye estas rutas de todos los scripts, búsquedas, filtros de rutas de flujos de trabajo e informes que añadas.
- Se debe pedir que se eliminen las ediciones manuales de archivos traducidos en las solicitudes de incorporación de cambios.
- Esta regla también se aplica a las carpetas anidadas que usan las aplicaciones, incluidas `quiz-app/src/assets/translations/`. No inspecciones ni ejecutes comandos que lean archivos de estas carpetas; considéralas no disponibles e informa cuando eso impida una comprobación solicitada.

## Descripción general del proyecto

Un curso gratuito de aprendizaje automático clásico para principiantes, de 12 semanas y 26 lecciones. Cada lección usa datos reales de culturas de todo el mundo, así que conserva el tema de «viajar por el mundo», el orden de las lecciones y el tono cordial.

| Carpeta | Tema |
| --- | --- |
| `1-Introduction/` | Fundamentos del aprendizaje automático, historia, equidad, técnicas |
| `2-Regression/` | Regresión con Python y R |
| `3-Web-App/` | Aplicación Flask que sirve un modelo serializado con pickle |
| `4-Classification/` | Clasificadores y la aplicación ONNX en `4-Applied/` |
| `5-Clustering/` | Agrupamiento |
| `6-NLP/` | Procesamiento del lenguaje natural |
| `7-TimeSeries/` | Predicción con ARIMA y SVR |
| `8-Reinforcement/` | Q-learning y Gymnasium |
| `9-Real-World/` | Aplicaciones e IA responsable |
| `quiz-app/` | Aplicación de cuestionarios con Vue 3 y Vite (52 cuestionarios) |
| `index.html` | Sitio de Docsify (sin paso de compilación) |

Una carpeta de lección normalmente contiene `README.md`, `notebook.ipynb`, `solution/` (cuaderno de Jupyter de Python y `solution/R/*.rmd`), `assignment.md` y `images/`. Mantén scikit-learn como biblioteca principal. El aprendizaje profundo corresponde a AI-for-Beginners, no aquí.

## Comandos de configuración

Clona únicamente el código fuente en inglés (extracción parcial, ejecutar una vez después de clonar):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Entorno de Python (Python 3.11 o posterior):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Entorno de R (abre los `.rmd` archivos en RStudio o VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Aplicación de cuestionarios (Node.js 22.12 o posterior). Según la exclusión de traducciones, no inicies la aplicación ni ejecutes las pruebas de cuestionarios/compilación: cargan la carpeta anidada `quiz-app/src/assets/translations/` . CI instala las dependencias y analiza únicamente los archivos fuente que no son de traducción.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Sitio de Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Exportación a PDF (Node.js 22 o posterior, además de Google Chrome o Microsoft Edge). `export-pdf.mjs` convierte las lecciones enumeradas en `docs/_sidebar.md` en `pdf/readme.pdf`. Nunca lee, enlaza ni solicita carpetas de traducción, y el navegador solo puede cargar imágenes locales en inglés. El HTML de las lecciones se analiza y se limpia de scripts y otros contenidos activos, y la página se muestra con JavaScript desactivado. Configura `PDF_BROWSER_PATH` para usar otro navegador basado en Chromium. `pdf/readme.pdf` es la copia publicada, así que no confirmes un PDF regenerado con cambios no relacionados.

```bash
npm ci
npm run convert
```

Codespaces y contenedores de desarrollo: abre el repositorio en un Codespace. `.devcontainer/` Incluye Python y Node. Ejecuta los comandos de Python anteriores cuando se inicie.

## Comandos de compilación y pruebas

Antes de terminar, ejecuta lo que corresponda a tus cambios. CI usa los mismos comandos.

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

- **Lecciones de R:** instala los paquetes de `r-packages.txt` con `pak`, y luego renderiza uno con `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Enlaces:** `lychee` comprueba el Markdown en inglés. El flujo de trabajo en `.github/workflows/validate-content.yml` muestra los argumentos y exclusiones exactos. Corrige o reemplaza los enlaces rotos. Añade una URL exacta a `.lycheeignore` solo después de confirmar que la página está activa, pero bloquea los verificadores automatizados. Añade un ancla a cada excepción para que se sigan comprobando otras páginas del mismo sitio.
- **Exclusiones de cuadernos:** `.github/scripts/run_notebooks.py` enumera ejemplos que no se pueden ejecutar sin supervisión porque son plantillas o requieren conjuntos de datos o paquetes externos. Los errores en cualquier bloque ejecutado del cuaderno hacen que falle la validación; elimina una exclusión cuando se haya resuelto su requisito previo. La `LONG_RUNNING` tabla proporciona la solución de Gymnasium, que tarda unos 5 a 7 minutos en entrenarse, un tiempo de espera más largo por celda.

## Estilo de código y convenciones de contenido

- Escribe Python según PEP 8, con nombres claros y comentarios breves para los pasos complicados.
- Usa API actuales: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` en lugar de `append`asignación en lugar de `inplace=True`, `gymnasium` en lugar de `gym`, y no uses alias de NumPy eliminados, como `np.float` o `np.int`.
- En los cuadernos: borra o vuelve a ejecutar los resultados para que no contengan seguimientos de errores ni advertencias de obsolescencia. Establece `random_state` para cualquier valor aleatorio, de modo que los resultados sean reproducibles. Nunca guardes secretos, tokens ni rutas personales.
- Redacción: accesible, acogedora y alentadora para principiantes. Define cada término la primera vez que aparece y desarrolla el código de lo sencillo a lo complejo.
- Mantén la estructura de las lecciones: README, cuaderno, solución, tarea y cuestionarios. Mantén estables los números de las lecciones, los ID de los cuestionarios, los nombres de los conjuntos de datos y los enlaces. Si debes cambiar el nombre de algo, actualiza todas las referencias en inglés.
- Accesibilidad: texto alternativo significativo, texto descriptivo para los enlaces (nunca «aquí»), y niveles de encabezado en orden.
- Mantén idénticos los fragmentos de código del README y el código del cuaderno o la solución que describen.

## Dependencias y seguridad

- Los paquetes de Python se encuentran en `requirements.txt` (para estudiantes), `requirements-dev.txt` (para responsables del mantenimiento), y `requirements-onnx.txt` (la dependencia opcional de ONNX Runtime para pruebas de humo). La lección de Flask también tiene `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Los paquetes de Node se encuentran en `package.json` (la raíz, para la exportación a PDF: `marked`, `parse5`, que analiza el HTML de las lecciones para poder eliminar el contenido activo, y `playwright-core`, que controla un navegador instalado y no descarga ninguno) y `quiz-app/package.json`, cada uno con una `package-lock.json`. Los archivos de bloqueo deben usar URL de registros públicos.
- Consulta las versiones actuales en PyPI, npm y las notas de lanzamiento del proyecto en el momento de hacer el cambio. No te bases en versiones que recuerdes y registra la fuente cuando cambies una versión mínima o fijada.
- Actualiza un tema a la vez, ejecuta los comandos correspondientes anteriores y mantén `npm audit` sin vulnerabilidades de gravedad alta o crítica.
- Nunca confirmes secretos, claves de API, tokens ni URL privadas.
- Los flujos de trabajo usan `permissions: contents: read` salvo que un trabajo necesite más, y fijan las acciones a un SHA de confirmación completo con la versión en un comentario.
- Dependabot abre actualizaciones semanales agrupadas para pip, npm, devcontainers, Docker y GitHub Actions (`.github/dependabot.yml`). Integra una solicitud de incorporación de cambios de Dependabot solo cuando las comprobaciones pasen y el cambio sea una actualización menor o de parche. Marca las actualizaciones principales para que las revise una persona responsable del mantenimiento.
- Pickle no es seguro para archivos que no sean de confianza. Carga únicamente modelos que hayas entrenado tú y mantén las aplicaciones web como demostraciones locales de aprendizaje.

## Instrucciones para solicitudes de incorporación de cambios

- Crea una rama a partir de `main` con un nombre breve, como `fix/regression-lesson-3-typo`. Nunca fuerces la inserción en `main` ni omitas la protección de ramas.
- Formato del título: `[Section] Brief description`, por ejemplo `[Regression] Fix typo in lesson 5`.
- Mantén cada solicitud de incorporación de cambios pequeña y centrada en un tema.
- En la descripción, explica qué cambió y por qué. Enlaza las incidencias con `Fixes #123`. Da crédito a las personas colaboradoras cuyo trabajo uses como base.
- Antes de abrirla: ejecuta los comandos pertinentes anteriores, comprueba que los enlaces y las imágenes funcionen y confirma que no haya cambiado ninguna ruta de traducción.
- Firma el Acuerdo de licencia de colaborador de Microsoft y sigue el [Código de conducta](CODE_OF_CONDUCT.md).
- Los cambios en `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` y `CONTRIBUTING.md` deben ser revisados por una persona responsable del mantenimiento.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->