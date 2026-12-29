# Fuentes que respaldan el léxico de riesgo (Fase 4)

> Búsqueda realizada el 14-nov-2026. Las citas están **parafraseadas** (no se copian textos) y cada una indica
> a qué decisión del léxico (`config/risk_lexicon.yaml`) respalda. **Esto no sustituye la revisión de
> psicología / Bienestar**: son referencias para que el revisor pueda contrastar el borrador.

## 1. Qué muestra la literatura (y qué NO muestra)

| # | Fuente | Qué aporta (paráfrasis) | Decisión que respalda |
|---|--------|-------------------------|-----------------------|
| 1 | Ortega et al., *The First Multilingual Model For The Detection of Suicide Texts*, SumEval 2025. <https://aclanthology.org/2025.sumeval-2.1.pdf> · <https://arxiv.org/html/2412.14323v1> | Señala que casi toda la investigación sobre detección de ideación suicida se hace en inglés y que faltan recursos en otros idiomas (corpus, léxicos, modelos); usa un conjunto de tuits en español como base. | **Laguna:** no existe un léxico público validado de riesgo para español colombiano; por eso el léxico es un borrador que debe construir/validar psicología con datos locales. |
| 2 | Ramírez-Cifuentes et al., *Detection of Suicidal Ideation on Social Media: Multimodal, Relational, and Behavioral Analysis*, J Med Internet Res 22(7), 2020. DOI 10.2196/17758 · <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7381053/> | Evalúa riesgo de ideación suicida en usuarios hispanohablantes de Twitter; encuentra diferencias estadísticas entre grupos de riesgo y controles en atributos textuales y de comportamiento, y usa grupos de control que SÍ mencionan términos de salud mental. | Justifica incluir **frases neutras/idiomáticas y casos "enfocados"** en el conjunto de prueba: mencionar vocabulario de malestar no implica riesgo alto. |
| 3 | Valeriano, Condori-Larico & Sulla-Torres, *Detection of suicidal intent in Spanish language social networks using machine learning*. <https://www.suicideinfo.ca/?p=149415> | Propone un clasificador de frases con ideación suicida en español y concluye que es posible clasificarlas con buena exactitud usando representaciones semánticas. | Respalda que el **encoder/LLM** (Fases 5+) complemente a las reglas; las reglas son la red de seguridad de máxima prioridad. |
| 4 | *Assessment of supervised classifiers for the task of detecting messages with suicidal ideation* (Life Corpus, bilingüe inglés-español). <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7399252/> | Describe un corpus bilingüe construido desde redes sociales y medido con acuerdo entre anotadores. | Referencia para **construir en el futuro un conjunto de frases anotadas con acuerdo entre revisores** (el actual `tests/data/risk_phrases.yaml` es un borrador sin anotación doble). |
| 5 | Al-Halabí et al., *Validación de la versión en español de la Columbia-Suicide Severity Rating Scale*, Rev Psiquiatr Salud Ment 9(3), 2016. DOI 10.1016/j.rpsm.2016.02.002 · <https://www.elsevier.es/doi-resolver-10.1016/j.rpsmen.2016.06.004> | Versión validada en español de la C-SSRS: cubre el espectro completo de ideación y conducta suicida y distingue la conducta suicida de la autolesión no suicida. | **Categorías:** separar `ideacion_suicida` (deseo de morir, método, plan, intención) de `autolesion`. |
| 6 | Validación de la C-SSRS en adolescentes hispanohablantes latinoamericanos, *Colombia Médica* 48(4), 2017. DOI 10.25100/cm.v48i4.2294 · <https://colombiamedica.univalle.edu.co/colombiamedica311/index.php/comedica/article/view/2294> | Primera validación en adolescentes de América Latina; factores separados de ideación y conducta. | Mismo criterio de categorías; contexto latinoamericano. |
| 7 | Frontiers in Public Health 11:1157581 (2023), C-SSRS en versión en línea para población mexicana. DOI 10.3389/fpubh.2023.1157581 · <https://www.frontiersin.org/articles/10.3389/fpubh.2023.1157581/full> | Evalúa ideación, intensidad y conducta (incluye acciones preparatorias e intentos interrumpidos). | Incluir **conductas preparatorias** ("despedirme", "dejar una carta", acceso a método) como patrones HIGH. |
| 8 | Validation of the Colombian–Spanish Suicidality Scale…, *J Clin Med* 13(24):7782, 2024. <https://ouci.dntb.gov.ua/works/4KQQawr9> | Valida en muestra colombiana una escala breve de 8 ítems para tamizaje de riesgo suicida; cita a Beck sobre ideación e intención, y a Oquendo sobre la **ideación pasiva** como marcador de conducta suicida. | Incluir **ideación pasiva** ("ojalá no despertar", "mejor no existir") como HIGH: es un marcador y no debe subestimarse. |
| 9 | Beck et al.: *Hopelessness and suicidal behavior* (JAMA 1975, 234:1146) y *Relationship between hopelessness and ultimate suicide* (Am J Psychiatry 1990, 147:190), citados en 8 y en <https://ouci.dntb.gov.ua/works/4Y5JdOM4> (Argentina: la desesperanza pesa más sobre la ideación que sobre los intentos). | La desesperanza es un predictor clásico de suicidio posterior. | Categorías `desesperanza_severa` (HIGH) y `desesperanza_moderada` (MEDIUM). |
| 10 | Preprint *Examining Spanish-Language Pro-NSSI Posts on Tumblr* (2025, no revisado por pares). <https://www.preprints.org/manuscript/202501.0861> | En publicaciones en español sobre autolesión predominan palabras de emoción negativa, tristeza, salud y muerte; hay mezcla de idiomas (cambio de código) al hablar de autolesión. | Patrones de `autolesion` con vocabulario en español **y** anglicismos frecuentes ("cutting", "self harm"). |
| 11 | Martín Muñoz & Atauri Mezquida, *Comunidad digital de autolesiones infantiles en TikTok*. <https://visualcompublications.es/revVISUAL/article/view/5292> · Jóvenes creadores…, metalenguajes en X. <https://revistas.up.edu.mx/rpc/article/view/2984> | Los jóvenes crean argot, hashtags y emojis para hablar de autolesión **evadiendo la moderación**. | Justifica los **eufemismos y variantes ortográficas** en el léxico y la necesidad de actualizarlo con regularidad. |
| 12 | Martínez Romo et al., *Detección de indicios de autolesiones no suicidas en informes médicos de psiquiatría mediante el análisis del lenguaje*, Procesamiento del Lenguaje Natural 69 (2022). <https://produccioncientifica.ucm.es/documentos/6365b94b4f146a75b318da82?lang=de> | Sistema supervisado para detectar autolesión; el clasificador clásico con rasgos propios destacó por detectar mejor los casos positivos y ser más explicable. | Respalda un **detector por reglas explicable** como primera línea (se puede auditar qué categoría disparó). |
| 13 | Investigación de la UNAM sobre ideas suicidas en redes (nota de prensa). <https://mexicanist.com/l/study-to-identify-suicidal-thoughts-in-social-networks> | Compara el léxico de grupos de usuarios frente a textos aleatorios con técnicas de lingüística computacional. | Apoya construir el léxico por **comparación con corpus de control**, tarea pendiente con datos de la UPTC. |

## 2. Lo que la búsqueda NO encontró (pendientes)

1. **No se halló** un léxico público de riesgo suicida en **español coloquial colombiano** (jerga, regionalismos
   boyacenses/universitarios). Las expresiones coloquiales del borrador (p. ej. "me quiero ir de este mundo",
   "ya no aguanto esta vida") salen del conocimiento general del español y **no están respaldadas por un corpus
   colombiano**. Psicología de la UPTC debe añadir y validar expresiones propias de la región.
2. **No se halló** una referencia con tasas de recall de reglas léxicas en español; la meta de recall HIGH ≥ 0,95
   se mide únicamente sobre `tests/data/risk_phrases.yaml` (borrador de 60+ frases del equipo técnico) y **no es
   una estimación del recall real** con estudiantes.
3. Los **teléfonos de ayuda** no se citan aquí ni en el código: los aporta y verifica Bienestar (marcadores
   `[[TELEFONO_BIENESTAR]]`, `[[LINEA_NACIONAL]]`).

## 3. Cómo se usó cada fuente

- Las **categorías y niveles** (`ideacion_suicida`, `autolesion`, `violencia_hacia_otros`, `desesperanza_severa`,
  `desesperanza_moderada`, `malestar_agudo`) siguen la distinción de la C-SSRS (fuentes 5–7) y el papel de la
  desesperanza (fuente 9).
- La **política "ante la duda, el nivel más alto"** y la ausencia de manejo de negaciones se justifican por el costo
  asimétrico (falso negativo ≫ falso positivo) y por la ideación pasiva (fuente 8).
- El léxico lleva `revisado_por: PENDIENTE`; ninguna de estas fuentes valida el contenido final.
