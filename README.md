# Análisis temático de proyectos de investigación

**Asignatura:** Procesamiento de Datos  
**Titulación:** Máster en Ingeniería de Telecomunicación

## 1. Introducción

Este proyecto tiene como objetivo estudiar diferentes técnicas de Machine Learning para clasificar automáticamente proyectos de investigación según su temática científica.

Para ello, se utiliza un conjunto de datos de proyectos financiados por la Comisión Europea dentro del programa Horizonte 2020 (H2020). La clasificación se realiza a partir de los resúmenes de los proyectos, utilizando las categorías temáticas definidas en la taxonomía EuroSciVoc.

A lo largo del trabajo se comparan distintas formas de representar el texto, como TF-IDF, Word2Vec y embeddings obtenidos mediante Transformers, junto con diferentes modelos de clasificación, incluyendo SVM y redes neuronales.

La evaluación se realiza mediante las métricas accuracy y F1-macro. Además, se analizan los errores de clasificación, la incertidumbre de los resultados y la influencia de los metadatos administrativos mediante una extensión adicional.

El objetivo final es comparar el rendimiento de las diferentes alternativas y estudiar qué técnicas resultan más adecuadas para identificar la temática de los proyectos de investigación.

## 2. Conjunto de datos y preparación

### 2.1. Descripción del conjunto de datos

El conjunto de datos utilizado corresponde a proyectos de investigación financiados por la Comisión Europea mediante el programa Horizonte 2020 (H2020). La información original se encuentra en el archivo `projects.xlsx`, que contiene 35.378 proyectos.

Para cada proyecto se dispone de su identificador, título, resumen, fechas de ejecución, información económica, países participantes y códigos de clasificación científica. El archivo `SciVocCodes.xlsx` permite relacionar estos códigos con las categorías de la taxonomía EuroSciVoc.

El objetivo del trabajo es predecir la categoría científica de segundo nivel a partir del resumen de cada proyecto.

### 2.2. Selección y clasificación de los proyectos

Como algunos proyectos tienen asociados varios códigos EuroSciVoc, se decidió utilizar el primer código válido de cada proyecto que permitiera identificar una categoría de segundo nivel.

Se descartaron los registros para los que no fue posible obtener una categoría válida. De los 35.378 proyectos originales, se conservaron 31.982, distribuidos en 39 categorías de segundo nivel, pertenecientes a 6 áreas generales de primer nivel.

![Distribución de proyectos por categoría EuroSciVoc de nivel 2](graficas/distribucion_clases_nivel2.png)

La distribución de los proyectos no es uniforme entre las 39 categorías. Este desequilibrio debe tenerse en cuenta al evaluar los modelos, ya que una buena proporción global de aciertos no garantiza un rendimiento adecuado en las categorías menos representadas.

### 2.3. Análisis exploratorio del conjunto de datos

Además de estudiar la distribución de categorías, se analizaron la longitud de los resúmenes, la evolución temporal de los proyectos y los países encargados de su coordinación.

**Longitud de los resúmenes**

![Distribución de la longitud de los resúmenes](graficas/longitud_resumenes.png)

Los 31.982 resúmenes utilizados tienen una longitud media aproximada de 265 palabras y una mediana de 276 palabras. El percentil 95 se sitúa en 307 palabras, aunque existen documentos considerablemente más largos. Estas diferencias de longitud resultan relevantes al elegir cómo representar los textos y al establecer los límites de entrada de los modelos Transformer.

**Proyectos por año de inicio**

![Distribución de proyectos según el año de inicio](graficas/proyectos_por_anio.png)

La mayor parte de los proyectos del conjunto seleccionado comenzó entre 2015 y 2021. El año con más proyectos es 2019, con 4.799 registros. Esta gráfica permite contextualizar temporalmente los datos utilizados en el estudio.

**Proyectos según el país coordinador**

![Los 15 países con mayor número de proyectos coordinados](graficas/proyectos_por_pais.png)

Los países con mayor número de proyectos coordinados en el conjunto analizado son Reino Unido (5.027), España (3.929) y Alemania (3.466). La gráfica representa los 15 países con más proyectos y muestra que el volumen de coordinación no se distribuye por igual entre países. Esta información permite completar la descripción de los datos, aunque no se utiliza como entrada en los modelos del proyecto básico.

### 2.4. División de los datos

Los proyectos se dividieron en tres conjuntos independientes:

| Conjunto | Número de proyectos | Porcentaje aproximado |
|---|---:|---:|
| Entrenamiento | 19.188 | 60 % |
| Validación | 6.397 | 20 % |
| Prueba | 6.397 | 20 % |
| **Total** | **31.982** | **100 %** |

Se utilizó `StratifiedGroupKFold` de Scikit-learn, agrupando los proyectos que compartían resúmenes idénticos para evitar que aparecieran en diferentes conjuntos. También se buscó mantener una distribución adecuada de las categorías.

El conjunto de entrenamiento se utilizó para ajustar los modelos, el de validación para comparar configuraciones y el de prueba para evaluar los resultados finales.

### 2.5. Preprocesamiento y análisis del texto

Para las representaciones basadas en TF-IDF y Word2Vec se realizó un procesamiento de los resúmenes mediante spaCy y su modelo de inglés `en_core_web_sm`.

Se eliminaron las palabras vacías y los elementos que no estaban formados únicamente por letras. Además, se aplicó lematización, se convirtieron los términos a minúsculas y se conservaron únicamente las palabras con al menos tres caracteres.

Este procesamiento permitió reducir las variaciones de las palabras y preparar los documentos para su representación numérica.

Para los modelos basados en Transformers se conservaron los resúmenes originales, utilizando la tokenización correspondiente al modelo preentrenado.

Para completar el análisis exploratorio del contenido textual, se estudiaron las palabras más frecuentes después del preprocesamiento. Este recuento se realizó únicamente con los resúmenes del conjunto de entrenamiento.

**Términos más frecuentes**

![Los 20 términos más frecuentes en los resúmenes de entrenamiento](graficas/terminos_frecuentes_entrenamiento.png)

Entre los términos con mayor número de apariciones se encuentran *project*, *new*, *research*, *system*, *develop* y *technology*. Son palabras habituales en descripciones de proyectos científicos y tecnológicos. Su elevada frecuencia no implica que sean las más útiles para diferenciar categorías, porque muchas pueden aparecer en áreas de investigación distintas.

**Nube de palabras**

![Nube de palabras de los resúmenes de entrenamiento](graficas/nube_palabras_entrenamiento.png)

La nube de palabras representa visualmente los términos más frecuentes del conjunto de entrenamiento: cuanto mayor es una palabra, mayor es su frecuencia. Predominan términos generales como *project*, *research*, *system* y *development*, junto con otros más relacionados con áreas concretas, como *energy* o *cell*. Esta visualización complementa el gráfico de frecuencias y ayuda a comprender el vocabulario del corpus antes de construir las representaciones TF-IDF, Word2Vec y DistilBERT.

## 3. Metodología y modelos de clasificación

Para estudiar la influencia de las distintas representaciones del texto, se han entrenado varios modelos utilizando las mismas particiones de entrenamiento, validación y prueba.

El rendimiento se ha evaluado mediante accuracy y F1-macro. Esta segunda métrica resulta especialmente importante porque las 39 categorías no tienen el mismo número de proyectos y permite valorar el comportamiento del clasificador en las clases minoritarias.

### 3.1. Modelo de referencia

En primer lugar, se estableció un modelo de referencia que asigna siempre la categoría más frecuente del conjunto de entrenamiento (*biological sciences*). En el conjunto de validación obtuvo un **accuracy del 10,83 %** y un **F1-macro de 0,0050**.

Este resultado permite comprobar cuánto mejoran los modelos entrenados respecto a una estrategia sencilla que no tiene en cuenta el contenido de los resúmenes.

### 3.2. TF-IDF y SVM lineal

La primera representación utilizada fue TF-IDF, que asigna pesos a los términos en función de su frecuencia dentro de cada documento y de su presencia en el conjunto de entrenamiento.

Se utilizó `TfidfVectorizer` de Scikit-learn con las siguientes características:

- Palabras individuales y pares de palabras (*unigramas y bigramas*).
- Frecuencia mínima de aparición en 3 documentos.
- Frecuencia máxima del 95 % de los documentos.
- Un máximo de 50.000 características.
- Frecuencia de términos sublineal y normalización L2.

El vocabulario y los pesos TF-IDF se ajustaron únicamente con los datos de entrenamiento.

Posteriormente, se entrenó un clasificador SVM lineal mediante `LinearSVC`. Para seleccionar su configuración, se compararon valores del parámetro de regularización `C` de 0,1, 1 y 10, tanto con pesos balanceados como sin ellos.

La selección se realizó utilizando el F1-macro del conjunto de validación.

![Curva de validación del SVM con TF-IDF](graficas/curva_validacion_svm_tfidf.png)

### 3.3. Word2Vec y SVM lineal

Como segunda representación, se utilizó Word2Vec para obtener vectores que representaran las relaciones entre las palabras.

El modelo se entrenó con los textos procesados del conjunto de entrenamiento, utilizando vectores de 200 dimensiones, una ventana de contexto de 5 palabras, una frecuencia mínima de 5 apariciones y el algoritmo Skip-gram durante 5 épocas.

Para representar cada proyecto, se calculó la media de los vectores de las palabras conocidas presentes en su resumen. Las palabras fuera de vocabulario (OOV) se omitieron; cuando un documento no contenía ninguna palabra con vector disponible, se utilizó un vector de ceros. En validación se detectó un documento en esta situación.

A continuación, los vectores obtenidos se estandarizaron mediante `StandardScaler`, ajustado únicamente sobre el conjunto de entrenamiento.

Finalmente, se entrenó un SVM lineal y se compararon diferentes configuraciones de regularización y ponderación de clases, seleccionando la mejor mediante el F1-macro de validación.

### 3.4. Embeddings de DistilBERT y SVM

Como tercera representación del texto, se utilizó el modelo preentrenado `distilbert-base-uncased` de Hugging Face.

En este primer experimento, DistilBERT se empleó como extractor de características, manteniendo congelados sus parámetros. Por tanto, no se modificaron sus pesos durante la obtención de los embeddings.

Los resúmenes originales se procesaron mediante el tokenizador de DistilBERT, con una longitud máxima de 512 tokens. Para obtener una representación de cada proyecto, se calculó la media de los vectores de los tokens válidos, teniendo en cuenta la máscara de atención.

De este modo, cada proyecto quedó representado mediante un vector de 768 dimensiones.

Los embeddings se estandarizaron utilizando `StandardScaler`, ajustado exclusivamente sobre los datos de entrenamiento. Posteriormente, se entrenó un SVM lineal y se compararon configuraciones con y sin ponderación balanceada de clases, utilizando el F1-macro de validación para seleccionar el modelo.

### 3.5. Red neuronal con PyTorch

A partir de los embeddings obtenidos con DistilBERT, se desarrolló una red neuronal mediante PyTorch para comprobar si un clasificador neuronal podía mejorar los resultados del SVM.

La arquitectura utilizada fue una red neuronal completamente conectada, con las siguientes capas:

- Capa de entrada de 768 características.
- Capa oculta de 256 neuronas.
- Función de activación ReLU.
- Capa Dropout con probabilidad de 0,3.
- Capa de salida de 39 neuronas, una por categoría científica.

Para el entrenamiento se utilizó la función de pérdida `CrossEntropyLoss` y el optimizador Adam, con una tasa de aprendizaje de 0,001 y lotes de 64 proyectos.

Inicialmente se entrenó durante 12 épocas y posteriormente se amplió el entrenamiento hasta completar 20. Después de cada época se evaluó el modelo utilizando el conjunto de validación y se guardaron los pesos cuando mejoraba el F1-macro.

La mejor configuración se obtuvo en la época 9, con un F1-macro de validación de 0,3095. Se conservaron sus pesos para realizar posteriormente la evaluación sobre el conjunto de prueba.

![Evolución del F1-macro de la red neuronal PyTorch](graficas/f1_red_pytorch.png)

![Evolución de la pérdida de entrenamiento de la red PyTorch](graficas/perdida_red_pytorch.png)

### 3.6. Fine-tuning de DistilBERT

Finalmente, se realizó un ajuste fino (*fine-tuning*) de DistilBERT para adaptar directamente el modelo preentrenado a la clasificación de las 39 categorías científicas.

A diferencia del experimento anterior con embeddings congelados, en este caso se actualizaron los parámetros de DistilBERT durante el entrenamiento, junto con la capa de clasificación.

Se utilizó `AutoModelForSequenceClassification` y la herramienta `Trainer` de Hugging Face.

La configuración principal fue la siguiente:

| Parámetro | Valor |
|---|---|
| Modelo preentrenado | `distilbert-base-uncased` |
| Número de categorías | 39 |
| Épocas | 3 |
| Tamaño de lote de entrenamiento | 8 |
| Tamaño de lote de validación | 16 |
| Acumulación de gradientes | 2 |
| Tasa de aprendizaje | 0,00002 |
| Weight decay | 0,01 |
| Longitud máxima | 512 tokens |
| Precisión mixta | FP16 |
| Semilla aleatoria | 42 |

El modelo se evaluó al finalizar cada época, utilizando el F1-macro de validación como criterio de selección. Al terminar el entrenamiento, se recuperó y guardó la versión que había obtenido el mejor resultado.

Este experimento permitió comparar el uso de un Transformer como extractor fijo de características frente a su adaptación mediante fine-tuning.

![Evolución del F1-macro durante el fine-tuning de DistilBERT](graficas/f1_finetuning_distilbert.png)

![Evolución de la pérdida durante el fine-tuning de DistilBERT](graficas/perdida_finetuning_distilbert.png)

## 4. Resultados experimentales

### 4.1. Comparación de los modelos

Una vez entrenados los distintos clasificadores, se evaluó su rendimiento sobre los conjuntos de validación y prueba. Para comparar los resultados se utilizaron las métricas accuracy y F1-macro.

Los resultados obtenidos fueron los siguientes:

| Modelo | Accuracy validación | F1-macro validación | Accuracy prueba | F1-macro prueba |
|---|---:|---:|---:|---:|
| TF-IDF + SVM | 0,5356 | 0,4103 | 0,5298 | 0,4100 |
| Word2Vec + SVM | 0,4627 | 0,2922 | 0,4410 | 0,2867 |
| DistilBERT congelado + SVM | 0,4116 | 0,2601 | 0,3958 | 0,2453 |
| DistilBERT + red PyTorch | 0,4576 | 0,3095 | 0,4479 | 0,3052 |
| DistilBERT con fine-tuning | 0,5673 | 0,3288 | 0,5554 | 0,3161 |

![Comparación general de los modelos](graficas/comparacion_general_modelos.png)

### 4.2. Análisis de los resultados

El modelo basado en TF-IDF y SVM lineal consiguió el mejor F1-macro, con un valor de 0,4100 en el conjunto de prueba. Esto indica que fue el modelo que ofreció un mejor equilibrio en la clasificación de las 39 categorías científicas.

Por otro lado, DistilBERT con fine-tuning obtuvo el mayor accuracy, alcanzando un 55,54 % en prueba. Sin embargo, su F1-macro fue inferior al de TF-IDF, lo que indica que su mayor proporción global de aciertos no se tradujo en un mejor comportamiento equilibrado entre todas las categorías.

El modelo Word2Vec + SVM obtuvo resultados intermedios, con un F1-macro de 0,2867 en prueba. Por su parte, la representación mediante embeddings de DistilBERT congelado y SVM alcanzó un F1-macro de 0,2453.

Al utilizar estos mismos embeddings como entrada de una red neuronal desarrollada con PyTorch, el F1-macro aumentó hasta 0,3052, superando al clasificador SVM basado en embeddings congelados.

En conjunto, los resultados muestran que una representación tradicional como TF-IDF, combinada con un SVM lineal, puede resultar muy competitiva para esta tarea. También se observa que el fine-tuning de DistilBERT mejora el accuracy, aunque no consigue superar a TF-IDF en F1-macro.

### 4.3. Selección del modelo

Teniendo en cuenta que las categorías del conjunto de datos presentan diferentes frecuencias, se considera el F1-macro como la métrica principal para comparar los clasificadores.

De acuerdo con los resultados de validación, se seleccionó TF-IDF + SVM como el modelo principal del proyecto. Su evaluación final sobre los 6.397 proyectos de prueba obtuvo un accuracy del 52,98 % y un F1-macro de 0,4100.

No obstante, el fine-tuning de DistilBERT se mantiene como una alternativa destacable por conseguir el mayor porcentaje global de clasificaciones correctas.

### 4.4. Análisis de errores según EuroSciVoc

Para estudiar los errores de clasificación, se calculó la matriz de confusión del modelo TF-IDF + SVM sobre el conjunto de prueba.

De los 6.397 proyectos evaluados, el modelo clasificó correctamente 3.389 y cometió 3.008 errores.

Aprovechando la estructura jerárquica de EuroSciVoc, se analizaron estos errores para comprobar si las categorías confundidas pertenecían a la misma rama científica de primer nivel.

Los resultados fueron los siguientes:

| Tipo de error | Proyectos | Porcentaje |
|---|---:|---:|
| Categorías de la misma rama | 997 | 33,14 % |
| Categorías de ramas diferentes | 2.011 | 66,86 % |
| **Total** | **3.008** | **100 %** |

Estos resultados indican que aproximadamente un tercio de los errores se produce entre categorías que comparten una misma área científica general, mientras que los restantes corresponden a confusiones entre áreas diferentes.

Entre las confusiones más frecuentes se encuentran las relacionadas con ciencias biológicas, medicina e ingeniería, que pueden compartir terminología en sus resúmenes.

![Matriz de confusión del modelo TF-IDF + SVM en prueba](graficas/matriz_confusion_tfidf_test.png)

Como análisis complementario, se muestran también las matrices de confusión correspondientes a la red neuronal entrenada en PyTorch y al modelo DistilBERT con fine-tuning. **Estas dos matrices se obtuvieron sobre el conjunto de validación**, a diferencia de la matriz anterior de TF-IDF + SVM, que corresponde al conjunto de prueba. Todas emplean las mismas 39 categorías, pero sus recuentos deben interpretarse teniendo en cuenta el conjunto evaluado y el desequilibrio entre clases.

![Matriz de confusión de la red neuronal PyTorch en validación](graficas/matriz_confusion_red_pytorch.png)

![Matriz de confusión de DistilBERT con fine-tuning en validación](graficas/matriz_confusion_finetuning.png)

### 4.5. Análisis de incertidumbre

Para estimar la incertidumbre de los resultados se utilizó el método bootstrap, realizando 1.000 repeticiones con muestreo aleatorio con reemplazo sobre el conjunto de prueba.

Para el modelo TF-IDF + SVM se obtuvieron los siguientes resultados:

| Métrica | Valor | Intervalo bootstrap del 95 % |
|---|---:|---|
| Accuracy | 0,5298 | [0,5168; 0,5417] |
| F1-macro | 0,4100 | [0,3879; 0,4273] |

Además, se realizó una comparación bootstrap pareada entre TF-IDF + SVM y DistilBERT con fine-tuning.

La diferencia de F1-macro fue de 0,0939 a favor de TF-IDF, con un intervalo del 95 % de [0,0720; 0,1135]. Como el intervalo no incluye el cero, los resultados proporcionan evidencia de una diferencia favorable a TF-IDF.

También se compararon Word2Vec + SVM y la red neuronal PyTorch. En este caso, la diferencia de F1-macro fue de 0,0185 a favor de PyTorch, con un intervalo del 95 % de [−0,0034; 0,0388].

Como este último intervalo incluye el cero, no se dispone de evidencia suficiente para afirmar que la diferencia observada entre ambos modelos sea consistente.

![Comparaciones estadísticas mediante bootstrap](graficas/comparaciones_estadisticas.png)

### 4.6. Comparación entre los niveles 1 y 2 de EuroSciVoc

Además de la clasificación principal en 39 categorías de segundo nivel, se estudió el rendimiento de diferentes representaciones al utilizar las 6 categorías generales de primer nivel de EuroSciVoc.

El objetivo de este experimento fue comprobar cómo influye el nivel de detalle de las categorías en la dificultad del problema de clasificación.

Los resultados obtenidos mediante F1-macro fueron los siguientes:

| Representación | F1-macro nivel 1 | F1-macro nivel 2 |
|---|---:|---:|
| TF-IDF + SVM | 0,6272 | 0,4103 |
| Word2Vec + SVM | 0,5491 | 0,2922 |
| DistilBERT congelado + SVM | 0,5874 | 0,2601 |

![Comparación del F1-macro entre los niveles 1 y 2 de EuroSciVoc](graficas/comparacion_niveles_1_2.png)

Los tres modelos obtuvieron un F1-macro superior al clasificar los proyectos en categorías de primer nivel.

Este comportamiento es razonable, ya que distinguir entre 6 áreas científicas generales resulta menos complejo que diferenciar entre 39 categorías específicas.

TF-IDF + SVM obtuvo el mejor F1-macro en ambos niveles. Sin embargo, el orden de las otras representaciones cambió: mientras que Word2Vec superó a DistilBERT congelado en el segundo nivel, DistilBERT obtuvo mejores resultados al utilizar las categorías generales del primer nivel.

Estos resultados muestran que el rendimiento relativo de las representaciones puede variar dependiendo del nivel de detalle de la clasificación.

## 5. Extensión: ¿Qué aporta el texto?

### 5.1. Objetivo

En esta extensión se estudió la importancia del contenido textual frente a los metadatos administrativos para clasificar la temática científica de los proyectos.

Para ello, se compararon tres enfoques: un clasificador que utiliza únicamente metadatos, otro basado exclusivamente en los resúmenes mediante TF-IDF y SVM, y un tercero que combina ambas fuentes de información.

Se mantuvieron las mismas particiones de entrenamiento, validación y prueba utilizadas en el resto del proyecto para poder comparar los resultados.

### 5.2. Preparación de los metadatos

Se utilizaron cinco características administrativas de cada proyecto:

- Coste total (`totalCost`).
- Financiación máxima de la Unión Europea (`ecMaxContribution`).
- Duración del proyecto en días, calculada a partir de las fechas de inicio y finalización.
- Número de países participantes, estimado a partir de los países presentes en `countryContr`.
- País coordinador (`coordinatorCountry`).

Durante el análisis inicial se identificaron 11 proyectos sin información suficiente para calcular su duración. Estos valores se sustituyeron por la mediana obtenida exclusivamente del conjunto de entrenamiento.

Las cuatro características numéricas se sometieron a una transformación logarítmica mediante `log1p` y posteriormente se estandarizaron utilizando `StandardScaler`.

Por su parte, el país coordinador se transformó mediante One-Hot Encoding. Como resultado, cada proyecto quedó representado mediante 57 características administrativas.

### 5.3. Modelos utilizados

En primer lugar, se entrenó un SVM lineal utilizando únicamente los metadatos. Se probaron configuraciones con pesos de clase balanceados y sin balancear. La segunda obtuvo mejores resultados en validación y fue seleccionada para la evaluación final.

A continuación, se recuperó el modelo TF-IDF + SVM desarrollado anteriormente para utilizarlo como referencia de clasificación basada exclusivamente en texto.

Finalmente, se creó una representación combinada concatenando las 50.000 características TF-IDF con las 57 características administrativas.

Para estudiar la influencia de los metadatos, se probaron tres ponderaciones: 1,0; 0,1 y 0,01. La selección se realizó utilizando el F1-macro de validación, obteniéndose el mejor resultado entre los modelos combinados con un peso de 0,01.

### 5.4. Resultados experimentales

Los resultados de los tres modelos seleccionados fueron los siguientes:

| Modelo | Accuracy validación | F1-macro validación | Accuracy prueba | F1-macro prueba |
|---|---:|---:|---:|---:|
| Solo texto | 0,5356 | 0,4103 | 0,5298 | 0,4100 |
| Solo metadatos | 0,1466 | 0,0223 | 0,1471 | 0,0214 |
| Texto + metadatos | 0,5353 | 0,4105 | 0,5288 | 0,4090 |

![Comparación del F1-macro entre texto, metadatos y modelo combinado](graficas/grafica_extension_f1.png)

Los resultados muestran que el texto proporciona mucha más información útil para clasificar los proyectos que los metadatos administrativos.

El modelo basado únicamente en metadatos obtuvo un F1-macro de 0,0214 en prueba, mientras que el basado en texto alcanzó 0,4100.

Al combinar ambas fuentes de información, se obtuvo un F1-macro de 0,4090, muy próximo pero ligeramente inferior al del modelo basado únicamente en texto.

### 5.5. Análisis de las diferencias

Para estudiar el efecto de incorporar metadatos se compararon las predicciones de los modelos de texto y combinado sobre los 6.397 proyectos de prueba.

El modelo de texto clasificó correctamente 3.389 proyectos, mientras que el modelo combinado acertó 3.383.

Al incorporar los metadatos, 3 proyectos que antes se clasificaban incorrectamente pasaron a clasificarse correctamente. Sin embargo, otros 9 proyectos que antes se clasificaban correctamente pasaron a clasificarse incorrectamente. El balance neto fue de 6 aciertos menos para el modelo combinado.

También se realizó un análisis bootstrap pareado con 1.000 repeticiones.

La diferencia de F1-macro entre el modelo combinado y el modelo de texto fue de −0,000934, con un intervalo bootstrap del 95 % comprendido entre −0,001629 y −0,000265.

El intervalo de confianza no incluye el cero y sus dos límites son negativos. Por tanto, en esta comparación bootstrap pareada, añadir metadatos se asoció con una pequeña reducción del F1-macro. La magnitud de la diferencia es, no obstante, muy reducida desde el punto de vista práctico.

### 5.6. Conclusiones de la extensión

Los experimentos realizados indican que el contenido textual de los resúmenes resulta mucho más útil para identificar la temática científica de los proyectos que los metadatos administrativos considerados.

Aunque los metadatos permiten obtener cierta información sobre los proyectos, su capacidad para distinguir entre las 39 categorías científicas es limitada.

Además, su incorporación al modelo TF-IDF + SVM no produjo una mejora apreciable del rendimiento.

Por tanto, para este conjunto de datos y las configuraciones evaluadas, el modelo basado únicamente en texto ofrece un F1-macro ligeramente superior al del modelo combinado, sin necesidad de incorporar información administrativa adicional. Aunque la reducción observada al añadir metadatos es muy pequeña, el intervalo bootstrap pareado calculado en esta ejecución queda por debajo de cero.

## 6. Conclusiones generales y limitaciones

### 6.1. Conclusiones generales

En este proyecto se han comparado diferentes técnicas de representación de texto y modelos de Machine Learning para clasificar proyectos de investigación del programa Horizonte 2020 según las categorías científicas de EuroSciVoc.

Los experimentos realizados muestran que TF-IDF combinado con un SVM lineal fue la alternativa que obtuvo el mejor F1-macro, alcanzando un valor de 0,4100 sobre el conjunto de prueba. Este resultado demuestra que los métodos tradicionales de representación de texto siguen siendo competitivos en problemas de clasificación documental.

Por otro lado, DistilBERT con fine-tuning consiguió el mayor accuracy, con un 55,54 % de aciertos. Sin embargo, su F1-macro fue inferior al de TF-IDF, lo que refleja la importancia de utilizar diferentes métricas cuando las categorías presentan una distribución desigual.

También se comprobó que el rendimiento mejora al clasificar los proyectos en las seis categorías generales de EuroSciVoc en lugar de utilizar las 39 categorías específicas. Esto pone de manifiesto la mayor dificultad de distinguir entre áreas científicas con un nivel de detalle elevado.

El análisis de incertidumbre permitió estudiar la variabilidad de los resultados y comparar estadísticamente algunos de los modelos.

Finalmente, la extensión mostró que los metadatos administrativos tienen una capacidad predictiva limitada frente al contenido de los resúmenes. Además, su incorporación al modelo de texto no produjo una mejora apreciable en el rendimiento; en esta ejecución, el F1-macro disminuyó ligeramente.

En conjunto, los resultados indican que la elección de la representación textual, el clasificador y la métrica de evaluación tiene una influencia importante en la calidad de la clasificación.

### 6.2. Limitaciones del trabajo

A pesar de los resultados obtenidos, existen algunas limitaciones que deben tenerse en cuenta.

En primer lugar, el conjunto de datos presenta un desequilibrio entre categorías. Algunas áreas científicas contienen muchos más proyectos que otras, lo que dificulta la clasificación de las clases menos representadas.

Además, algunos proyectos están asociados a varios códigos EuroSciVoc. Para formular el problema como una clasificación multiclase, se seleccionó una única categoría de segundo nivel por proyecto. Por tanto, no se representa completamente el carácter multidisciplinar de determinadas investigaciones.

Otra limitación es que los resúmenes pueden contener terminología similar en categorías científicas diferentes, lo que provoca confusiones entre áreas relacionadas.

En el caso de DistilBERT, los textos se limitaron a un máximo de 512 tokens. Esto implica que, cuando un resumen supera esa longitud, parte de su contenido puede quedar fuera de la representación utilizada por el modelo.

Por último, las conclusiones corresponden al conjunto de datos y a las configuraciones evaluadas. No puede garantizarse que el mismo orden de rendimiento se mantenga con otros conjuntos de documentos, modelos o estrategias de entrenamiento.

### 6.3. Posibles mejoras

Como continuación de este trabajo, podrían estudiarse técnicas específicas para tratar el desequilibrio entre categorías o modelos capaces de asignar varias etiquetas a un mismo proyecto.

También sería interesante analizar otras arquitecturas Transformer y diferentes estrategias de ajuste fino, así como estudiar representaciones que aprovechen directamente la estructura jerárquica de EuroSciVoc.

Estas alternativas permitirían profundizar en el problema y explorar posibles mejoras sobre los resultados obtenidos.

## 7. Reproducibilidad del proyecto

### 7.1. Entorno de desarrollo

El proyecto se ha desarrollado en Python utilizando Google Colab.

Las principales bibliotecas utilizadas son:

- `numpy` y `pandas`: tratamiento y análisis de datos.
- `scikit-learn`: representaciones TF-IDF, clasificadores SVM y evaluación.
- `spaCy`: preprocesamiento lingüístico.
- `gensim`: entrenamiento de Word2Vec.
- `PyTorch`: implementación y entrenamiento de redes neuronales.
- `transformers`, `datasets` y `accelerate`: modelos DistilBERT y fine-tuning.
- `matplotlib`: representación gráfica de resultados.
- `scipy`, `joblib` y `wordcloud`: operaciones auxiliares, almacenamiento de modelos y visualización.

El notebook contiene las instrucciones de instalación de las bibliotecas adicionales utilizadas durante el desarrollo.

Para los experimentos con DistilBERT, especialmente el fine-tuning, se recomienda utilizar un entorno con GPU.

### 7.2. Archivos necesarios

El código principal se encuentra en el notebook [`ProyectoDatos_v5.ipynb`](ProyectoDatos_v5.ipynb).

Los datos originales se proporcionan mediante el archivo `H2020.zip`, que contiene:

- `projects.xlsx`: información de los proyectos de investigación.
- `SciVocCodes.xlsx`: catálogo de códigos y categorías EuroSciVoc.

Estos datos no se incluyen directamente en el repositorio. Para ejecutar el proyecto es necesario disponer de los archivos originales facilitados para la práctica.

### 7.3. Ejecución del notebook

Para ejecutar el proyecto desde los datos originales:

1. Abrir el notebook en Google Colab.
2. Subir el archivo `H2020.zip` al directorio `/content/`.
3. Instalar las dependencias indicadas en las celdas correspondientes.
4. Ejecutar los apartados de preparación de datos, representación del texto, entrenamiento y evaluación siguiendo su orden.

Durante el desarrollo se incorporaron celdas para guardar y recuperar resultados cuando Google Colab reiniciaba la sesión. Estas celdas utilizan archivos ZIP intermedios que se generan durante el propio trabajo y permiten continuar los experimentos sin repetir los entrenamientos anteriores.

Por tanto, al reanudar una sesión es necesario disponer de la copia de seguridad correspondiente. Si se realiza una ejecución continua desde el principio, las celdas de recuperación deben revisarse según el estado de los archivos y variables disponibles.

La ejecución completa, especialmente la extracción de embeddings y el fine-tuning de DistilBERT, puede requerir tiempos de procesamiento elevados y recursos de GPU.

La versión de referencia de esta entrega es `ProyectoDatos_v5.ipynb`. Los valores de las tablas y las conclusiones de este informe corresponden a los resultados guardados en esa ejecución. Algunas celdas de recuperación sirven para sesiones interrumpidas; para reproducir los experimentos desde cero es necesario disponer de los datos originales y ejecutar las etapas según sus dependencias, sin mezclar artefactos de ejecuciones distintas.

### 7.4. Resultados

El repositorio incluye las principales gráficas en la carpeta [`graficas`](graficas/).

Las tablas y figuras del README permiten consultar los resultados experimentales y las conclusiones del proyecto sin necesidad de ejecutar nuevamente los modelos.

Los modelos entrenados y los resultados intermedios se guardaron durante el desarrollo en una carpeta de resultados y en copias de seguridad independientes, que no forman parte de este repositorio.

## 8. Referencias y herramientas utilizadas

Para el desarrollo del proyecto se han utilizado los siguientes recursos:

### 8.1. Conjunto de datos

- **Comisión Europea — CORDIS:** fuente de información sobre los proyectos de investigación financiados por el programa Horizonte 2020. [Portal de datos de CORDIS](https://data.europa.eu/data/datasets/cordish2020projects).

- **EuroSciVoc:** clasificación temática utilizada para asignar las categorías científicas a los proyectos. Los códigos y sus correspondencias se han obtenido del archivo `SciVocCodes.xlsx` facilitado para la práctica.

### 8.2. Bibliotecas y modelos

- **Scikit-learn:** implementación de TF-IDF, SVM, herramientas de preprocesamiento y métricas de evaluación. [Documentación oficial](https://scikit-learn.org/stable/).

- **spaCy:** procesamiento lingüístico y lematización de los resúmenes. [Documentación oficial](https://spacy.io/usage).

- **Gensim:** entrenamiento de la representación Word2Vec. [Documentación oficial](https://radimrehurek.com/gensim/).

- **PyTorch:** desarrollo y entrenamiento de la red neuronal. [Documentación oficial](https://pytorch.org/docs/stable/).

- **Hugging Face Transformers:** utilización de DistilBERT para la extracción de embeddings y el fine-tuning. [Documentación oficial](https://huggingface.co/docs/transformers/index).

### 8.3. Publicaciones de referencia

- Mikolov, T. et al. (2013). *Efficient Estimation of Word Representations in Vector Space*. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781).

- Sanh, V. et al. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108).
