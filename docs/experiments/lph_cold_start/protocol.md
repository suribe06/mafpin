# Protocolo: ¿la homofilia local coincide con gustos parecidos?

**Rama:** `feat/lph-guided-cold-start`  
**Fecha de registro:** 2026-12-08, antes de mirar el resultado.  
**Qué no es:** una inserción de usuarios nuevos ni un recomendador.

## Hipótesis

La homofilia pluralista local mide si un nodo se conecta con nodos de sus mismas comunidades. Si eso describe afinidad real, dos usuarios unidos por la red y con comunidades parecidas deberían parecerse en lo que valoran, más que dos usuarios unidos pero de comunidades distintas.

Eso no dice todavía que un usuario sin datos pueda ser insertado. Solo dice si, entre quienes ya están en la red, la señal significa lo que se le quiere hacer significar. Si esta prueba sale nula, no hay motivo para usarla como guía de inserción.

## Datos

MovieLens pequeño: 671 usuarios, 9066 películas y 100004 valoraciones. El split deja para test el último 20 % de las valoraciones de cada usuario (79748 de train, 20256 de test). Las cascadas, las redes y las comunidades se construyen solo con train. La semejanza de gustos también usa solo esas valoraciones.

NetInf no produce una sola red. Para cada modelo de transmisión recorre 100 valores del parámetro α y devuelve una red dirigida de unas 1342 aristas, el presupuesto fijo de dos aristas por usuario. Los tres modelos son hipótesis distintas sobre cuánto tarda en propagarse una película:

- **Exponencial y Rayleigh.** α es una tasa. La rejilla es logarítmica, centrada en el tiempo típico entre dos valoraciones de la misma película. En Rayleigh, α = 0.002085 días⁻² en el índice 68.
- **Power law.** α es un exponente de forma, sin unidad de tiempo. La rejilla va en línea recta de 1.1 a 5.0. En el índice 68, α = 3.78.
- **Exponencial, índice 68.** α = 0.0636 días⁻¹.

El índice 68 es la posición 69 de esa rejilla, contando desde cero. No es una red elegida por homofilia. En Rayleigh coincide, además, con la red que el recomendador M3 había seleccionado porque daba el menor error de validación al añadir atributos de comunidad (RMSE de validación 0.8885). M3 es ese recomendador, no una propiedad de la red. Para no quedarse en una sola hipótesis de difusión, la misma posición 68 se repite en exponencial y en power law.

Antes de detectar comunidades, cada red dirigida se vuelve no dirigida: si existe u→v o v→u, queda la arista u—v. Por eso el número de aristas no dirigidas (unas 900) es menor que las 1342 dirigidas. Las comunidades son las de DEMON, superpuestas, sobre ese grafo no dirigido.

## Medida

Para cada arista no dirigida cuyos dos extremos tienen al menos una comunidad y al menos 5 ratings de train:

- Solapamiento de comunidades: Jaccard de los conjuntos de comunidades.
- Semejanza de gustos: coseno de las valoraciones en los ítems que ambos puntuaron. Si comparten menos de 2 ítems, la arista no entra y se cuenta cuántas se pierden.

## Comparación principal

Diferencia entre la semejanza media de las aristas con Jaccard mayor que 0.5 y la de las aristas con Jaccard igual a 0.

Incertidumbre: bootstrap de 1000 remuestras de aristas, semilla 42, intervalo percentil al 95 %.

## Criterio, fijado antes del resultado

- **A favor:** el intervalo queda entero por encima de 0.
- **En contra:** el intervalo cruza 0 o queda por debajo.
- Un resultado a favor no autoriza el cold start sin datos del usuario. Solo autoriza diseñar la inserción en una segunda prueba, donde el usuario nuevo aporte alguna señal para elegir la comunidad.
- Un resultado en contra cierra esta línea.

## Prueba con \(\tilde h_v\) (registrada el 2026-12-08, antes de mirarla)

La homofilia del paper es un número por usuario, \(\tilde h_v\), guardado en la columna `lph_score`. No está acotada entre −1 y 1. Para cada arista se calcula la distancia \(|\tilde h_u - \tilde h_v|\).

La semejanza de gustos es el coseno de las valoraciones centradas: a cada usuario se le resta su propia media en los ítems que ambos puntuaron. Hacen falta al menos 5 valoraciones de train por usuario y al menos 2 ítems en común. El test no entra en el cálculo.

Grupos, con los cortes calculados una sola vez sobre todas las aristas válidas:

- Homofilia parecida: distancia menor o igual al percentil 25.
- Homofilia distinta: distancia mayor o igual al percentil 75.

La diferencia es la semejanza media del primer grupo menos la del segundo. El bootstrap de 1000 remuestras, semilla 42, mantiene esos dos cortes fijos. A favor: el intervalo de 95 % queda entero por encima de 0. También se reporta la correlación de Spearman entre la distancia de \(\tilde h_v\) y la semejanza. Si la homofilia parecida acerca los gustos, esa correlación tiene que ser negativa.

## Control

La misma diferencia usando pares al azar con el mismo número de aristas, no solo los extremos de la red. Si las aristas de comunidades compartidas no superan a esos pares, la red no está concentrando gustos parecidos.

## Resultado (2026-12-08)

La comparación registrada no se puede leer en ninguna de las tres redes. Casi todas las aristas unen usuarios que ya comparten comunidades. El grupo de Jaccard 0 tiene 0, 7 y 3 aristas. Con tan pocas, un intervalo que cruza o no cruza cero no dice nada.

| Modelo | α en el índice 68 | Aristas válidas | Jaccard > 0.5 | Jaccard = 0 | Diferencia registrada | IC 95 % |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Exponencial | 0.0636 días⁻¹ | 912 | 620 | 0 | no calculable | — |
| Power law | 3.78 | 892 | 621 | 7 | −0.012 | [−0.025, 0.005], cruza 0 |
| Rayleigh | 0.002085 días⁻² | 927 | 660 | 3 | −0.025 | [−0.028, −0.021], pero con 3 aristas |

Como ese contraste se queda sin grupo de comparación, se miró después la correlación de Spearman en todas las aristas. No formaba parte del criterio registrado.

| Modelo | Spearman, coseno crudo | Spearman, coseno centrado |
| --- | --- | --- |
| Exponencial | −0.023 (p = 0.49) | 0.039 (p = 0.24) |
| Power law | 0.005 (p = 0.89) | 0.105 (p = 0.0016) |
| Rayleigh | 0.022 (p = 0.50) | −0.021 (p = 0.52) |

El coseno centrado resta la media de cada usuario, para que no cuente como afinidad el hecho de que casi todo el mundo puntúa entre 3 y 5. Solo power law muestra una asociación detectable, y es pequeña: 0.10. En exponencial y Rayleigh no hay asociación. Ninguna red cumple el criterio de evidencia a favor en la comparación de Jaccard.

## Resultado de \(\tilde h_v\) (2026-12-08)

Entran todas las aristas con homofilia definida, aunque un extremo no tenga comunidad. Por eso hay unas 1300 aristas, más que en la prueba de Jaccard. El coseno centrado vale cerca de 0.20 en promedio.

| Modelo | Aristas | Parecidas / distintas | Semejanza parecida | Semejanza distinta | Diferencia | IC 95 % | Spearman distancia vs gusto |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Exponencial | 1300 | 325 / 327 | 0.210 | 0.198 | 0.012 | [−0.021, 0.044] | −0.016 (p = 0.57) |
| Power law | 1306 | 327 / 327 | 0.233 | 0.174 | 0.058 | [0.024, 0.093] | −0.096 (p = 0.0005) |
| Rayleigh | 1284 | 325 / 328 | 0.213 | 0.201 | 0.013 | [−0.020, 0.046] | −0.036 (p = 0.20) |

Solo power law cumple el criterio: el intervalo queda por encima de cero y la correlación es negativa, como predice la hipótesis. La diferencia es 0.058 en el coseno centrado. En exponencial y Rayleigh el intervalo cruza cero. La señal no se sostiene en las tres hipótesis de difusión. No alcanza para pasar a la inserción de un usuario nuevo.

## Réplica en 33 redes por modelo

El índice 68 puede ser un caso suelto. Antes de mirar el resto, se fija la muestra: los índices 0, 3, 6, …, 96, treinta y tres posiciones espaciadas en la rejilla de 100, las mismas en exponencial, power law y Rayleigh. El criterio no cambia: el intervalo de la diferencia de cuartiles tiene que quedar entero por encima de 0. Una red que lo cumple no se interpreta sola. Lo que importa es cuántas de las 33 lo cumplen.

## Resultado de las 33 redes (2026-12-08)

El índice 68 no era un caso aislado, y la señal no está solo en power law. La diferencia media es positiva en los tres modelos. Power law es donde más a menudo el intervalo queda por encima de cero.

| Modelo | Redes con IC por encima de 0 | Diferencia media | Spearman medio |
| --- | ---: | ---: | ---: |
| Exponencial | 14 de 33 | 0.022 | −0.033 |
| Power law | 24 de 33 | 0.039 | −0.068 |
| Rayleigh | 11 de 33 | 0.017 | −0.024 |

En exponencial y Rayleigh las redes que cumplen están sobre todo al inicio de la rejilla, donde α es pequeño. Hacia el final de la rejilla la diferencia se acerca a cero o cambia de signo. En power law el cumplimiento se reparte por toda la rejilla, incluidos los índices altos. El índice 68 cae en la zona débil de exponencial y Rayleigh, por eso esas dos redes solas no mostraban la señal.

Power law aquí es el modelo del tiempo de espera entre valoraciones, no la distribución de grados de una red natural. Aun así, es el modelo de difusión en el que la homofilia parecida coincide con más frecuencia con gustos parecidos. Sigue siendo una asociación entre usuarios que ya están en la red. No es todavía una inserción de un usuario nuevo.

## Las 100 redes de cada modelo (2026-12-08)

La misma prueba, en los índices 0 a 99 de los tres modelos. El criterio no cambia: el intervalo de la diferencia de cuartiles queda entero por encima de 0.

| Modelo | Redes con IC por encima de 0 | Diferencia media | Spearman medio |
| --- | ---: | ---: | ---: |
| Exponencial | 45 de 100 | 0.022 | −0.035 |
| Power law | 71 de 100 | 0.039 | −0.067 |
| Rayleigh | 27 de 100 | 0.014 | −0.019 |

El patrón de las 33 se mantiene. Power law cumple en 71 de 100 redes y la diferencia media es la más grande. Exponencial cumple en 45, concentradas en los α pequeños. Rayleigh cumple en 27, también hacia el inicio de la rejilla. La señal no es un accidente del índice 68 ni de la muestra de 33, y tampoco es exclusiva de power law. Power law es donde aparece con más frecuencia. Sigue sin ser una inserción de un usuario nuevo.

En power law, la diferencia crece levemente con α. La correlación de Spearman entre α y la diferencia, sobre las 100 redes, es 0.29 (p = 0.003). No es una recta limpia: el intervalo queda por encima de cero en la mayor parte de la rejilla, con huecos entre α ≈ 1.6 y 2.4. La figura está en [findings/figures/lph_powerlaw_ci_vs_alpha.png](findings/figures/lph_powerlaw_ci_vs_alpha.png).

Compartir comunidades, en estas tres redes, no distingue a quienes valoran parecido de quienes no. No da base para insertar a un usuario nuevo con esta señal. El control de pares al azar no se calculó: la comparación principal no tenía un grupo de contraste utilizable.
