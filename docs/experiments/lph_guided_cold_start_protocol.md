# Protocolo: ¿la homofilia local coincide con gustos parecidos?

**Rama:** `feat/lph-guided-cold-start`  
**Fecha de registro:** 2026-12-08, antes de mirar el resultado.  
**Qué no es:** una inserción de usuarios nuevos ni un recomendador.

## Hipótesis

La homofilia pluralista local mide si un nodo se conecta con nodos de sus mismas comunidades. Si eso describe afinidad real, dos usuarios unidos por la red y con comunidades parecidas deberían parecerse en lo que valoran, más que dos usuarios unidos pero de comunidades distintas.

Eso no dice todavía que un usuario sin datos pueda ser insertado. Solo dice si, entre quienes ya están en la red, la señal significa lo que se le quiere hacer significar. Si esta prueba sale nula, no hay motivo para usarla como guía de inserción.

## Datos

MovieLens, red congelada de M3: Rayleigh, índice 68. Cascadas, comunidades y aristas salen del train del split per-user leave-last. Las valoraciones de test no entran. La semejanza de gustos se calcula solo con ratings de train.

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

## Control

La misma diferencia usando pares al azar con el mismo número de aristas, no solo los extremos de la red. Si las aristas de comunidades compartidas no superan a esos pares, la red no está concentrando gustos parecidos.

## Resultado (2026-12-08)

La comparación registrada no se puede leer. De 927 aristas válidas, 660 tienen Jaccard mayor que 0.5 y solo 3 tienen Jaccard 0. El intervalo queda por debajo de cero (−0.025, IC [−0.028, −0.021]), pero se apoya en esas 3 aristas. No cuenta como evidencia ni a favor ni en contra.

Con las 927 aristas, la correlación de Spearman entre Jaccard y semejanza de gustos es 0.022 (p = 0.50). Usando el coseno de las valoraciones centradas en la media de cada usuario, que quita el efecto de que casi todo el mundo puntúa alto, la correlación es −0.021 (p = 0.52). Este segundo cálculo no estaba en el criterio registrado; se hizo al ver que el grupo de Jaccard 0 estaba vacío. Tampoco muestra relación.

En esta red, compartir comunidades no coincide con valorar parecido. No da base para insertar a un usuario nuevo con esta señal. El control de pares al azar del protocolo no se llegó a calcular: la comparación principal ya no tenía un grupo de contraste.
