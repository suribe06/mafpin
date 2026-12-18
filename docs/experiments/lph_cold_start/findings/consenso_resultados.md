# Consenso de comunidades y \(\tilde h_v\): resultados de E1 a E5

**Rama:** `feat/lph-guided-cold-start`  
**Fecha:** 2026-12-10  
**Protocolo:** `../proximos_experimentos.md`. Auditoría previa: `audit_2026-12-10.md`.  
**Código:** `scripts/lph_consensus_followups.py`, con tests en `tests/test_lph_consensus_followups.py`.  
**Resultados crudos:** `data/movielens/validation/lph_followups/e1.json` a `e5.json`, más un log por experimento.  
**No ejecutado:** E6 (volver a inferir la red dejando fuera al usuario), por decisión del 2026-12-10.

## Resumen

Ninguna de las dos partes de la hipótesis tiene apoyo en estos datos.

1. **Consenso (E2, E3).** El consenso de las comunidades de un usuario no queda más cerca de su valoración que el de un grupo al azar del mismo tamaño (E2, nulo A). Tampoco mejora un baseline con sesgos de usuario e ítem cuando se usa como corrección encogida (E3). Pasa en los tres modelos de difusión.
2. **\(\tilde h\) (E1, E4).** Las comunidades no ayudan más a los usuarios con \(\tilde h\) alto. El contraste tiene signo negativo en los tres modelos y su intervalo cruza 0. \(\tilde h\) no explica la ayuda de las comunidades mejor que un número al azar.
3. **Gustos entre aristas (E5).** La asociación entre un \(\tilde h\) parecido y gustos parecidos en power law resiste la permutación (p = 0.002). Pero casi desaparece al controlar ítems compartidos y actividad: el Spearman parcial es −0.020, con IC [−0.119, 0.091].
4. **Hallazgo nuevo sobre la métrica.** En los 300 archivos de comunidades, \(s(v) = |C(v)|\) para todo usuario con comunidad. DEMON arma cada comunidad desde la ego-red del nodo, así que cada comunidad propia siempre tiene algún vecino dentro. Por eso \(\delta_v\) es la diferencia media entre el **número de comunidades** de \(v\) y el de sus vecinos, y \(\tilde h\) no mira qué comunidades se comparten.

## Configuración común

- **Datos.** MovieLens pequeño, split temporal por usuario: 79748 valoraciones de train y 20256 de test. No hay pares usuario–ítem repetidos entre train y test; el script lo verifica.
- **Baseline.** \(b_{ui} = \mu + b_u + b_i\), ajustado por actualizaciones alternadas con regularización L2. Para elegir λ se usa el último 10 % del train de cada usuario como validación: en la rejilla {1, 2, 5, 10, 25, 50} ganó **λ = 2**. Después se reajusta con todo el train.
- **Redes.** Hay una red principal por modelo, el índice 68 (fijado antes de mirar), y las redes **distintas** como sensibilidad: se descartan las que tienen exactamente el mismo archivo de red. Quedan 78 distintas en exponencial, 87 en power law y 100 en Rayleigh.
- **Inferencia.** Bootstrap de 1000 remuestras de usuarios con semilla 42. En E5 el bootstrap remuestrea nodos y además hay 1000 permutaciones de \(\tilde h\) entre usuarios.
- **Covariables.** Logaritmo de las valoraciones de train, grado no dirigido, número de comunidades y desviación típica de las notas de train.

## E1. Ganancia por usuario según \(\tilde h\)

\(g_u = \text{MAE}_{\text{ítem}} - \text{MAE}_{\text{comunidades}}\), con las predicciones crudas del experimento original. Un \(g_u\) positivo significa que las comunidades ayudan. El contraste es la media de \(g_u\) en el cuartil alto de \(\tilde h\) menos la del cuartil bajo. El coeficiente sale de una regresión ponderada de \(g_u\) contra \(\tilde h\) estandarizado y las covariables.

| Modelo | Usuarios (alto / bajo) | \(g_u\) medio | \(g_u\) alto | \(g_u\) bajo | Contraste | IC 95 % | Coeficiente de \(\tilde h\) | IC 95 % |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Exponencial | 267 (67 / 94) | −0.010 | −0.027 | −0.018 | −0.009 | [−0.039, 0.015] | −0.010 | [−0.023, 0.001] |
| Power law | 269 (68 / 103) | −0.008 | −0.019 | −0.013 | −0.006 | [−0.032, 0.017] | −0.007 | [−0.023, 0.006] |
| Rayleigh | 281 (71 / 78) | −0.039 | −0.066 | −0.037 | −0.029 | [−0.065, 0.003] | 0.000 | [−0.010, 0.009] |

Sensibilidad sobre las redes distintas:

| Modelo | Redes distintas | Contraste medio | IC sobre 0 | IC bajo 0 | Coeficiente medio | IC sobre 0 | IC bajo 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exponencial | 78 | −0.013 | 1 | 16 | −0.003 | 1 | 0 |
| Power law | 87 | −0.004 | 3 | 2 | −0.005 | 0 | 2 |
| Rayleigh | 100 | −0.020 | 1 | 40 | −0.003 | 1 | 8 |

**Según el criterio:** en contra. En ninguna red principal el contraste queda sobre 0, y el coeficiente de \(\tilde h\) no se distingue de 0 con covariables. El signo es negativo en los tres modelos. En Rayleigh, 40 de las 100 redes distintas tienen el contraste entero bajo 0: las comunidades ayudan *menos* a quien \(\tilde h\) marca como alineado. El \(g_u\) medio también es negativo en todos los casos: la media cruda de comunidades se equivoca más que la media del ítem.

## E4. Comparación de \(\tilde h\) con otras medidas

La respuesta es la \(g_u\) de E1, en la red principal. Para cada medida se reporta el Spearman con \(g_u\) y el aumento de \(R^2\) (\(\Delta R^2\)) al añadirla a las covariables. Para las medidas que ya son covariables, el \(\Delta R^2\) es lo que se pierde al quitarlas.

| Medida | Exponencial: Spearman [IC] | Power law: Spearman [IC] | Rayleigh: Spearman [IC] |
| --- | --- | --- | --- |
| \(\tilde h\) | 0.009 [−0.122, 0.134] | 0.028 [−0.087, 0.154] | −0.098 [−0.216, 0.020] |
| \(s(v)/\lvert C(v)\rvert\) | constante (1.0) | constante (1.0) | constante (1.0) |
| LPH Jaccard | 0.058 [−0.068, 0.185] | 0.020 [−0.096, 0.139] | −0.038 [−0.164, 0.089] |
| Al azar | 0.084 [−0.042, 0.208] | 0.011 [−0.117, 0.139] | 0.012 [−0.105, 0.130] |
| Log valoraciones de train | 0.066 [−0.049, 0.191] | 0.099 [−0.025, 0.223] | 0.020 [−0.097, 0.132] |
| Grado | 0.104 [−0.022, 0.222] | 0.078 [−0.046, 0.203] | 0.052 [−0.075, 0.168] |
| Número de comunidades | 0.093 [−0.033, 0.216] | 0.066 [−0.063, 0.196] | 0.120 [0.009, 0.236] |

| Medida | Exponencial: \(\Delta R^2\) | Power law: \(\Delta R^2\) | Rayleigh: \(\Delta R^2\) |
| --- | ---: | ---: | ---: |
| \(\tilde h\) | 0.021 | 0.009 | 0.000 |
| LPH Jaccard | 0.018 | 0.007 | 0.000 |
| Al azar | 0.025 | 0.011 | 0.000 |

**Según el criterio:** en contra. \(\tilde h\) no supera al orden al azar en Spearman ni en \(\Delta R^2\). El \(\Delta R^2\) de la medida al azar es igual o mayor que el de \(\tilde h\) en los tres modelos. Los intervalos de \(\Delta R^2\) no se reportan como evidencia, porque \(\Delta R^2 \ge 0\) por construcción. La única correlación con IC que no cruza 0 es la del número de comunidades en Rayleigh (0.120). Es una covariable de actividad, no una medida de alineación. LPH Jaccard tampoco le gana a \(\tilde h\) ni al azar.

**Lo que mostró E4 sobre la métrica.** \(s(v)/|C(v)|\) vale 1 para todos los usuarios con comunidad, en los 300 archivos. La medida que el protocolo proponía como alternativa no existe con DEMON. Además confirma que \(\tilde h\) solo compara conteos de comunidades entre vecinos.

## E2. Comunidad contra grupo al azar del mismo tamaño

Todo se mide sobre residuos \(e = r - b_{ui}\). Para cada valoración de test, la distancia de la comunidad es \(|\bar e_{\text{comunidades}} - e_{ui}|\), con el mismo peso por comunidad.

- **Nulo A:** para cada comunidad, un grupo al azar del mismo tamaño tomado entre todos los que puntuaron el ítem en train. Se hacen 200 sorteos.
- **Nulo B:** comunidades DEMON sobre la red recableada conservando grados, 20 veces.

La brecha es la distancia del nulo menos la de la comunidad, promediada por usuario. Positiva significa que la comunidad queda más cerca.

| Modelo | Valoraciones | Usuarios | Distancia comunidad | Distancia grupo al azar | Brecha nulo A | IC 95 % | Cobertura nulo B | Brecha nulo B | IC 95 % |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Exponencial | 14460 | 267 | 0.702 | 0.699 | −0.001 | [−0.005, 0.003] | 71 % | +0.001 | [−0.005, 0.006] |
| Power law | 14566 | 269 | 0.700 | 0.698 | +0.001 | [−0.004, 0.005] | 80 % | −0.002 | [−0.007, 0.001] |
| Rayleigh | 13723 | 281 | 0.720 | 0.711 | −0.006 | [−0.013, 0.000] | 62 % | −0.014 | [−0.022, −0.006] |

**Según el criterio:** en contra de la parte 1 de la intuición. En ningún modelo la comunidad supera al nulo A. Las brechas son de milésimas, con intervalos que cruzan 0. En Rayleigh la comunidad queda incluso *más lejos* que las comunidades de la red recableada. La cobertura del nulo B es parcial (62–80 % de las valoraciones), porque la red recableada cambia quién queda con comunidad. Ese contraste se hace solo sobre las valoraciones cubiertas por los dos.

Como la parte 1 no se sostiene, la parte 2 (\(\tilde h\)) no tiene un efecto sobre el cual apoyarse. Eso coincide con E1 y E4.

## E3. Consenso como corrección encogida

\(\hat r_{ui} = b_{ui} + \frac{1}{|C_u|}\sum_c \frac{n_{ci}}{n_{ci}+k}\,\bar e_{ci}\). La constante \(k\) se eligió en la validación interna de cada red principal, en la rejilla {0, 1, 2, 5, …, 1000, 10⁹}. Se evalúa sobre las mismas valoraciones de E2. En el nulo A se reemplaza cada comunidad por un grupo al azar del mismo tamaño, con 20 sorteos.

| Modelo | k | RMSE baseline | RMSE comunidades | RMSE ponderado por tamaño | RMSE grupo al azar |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exponencial | 20 | 0.8844 | 0.8851 | 0.8854 | 0.8859 |
| Power law | 50 | 0.8840 | 0.8848 | 0.8848 | 0.8847 |
| Rayleigh | 20 | 0.8824 | 0.8824 | 0.8825 | 0.8837 |

| Modelo | Comunidades − baseline [IC] | Comunidades − grupo al azar [IC] | Mismo peso − ponderado por tamaño [IC] |
| --- | --- | --- | --- |
| Exponencial | +0.0007 [−0.0007, +0.0022] | −0.0008 [−0.0017, +0.0002] | −0.0002 [−0.0004, −0.0001] |
| Power law | +0.0008 [+0.00003, +0.0015] | +0.0001 [−0.0004, +0.0005] | 0.0000 [−0.00001, +0.00002] |
| Rayleigh | 0.0000 [−0.0016, +0.0014] | −0.0014 [−0.0027, −0.0003] | −0.0001 [−0.0002, −0.00001] |

**Según el criterio:** en contra. El criterio pedía RMSE por debajo de \(b_{ui}\) con IC bajo 0 y, además, por debajo del nulo A. En ningún modelo el consenso mejora el baseline. En power law lo empeora: el IC queda entero sobre 0. En Rayleigh el consenso encogido le gana al grupo al azar, pero solo porque el grupo al azar empeora el baseline, y el consenso queda igual que el baseline. Dar el mismo peso a cada comunidad es un poco mejor que ponderar por tamaño en exponencial y Rayleigh, por diezmilésimas.

Este resultado no coincide en todo con E2 para Rayleigh, donde la distancia absoluta favorecía al grupo al azar. Las dos pruebas miden cosas distintas: distancia absoluta sin encoger en E2, error cuadrático con encogimiento en E3. Ninguna de las dos da una ventaja que alcance el criterio.

### Predicción con pocas valoraciones, corregida

Repite el diseño de `lph_profile_prediction.py` con los arreglos de la auditoría:

- Vecinos elegidos por coseno centrado en la media de cada usuario, sobre las 5 valoraciones más antiguas.
- Desempate al azar con semilla 42.
- Corrección encogida sobre \(b_{ui}\), con \(k\) elegido en validación (\(k = 50\) en los tres modelos).
- Dos controles: los mismos 30 vecinos sin filtrar por comunidad, y los mismos pesos \(\exp(-|\Delta\tilde h|)\) barajados entre los mismos vecinos (20 veces). El segundo control conserva la dispersión de los pesos y solo rompe su relación con \(\tilde h\).

| Modelo | Valoraciones | Baseline | Todos los vecinos | Vecinos de comunidad | Con pesos \(\tilde h\) | Pesos barajados |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exponencial | 11161 | 0.87692 | 0.87708 | 0.87697 | 0.87696 | 0.87707 |
| Power law | 11244 | 0.87535 | 0.87548 | 0.87543 | 0.87544 | 0.87557 |
| Rayleigh | 9907 | 0.87276 | 0.87294 | 0.87259 | 0.87260 | 0.87270 |

Todas las diferencias son de 10⁻⁴ o menos, y todos los IC cruzan 0. Por ejemplo, \(\tilde h\) contra barajado en power law da −0.00011 [−0.00041, 0.00019], y comunidad contra baseline da +0.00008 [−0.00075, 0.00090]. En las 87 redes distintas de power law, los pesos con \(\tilde h\) quedan por debajo de los barajados en 73, y por debajo del perfil de comunidad sin pesos en 40. El perfil de comunidad queda por debajo del baseline en 14. La ventaja de \(\tilde h\) sobre los pesos barajados es sistemática en signo, pero es de una diezmilésima de RMSE: no sirve para predecir.

Con el diseño corregido, ya no hay pérdida grande contra la media del ítem (antes 1.098 contra 0.971). El perfil queda igual que el baseline. La conclusión anterior, "\(\tilde h\) empeora la predicción", era un artefacto del diseño. La conclusión corregida es que \(\tilde h\) no cambia la predicción.

## E5. Gustos entre aristas, con inferencia por usuario

Para cada arista se mide la distancia \(|\tilde h_u - \tilde h_v|\) y la semejanza de gustos como coseno centrado. El p de permutación baraja \(\tilde h\) entre usuarios con la red y los gustos fijos. El Spearman parcial controla ítems compartidos y la suma de valoraciones de train de los dos extremos.

| Modelo | Aristas | Spearman | p perm. (dos colas) | Spearman parcial [IC nodos] | Diferencia de cuartiles | IC por nodos | IC por aristas |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| Exponencial | 1300 | −0.016 | 0.61 | +0.020 [−0.092, 0.126] | 0.012 | [−0.051, 0.072] | [−0.021, 0.044] |
| Power law | 1306 | −0.096 | 0.002 | −0.020 [−0.119, 0.091] | 0.058 | [−0.005, 0.116] | [0.024, 0.094] |
| Rayleigh | 1284 | −0.036 | 0.30 | −0.011 [−0.116, 0.095] | 0.013 | [−0.048, 0.078] | [−0.020, 0.046] |

Sensibilidad sobre las redes distintas:

| Modelo | Redes distintas | Spearman medio | p < 0.05 sin corregir | Spearman parcial medio | Parcial negativo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exponencial | 78 | −0.026 | 15 | +0.026 | 9 |
| Power law | 87 | −0.068 | 60 | +0.014 | 18 |
| Rayleigh | 100 | −0.019 | 24 | +0.021 | 29 |

**Según el criterio:** en contra. Hacía falta p de permutación < 0.05 *y* Spearman parcial negativo con IC bajo 0 en la red principal. Power law cumple lo primero, pero no lo segundo. Al controlar actividad, el Spearman parcial pasa de −0.096 a −0.020, y en las redes distintas su media se vuelve positiva en los tres modelos. Con el bootstrap por nodos, el IC de la diferencia de cuartiles en power law cruza 0 ([−0.005, 0.116]); con el bootstrap por aristas no la cruzaba ([0.024, 0.094]). Eso confirma que los intervalos de `htilde_gustos.md` eran demasiado estrechos.

En la auditoría, el parcial controlando solo ítems compartidos daba −0.072. Al sumar la actividad total de los dos extremos baja a −0.020: la asociación que queda la explica sobre todo cuánto puntúa cada usuario.

**Holm no se puede leer.** Con 1000 permutaciones, el p mínimo es 1/1001. Holm sobre 87 redes da como mínimo 87/1001 = 0.087 > 0.05, así que ninguna red puede pasar la corrección. El 0 de Holm en las tres filas es un límite de resolución, no un resultado. Para usar Holm harían falta unas 10⁵ permutaciones por red. Dado el parcial, no parece que valga la pena.

## Conclusión

Con MovieLens pequeño, NetInf y DEMON:

- Compartir comunidades no acerca la opinión de un usuario al consenso de esas comunidades más que un grupo al azar del mismo tamaño. Usado como corrección, ese consenso no mejora un baseline de sesgos.
- \(\tilde h\) no identifica a quién le sirve más ese consenso. El contraste va en contra en los tres modelos y \(\tilde h\) no supera a un número al azar.
- La asociación entre un \(\tilde h\) parecido y gustos parecidos en power law existe en crudo, pero es casi toda actividad.
- Con DEMON, \(\tilde h\) compara cuántas comunidades tiene cada usuario con cuántas tienen sus vecinos. No mide pertenencia compartida ni cercanía de opinión.

La hipótesis, tal como está formulada, no se sostiene en estos datos. Si se quiere seguir, lo que falta probar es otra cosa: una medida de alineación que mire pertenencia y opinión, o comunidades que no salgan de una red inferida con las mismas valoraciones. Continuar con \(\tilde h\) o con las comunidades DEMON de NetInf no parece prometedor.

## Límites

- E6 no se ejecutó. Las comunidades de cada usuario se infieren con sus propias valoraciones de train. Eso, si acaso, favorecería a la hipótesis, y aun así no aparece efecto.
- Un solo dataset. Ciao no se probó.
- E1 y E4 usan las predicciones crudas del experimento original (media del ítem contra media de comunidades). E2 y E3 usan residuos.
- En E2, el nulo B solo compara las valoraciones que quedan cubiertas tanto por la partición real como por la recableada.
- \(k\) y λ se eligieron con un 10 % interno del train. Las comunidades se construyeron con todo el train, incluido ese 10 %. Solo afecta la elección de \(k\), no la evaluación en test.

## Reproducción

```bash
uv run python scripts/lph_consensus_followups.py --only e1 e4 e2 e3 e5
```

Valores por defecto: 1000 remuestras, semilla 42, 200 sorteos en E2, 20 en E3, 20 recableados y 1000 permutaciones. Cada experimento escribe `data/movielens/validation/lph_followups/<e>.json`. Con un proceso por experimento en paralelo, la corrida completa tarda unos 15 minutos.
