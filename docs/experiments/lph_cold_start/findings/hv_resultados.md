# Re-corrida LPH con \(h_v\) (Eq. 2)

**Rama:** `feat/lph-guided-cold-start`  
**Fecha:** 2026-12-16  
**Métrica:** \(h_v\) sobre \(m_v=|C(v)|\), columna `lph_hv` (no sustituye `lph_score`/\(\tilde h_v\)).  
**Fórmula:** \(h_v=\sum_{i\in N(v)}(m_v-\mu_q)(m_i-\mu_q)/(2M\sigma_q^2)\), con \(\mu_q,\sigma_q^2\) sobre nodos y \(M=|V|\).  
**Código:** `networks/communities/lph.py` (`compute_local_pluralistic_homophily_hv`), scripts con `--lph-column lph_hv`.  
**Datos crudos:** `data/movielens/validation/lph_hv/` y `data/movielens/lph_insertion/results/exp1_exp2_hv.csv`.  
**Comparación:** hallazgos previos con \(\tilde h\) en `htilde_gustos.md`, `consenso_resultados.md`, `insertion_exp1_exp2_resultados.md`.

## Resumen

Cambiar de \(\tilde h_v\) (fronteras) a \(h_v\) (assortatividad local de membresías) **refuerza la asociación cruda entre “LPH parecida” y gustos en power law**, pero **no salva** la utilidad para predecir ratings ni para insertar usuarios fríos.

| Línea | Con \(\tilde h\) (antes) | Con \(h_v\) (ahora) |
| --- | --- | --- |
| Gustos en aristas (grid) | PL 71/100 IC>0; diff≈0.039 | **PL 100/100 IC>0; diff≈0.069** |
| E5 (parcial / controles) | Spearman parcial ≈0; IC cruza 0 | Parcial −0.085; **IC aún cruza 0**; Holm 0 |
| E1 (ganancia comunitaria × LPH) | Contraste **negativo** / nulo | Contraste **positivo** en expo/Rayleigh (IC>0); PL cruza 0; β estandarizado sigue ≤0 |
| Consenso / E2–E3 | Sin apoyo | Sin apoyo (igual) |
| Perfil / pesos LPH | Peor que media de ítem | Peor que media de ítem (igual) |
| Inserción Exp1–2 | LPH-CS gana estructura \(\tilde h\); pierde RMSE | \(h_v\) casi no discrimina métodos; **sigue perdiendo RMSE** vs ítem |

**Lectura corta:** \(h_v\) es una señal de *mezcla de conteos de comunidades* más alineada con gustos en power law que \(\tilde h\), pero sigue sin ser un predictor de ratings ni una guía de inserción que bata priors simples.

## Configuración

Igual que los protocolos previos: MovieLens pequeño, split temporal, DEMON, redes NetInf por modelo. Índice primario 68. Bootstrap / semillas como en `proximos_experimentos.md` y la inserción (`seed_size∈{0,5}`, B≈4). `lph_score` del pipeline MAFPIN **no se tocó**.

## 1. Gustos entre aristas (taste / E5)

Distancia \(|h_u-h_v|\); cuartiles 25/75; diferencia = gusto medio (cuartil cercano) − (cuartil lejano). A favor si IC 95 % del bootstrap de aristas queda > 0.

### Grid 100 redes

| Modelo | Redes con IC > 0 (\(h_v\)) | Diff media | Spearman medio | Antes (\(\tilde h\)): IC>0 / diff |
| --- | ---: | ---: | ---: | ---: |
| Exponencial | 57/100 | 0.023 | −0.050 | 45/100 / 0.022 |
| **Power law** | **100/100** | **0.069** | **−0.133** | 71/100 / 0.039 |
| Rayleigh | 18/100 | −0.011 | +0.020 | 27/100 / 0.014 |

### Red primaria (idx 68)

| Modelo | Diff | IC 95 % | ¿Excluye 0? | Spearman |
| --- | ---: | --- | --- | ---: |
| Exponencial | −0.023 | [−0.055, 0.009] | no | +0.043 |
| **Power law** | **+0.076** | **[+0.049, +0.106]** | **sí (a favor)** | **−0.136** |
| Rayleigh | −0.053 | [−0.084, −0.019] | sí, **en contra** | +0.064 |

**E5 (follow-ups, power law 68):** permutación del Spearman crudo p≈0.003; Spearman parcial −0.085 con IC nodo [−0.189, 0.041] (cruza 0). En redes distintas: 87/87 con p permutación <0.05 en crudo, **0** tras Holm; parcial negativo en las 87, media −0.079.

**Veredicto:** apoyo **condicional y crudo** en power law; no sobrevive el control por ítems compartidos / actividad al criterio estricto. Rayleigh empeora respecto a \(\tilde h\).

## 2. Consenso de comunidades y E2–E3

El contraste de consenso **no usa** \(h_v\) en el predictor (media de comunidades). Solo se re-cortó el cuartil alto/bajo de \(h_v\) para “¿quién se beneficia?”.

- **Consenso grid:** 0/100 redes con comunidad mejor que media de ítem (IC RMSE comunidad−ítem < 0) en los tres modelos.
- **“lph_closer”** (MAE del consenso menor en cuartil alto de \(h_v\)): expo 17/100, PL **1/100**, Rayleigh 34/100 — no es un patrón fiable en el modelo principal.
- **E2:** gaps nulo A/B cruzan 0 o son negativos (comunidad no más cerca que grupo al azar / rewire).
- **E3 consenso:** comunidad no bate baseline ni grupo al azar de forma limpia (PL: comunidad−baseline IC **por encima** de 0 → comunidad **peor**).

**Veredicto:** sin cambio — el consenso comunitario sigue sin aportar frente a baselines.

## 3. E1 / E4 — ¿\(h_v\) marca a quién ayudan las comunidades?

\(g_u=\mathrm{MAE}_{ítem}-\mathrm{MAE}_{comunidades}\) (positivo = comunidades ayudan). Contraste = media \(g_u\) cuartil alto \(h_v\) − cuartil bajo.

| Modelo (idx 68) | Contraste | IC 95 % | β estandarizado | IC β |
| --- | ---: | --- | ---: | --- |
| Exponencial | **+0.020** | **[+0.002, +0.039]** | −0.016 | [−0.031, −0.001] |
| Power law | +0.020 | [−0.003, +0.045] | −0.010 | [−0.028, +0.004] |
| Rayleigh | **+0.041** | **[+0.011, +0.073]** | −0.013 | [−0.032, +0.003] |

Sensibilidad (redes distintas): muchos contrastes con IC>0 (49/78 expo, 49/87 PL, 76/100 Rayleigh); **ningún** β con IC>0; varios con IC<0.

**E4:** Spearman de \(h_v\) con \(g_u\) — IC cruza 0 en expo/PL; en Rayleigh [0.019, 0.247]. \(\Delta R^2\) de \(h_v\) no supera de forma clara al “random” en el criterio previo (sigue siendo ruido útil limitado).

**Veredicto:** el **signo del contraste se invierte** respecto a \(\tilde h\) (antes negativo). Hay indicios de que el cuartil alto de \(h_v\) tiene más ganancia comunitaria en algunas redes, pero la regresión con covariables no deja a \(h_v\) como predictor limpio. No cierra la hipótesis fuerte.

## 4. Predicción de perfil (pocas ratings + pesos \(h_v\))

Misma fallas de diseño que la auditoría señaló; se re-corrió con pesos \(\exp(-|h_u-h_v|)\).

| Modelo | Redes | RMSE ítem | RMSE comunidad | RMSE \(h_v\) | \(h_v\) gana a ambas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exponencial | 57 | 0.971 | 1.098 | 1.097 | **0** |
| Power law | 100 | 0.971 | 1.098 | 1.097 | **0** |
| Rayleigh | 18 | 0.974 | 1.104 | 1.103 | **0** |

**E3 perfil (follow-up):** `hv_weighted` vs `community_neighbors` mejora del orden \(10^{-5}\); IC cruza 0. En sensibilidad PL, `hv_weighted` gana en conteo (87/87) con efecto negligible.

**Veredicto:** sin apoyo práctico.

## 5. Inserción Exp 1–2 con objetivo \(h_v\)

n = **671** usuarios (prepare completo). Salida: `exp1_exp2_hv.csv`.

### Exp 1 — estructura (seed = 5)

| Método | \(\lvert h_u-\mathrm{med}\rvert\) medio | Jaccard vecinos |
| --- | ---: | ---: |
| none | ≈0 | 0 |
| random | 0.0080 | 0.605 |
| community | **0.0004** | **0.947** |
| lph_cs | 0.0015 | 0.778 |
| placebo | 0.0012 | 0.690 |

Con \(h_v\), la escala es pequeña y **community** queda tan cerca (o más) de la mediana que `lph_cs`. El objetivo mixto LPH-CS ya no separa como con \(\tilde h\) (antes `lph_cs` tenía |dev|≈0.13 vs community≈1.76).

### Exp 2 — RMSE vecinos (seed = 5)

| Método | RMSE | Frac. &lt; ítem | vs ítem |
| --- | ---: | ---: | --- |
| none / ítem | 0.980 | — | 0 |
| random | 1.126 | 0.077 | +0.145 |
| community | 1.062 | 0.124 | +0.081 |
| lph_cs | 1.076 | 0.101 | +0.096 |
| placebo | 1.075 | 0.103 | +0.094 |
| baseline \(\mu+b_u+b_i\) | 0.959 | — | — |

`lph_cs − community` ≈ **+0.014** (community mejor; p≪0.001). `lph_cs` ≈ placebo (p≈0.15). Seed = 0: mismos signos; nadie bate ítem.

**Veredicto H1/H2 (estructura con \(h_v\)):** no hay ventaja clara de LPH-CS sobre community.  
**H3 / utilidad:** sin apoyo — igual que con \(\tilde h\).

## Qué cambia y qué no

1. **Sí cambia:** en power law, \(h_v\) cerca ↔ gustos cerca es más frecuente y más fuerte en el contraste de cuartiles (100/100 redes). El contraste E1 deja de ser sistemáticamente negativo.
2. **No cambia:** consenso comunitario, baselines de ítem/bias, predicción de perfil, e inserción fría por media de vecinos.
3. **Cuidado de diseño:** \(h_v\) tiene rango estrecho en estas redes leave-out; usarla como “acercarse a la mediana” en LPH-CS **colapsa** la discriminación estructural que \(\tilde h\) daba “de fábrica”.

## Recomendaciones

1. Tratar \(h_v\) como **métrica descriptiva de assortatividad de membresías**, no como score de cold-start hasta tener un predictor que use aristas mejor que la media de ítem.
2. Si se documenta la línea “LPH ↔ gustos”, citar **power law + \(h_v\)** con la salvedad del Spearman parcial / Holm.
3. No lanzar Exp 3–5 de inserción con el predictor congelado actual: el cuello de botella no era solo la fórmula de LPH.
4. Mantener `lph_score` (\(\tilde h\)) y `lph_hv` separados en el glosario (ya en `docs/lph.md` y `decisions_implementacion.md`).

## Artefactos

```text
data/movielens/validation/lph_hv/taste_grid100.json
data/movielens/validation/lph_hv/taste_*_068.json
data/movielens/validation/lph_hv/consensus_*.json
data/movielens/validation/lph_hv/profile_prediction.json
data/movielens/validation/lph_hv/followups/e1.json … e5.json
data/movielens/lph_insertion/results/exp1_exp2_hv.csv
data/movielens/lph_insertion/results/exp1_exp2_hv_summary.json
```
