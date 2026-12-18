# Inserción LPH-CS: resultados Exp 1 y Exp 2

**Rama:** `feat/lph-guided-cold-start`  
**Fecha:** 2026-12-15  
**Protocolo:** [`../especificacion.md`](../especificacion.md) (§9–10, H1–H3).  
**Decisiones:** [`../decisions_implementacion.md`](../decisions_implementacion.md).  
**Código:** `scripts/lph_insertion/`, `scripts/run_lph_insertion.sh`.  
**Datos crudos:** `data/movielens/lph_insertion/results/exp1_exp2.csv`, `exp1_exp2_summary.json`.  
**No ejecutado:** Exp 3–5 (stubs).

## Resumen

LPH-CS **sí** coloca al usuario nuevo donde la red espera estructuralmente (H1/H2). Eso **no** se traduce en mejores predicciones de ratings con el predictor congelado de vecinos (H3/H4 en este setup).

1. **Exp 1 (estructura).** `lph_cs` minimiza \(|\tilde h_u - \mathrm{mediana}|\) frente a random/community/placebo (seed 5 y 0). `community` maximiza el Jaccard de comunidades con vecinos, pero deja \(\tilde h\) lejos de la mediana.
2. **Exp 2 (gustos).** Todas las inserciones con vecinos **empeoran** el RMSE frente a media de ítem y frente a \(\mu+b_u+b_i\). Los IC bootstrap del delta RMSE (`método − ítem`) quedan enteros por encima de 0.
3. **Disociación.** El método con mejor estructura (`lph_cs`) no es el de mejor RMSE entre los que insertan aristas: con seed=5 gana `community`; con seed=0 `lph_cs` y `community` no se distinguen. Solo ~21 % de usuarios tienen el mismo “mejor método” en estructura y en RMSE.
4. **Placebo no es placebo estructural.** `placebo` no iguala a `lph_cs` en \(\tilde h\) ni en Jaccard; H3 (LPH vs placebo *con estructura equivalente*) **no se puede adjudicar** con este contraste.
5. **Cobertura.** Evaluate usó **661/671** usuarios. Faltan comunidades DEMON en 10 leave-outs (red sí existe). No cambia el signo de los contrastes.

## Configuración

| Pieza | Valor |
| --- | --- |
| Dataset | MovieLens pequeño, split temporal por usuario |
| Leave-out | NetInf power law idx 68 (α≈3.78), sin cascadas del usuario; DEMON+LPH bajo `lph_insertion/leave_out/` |
| Presupuesto | B = 4 (grado medio no dirigido) |
| Semilla de ratings | 5 más antiguas de train; ablación 0 |
| Holdout | resto train del usuario + su test (mediana ~67 ítems con seed=5) |
| Predictor | congelado: media de ítem, baseline \(\mu+b_u+b_i\), media de vecinos sobre el ítem (sin refit CMF) |
| Métodos | `none`, `random`, `community`, `lph_cs`, `placebo` |

## Exp 1 — compatibilidad estructural

Medias por usuario (n = 661). Menor `htilde_abs_dev` = más cerca de la mediana de la red. Mayor Jaccard = vecinos más alineados en membresía comunitaria.

### Seed = 5

| Método | \(\lvert\tilde h - \mathrm{med}\rvert\) | Jaccard comunidades | Comunidades asignadas (media) |
| --- | ---: | ---: | ---: |
| none | 1.880 | 0.000 | 0.00 |
| random | 0.879 | 0.594 | 3.83 |
| community | 1.763 | **0.948** | 1.25 |
| **lph_cs** | **0.125** | 0.456 | 3.81 |
| placebo | 1.265 | 0.700 | 2.05 |

Pareado vs random (Wilcoxon, `htilde_abs_dev`):

| Contraste | Δ media (método − random) | Frac. mejor (menor) | p |
| --- | ---: | ---: | ---: |
| lph_cs | **−0.754** | 0.955 | ~1e−106 |
| community | +0.885 | 0.098 | ~1e−101 |
| placebo | +0.386 | 0.351 | ~4e−28 |

`community` sí gana a random en Jaccard (Δ +0.35, 91 % de usuarios). `lph_cs` **pierde** Jaccard frente a random (Δ −0.14).

### Seed = 0

Mismo patrón, más extremo: `lph_cs` `htilde_abs_dev` = 0.024 (99.7 % mejor que random); `community` Jaccard = 0.988.

**H1:** apoyo (LPH-CS ≫ controles en la métrica LPH predefinida).  
**H2:** apoyo vs `community` en \(\tilde h\); **no** en Jaccard (community gana esa métrica por diseño).

## Exp 2 — información predictiva

RMSE medio del predictor de vecinos vs ítem / baseline (mismas filas holdout).

### Seed = 5

| Método | RMSE vecinos | Frac. &lt; ítem | Frac. &lt; baseline | Δ vs ítem [IC 95 % boot] | Δ vs random [IC 95 %] |
| --- | ---: | ---: | ---: | --- | --- |
| none (= ítem) | 0.981 | — | 0.425 | 0 | −0.144 [−…] |
| random | 1.125 | 0.077 | 0.148 | **+0.144** [+0.135, +0.155] | 0 |
| community | 1.062 | 0.126 | 0.233 | **+0.081** [+0.073, +0.089] | −0.063 [−0.075, −0.051] |
| lph_cs | 1.087 | 0.100 | 0.175 | **+0.106** [+0.098, +0.114] | −0.038 [−0.050, −0.027] |
| placebo | 1.078 | 0.106 | 0.189 | **+0.097** [+0.088, +0.105] | −0.048 [−0.059, −0.037] |
| baseline \(\mu+b_u+b_i\) | 0.959 | — | — | — | — |

- Todos los métodos con aristas son peores que la media de ítem (IC del delta enteramente &gt; 0).
- Entre métodos con aristas, el orden por RMSE es `community` &lt; `placebo` ≈ `lph_cs` &lt; `random`.
- `lph_cs − community` = **+0.025** (solo 38 % de usuarios mejor con LPH; Wilcoxon p ~ 1e−10 a favor de community).
- Correlación entre ajuste \(\tilde h\) de `lph_cs` y ganancia vs ítem ≈ 0.00.

### Seed = 0

| Método | RMSE vecinos | Frac. &lt; ítem | Δ vs random |
| --- | ---: | ---: | ---: |
| none | 0.984 | — | −0.144 |
| random | 1.128 | 0.086 | 0 |
| community | 1.105 | 0.057 | −0.024 |
| **lph_cs** | **1.096** | 0.092 | −0.032 |
| placebo | 1.099 | 0.077 | −0.029 |

Sin semilla, `lph_cs` y `community` no se distinguen (Δ −0.009, p = 0.17). Las 5 ratings de semilla ayudan más a `community` (mejora ~0.042) que a `lph_cs` (~0.008).

**H3:** no adjudicable (placebo ≠ estructura de LPH) y, en el contraste crudo disponible, **sin apoyo** (LPH no bate placebo ni community en RMSE).  
**Utilidad práctica en este predictor:** sin apoyo — `none`/ítem y el baseline ganan.

## Limitaciones que importan para decidir

1. **Predictor ≠ MAFPIN completo.** Solo media de vecinos congelada. Un CMF social podría usar las aristas distinto; este resultado no cierra H4 del factorial 2×2.
2. **Placebo inválido para H3.** Hay que rediseñar el placebo para igualar \(\tilde h\) (o el score de selección) permutando etiquetas *después* de fijar el multiconjunto estructural.
3. **10 usuarios incompletos** (12, 105, 135, 221, 251, 300, 527, 632, 659, 666): tienen NetInf, falta DEMON. `./scripts/run_lph_insertion.sh prepare` retoma solo comunidades; luego re-evaluate.
4. **Una sola red** (power law 68). Sin sensibilidad a modelo/α.
5. Consistente con findings de consenso (`consenso_resultados.md`): estructura comunitaria / \(\tilde h\) ≠ señal de gustos bajo agregaciones simples.

## Qué hacer a continuación (recomendado)

Orden práctico, de barato a caro:

| Prioridad | Acción | Por qué |
| --- | --- | --- |
| 1 | Terminar prepare de los 10 users + re-correr `evaluate --also-zero-seed` | Cerrar n=671; barato (solo DEMON). |
| 2 | **No** lanzar Exp 3–5 todavía | Dependen de que las aristas aporten con el predictor actual; aquí no aportan. |
| 3 | Rediseñar placebo estructural (match de score / \(\tilde h\)) y re-medir H3 | Sin eso H3 queda abierta por diseño, no por datos. |
| 4 | Decidir el predictor de Exp 2: (a) quedarse en vecinos+baseline y reportar la disociación estructura/gustos, o (b) un proxy más cercano a MAFPIN (p. ej. residuales de vecinos sobre \(b_{ui}\), o un único CMF fit en la red leave-out global) | Hoy el mensaje científico útil es la disociación; el mensaje de producto (“insertar ayuda al RS”) no tiene apoyo. |
| 5 | Si se insiste en utilidad: ablación “solo usuarios con holdout difícil” / ítems de cola — en cuartiles de holdout el signo vs ítem no cambia | Evita perseguir un efecto que no aparece en el promedio. |
| 6 | Documentar H1/H2 como resultado positivo estructural y alinear el paper con la hipótesis débil (inserción coherente ≠ mejor rating) | Encaja con la auditoría y E1–E5 previos. |

### Lectura corta para el paper / tesis

> Sabemos insertar un usuario nuevo para que su \(\tilde h\) encaje en la red leave-out mejor que random, community-only o un placebo ingenuo. Esa posición no mejora (y suele empeorar) un predictor por media de vecinos frente a prior de ítem. La hipótesis fuerte “LPH → mejores recomendaciones vía aristas” no tiene apoyo en Exp 1–2 con el setup congelado; la hipótesis débil de compatibilidad estructural sí.

## Artefactos

```text
data/movielens/lph_insertion/leave_out/user_XXXX/   # redes leave-out
data/movielens/lph_insertion/results/exp1_exp2.csv
data/movielens/lph_insertion/results/exp1_exp2_summary.json
data/movielens/lph_insertion/manifest.json            # tras prepare completo
```

Comandos:

```bash
./scripts/run_lph_insertion.sh status
./scripts/run_lph_insertion.sh prepare --workers 4    # retoma los 10
./scripts/run_lph_insertion.sh evaluate --also-zero-seed
```
