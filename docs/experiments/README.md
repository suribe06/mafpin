# Experiments

Cada línea de investigación es una carpeta con el mismo estándar:

```text
docs/experiments/<linea>/
  protocol.md      # protocolo / plan (obligatorio)
  commands.md      # comandos, si aplica
  findings/        # resultados, auditorías y figuras de resultados
```

| Línea | Protocolo | Findings |
| --- | --- | --- |
| Core experiment | [`core_experiment/protocol.md`](core_experiment/protocol.md) | [`core_experiment/findings/`](core_experiment/findings/) |
| Cold start | [`cold_start/protocol.md`](cold_start/protocol.md) | [`cold_start/findings/`](cold_start/findings/) |
| Route B | [`route_b/protocol.md`](route_b/protocol.md) | [`route_b/findings/`](route_b/findings/) |
| LPH cold start | [`lph_cold_start/protocol.md`](lph_cold_start/protocol.md) | [`lph_cold_start/findings/`](lph_cold_start/findings/) |
| Ciao trust | [`ciao_trust/protocol.md`](ciao_trust/protocol.md) | [`ciao_trust/findings/`](ciao_trust/findings/) |

Convención:

- Una carpeta por línea, no por corrida suelta.
- `protocol.md` es el documento de entrada. Otros planes (`commands.md`, pre-registro, especificación) pueden vivir al lado.
- Resultados, auditorías y figuras de resultados van en `findings/` de esa línea.
- Artefactos crudos (CSV, JSON, redes) viven en `data/`, no aquí.
