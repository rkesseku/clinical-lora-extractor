# Evaluation report

Held-out test set: **200** documents (identical for every system). 95% percentile-bootstrap CIs over documents (1000 resamples).
- base_model: `Qwen/Qwen2.5-1.5B-Instruct`
- dataset: `BC5CDR (biomedical literature; proxy for clinical text, no PHI)`
- n_train: `5228`
- lora: `{'r': 16, 'alpha': 32, '4bit': False}`

## Entity-level F1 (micro) with 95% CI

### Strict match

| System | Chemicals F1 | Diseases F1 | Overall P | Overall R | Overall F1 |
|---|---|---|---|---|---|
| base few-shot (k=3) | 0.551 [0.453, 0.636] | 0.348 [0.265, 0.425] | 0.665 | 0.352 | 0.460 [0.392, 0.521] |
| LoRA fine-tuned (0-shot) | 0.924 [0.881, 0.958] | 0.861 [0.812, 0.909] | 0.894 | 0.896 | 0.895 [0.861, 0.926] |

### Relaxed match

| System | Chemicals F1 | Diseases F1 | Overall P | Overall R | Overall F1 |
|---|---|---|---|---|---|
| base few-shot (k=3) | 0.622 [0.529, 0.710] | 0.470 [0.381, 0.551] | 0.799 | 0.424 | 0.554 [0.492, 0.617] |
| LoRA fine-tuned (0-shot) | 0.929 [0.891, 0.959] | 0.919 [0.886, 0.948] | 0.923 | 0.926 | 0.924 [0.899, 0.949] |

## Output validity, latency, tokens, cost

| System | Strict-JSON rate | Parsed after repair | Latency mean / p95 (s) | Prompt tok | New tok | Cost / 1k ex (USD) |
|---|---|---|---|---|---|---|
| base few-shot (k=3) | 1.000 | 1.000 | 0.237 / 0.447 | 381 | 17 | n/a |
| LoRA fine-tuned (0-shot) | 1.000 | 1.000 | 0.404 / 0.575 | 113 | 21 | n/a |

## Notes

- Invalid/unparseable outputs are scored as empty predictions (all gold entities missed).
- Latency is wall-clock generation time divided by batch size (amortised); compare systems only when run on the same hardware and batch size.
- Local models have no per-token cost; `n/a` means no price was supplied.
