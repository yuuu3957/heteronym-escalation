### H1: majority vs minority accuracy

| method | gap (points) | 95% CI (word bootstrap) | Fisher p | supported |
|---|---|---|---|---|
| s0_sudachi | 59.5 | [37.5, 79.2] | 1.6e-38 | True |
| s1_openjtalk | 54.0 | [30.2, 75.1] | 1.3e-31 | True |

### H2: S3 vs S2

| accuracy measure | S0 | S2 | S3 | recovery |
|---|---|---|---|---|
| acc_items | 49.7 | 51.6 | 56.0 | 322% |
| acc_natural | 73.9 | 76.0 | 74.6 | 32% |

Token ratio S3/S2 on running text: 3.7%. Supported on stratified items: True; on natural distribution: False.

### Pairwise (exact McNemar, Holm-corrected)

| comparison | only A correct | only B correct | p | p (Holm) |
|---|---|---|---|---|
| s3_select vs s0_sudachi | 72 | 43 | 0.0087 | 0.0349 |
| s3_select vs s2_llm_full | 61 | 41 | 0.0594 | 0.1447 |
| s2_llm_full vs s0_sudachi | 38 | 29 | 0.3284 | 0.3284 |
| s3_select vs s3_free | 62 | 41 | 0.0482 | 0.1447 |

### H3: S3 error categories

| category | errors |
|---|---|
| LLM wrong: minority type B | 96 |
| LLM wrong: minority type A | 64 |
| LLM wrong: majority reading | 33 |
| segmentation mismatch | 5 |
| trigger miss | 1 |
| invalid LLM answer | 1 |

Largest category: LLM wrong: minority type B (H3 supported: False).
