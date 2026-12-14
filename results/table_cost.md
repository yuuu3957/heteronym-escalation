| method | API calls | input tokens | output tokens | USD per 2,000 sentences |
|---|---|---|---|---|
| S2 (every sentence) | 2000 | 278,860 | 274,281 | 0.5504 |
| S3 (heteronyms only) | 152 | 19,245 | 1,223 | 0.0097 |
| S3-free (no candidates) | 152 | 17,182 | 1,223 | 0.0088 |

Sentences with at least one trigger: 143/2000 (7.2%); triggered kanji pieces: 152/12558 (1.21%).
Token ratio S3/S2: 3.7%; cost ratio: 1.8%.
Per-call mean absolute error of the token estimate on Set A: s2_input_per_call 0.0%, s2_output_per_call 6.8%, s3_input_per_call 0.0%
