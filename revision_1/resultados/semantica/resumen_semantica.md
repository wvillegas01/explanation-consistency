# Revision 1 - validacion semantica

## Medias por familia y representacion

| rep   | model_id     | task_family                 |    ECS |    EVR |    EDI |
|:------|:-------------|:----------------------------|-------:|-------:|-------:|
| bge   | gpt-5.4      | open_ended_reasoning        | 0.8947 | 0.1032 | 0.1012 |
| bge   | gpt-5.4      | structured_decision_support | 0.9315 | 0.0679 | 0.07   |
| bge   | gpt-5.4      | text_classification         | 0.9381 | 0.0606 | 0.0637 |
| bge   | gpt-5.4-mini | open_ended_reasoning        | 0.8811 | 0.1194 | 0.118  |
| bge   | gpt-5.4-mini | structured_decision_support | 0.9182 | 0.0819 | 0.079  |
| bge   | gpt-5.4-mini | text_classification         | 0.9389 | 0.0615 | 0.061  |
| mpnet | gpt-5.4      | open_ended_reasoning        | 0.83   | 0.1612 | 0.1702 |
| mpnet | gpt-5.4      | structured_decision_support | 0.9037 | 0.0947 | 0.0963 |
| mpnet | gpt-5.4      | text_classification         | 0.9332 | 0.0647 | 0.0672 |
| mpnet | gpt-5.4-mini | open_ended_reasoning        | 0.8231 | 0.1788 | 0.1764 |
| mpnet | gpt-5.4-mini | structured_decision_support | 0.8748 | 0.1266 | 0.1213 |
| mpnet | gpt-5.4-mini | text_classification         | 0.9265 | 0.0755 | 0.0758 |
| tfidf | gpt-5.4      | open_ended_reasoning        | 0.481  | 0.5177 | 0.514  |
| tfidf | gpt-5.4      | structured_decision_support | 0.4574 | 0.545  | 0.5395 |
| tfidf | gpt-5.4      | text_classification         | 0.6315 | 0.3613 | 0.3771 |
| tfidf | gpt-5.4-mini | open_ended_reasoning        | 0.4203 | 0.5862 | 0.572  |
| tfidf | gpt-5.4-mini | structured_decision_support | 0.4139 | 0.5827 | 0.5849 |
| tfidf | gpt-5.4-mini | text_classification         | 0.6608 | 0.3417 | 0.3405 |

## Concordancia TF-IDF vs embeddings (Spearman, nivel caso-modelo)

| representation   | metric   | scope                       |   spearman |      p |
|:-----------------|:---------|:----------------------------|-----------:|-------:|
| mpnet            | ECS      | all 200                     |     0.6916 | 0      |
| mpnet            | ECS      | open_ended_reasoning        |     0.6768 | 0      |
| mpnet            | ECS      | text_classification         |     0.2962 | 0.0128 |
| mpnet            | ECS      | structured_decision_support |     0.4806 | 0.0001 |
| mpnet            | EVR      | all 200                     |     0.677  | 0      |
| mpnet            | EVR      | open_ended_reasoning        |     0.6374 | 0      |
| mpnet            | EVR      | text_classification         |     0.3287 | 0.0055 |
| mpnet            | EVR      | structured_decision_support |     0.4657 | 0.0002 |
| mpnet            | EDI      | all 200                     |     0.636  | 0      |
| mpnet            | EDI      | open_ended_reasoning        |     0.6234 | 0      |
| mpnet            | EDI      | text_classification         |     0.1765 | 0.144  |
| mpnet            | EDI      | structured_decision_support |     0.402  | 0.0015 |
| bge              | ECS      | all 200                     |     0.725  | 0      |
| bge              | ECS      | open_ended_reasoning        |     0.8414 | 0      |
| bge              | ECS      | text_classification         |     0.3954 | 0.0007 |
| bge              | ECS      | structured_decision_support |     0.5767 | 0      |
| bge              | EVR      | all 200                     |     0.7292 | 0      |
| bge              | EVR      | open_ended_reasoning        |     0.8375 | 0      |
| bge              | EVR      | text_classification         |     0.395  | 0.0007 |
| bge              | EVR      | structured_decision_support |     0.5557 | 0      |
| bge              | EDI      | all 200                     |     0.6891 | 0      |
| bge              | EDI      | open_ended_reasoning        |     0.7915 | 0      |
| bge              | EDI      | text_classification         |     0.3164 | 0.0076 |
| bge              | EDI      | structured_decision_support |     0.5071 | 0      |

Concordancia a nivel de par: TF-IDF~mpnet rho = 0.628; TF-IDF~bge rho = 0.671

## Inferencia emparejada por representacion

| rep   | family              | scope                       | metric   |     stat |        p |      es |   es_lo |   es_hi |   mean_diff |   diff_lo |   diff_hi |   p_holm |
|:------|:--------------------|:----------------------------|:---------|---------:|---------:|--------:|--------:|--------:|------------:|----------:|----------:|---------:|
| tfidf | task_family         | gpt-5.4                     | ECS      |  41.661  | 8.98e-10 |  0.4089 |  0.2923 |  0.5505 |    nan      |  nan      |  nan      | 1.8e-09  |
| tfidf | task_family         | gpt-5.4                     | EVR      |  44.3512 | 2.34e-10 |  0.4366 |  0.3248 |  0.5623 |    nan      |  nan      |  nan      | 7.02e-10 |
| tfidf | task_family         | gpt-5.4                     | EDI      |  34.6565 | 2.98e-08 |  0.3367 |  0.1976 |  0.4982 |    nan      |  nan      |  nan      | 2.98e-08 |
| tfidf | task_family         | gpt-5.4-mini                | ECS      |  57.0468 | 4.1e-13  |  0.5675 |  0.4673 |  0.6784 |    nan      |  nan      |  nan      | 2.46e-12 |
| tfidf | task_family         | gpt-5.4-mini                | EVR      |  55.3679 | 9.48e-13 |  0.5502 |  0.4467 |  0.672  |    nan      |  nan      |  nan      | 4.74e-12 |
| tfidf | task_family         | gpt-5.4-mini                | EDI      |  52.9147 | 3.23e-12 |  0.5249 |  0.4192 |  0.6398 |    nan      |  nan      |  nan      | 1.29e-11 |
| tfidf | interaction         | mini - gpt-5.4              | ECS      |  20.2519 | 4e-05    |  0.1882 |  0.0729 |  0.3611 |    nan      |  nan      |  nan      | 0.00012  |
| tfidf | interaction         | mini - gpt-5.4              | EVR      |  15.3138 | 0.000473 |  0.1373 |  0.0337 |  0.3042 |    nan      |  nan      |  nan      | 0.000473 |
| tfidf | interaction         | mini - gpt-5.4              | EDI      |  16.8457 | 0.00022  |  0.153  |  0.0454 |  0.3127 |    nan      |  nan      |  nan      | 0.00044  |
| tfidf | model_within_family | open_ended_reasoning        | ECS      | 118      | 0.000838 | -0.6254 | -0.8508 | -0.327  |     -0.0607 |   -0.0913 |   -0.0317 | 0.00671  |
| tfidf | model_within_family | open_ended_reasoning        | EVR      | 124      | 0.00125  |  0.6063 |  0.2825 |  0.8444 |      0.0685 |    0.0346 |    0.1028 | 0.00877  |
| tfidf | model_within_family | open_ended_reasoning        | EDI      | 164      | 0.0124   |  0.4794 |  0.1206 |  0.7683 |      0.058  |    0.0223 |    0.0965 | 0.0496   |
| tfidf | model_within_family | text_classification         | ECS      | 186      | 0.0341   |  0.4095 |  0.0444 |  0.7175 |      0.0293 |    0.006  |    0.0529 | 0.0683   |
| tfidf | model_within_family | text_classification         | EVR      | 220      | 0.123    | -0.3016 | -0.654  |  0.0635 |     -0.0196 |   -0.0426 |    0.0032 | 0.123    |
| tfidf | model_within_family | text_classification         | EDI      | 170      | 0.0166   | -0.4603 | -0.7651 | -0.111  |     -0.0366 |   -0.0645 |   -0.0082 | 0.0498   |
| tfidf | model_within_family | structured_decision_support | ECS      |  59      | 0.000153 | -0.7462 | -0.9613 | -0.4495 |     -0.0435 |   -0.0643 |   -0.0226 | 0.00138  |
| tfidf | model_within_family | structured_decision_support | EVR      |  95      | 0.00374  |  0.5914 |  0.2473 |  0.8624 |      0.0378 |    0.016  |    0.0597 | 0.0225   |
| tfidf | model_within_family | structured_decision_support | EDI      | 103      | 0.00664  |  0.557  |  0.187  |  0.8323 |      0.0454 |    0.0162 |    0.0781 | 0.0332   |
| mpnet | task_family         | gpt-5.4                     | ECS      |  40.4056 | 1.68e-09 |  0.3959 |  0.2193 |  0.6066 |    nan      |  nan      |  nan      | 1.01e-08 |
| mpnet | task_family         | gpt-5.4                     | EVR      |  37.9544 | 5.73e-09 |  0.3707 |  0.2016 |  0.5843 |    nan      |  nan      |  nan      | 2.87e-08 |
| mpnet | task_family         | gpt-5.4                     | EDI      |  33.9261 | 4.3e-08  |  0.3291 |  0.1617 |  0.5441 |    nan      |  nan      |  nan      | 1.29e-07 |
| mpnet | task_family         | gpt-5.4-mini                | ECS      |  37.4552 | 7.36e-09 |  0.3655 |  0.2132 |  0.5458 |    nan      |  nan      |  nan      | 2.94e-08 |
| mpnet | task_family         | gpt-5.4-mini                | EVR      |  33.082  | 6.55e-08 |  0.3204 |  0.1743 |  0.4958 |    nan      |  nan      |  nan      | 1.31e-07 |
| mpnet | task_family         | gpt-5.4-mini                | EDI      |  32.1187 | 1.06e-07 |  0.3105 |  0.1617 |  0.507  |    nan      |  nan      |  nan      | 1.31e-07 |
| mpnet | interaction         | mini - gpt-5.4              | ECS      |   6.703  | 0.035    |  0.0485 | -0.0071 |  0.1859 |    nan      |  nan      |  nan      | 0.105    |
| mpnet | interaction         | mini - gpt-5.4              | EVR      |   4.8476 | 0.0886   |  0.0294 | -0.013  |  0.1467 |    nan      |  nan      |  nan      | 0.177    |
| mpnet | interaction         | mini - gpt-5.4              | EDI      |   3.0243 | 0.22     |  0.0106 | -0.0173 |  0.1194 |    nan      |  nan      |  nan      | 0.22     |
| mpnet | model_within_family | open_ended_reasoning        | ECS      | 265      | 0.422    | -0.1587 | -0.5079 |  0.2222 |     -0.0069 |   -0.026  |    0.0126 | 1        |
| mpnet | model_within_family | open_ended_reasoning        | EVR      | 231      | 0.174    |  0.2667 | -0.1302 |  0.6063 |      0.0176 |   -0.0057 |    0.0396 | 1        |
| mpnet | model_within_family | open_ended_reasoning        | EDI      | 266      | 0.432    |  0.1556 | -0.2096 |  0.5302 |      0.0062 |   -0.0245 |    0.0361 | 1        |
| mpnet | model_within_family | text_classification         | ECS      | 271      | 0.481    | -0.1397 | -0.4921 |  0.2476 |     -0.0067 |   -0.0191 |    0.0052 | 1        |
| mpnet | model_within_family | text_classification         | EVR      | 250      | 0.295    |  0.2063 | -0.181  |  0.5587 |      0.0108 |   -0.0023 |    0.0248 | 1        |
| mpnet | model_within_family | text_classification         | EDI      | 286      | 0.645    |  0.0921 | -0.3048 |  0.4667 |      0.0086 |   -0.0063 |    0.0247 | 1        |
| mpnet | model_within_family | structured_decision_support | ECS      |  53      | 7.91e-05 | -0.772  | -0.9871 | -0.4925 |     -0.0289 |   -0.0406 |   -0.0166 | 0.000712 |
| mpnet | model_within_family | structured_decision_support | EVR      |  70      | 0.00046  |  0.6989 |  0.372  |  0.9527 |      0.0319 |    0.0158 |    0.0471 | 0.00368  |
| mpnet | model_within_family | structured_decision_support | EDI      |  83      | 0.00146  |  0.643  |  0.3204 |  0.8882 |      0.025  |    0.0116 |    0.0388 | 0.0102   |
| bge   | task_family         | gpt-5.4                     | ECS      |  25.8476 | 2.44e-06 |  0.2459 |  0.0941 |  0.4563 |    nan      |  nan      |  nan      | 4.89e-06 |
| bge   | task_family         | gpt-5.4                     | EVR      |  26.655  | 1.63e-06 |  0.2542 |  0.1063 |  0.4659 |    nan      |  nan      |  nan      | 4.89e-06 |
| bge   | task_family         | gpt-5.4                     | EDI      |  18.0377 | 0.000121 |  0.1653 |  0.038  |  0.3787 |    nan      |  nan      |  nan      | 0.000121 |
| bge   | task_family         | gpt-5.4-mini                | ECS      |  31.9652 | 1.15e-07 |  0.3089 |  0.1578 |  0.5106 |    nan      |  nan      |  nan      | 6.87e-07 |
| bge   | task_family         | gpt-5.4-mini                | EVR      |  29.4873 | 3.95e-07 |  0.2834 |  0.1303 |  0.4983 |    nan      |  nan      |  nan      | 1.58e-06 |
| bge   | task_family         | gpt-5.4-mini                | EDI      |  30.9607 | 1.89e-07 |  0.2986 |  0.134  |  0.5056 |    nan      |  nan      |  nan      | 9.46e-07 |
| bge   | interaction         | mini - gpt-5.4              | ECS      |   8.7338 | 0.0127   |  0.0694 |  0.0006 |  0.2084 |    nan      |  nan      |  nan      | 0.0381   |
| bge   | interaction         | mini - gpt-5.4              | EVR      |   6.1757 | 0.0456   |  0.043  | -0.0086 |  0.1783 |    nan      |  nan      |  nan      | 0.0705   |
| bge   | interaction         | mini - gpt-5.4              | EDI      |   6.6905 | 0.0353   |  0.0484 | -0.0079 |  0.1857 |    nan      |  nan      |  nan      | 0.0705   |
| bge   | model_within_family | open_ended_reasoning        | ECS      | 184      | 0.0313   | -0.4159 | -0.7206 | -0.0634 |     -0.0136 |   -0.0245 |   -0.0026 | 0.157    |
| bge   | model_within_family | open_ended_reasoning        | EVR      | 175      | 0.021    |  0.4444 |  0.0825 |  0.7619 |      0.0162 |    0.0031 |    0.0296 | 0.126    |
| bge   | model_within_family | open_ended_reasoning        | EDI      | 185      | 0.0327   |  0.4127 |  0.0475 |  0.7143 |      0.0167 |    0.0033 |    0.0297 | 0.157    |
| bge   | model_within_family | text_classification         | ECS      | 309      | 0.929    |  0.019  | -0.3651 |  0.4063 |      0.0009 |   -0.0071 |    0.0092 | 1        |
| bge   | model_within_family | text_classification         | EVR      | 305      | 0.878    |  0.0317 | -0.3524 |  0.4128 |      0.0009 |   -0.0077 |    0.0099 | 1        |
| bge   | model_within_family | text_classification         | EDI      | 277      | 0.544    | -0.1206 | -0.4826 |  0.2604 |     -0.0027 |   -0.0113 |    0.006  | 1        |
| bge   | model_within_family | structured_decision_support | ECS      |  57      | 0.000123 | -0.7548 | -0.9527 | -0.471  |     -0.0133 |   -0.0193 |   -0.0075 | 0.00111  |
| bge   | model_within_family | structured_decision_support | EVR      |  81      | 0.00123  |  0.6516 |  0.3075 |  0.9054 |      0.0141 |    0.0064 |    0.0212 | 0.00986  |
| bge   | model_within_family | structured_decision_support | EDI      | 115      | 0.0145   |  0.5054 |  0.1312 |  0.8151 |      0.0091 |    0.0022 |    0.0157 | 0.102    |

## NLI (pares de explicaciones)

Total: {"equivalent":769,"one-way entailment":652,"neutral":565,"contradiction":14}

| model_id     | task_family                 |   contradiction |   equivalent |   neutral |   one-way entailment |
|:-------------|:----------------------------|----------------:|-------------:|----------:|---------------------:|
| gpt-5.4      | open_ended_reasoning        |          0.02   |       0.1857 |    0.4229 |               0.3714 |
| gpt-5.4      | structured_decision_support |          0      |       0.7    |    0.0667 |               0.2333 |
| gpt-5.4      | text_classification         |          0.0057 |       0.4657 |    0.1571 |               0.3714 |
| gpt-5.4-mini | open_ended_reasoning        |          0.0143 |       0.1257 |    0.5314 |               0.3286 |
| gpt-5.4-mini | structured_decision_support |          0      |       0.7133 |    0.06   |               0.2267 |
| gpt-5.4-mini | text_classification         |          0      |       0.2086 |    0.3943 |               0.3971 |

| scope        | metric      | test           |    stat |      p |     es |   es_lo |   es_hi |   p_holm |
|:-------------|:------------|:---------------|--------:|-------:|-------:|--------:|--------:|---------:|
| gpt-5.4      | contra_rate | Kruskal-Wallis |  4.8735 | 0.0874 | 0.0296 | -0.0117 |  0.1219 |   0.1166 |
| gpt-5.4      | equiv_rate  | Kruskal-Wallis | 44.7293 | 0      | 0.4405 |  0.2981 |  0.6005 |   0      |
| gpt-5.4-mini | contra_rate | Kruskal-Wallis |  5.6851 | 0.0583 | 0.038  | -0.0015 |  0.1219 |   0.1166 |
| gpt-5.4-mini | equiv_rate  | Kruskal-Wallis | 56.5703 | 0      | 0.5626 |  0.451  |  0.6792 |   0      |

Spearman ECS(TF-IDF) ~ tasa de contradiccion: rho = -0.142, p = 0.0454
Spearman ECS(TF-IDF) ~ tasa de equivalencia: rho = -0.001, p = 0.99

Similitud media por clase NLI:

| nli_class          |   ('sim_tfidf', 'mean') |   ('sim_tfidf', 'count') |   ('sim_mpnet', 'mean') |   ('sim_mpnet', 'count') |   ('sim_bge', 'mean') |   ('sim_bge', 'count') |
|:-------------------|------------------------:|-------------------------:|------------------------:|-------------------------:|----------------------:|-----------------------:|
| contradiction      |                  0.4593 |                       14 |                  0.7541 |                       14 |                0.8697 |                     14 |
| equivalent         |                  0.5203 |                      769 |                  0.9054 |                      769 |                0.9303 |                    769 |
| neutral            |                  0.482  |                      565 |                  0.8493 |                      565 |                0.8963 |                    565 |
| one-way entailment |                  0.5372 |                      652 |                  0.8841 |                      652 |                0.9192 |                    652 |

## Discrepancias

Parafrasis probable (TF-IDF <= P25 y mpnet >= P75): 10 pares (0.5 %)
Contradiccion con TF-IDF >= P75: 2 pares (0.1 %)
por familia (parafrasis): {"open_ended_reasoning":5,"structured_decision_support":5}
por familia (contradiccion alto lexico): {"open_ended_reasoning":2}

## Respuestas finales en razonamiento abierto

Pares con contradiccion NLI entre respuestas finales: 3 / 700
Casos OE con al menos una contradiccion en la respuesta final: 3 / 70

Muestra para codificacion manual: 12 pares por estrato -> {"contradiction":12,"high-lexical":12,"low-lexical":12,"middle":12,"low-lexical\/high-embedding":10}