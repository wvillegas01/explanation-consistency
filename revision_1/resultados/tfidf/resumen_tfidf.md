# Revision 1 - robustez TF-IDF

Verificacion contra metricas publicadas (max |diff|): {"ECS": 3.3306690738754696e-16, "EVR": 2.7755575615628914e-16, "EDI": 3.885780586188048e-16}

## B. Respuesta final

| task_family                 | model_id     | answer_stable   |   n |    ECS |    EVR |    EDI |   accuracy |
|:----------------------------|:-------------|:----------------|----:|-------:|-------:|-------:|-----------:|
| structured_decision_support | gpt-5.4      | False           |   2 | 0.3941 | 0.637  | 0.6241 |     0.2    |
| structured_decision_support | gpt-5.4      | True            |  28 | 0.4619 | 0.5384 | 0.5334 |     0.3214 |
| structured_decision_support | gpt-5.4-mini | True            |  30 | 0.4139 | 0.5827 | 0.5849 |     0.2667 |
| text_classification         | gpt-5.4      | False           |   3 | 0.5555 | 0.4029 | 0.4528 |     0.6    |
| text_classification         | gpt-5.4      | True            |  32 | 0.6386 | 0.3574 | 0.37   |     0.9375 |
| text_classification         | gpt-5.4-mini | True            |  35 | 0.6608 | 0.3417 | 0.3405 |     0.9714 |

Casos (caso-modelo) con respuesta cambiante: TC 3/70, SD 2/60

Wilcoxon solo con respuestas estables:

| scope                       | metric   |   n_pairs |   mean_diff |   W |      p |   rank_biserial |   p_holm |
|:----------------------------|:---------|----------:|------------:|----:|-------:|----------------:|---------:|
| open_ended_reasoning        | ECS      |        35 |     -0.0607 | 118 | 0.0008 |         -0.6254 |   0.0067 |
| open_ended_reasoning        | EVR      |        35 |      0.0685 | 124 | 0.0013 |          0.6063 |   0.0088 |
| open_ended_reasoning        | EDI      |        35 |      0.058  | 164 | 0.0124 |          0.4794 |   0.0496 |
| text_classification         | ECS      |        32 |      0.0235 | 166 | 0.0678 |          0.3712 |   0.1362 |
| text_classification         | EVR      |        32 |     -0.0177 | 187 | 0.1545 |         -0.2917 |   0.1545 |
| text_classification         | EDI      |        32 |     -0.03   | 157 | 0.0454 |         -0.4053 |   0.1362 |
| structured_decision_support | ECS      |        28 |     -0.0469 |  44 | 0.0001 |         -0.7833 |   0.001  |
| structured_decision_support | EVR      |        28 |      0.0426 |  69 | 0.0016 |          0.6601 |   0.0093 |
| structured_decision_support | EDI      |        28 |      0.0501 |  77 | 0.0032 |          0.6207 |   0.0158 |

Medias por familia solo con respuestas estables:

| model_id     | task_family                 |    ECS |    EVR |    EDI |
|:-------------|:----------------------------|-------:|-------:|-------:|
| gpt-5.4      | open_ended_reasoning        | 0.481  | 0.5177 | 0.514  |
| gpt-5.4      | structured_decision_support | 0.4619 | 0.5384 | 0.5334 |
| gpt-5.4      | text_classification         | 0.6386 | 0.3574 | 0.37   |
| gpt-5.4-mini | open_ended_reasoning        | 0.4203 | 0.5862 | 0.572  |
| gpt-5.4-mini | structured_decision_support | 0.4139 | 0.5827 | 0.5849 |
| gpt-5.4-mini | text_classification         | 0.6608 | 0.3417 | 0.3405 |

## C. Inferencia emparejada + Holm

| family              | test                                 | scope                                                             | metric   |   n |      stat |        p | effect        |      es |   es_lo |   es_hi |   mean_diff |   diff_lo |   diff_hi |   p_holm |
|:--------------------|:-------------------------------------|:------------------------------------------------------------------|:---------|----:|----------:|---------:|:--------------|--------:|--------:|--------:|------------:|----------:|----------:|---------:|
| task_family         | Kruskal-Wallis                       | gpt-5.4                                                           | ECS      | 100 |   41.661  | 8.98e-10 | epsilon2      |  0.4089 |  0.2923 |  0.5505 |    nan      |  nan      |  nan      | 1.8e-09  |
| task_family         | Kruskal-Wallis                       | gpt-5.4                                                           | EVR      | 100 |   44.3512 | 2.34e-10 | epsilon2      |  0.4366 |  0.3248 |  0.5623 |    nan      |  nan      |  nan      | 7.02e-10 |
| task_family         | Kruskal-Wallis                       | gpt-5.4                                                           | EDI      | 100 |   34.6565 | 2.98e-08 | epsilon2      |  0.3367 |  0.1976 |  0.4982 |    nan      |  nan      |  nan      | 2.98e-08 |
| task_family         | Kruskal-Wallis                       | gpt-5.4-mini                                                      | ECS      | 100 |   57.0468 | 4.1e-13  | epsilon2      |  0.5675 |  0.4673 |  0.6784 |    nan      |  nan      |  nan      | 3.69e-12 |
| task_family         | Kruskal-Wallis                       | gpt-5.4-mini                                                      | EVR      | 100 |   55.3679 | 9.48e-13 | epsilon2      |  0.5502 |  0.4467 |  0.672  |    nan      |  nan      |  nan      | 7.59e-12 |
| task_family         | Kruskal-Wallis                       | gpt-5.4-mini                                                      | EDI      | 100 |   52.9147 | 3.23e-12 | epsilon2      |  0.5249 |  0.4192 |  0.6398 |    nan      |  nan      |  nan      | 1.72e-11 |
| task_family         | Kruskal-Wallis                       | prompt mean of both models                                        | ECS      | 100 |   53.6539 | 2.23e-12 | epsilon2      |  0.5325 |  0.4375 |  0.6401 |    nan      |  nan      |  nan      | 1.56e-11 |
| task_family         | Kruskal-Wallis                       | prompt mean of both models                                        | EVR      | 100 |   53.1596 | 2.86e-12 | epsilon2      |  0.5274 |  0.4234 |  0.6431 |    nan      |  nan      |  nan      | 1.72e-11 |
| task_family         | Kruskal-Wallis                       | prompt mean of both models                                        | EDI      | 100 |   51.6084 | 6.21e-12 | epsilon2      |  0.5114 |  0.4151 |  0.6222 |    nan      |  nan      |  nan      | 2.49e-11 |
| interaction         | Kruskal-Wallis on paired differences | mini - gpt-5.4                                                    | ECS      | 100 |   20.2519 | 4e-05    | epsilon2      |  0.1882 |  0.0739 |  0.3494 |    nan      |  nan      |  nan      | 0.00012  |
| interaction         | Kruskal-Wallis on paired differences | mini - gpt-5.4                                                    | EVR      | 100 |   15.3138 | 0.000473 | epsilon2      |  0.1373 |  0.0309 |  0.3055 |    nan      |  nan      |  nan      | 0.000473 |
| interaction         | Kruskal-Wallis on paired differences | mini - gpt-5.4                                                    | EDI      | 100 |   16.8457 | 0.00022  | epsilon2      |  0.153  |  0.0452 |  0.3109 |    nan      |  nan      |  nan      | 0.00044  |
| model_within_family | Wilcoxon signed-rank                 | open_ended_reasoning                                              | ECS      |  35 |  118      | 0.000838 | rank-biserial | -0.6254 | -0.8476 | -0.3238 |     -0.0607 |   -0.0918 |   -0.0308 | 0.00671  |
| model_within_family | Wilcoxon signed-rank                 | open_ended_reasoning                                              | EVR      |  35 |  124      | 0.00125  | rank-biserial |  0.6063 |  0.292  |  0.8381 |      0.0685 |    0.0348 |    0.1033 | 0.00877  |
| model_within_family | Wilcoxon signed-rank                 | open_ended_reasoning                                              | EDI      |  35 |  164      | 0.0124   | rank-biserial |  0.4794 |  0.1333 |  0.7556 |      0.058  |    0.0231 |    0.0962 | 0.0496   |
| model_within_family | Wilcoxon signed-rank                 | text_classification                                               | ECS      |  35 |  186      | 0.0341   | rank-biserial |  0.4095 |  0.0666 |  0.7238 |      0.0293 |    0.0071 |    0.0523 | 0.0683   |
| model_within_family | Wilcoxon signed-rank                 | text_classification                                               | EVR      |  35 |  220      | 0.123    | rank-biserial | -0.3016 | -0.6444 |  0.0698 |     -0.0196 |   -0.0424 |    0.0041 | 0.123    |
| model_within_family | Wilcoxon signed-rank                 | text_classification                                               | EDI      |  35 |  170      | 0.0166   | rank-biserial | -0.4603 | -0.7651 | -0.1016 |     -0.0366 |   -0.0656 |   -0.0074 | 0.0498   |
| model_within_family | Wilcoxon signed-rank                 | structured_decision_support                                       | ECS      |  30 |   59      | 0.000153 | rank-biserial | -0.7462 | -0.9613 | -0.4495 |     -0.0435 |   -0.0643 |   -0.0227 | 0.00138  |
| model_within_family | Wilcoxon signed-rank                 | structured_decision_support                                       | EVR      |  30 |   95      | 0.00374  | rank-biserial |  0.5914 |  0.2472 |  0.8625 |      0.0378 |    0.0152 |    0.0597 | 0.0225   |
| model_within_family | Wilcoxon signed-rank                 | structured_decision_support                                       | EDI      |  30 |  103      | 0.00664  | rank-biserial |  0.557  |  0.2    |  0.828  |      0.0454 |    0.0168 |    0.0782 | 0.0332   |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4: open_ended_reasoning vs text_classification              | ECS      |  70 |  212      | 2.62e-06 | Cliff delta   | -0.6539 | -0.8531 | -0.4269 |    nan      |  nan      |  nan      | 2.1e-05  |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4: open_ended_reasoning vs structured_decision_support      | ECS      |  65 |  547      | 0.777    | Cliff delta   |  0.0419 | -0.2572 |  0.341  |    nan      |  nan      |  nan      | 1        |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4: text_classification vs structured_decision_support       | ECS      |  65 | 1010      | 1.82e-10 | Cliff delta   |  0.9238 |  0.8151 |  1      |    nan      |  nan      |  nan      | 2.55e-09 |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4: open_ended_reasoning vs text_classification              | EVR      |  70 | 1028      | 1.09e-06 | Cliff delta   |  0.6784 |  0.4514 |  0.8694 |    nan      |  nan      |  nan      | 9.81e-06 |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4: open_ended_reasoning vs structured_decision_support      | EVR      |  65 |  486      | 0.612    | Cliff delta   | -0.0743 | -0.3676 |  0.2133 |    nan      |  nan      |  nan      | 1        |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4: text_classification vs structured_decision_support       | EVR      |  65 |   29      | 7.02e-11 | Cliff delta   | -0.9448 | -0.9981 | -0.861  |    nan      |  nan      |  nan      | 1.05e-09 |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4: open_ended_reasoning vs text_classification              | EDI      |  70 |  981      | 1.54e-05 | Cliff delta   |  0.6016 |  0.3698 |  0.8155 |    nan      |  nan      |  nan      | 0.000108 |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4: open_ended_reasoning vs structured_decision_support      | EDI      |  65 |  524      | 0.995    | Cliff delta   | -0.0019 | -0.2877 |  0.2933 |    nan      |  nan      |  nan      | 1        |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4: text_classification vs structured_decision_support       | EDI      |  65 |   83      | 6.26e-09 | Cliff delta   | -0.8419 | -0.9886 | -0.659  |    nan      |  nan      |  nan      | 6.88e-08 |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4-mini: open_ended_reasoning vs text_classification         | ECS      |  70 |   93      | 1.09e-09 | Cliff delta   | -0.8482 | -0.9967 | -0.662  |    nan      |  nan      |  nan      | 1.41e-08 |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4-mini: open_ended_reasoning vs structured_decision_support | ECS      |  65 |  513      | 0.88     | Cliff delta   | -0.0229 | -0.3181 |  0.2782 |    nan      |  nan      |  nan      | 1        |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4-mini: text_classification vs structured_decision_support  | ECS      |  65 | 1050      | 5.13e-12 | Cliff delta   |  1      |  1      |  1      |    nan      |  nan      |  nan      | 9.24e-11 |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4-mini: open_ended_reasoning vs text_classification         | EVR      |  70 | 1117      | 3.22e-09 | Cliff delta   |  0.8237 |  0.6408 |  0.9837 |    nan      |  nan      |  nan      | 3.86e-08 |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4-mini: open_ended_reasoning vs structured_decision_support | EVR      |  65 |  560      | 0.65     | Cliff delta   |  0.0667 | -0.2268 |  0.3467 |    nan      |  nan      |  nan      | 1        |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4-mini: text_classification vs structured_decision_support  | EVR      |  65 |    0      | 5.13e-12 | Cliff delta   | -1      | -1      | -1      |    nan      |  nan      |  nan      | 9.24e-11 |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4-mini: open_ended_reasoning vs text_classification         | EDI      |  70 | 1101      | 9.92e-09 | Cliff delta   |  0.7976 |  0.6031 |  0.9429 |    nan      |  nan      |  nan      | 9.92e-08 |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4-mini: open_ended_reasoning vs structured_decision_support | EDI      |  65 |  500      | 0.747    | Cliff delta   | -0.0476 | -0.3219 |  0.259  |    nan      |  nan      |  nan      | 1        |
| posthoc_families    | Mann-Whitney U                       | gpt-5.4-mini: text_classification vs structured_decision_support  | EDI      |  65 |   11      | 1.41e-11 | Cliff delta   | -0.979  | -1      | -0.9238 |    nan      |  nan      |  nan      | 2.25e-10 |

## D. EDI: referencia y orden

| model_id     | task_family                 |   EDI_ref1 |   EDI_ref2 |   EDI_ref3 |   EDI_ref4 |   EDI_ref5 |   EDI_medoid |    EVR |   EVR_perm_mean |    ECS |   one_minus_ECS |
|:-------------|:----------------------------|-----------:|-----------:|-----------:|-----------:|-----------:|-------------:|-------:|----------------:|-------:|----------------:|
| gpt-5.4      | open_ended_reasoning        |     0.514  |     0.5304 |     0.5166 |     0.5246 |     0.5093 |       0.4746 | 0.5177 |          0.519  | 0.481  |          0.519  |
| gpt-5.4      | structured_decision_support |     0.5395 |     0.5479 |     0.54   |     0.5413 |     0.5445 |       0.502  | 0.545  |          0.5426 | 0.4574 |          0.5426 |
| gpt-5.4      | text_classification         |     0.3771 |     0.3638 |     0.3729 |     0.3665 |     0.3621 |       0.3357 | 0.3613 |          0.3685 | 0.6315 |          0.3685 |
| gpt-5.4-mini | open_ended_reasoning        |     0.572  |     0.583  |     0.5764 |     0.5825 |     0.5843 |       0.5314 | 0.5862 |          0.5797 | 0.4203 |          0.5797 |
| gpt-5.4-mini | structured_decision_support |     0.5849 |     0.5826 |     0.5861 |     0.5899 |     0.5872 |       0.5533 | 0.5827 |          0.5861 | 0.4139 |          0.5861 |
| gpt-5.4-mini | text_classification         |     0.3405 |     0.3373 |     0.3475 |     0.3441 |     0.3265 |       0.2984 | 0.3417 |          0.3392 | 0.6608 |          0.3392 |

Orden de familias identico con cualquier referencia: {'gpt-5.4': True, 'gpt-5.4-mini': False}
Rango medio de EDI entre referencias (por caso): 0.0917; P90 0.1421
Similitud media por desfase:

| task_family                 |      1 |      2 |      3 |      4 |
|:----------------------------|-------:|-------:|-------:|-------:|
| open_ended_reasoning        | 0.448  | 0.4536 | 0.4446 | 0.4646 |
| structured_decision_support | 0.4362 | 0.4334 | 0.4363 | 0.4389 |
| text_classification         | 0.6485 | 0.6406 | 0.648  | 0.6496 |

Pendiente sim(1,j) vs j: mediana 0.0009, Wilcoxon p = 0.588
Pendiente sim vs desfase (todos los pares): mediana 0.0032, Wilcoxon p = 0.452
Peticiones ejecutadas en orden de repeticion: 1.000; segundos entre 1.a y 5.a (mediana) 17, max 38

## E. Numero de repeticiones (ECS)

|   k | model_id     |   n_subsets |   rho_min |   rho_mean |   KW_p_max |   TC_highest_share |   ECS_open_ended_reasoning_min |   ECS_text_classification_min |   ECS_structured_decision_support_min |   ECS_open_ended_reasoning_max |   ECS_text_classification_max |   ECS_structured_decision_support_max |
|----:|:-------------|------------:|----------:|-----------:|-----------:|-------------------:|-------------------------------:|------------------------------:|--------------------------------------:|-------------------------------:|------------------------------:|--------------------------------------:|
|   2 | gpt-5.4      |          10 |    0.8439 |     0.8773 |          0 |                  1 |                         0.4543 |                        0.6088 |                                0.443  |                         0.508  |                        0.6499 |                                0.4727 |
|   2 | gpt-5.4-mini |          10 |    0.8439 |     0.8773 |          0 |                  1 |                         0.4031 |                        0.6439 |                                0.4024 |                         0.4506 |                        0.6831 |                                0.4272 |
|   3 | gpt-5.4      |          10 |    0.9439 |     0.9529 |          0 |                  1 |                         0.4696 |                        0.6211 |                                0.4502 |                         0.4949 |                        0.6413 |                                0.4641 |
|   3 | gpt-5.4-mini |          10 |    0.9439 |     0.9529 |          0 |                  1 |                         0.413  |                        0.6488 |                                0.4088 |                         0.4306 |                        0.6742 |                                0.4195 |
|   4 | gpt-5.4      |           5 |    0.9811 |     0.9824 |          0 |                  1 |                         0.4746 |                        0.6272 |                                0.4553 |                         0.4886 |                        0.6372 |                                0.4609 |
|   4 | gpt-5.4-mini |           5 |    0.9811 |     0.9824 |          0 |                  1 |                         0.4153 |                        0.6523 |                                0.4115 |                         0.4235 |                        0.6664 |                                0.4164 |
|   5 | gpt-5.4      |           1 |    1      |     1      |          0 |                  1 |                         0.481  |                        0.6315 |                                0.4574 |                         0.481  |                        0.6315 |                                0.4574 |
|   5 | gpt-5.4-mini |           1 |    1      |     1      |          0 |                  1 |                         0.4203 |                        0.6608 |                                0.4139 |                         0.4203 |                        0.6608 |                                0.4139 |

## F. Formato

| task_family                 |   ('expl_words_mean', 'mean') |   ('expl_words_mean', 'std') |   ('expl_types_mean', 'mean') |   ('expl_types_mean', 'std') |
|:----------------------------|------------------------------:|-----------------------------:|------------------------------:|-----------------------------:|
| open_ended_reasoning        |                          72.7 |                         16.3 |                          60.2 |                         12.7 |
| structured_decision_support |                         127.8 |                          8.7 |                          96.9 |                          7   |
| text_classification         |                          83.9 |                         26.1 |                          67.8 |                         18.7 |

| task_family                 |   spearman_ECS_length |      p |
|:----------------------------|----------------------:|-------:|
| open_ended_reasoning        |                0.1282 | 0.2902 |
| text_classification         |               -0.2266 | 0.0592 |
| structured_decision_support |                0.468  | 0.0002 |
