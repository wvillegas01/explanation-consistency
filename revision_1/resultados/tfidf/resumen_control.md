# Control de vocabulario y longitud

|                                                 |   share_prompt_words |   ECS |   ECS_ctrl |   words |
|:------------------------------------------------|---------------------:|------:|-----------:|--------:|
| ('gpt-5.4', 'open_ended_reasoning')             |                0.293 | 0.481 |      0.375 |  79.686 |
| ('gpt-5.4', 'structured_decision_support')      |                0.317 | 0.457 |      0.369 | 135.867 |
| ('gpt-5.4', 'text_classification')              |                0.516 | 0.632 |      0.43  | 108.6   |
| ('gpt-5.4-mini', 'open_ended_reasoning')        |                0.308 | 0.42  |      0.313 |  65.8   |
| ('gpt-5.4-mini', 'structured_decision_support') |                0.402 | 0.414 |      0.267 | 119.753 |
| ('gpt-5.4-mini', 'text_classification')         |                0.61  | 0.661 |      0.464 |  59.109 |

| test                                     |      stat |           p |
|:-----------------------------------------|----------:|------------:|
| KW ECS_ctrl gpt-5.4                      | 12.9478   | 0.0015432   |
| Familia | longitud (rangos) gpt-5.4      | 34.9787   | 3.88309e-12 |
| coef rango longitud gpt-5.4              | -0.175851 | 0.392712    |
| KW ECS_ctrl gpt-5.4-mini                 | 43.7428   | 3.17222e-10 |
| Familia | longitud (rangos) gpt-5.4-mini | 52.5066   | 3.92871e-16 |
| coef rango longitud gpt-5.4-mini         |  0.121522 | 0.277461    |

rho(ECS, ECS_ctrl) = 0.838