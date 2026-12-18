# Validacion externa contra juicios humanos

| dataset   | measure   | statistic                       |   value |    lo |    hi |
|:----------|:----------|:--------------------------------|--------:|------:|------:|
| stsb      | tfidf     | Spearman rho                    |   0.66  | 0.623 | 0.695 |
| stsb      | mpnet     | Spearman rho                    |   0.834 | 0.815 | 0.852 |
| stsb      | bge       | Spearman rho                    |   0.864 | 0.85  | 0.877 |
| sick      | tfidf     | Spearman rho                    |   0.56  | 0.538 | 0.581 |
| sick      | mpnet     | Spearman rho                    |   0.805 | 0.792 | 0.818 |
| sick      | bge       | Spearman rho                    |   0.799 | 0.787 | 0.812 |
| sick      | nli       | accuracy (3 classes)            |   0.63  | 0.617 | 0.642 |
| sick      | nli       | Cohen kappa                     |   0.433 | 0.415 | 0.451 |
| sick      | nli       | recall equivalent               |   0.895 | 0.871 | 0.92  |
| sick      | nli       | precision equivalent            |   0.777 | 0.745 | 0.806 |
| sick      | nli       | recall partial                  |   0.471 | 0.455 | 0.489 |
| sick      | nli       | precision partial               |   0.949 | 0.938 | 0.96  |
| sick      | nli       | recall contradiction            |   0.976 | 0.966 | 0.985 |
| sick      | nli       | precision contradiction         |   0.39  | 0.372 | 0.409 |
| sick      | tfidf     | AUC equivalent vs contradiction |   0.469 | 0.439 | 0.497 |
| sick      | mpnet     | AUC equivalent vs contradiction |   0.98  | 0.975 | 0.986 |
| sick      | bge       | AUC equivalent vs contradiction |   0.971 | 0.963 | 0.978 |
| paws      | tfidf     | AUC paraphrase                  |   0.487 | 0.475 | 0.501 |
| paws      | mpnet     | AUC paraphrase                  |   0.652 | 0.64  | 0.663 |
| paws      | bge       | AUC paraphrase                  |   0.618 | 0.606 | 0.63  |
| paws      | nli       | AUC paraphrase                  |   0.738 | 0.73  | 0.748 |
| paws      | nli       | precision equivalent            |   0.63  | 0.617 | 0.644 |
| paws      | nli       | recall equivalent               |   0.891 | 0.881 | 0.901 |

| dataset   | human_class    |    n |   tfidf |   mpnet |   bge |   nli_equivalent |   nli_contradiction |
|:----------|:---------------|-----:|--------:|--------:|------:|-----------------:|--------------------:|
| sick      | equivalent     |  610 |   0.768 |   0.936 | 0.954 |            0.895 |               0.005 |
| sick      | partial        | 3262 |   0.378 |   0.551 | 0.712 |            0.047 |               0.482 |
| sick      | contradiction  | 1034 |   0.765 |   0.563 | 0.765 |            0.004 |               0.976 |
| paws      | not paraphrase | 4464 |   0.941 |   0.954 | 0.973 |            0.414 |               0.538 |
| paws      | paraphrase     | 3536 |   0.94  |   0.972 | 0.979 |            0.891 |               0.027 |