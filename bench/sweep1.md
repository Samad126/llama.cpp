| model                          |       size |     params | backend    | ngl | n_ubatch | type_k | type_v |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | -----: | -----: | --: | --------------: | -------------------: |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |      256 |    f16 |    f16 |   0 |           pp512 |      2246.34 ± 21.12 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |      256 |    f16 |    f16 |   0 |          pp2048 |       2161.95 ± 2.46 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |      256 |    f16 |    f16 |   0 |           tg128 |         63.24 ± 0.07 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |      256 |    f16 |    f16 |   1 |           pp512 |      2252.33 ± 12.45 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |      256 |    f16 |    f16 |   1 |          pp2048 |       2240.55 ± 1.12 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |      256 |    f16 |    f16 |   1 |           tg128 |         63.60 ± 0.27 |
