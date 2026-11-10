  Device 0: NVIDIA GeForce RTX 3060 Laptop GPU, compute capability 8.6, VMM: yes, VRAM: 5804 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |           pp512 |       2419.42 ± 6.10 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |          pp2048 |       2371.87 ± 1.91 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |           tg128 |         63.89 ± 0.06 |

build: 7c2653a (1)
