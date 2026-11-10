  Device 0: NVIDIA GeForce RTX 3060 Laptop GPU, compute capability 8.6, VMM: yes, VRAM: 5804 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |           pp512 |      2240.68 ± 63.13 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |          pp2048 |      2329.47 ± 16.48 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | CUDA       |  -1 |           tg128 |         63.72 ± 0.20 |

build: 7c2653a (1)
