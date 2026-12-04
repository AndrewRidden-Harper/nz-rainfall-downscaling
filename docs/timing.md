# Training time: processor and graphics card (deepesd)

One epoch is one pass through the 6,570 fitting days, batch by batch,
followed by scoring the early-stopping years. Each time below is the mean of
3 epochs, after one warm-up epoch that is not counted. The data is already on
the device when the clock starts. Produced by `scripts/time_training.py`.

| Device | Batch size | Updates per epoch | Seconds per epoch | Peak card memory (GB) |
|---|---|---|---|---|
| Processor | 32 | 206 | 2.39 | – |
| Graphics card | 32 | 206 | 0.45 | 0.73 |
| Processor | 256 | 26 | 1.06 | – |
| Graphics card | 256 | 26 | 0.07 | 0.80 |

- Batch size 32: the card is about 5.3 times faster than the processor.
- Batch size 256: the card is about 15 times faster than the processor.

## The machine

- Processor: AMD Ryzen 7 9800X3D 8-Core Processor, 8 threads used by PyTorch
- Graphics card: NVIDIA GeForce RTX 5080
- PyTorch 2.15.0+cu132; code at commit `23d60ceb3e00649c1b0c02d327fbe28e813404a5`

These are times on one machine for one small network. They are not a general
statement about processors and graphics cards.

# Training time: processor and graphics card (unet)

One epoch is one pass through the 6,570 fitting days, batch by batch,
followed by scoring the early-stopping years. Each time below is the mean of
3 epochs, after one warm-up epoch that is not counted. The data is already on
the device when the clock starts. Produced by `scripts/time_training.py`.

| Device | Batch size | Updates per epoch | Seconds per epoch | Peak card memory (GB) |
|---|---|---|---|---|
| Processor | 32 | 206 | 62.40 | – |
| Graphics card | 32 | 206 | 2.23 | 3.06 |
| Processor | 256 | 26 | 72.10 | – |
| Graphics card | 256 | 26 | 2.24 | 3.71 |

- Batch size 32: the card is about 28 times faster than the processor.
- Batch size 256: the card is about 32 times faster than the processor.

## The machine

- Processor: AMD Ryzen 7 9800X3D 8-Core Processor, 8 threads used by PyTorch
- Graphics card: NVIDIA GeForce RTX 5080
- PyTorch 2.15.0+cu132; code at commit `974b8acc7e6b5f6478f5bbde0f68bc06e2abd5ea`

These are times on one machine for one small network. They are not a general
statement about processors and graphics cards.
