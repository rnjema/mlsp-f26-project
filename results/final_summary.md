# Final results

Rates: `bpp` = (stream + codebooks + Huffman tables) bits / luma pixels, the model counted once per sequence; `kbps` = stream only at the sequence frame rate. The final codec codes Y, Cb and Cr. PSNR-YUV = (6 PSNR-Y + PSNR-U + PSNR-V) / 8. Every final-codec stream was decoded from its packets and checked bit-exact against the encoder's reconstruction.

## hall_monitor (val): proposed codec

| lambda | kbps | bpp | PSNR-Y | PSNR-YUV | SSIM-Y | inter % | skip % | luma stages | layer 0 share | enc fps | dec fps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1799 | 0.6151 | 35.68 | 37.10 | 0.9507 | 91 | 18 | 4.60 | 40% | 20 | 8 |
| 12 | 1004 | 0.3535 | 35.16 | 36.44 | 0.9364 | 96 | 53 | 2.34 | 47% | 21 | 9 |
| 25 | 619 | 0.2269 | 34.26 | 35.42 | 0.9204 | 97 | 73 | 1.25 | 55% | 22 | 10 |
| 50 | 450 | 0.1712 | 33.12 | 34.31 | 0.9015 | 98 | 84 | 0.76 | 64% | 22 | 11 |
| 100 | 346 | 0.1369 | 31.64 | 33.10 | 0.8740 | 98 | 91 | 0.48 | 70% | 22 | 11 |
| 200 | 292 | 0.1191 | 30.01 | 31.79 | 0.8428 | 98 | 94 | 0.31 | 78% | 22 | 11 |
| 400 | 269 | 0.1117 | 28.03 | 30.05 | 0.8037 | 96 | 93 | 0.19 | 86% | 22 | 12 |
| 800 | 242 | 0.1025 | 25.93 | 27.79 | 0.7599 | 94 | 92 | 0.12 | 92% | 23 | 12 |
| 1600 | 193 | 0.0866 | 23.84 | 24.69 | 0.7106 | 84 | 84 | 0.12 | 95% | 23 | 13 |

Encoder fps excludes the cached motion search, which takes 625 ms/frame (+/-15 full search, 1 thread).

MJPEG: q=5: 565 kbps, 25.88 dB, SSIM 0.775; q=10: 896 kbps, 29.08 dB, SSIM 0.847; q=20: 1340 kbps, 32.07 dB, SSIM 0.902; q=35: 1890 kbps, 34.46 dB, SSIM 0.930; q=50: 2345 kbps, 35.95 dB, SSIM 0.945; q=70: 3250 kbps, 38.12 dB, SSIM 0.961; q=85: 4907 kbps, 41.27 dB, SSIM 0.976

## foreman (test): proposed codec

| lambda | kbps | bpp | PSNR-Y | PSNR-YUV | SSIM-Y | inter % | skip % | luma stages | layer 0 share | enc fps | dec fps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1851 | 0.6321 | 33.71 | 36.04 | 0.9218 | 95 | 24 | 5.36 | 31% | 20 | 8 |
| 12 | 1466 | 0.5056 | 33.39 | 35.45 | 0.9079 | 95 | 35 | 4.02 | 36% | 20 | 8 |
| 25 | 1077 | 0.3774 | 32.69 | 34.50 | 0.8834 | 95 | 48 | 2.73 | 44% | 21 | 9 |
| 50 | 782 | 0.2805 | 31.69 | 33.43 | 0.8523 | 95 | 61 | 1.77 | 53% | 14 | 9 |
| 100 | 549 | 0.2039 | 30.34 | 32.02 | 0.8092 | 95 | 74 | 1.03 | 63% | 15 | 9 |
| 200 | 394 | 0.1525 | 28.93 | 30.65 | 0.7612 | 95 | 83 | 0.54 | 75% | 16 | 9 |
| 400 | 314 | 0.1263 | 27.48 | 28.77 | 0.7097 | 93 | 86 | 0.29 | 87% | 16 | 10 |
| 800 | 262 | 0.1092 | 26.13 | 27.21 | 0.6647 | 91 | 89 | 0.19 | 92% | 16 | 10 |
| 1600 | 227 | 0.0978 | 24.82 | 25.79 | 0.6317 | 86 | 85 | 0.15 | 96% | 17 | 10 |

Encoder fps excludes the cached motion search, which takes 588 ms/frame (+/-15 full search, 1 thread).

MJPEG: q=5: 505 kbps, 26.07 dB, SSIM 0.704; q=10: 846 kbps, 28.73 dB, SSIM 0.793; q=20: 1393 kbps, 31.13 dB, SSIM 0.861; q=35: 2064 kbps, 32.97 dB, SSIM 0.901; q=50: 2611 kbps, 34.13 dB, SSIM 0.920; q=70: 3626 kbps, 36.03 dB, SSIM 0.943; q=85: 5411 kbps, 38.98 dB, SSIM 0.966

## football (test): proposed codec

| lambda | kbps | bpp | PSNR-Y | PSNR-YUV | SSIM-Y | inter % | skip % | luma stages | layer 0 share | enc fps | dec fps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 2715 | 0.9193 | 32.57 | 34.63 | 0.9266 | 78 | 7 | 6.89 | 31% | 14 | 7 |
| 12 | 2271 | 0.7733 | 32.39 | 34.25 | 0.9166 | 77 | 15 | 5.58 | 36% | 15 | 7 |
| 25 | 1762 | 0.6060 | 31.93 | 33.53 | 0.8931 | 77 | 27 | 4.09 | 43% | 16 | 8 |
| 50 | 1362 | 0.4744 | 31.26 | 32.54 | 0.8612 | 76 | 38 | 3.01 | 50% | 17 | 7 |
| 100 | 1052 | 0.3725 | 30.27 | 31.44 | 0.8164 | 78 | 52 | 2.09 | 58% | 17 | 8 |
| 200 | 810 | 0.2929 | 29.00 | 30.23 | 0.7605 | 79 | 61 | 1.36 | 68% | 17 | 8 |
| 400 | 647 | 0.2394 | 27.58 | 28.96 | 0.7035 | 78 | 66 | 0.83 | 80% | 15 | 9 |
| 800 | 512 | 0.1947 | 26.13 | 27.23 | 0.6495 | 78 | 73 | 0.48 | 89% | 16 | 9 |
| 1600 | 389 | 0.1544 | 24.86 | 25.29 | 0.6160 | 62 | 61 | 0.43 | 94% | 16 | 10 |

Encoder fps excludes the cached motion search, which takes 584 ms/frame (+/-15 full search, 1 thread).

MJPEG: q=5: 512 kbps, 25.92 dB, SSIM 0.666; q=10: 896 kbps, 28.62 dB, SSIM 0.768; q=20: 1555 kbps, 31.50 dB, SSIM 0.862; q=35: 2343 kbps, 33.83 dB, SSIM 0.914; q=50: 2941 kbps, 35.31 dB, SSIM 0.937; q=70: 3971 kbps, 37.53 dB, SSIM 0.960; q=85: 5715 kbps, 40.68 dB, SSIM 0.978

## BD metrics of the proposed codec (PSNR-Y, bpp with model) against each alternative

Negative BD-rate = the proposed codec needs fewer bits for the same PSNR-Y.

| sequence | reference | BD-rate | BD-PSNR |
|---|---|---|---|
| foreman | MJPEG | -43.1% | +2.56 dB |
| foreman | intra only (GOP 1) | -62.6% | +4.75 dB |
| foreman | mid-term VQ, luma only* | -53.8% | +4.34 dB |
| football | MJPEG | +0.1% | -0.27 dB |
| football | intra only (GOP 1) | -36.0% | +2.31 dB |
| football | mid-term VQ, luma only* | -29.1% | +1.40 dB |

\* the mid-term baseline codes luma only, so its rate omits chroma; the comparison favours it.

## Ablations (test): BD-rate of each variant against the proposed codec (PSNR-Y, bpp with model)

Positive = the variant needs more bits than the proposed codec.

| variant | foreman | football |
|---|---|---|
| GOP 10 | +12.0% (-0.56 dB) | +2.5% (-0.12 dB) |
| GOP 300 (one I frame) | -4.4% (+0.22 dB) | -0.6% (+0.03 dB) |
| intra only (GOP 1) | +167.1% (-4.75 dB) | +56.3% (-2.31 dB) |
| L <= 1 stage | +11.9% (-1.88 dB) | +16.7% (-2.09 dB) |
| L <= 2 stages | +6.6% (-1.00 dB) | +8.4% (-1.38 dB) |
| L <= 4 stages | +5.7% (-0.51 dB) | +7.3% (-0.78 dB) |
| fixed depth (all 8 stages) | +223.9% (n/a) | +127.3% (n/a) |
| K = 16 (vs 64) | +0.6% (-0.38 dB) | -0.7% (-0.50 dB) |
| K = 256 (vs 64) | +29.5% (-0.71 dB) | +18.8% (-0.48 dB) |

## Block size (intra luma RVQ, K=64, L=1..6, luma only)

| sequence | BD-rate of 4x4 vs 8x8 | BD-PSNR | max PSNR-Y 4x4 / 8x8 |
|---|---|---|---|
| foreman | +41.9% | -1.26 dB | 34.92 / 28.95 |
| football | +20.6% | -0.65 dB | 36.37 / 28.86 |

## Packet loss (test, lambda = 100): PSNR-Y in dB, mean +/- std over trials

### foreman, bernoulli

| setting | kbps | 0% | 0.5% | 1% | 2% | 3% | 5% |
|---|---|---|---|---|---|---|---|
| conceal: copy co-located | 549 | 30.34 | 29.66 +/- 0.40 | 28.61 +/- 0.58 | 26.86 +/- 0.62 | 26.93 +/- 0.62 | 25.42 +/- 0.57 |
| conceal: spatial MV recovery | 549 | 30.34 | 29.70 +/- 0.42 | 29.14 +/- 0.47 | 27.49 +/- 0.97 | 27.22 +/- 0.87 | 26.18 +/- 0.50 |
| conceal: Kalman MV tracking | 549 | 30.34 | 29.84 +/- 0.33 | 29.31 +/- 0.41 | 27.97 +/- 0.82 | 27.95 +/- 0.61 | 26.80 +/- 0.55 |
| conceal: hybrid (spatial, else Kalman) | 549 | 30.34 | 29.70 +/- 0.42 | 29.15 +/- 0.46 | 27.57 +/- 0.97 | 27.23 +/- 0.87 | 26.25 +/- 0.50 |
| parity: equal parity (all layers) | 684 | 30.34 | 30.24 +/- 0.16 | 30.21 +/- 0.11 | 30.28 +/- 0.08 | 29.63 +/- 0.43 | 28.66 +/- 0.81 |
| parity: unequal parity (layer 0 only) | 684 | 30.34 | 30.15 +/- 0.29 | 30.06 +/- 0.31 | 29.88 +/- 0.33 | 29.19 +/- 0.58 | 28.74 +/- 0.58 |
| GOP 10, hybrid | 629 | 30.36 | 30.07 +/- 0.14 | 29.66 +/- 0.19 | 28.84 +/- 0.48 | 28.46 +/- 0.16 | 27.54 +/- 0.64 |
| intra only (GOP 1), hybrid | 1602 | 29.37 | 29.20 +/- 0.07 | 29.02 +/- 0.07 | 28.75 +/- 0.13 | 28.46 +/- 0.10 | 27.97 +/- 0.19 |

### foreman, gilbert

| setting | kbps | 0% | 0.5% | 1% | 2% | 3% | 5% |
|---|---|---|---|---|---|---|---|
| conceal: copy co-located | 549 | 30.34 | 29.16 +/- 1.79 | 29.70 +/- 0.49 | 28.03 +/- 0.58 | 27.91 +/- 1.05 | 25.54 +/- 0.75 |
| conceal: spatial MV recovery | 549 | 30.34 | 29.05 +/- 1.77 | 29.64 +/- 0.52 | 28.16 +/- 0.70 | 28.06 +/- 1.10 | 25.60 +/- 0.74 |
| conceal: Kalman MV tracking | 549 | 30.34 | 29.29 +/- 1.79 | 29.81 +/- 0.37 | 28.90 +/- 0.39 | 28.60 +/- 0.80 | 27.00 +/- 0.72 |
| conceal: hybrid (spatial, else Kalman) | 549 | 30.34 | 29.07 +/- 1.78 | 29.65 +/- 0.48 | 28.59 +/- 0.55 | 28.43 +/- 0.77 | 26.69 +/- 0.62 |
| parity: equal parity (all layers) | 684 | 30.34 | 29.45 +/- 0.73 | 29.61 +/- 0.52 | 28.12 +/- 2.46 | 27.36 +/- 2.21 | 26.98 +/- 0.93 |
| parity: unequal parity (layer 0 only) | 684 | 30.34 | 29.01 +/- 1.95 | 29.13 +/- 0.89 | 28.61 +/- 0.60 | 28.31 +/- 0.49 | 26.81 +/- 0.84 |

### football, bernoulli

| setting | kbps | 0% | 0.5% | 1% | 2% | 3% | 5% |
|---|---|---|---|---|---|---|---|
| conceal: copy co-located | 1052 | 30.27 | 29.50 +/- 0.47 | 28.40 +/- 0.48 | 26.74 +/- 0.63 | 26.17 +/- 0.58 | 24.76 +/- 0.44 |
| conceal: spatial MV recovery | 1052 | 30.27 | 29.31 +/- 0.40 | 28.36 +/- 0.53 | 26.61 +/- 0.50 | 25.96 +/- 0.52 | 24.60 +/- 0.31 |
| conceal: Kalman MV tracking | 1052 | 30.27 | 29.67 +/- 0.35 | 28.76 +/- 0.42 | 27.26 +/- 0.57 | 26.93 +/- 0.43 | 25.56 +/- 0.40 |
| conceal: hybrid (spatial, else Kalman) | 1052 | 30.27 | 29.32 +/- 0.40 | 28.37 +/- 0.53 | 26.63 +/- 0.50 | 26.02 +/- 0.52 | 24.62 +/- 0.31 |
| parity: equal parity (all layers) | 1300 | 30.27 | 30.22 +/- 0.14 | 30.24 +/- 0.08 | 29.82 +/- 0.42 | 29.30 +/- 0.57 | 27.57 +/- 0.72 |
| parity: unequal parity (layer 0 only) | 1311 | 30.27 | 30.14 +/- 0.08 | 29.98 +/- 0.15 | 29.70 +/- 0.24 | 29.41 +/- 0.34 | 28.20 +/- 0.56 |
| GOP 10, hybrid | 1086 | 30.26 | 29.34 +/- 0.44 | 28.89 +/- 0.44 | 27.83 +/- 0.57 | 26.85 +/- 0.35 | 25.90 +/- 0.48 |
| intra only (GOP 1), hybrid | 1635 | 29.33 | 29.01 +/- 0.14 | 28.69 +/- 0.20 | 28.27 +/- 0.18 | 27.82 +/- 0.16 | 27.07 +/- 0.21 |

### football, gilbert

| setting | kbps | 0% | 0.5% | 1% | 2% | 3% | 5% |
|---|---|---|---|---|---|---|---|
| conceal: copy co-located | 1052 | 30.27 | 29.46 +/- 0.51 | 28.41 +/- 1.08 | 27.12 +/- 0.97 | 26.77 +/- 0.79 | 25.37 +/- 1.16 |
| conceal: spatial MV recovery | 1052 | 30.27 | 29.32 +/- 0.55 | 28.17 +/- 1.22 | 27.02 +/- 0.97 | 26.47 +/- 0.89 | 25.08 +/- 1.09 |
| conceal: Kalman MV tracking | 1052 | 30.27 | 29.62 +/- 0.41 | 28.75 +/- 0.88 | 27.81 +/- 0.80 | 27.50 +/- 0.78 | 26.13 +/- 1.04 |
| conceal: hybrid (spatial, else Kalman) | 1052 | 30.27 | 29.38 +/- 0.48 | 28.35 +/- 1.17 | 27.39 +/- 0.83 | 26.88 +/- 0.78 | 25.49 +/- 1.06 |
| parity: equal parity (all layers) | 1300 | 30.27 | 29.45 +/- 0.41 | 28.27 +/- 0.84 | 27.87 +/- 1.14 | 27.06 +/- 0.69 | 25.76 +/- 0.95 |
| parity: unequal parity (layer 0 only) | 1311 | 30.27 | 29.79 +/- 0.48 | 29.21 +/- 0.88 | 27.37 +/- 0.72 | 26.80 +/- 0.50 | 25.41 +/- 0.52 |

Parity overhead (bytes added to the stream): football equal: 23.5% (block sizes {"0": 6, "1": 6, "2": 6}); football uep: 24.6% (block sizes {"0": 3}); foreman equal: 24.5% (block sizes {"0": 6, "1": 6, "2": 6}); foreman uep: 24.5% (block sizes {"0": 3})
