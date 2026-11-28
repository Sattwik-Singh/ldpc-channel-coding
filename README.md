# Channel coding simulator: Hamming(7,4) and regular (3,6) LDPC

Monte Carlo bit-error simulation of two codes:
- Hamming(7,4), rate 4/7, with hard-decision syndrome decoding over a binary symmetric channel and over BPSK on AWGN.
- A random (3,6)-regular LDPC code with n = 1200 bits, 600 checks (actual rate 0.5, verified by GF(2) rank), decoded with sum-product (belief propagation), 50 iterations, over BPSK on AWGN. The all-zero codeword is simulated.

Results from `run_output.txt` (seed 1):

Hamming(7,4):
| Channel | Uncoded BER | Hamming BER |
|---|---|---|
| BSC p = 0.01 | 0.0100 | 0.00084 |
| BSC p = 0.05 | 0.0500 | 0.01934 |
| BI-AWGN Eb/N0 = 2 dB | 3.75e-2 | 5.50e-2 |
| BI-AWGN Eb/N0 = 4 dB | 1.25e-2 | 1.60e-2 |
| BI-AWGN Eb/N0 = 6 dB | 2.39e-3 | 2.33e-3 |

LDPC (3,6), n = 1200, 6000 blocks per point:
| Eb/N0 | Uncoded BER (theory) | LDPC BER | Block error rate |
|---|---|---|---|
| 1.5 dB | 4.64e-2 | 1.19e-2 | 0.1863 |
| 2.0 dB | 3.75e-2 | 7.28e-4 | 0.0138 |
| 2.5 dB | 2.97e-2 | 1.13e-5 | 0.0002 |
| 3.0 dB | 2.29e-2 | 0 | 0.0000 |

Run it (NumPy only):

```
pip install numpy
python3 channel_coding.py
```
