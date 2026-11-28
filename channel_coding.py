"""
Channel coding simulator: Hamming(7,4) and a regular (3,6) LDPC code.

Only NumPy is used. Fixed seed, so every number printed is reproducible.
Run:  python3 channel_coding.py

Parts
  1. Hamming(7,4) hard-decision decoding over a binary symmetric channel (BSC)
     and over BI-AWGN (hard decisions on the noisy symbols).
  2. A random (3,6)-regular LDPC parity-check matrix with n = 1200 bits,
     decoded with sum-product (belief propagation), 50 iterations, BI-AWGN.
     We simulate the all-zero codeword: for BPSK on AWGN with a symmetric
     decoder this gives the same error statistics as any codeword.
"""
import math
import numpy as np

SEED = 1
rng = np.random.default_rng(SEED)


def qfunc(x):
    """Gaussian tail probability Q(x)."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


# ----------------------------------------------------------------------------
# 1. Hamming(7,4)
# ----------------------------------------------------------------------------
# Systematic form: G = [I4 | P], H = [P^T | I3].  Rate R = 4/7.
P = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=np.int64)
G = np.hstack([np.eye(4, dtype=np.int64), P])
H = np.hstack([P.T, np.eye(3, dtype=np.int64)])
HAM_RATE = 4 / 7

# Each single-bit error gives a syndrome equal to the matching column of H.
# Column i read as a 3-bit number is the syndrome of an error in bit i.
col_syn = H[0] * 4 + H[1] * 2 + H[2]
syn_to_pos = np.full(8, -1, dtype=np.int64)
for pos, s in enumerate(col_syn):
    syn_to_pos[s] = pos


def hamming_encode(u):
    return (u @ G) % 2


def hamming_decode(r):
    """Syndrome decoding: flip the one bit the syndrome points to, return 4 info bits."""
    s = (r @ H.T) % 2
    syn = s[:, 0] * 4 + s[:, 1] * 2 + s[:, 2]
    pos = syn_to_pos[syn]
    out = r.copy()
    rows = np.nonzero(pos >= 0)[0]
    out[rows, pos[rows]] ^= 1
    return out[:, :4]


def check_hamming_sanity():
    """Noiseless words decode exactly and every single error is corrected."""
    u = rng.integers(0, 2, size=(16, 4))
    c = hamming_encode(u)
    assert np.array_equal(hamming_decode(c), u)
    for i in range(7):
        e = c.copy()
        e[:, i] ^= 1
        assert np.array_equal(hamming_decode(e), u)


def simulate_hamming(channel, param, blocks, batch=50000):
    """Return (info-bit BER, blocks simulated) for channel 'bsc' or 'awgn'."""
    bit_errors, total_bits = 0, 0
    for start in range(0, blocks, batch):
        B = min(batch, blocks - start)
        u = rng.integers(0, 2, size=(B, 4))
        c = hamming_encode(u)
        if channel == "bsc":
            p = param
            flips = (rng.random((B, 7)) < p).astype(np.int64)
            r = c ^ flips
        else:  # BI-AWGN, hard decision on each symbol
            ebn0 = 10 ** (param / 10)
            sigma = math.sqrt(1 / (2 * HAM_RATE * ebn0))
            x = 1.0 - 2.0 * c           # bit 0 -> +1, bit 1 -> -1
            y = x + sigma * rng.standard_normal((B, 7))
            r = (y < 0).astype(np.int64)
        uhat = hamming_decode(r)
        bit_errors += int(np.sum(uhat != u))
        total_bits += 4 * B
    return bit_errors / total_bits, blocks


# ----------------------------------------------------------------------------
# 2. Regular (3,6) LDPC code, sum-product decoding
# ----------------------------------------------------------------------------
N_LDPC, DV, DC = 1200, 3, 6
M_LDPC = N_LDPC * DV // DC          # 600 checks


def build_regular_ldpc(n, dv, dc, max_tries=5000):
    """Configuration-model construction: match variable sockets to check sockets.
    Retry until no (check, variable) pair appears twice."""
    m = n * dv // dc
    var_sockets = np.repeat(np.arange(n), dv)
    for _ in range(max_tries):
        vars_ = var_sockets[rng.permutation(n * dv)]
        pairs = np.repeat(np.arange(m), dc) * n + vars_
        if np.unique(pairs).size == pairs.size:
            return vars_.reshape(m, dc)
    raise RuntimeError("could not build a simple graph")


def gf2_rank(A):
    """Rank over GF(2) by Gaussian elimination (XOR row operations)."""
    A = A.astype(np.uint8).copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = np.nonzero(A[r:, c])[0]
        if piv.size == 0:
            continue
        p = piv[0] + r
        A[[r, p]] = A[[p, r]]
        mask = A[:, c].astype(bool)
        mask[r] = False
        A[mask] ^= A[r]
        r += 1
        if r == rows:
            break
    return r


chk_var = build_regular_ldpc(N_LDPC, DV, DC)
var_of_edge = chk_var.reshape(-1)               # edge e = check*dc + j
var_edge = np.argsort(var_of_edge, kind="stable").reshape(N_LDPC, DV)
E = var_of_edge.size

Hdense = np.zeros((M_LDPC, N_LDPC), dtype=np.uint8)
Hdense[np.repeat(np.arange(M_LDPC), DC), var_of_edge] = 1
RANK = gf2_rank(Hdense)
K_LDPC = N_LDPC - RANK                          # actual code dimension
R_LDPC = K_LDPC / N_LDPC                        # actual rate (about 1/2)


def bp_decode(llr, iters=50):
    """Sum-product decoding for a batch of blocks.
    llr: (B, n) channel log-likelihood ratios (positive means bit 0).
    Returns posterior LLRs (B, n). Extrinsic check products use prefix/suffix
    cumulative products, which avoids dividing by values close to zero."""
    B = llr.shape[0]
    M = llr[:, var_of_edge]                     # variable-to-check messages
    for _ in range(iters):
        t = np.tanh(0.5 * M).reshape(B, M_LDPC, DC)
        pre = np.cumprod(t, axis=2)
        suf = np.cumprod(t[:, :, ::-1], axis=2)[:, :, ::-1]
        ext = np.ones_like(t)
        ext[:, :, 1:] = pre[:, :, :-1]
        ext[:, :, :-1] *= suf[:, :, 1:]
        ext = np.clip(ext, -1 + 1e-12, 1 - 1e-12)
        C = (2 * np.arctanh(ext)).reshape(B, E)   # check-to-variable messages
        total = llr + C[:, var_edge].sum(axis=2)
        M = total[:, var_of_edge] - C
    return total


def simulate_ldpc(ebn0_db, blocks, batch=500):
    """All-zero codeword over BI-AWGN. Returns (BER on the 1200 bits, block error rate)."""
    ebn0 = 10 ** (ebn0_db / 10)
    sigma = math.sqrt(1 / (2 * R_LDPC * ebn0))
    bit_err, blk_err = 0, 0
    for start in range(0, blocks, batch):
        B = min(batch, blocks - start)
        y = 1.0 + sigma * rng.standard_normal((B, N_LDPC))   # all-zero -> +1
        post = bp_decode(2 * y / sigma ** 2)
        wrong = post < 0
        bit_err += int(wrong.sum())
        blk_err += int(wrong.any(axis=1).sum())
    return bit_err / (blocks * N_LDPC), blk_err / blocks


def simulate_uncoded(ebn0_db, bits=2_000_000):
    ebn0 = 10 ** (ebn0_db / 10)
    sigma = math.sqrt(1 / (2 * ebn0))
    y = 1.0 + sigma * rng.standard_normal(bits)
    return float(np.mean(y < 0))


if __name__ == "__main__":
    check_hamming_sanity()
    print(f"seed={SEED}")
    print("Hamming(7,4) sanity checks passed")
    print("\n[Hamming(7,4), rate 4/7]")
    for p in (0.01, 0.05):
        ber, nb = simulate_hamming("bsc", p, blocks=200_000)
        print(f"BSC p={p}: uncoded BER={p:.4f}  coded info BER={ber:.5f}  blocks={nb}")
    for ebn0 in (2, 4, 6):
        ber, nb = simulate_hamming("awgn", ebn0, blocks=400_000)
        unc = qfunc(math.sqrt(2 * 10 ** (ebn0 / 10)))
        print(f"BI-AWGN Eb/N0={ebn0} dB: uncoded BER={unc:.2e}  Hamming (hard) BER={ber:.2e}  blocks={nb}")

    print(f"\n[LDPC (3,6) regular, n={N_LDPC}, checks={M_LDPC}]")
    print(f"GF(2) rank of H = {RANK}, so actual dimension k={K_LDPC}, rate={R_LDPC:.4f}")
    print("Sum-product, 50 iterations, all-zero codeword, BI-AWGN")
    for ebn0 in (1.5, 2.0, 2.5, 3.0):
        ber, fer = simulate_ldpc(ebn0, blocks=6000)
        unc = qfunc(math.sqrt(2 * 10 ** (ebn0 / 10)))
        print(f"Eb/N0={ebn0} dB: uncoded BER(theory)={unc:.2e}  LDPC BER={ber:.2e}  block error rate={fer:.4f}  blocks=6000")
