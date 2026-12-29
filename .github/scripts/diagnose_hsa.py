"""Which operation of shm_hsa_batch gives other last digits than shm_hsa?"""
import platform
import sys
import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, "tests")
from sottek_hearing_model.shm_subs import (shm_hsa, shm_hsa_batch,  # noqa: E402
                                           shm_hsa_window_response)

lines = [f"{platform.platform()} numpy {np.__version__}, blas "
         f"{np.show_config('dicts')['Build Dependencies']['blas']['name']}"]


def placed(values, offset):
    """A copy that starts at another position in memory (offset*8 bytes)"""
    buffer = np.empty(values.size + 8)
    start = (-buffer.ctypes.data//8) % 8 + offset
    result = buffer[start % 8:start % 8 + values.size].reshape(values.shape)
    result[...] = values
    return result


rng = np.random.default_rng(0)
n_systems = 1500
for n in (3, 5, 7, 11):
    w = rng.standard_normal((n_systems, 25, n))
    a = w.mT@w
    x = rng.standard_normal((n_systems, n, 1))
    b = a@x*(1 + 1e-9*rng.standard_normal((n_systems, n, 1)))
    ref = [(w[i].T@w[i], x[i, :, 0]@a[i], x[i, :, 0]@a[i]@x[i, :, 0], (2*b[i, :, 0])@x[i, :, 0])
           for i in range(n_systems)]
    batch = (w.mT@w, (x.mT@a)[:, 0], (x.mT@a@x)[:, 0, 0], (2*b.mT@x)[:, 0, 0])
    counts = [sum(np.any(value[i] != ref[i][j]) for i in range(n_systems))
              for j, value in enumerate(batch)]
    lines.append(f"n {n}: different from single: W'W {counts[0]}, x'A {counts[1]}, "
                 f"x'Ax {counts[2]}, b'x {counts[3]} of {n_systems}")
    # the same single operation, with the same values at other memory positions
    changed = {"x@A": 0, "x@y": 0, "W.T@W": 0}
    for i in range(300):
        values = [set(), set(), set()]
        for offset in range(8):
            x_i, a_i = placed(x[i, :, 0], offset), placed(a[i], offset//2)
            w_i = placed(w[i], offset)
            values[0].add((x_i@a_i).tobytes())
            values[1].add((x_i@placed(b[i, :, 0], offset//2)).tobytes())
            values[2].add((w_i.T@w_i).tobytes())
        for name, found in zip(changed, values):
            changed[name] += len(found) > 1
    lines.append(f"n {n}: depends on the position in memory: {changed} of 300")

# the functions of the package, with the data of the test
import test_shm_fluctuation as t  # noqa: E402
size, rate = t.BLOCK_SIZE1500, t.SAMP_RATE1500
for n_lines in (1, 2, 3, 5):
    rng = np.random.default_rng(0)
    n_zb, n_ze = rng.integers(0, 600, 20), rng.integers(0, 600, 20)
    spectra = np.array([t._windowed_spectrum(rng.random(size), n_zb[i], n_ze[i])
                        for i in range(20)])
    i_blocks = rng.integers(0, 20, n_systems)
    fc = rng.uniform(0.1, 32, (n_systems, n_lines))
    fc[:1100] /= 5
    p_hat, err = shm_hsa_batch(fc, i_blocks, spectra, t._window_zero(n_zb, n_ze), size,
                               rate, n_zb, n_ze)
    single = [[shm_hsa(fc[i], spectra[j], size, rate, n_zb[j], n_ze[j])
               for i, j in enumerate(i_blocks)] for _ in range(2)]
    n_p = sum(np.any(p_hat[i] != single[0][i][0]) for i in range(n_systems))
    n_e = sum(err[i] != single[0][i][1] for i in range(n_systems))
    n_r = sum(single[1][i][1] != single[0][i][1] for i in range(n_systems))
    lines.append(f"{n_lines} lines: p_hat {n_p}, error {n_e} of {n_systems} different; "
                 f"shm_hsa called twice: {n_r} different")
for line in lines:
    print("::notice title=HSA::" + line)
