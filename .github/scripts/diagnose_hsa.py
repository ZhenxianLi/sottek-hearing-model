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
for step, name in ((1, "8"), (2, "16"), (4, "32")):
    counts = {}
    for n in (3, 5, 7, 11):
        changed = [0, 0]
        for i in range(300):
            x, y, a = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal((n, n))
            found = [set(), set()]
            for i_x in range(0, 8, step):
                for i_y in range(0, 8, step):
                    found[0].add((placed(x, i_x)@placed(y, i_y)).tobytes())
                    found[1].add((placed(x, i_x)@placed(a, i_y)).tobytes())
            changed = [c + (len(f) > 1) for c, f in zip(changed, found)]
        counts[n] = changed
    lines.append(f"positions at multiples of {name} bytes: [x@y, x@A] different for "
                 f"{counts} of 300")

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
