"""Are the FFTs of NumPy and SciPy, and the twiddle factors in them, the same?"""
import platform
from decimal import Decimal, getcontext
import numpy as np
import scipy
import scipy.fft

getcontext().prec = 50
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")


def exact(angle):
    """cos and sin with 50 digits, rounded to double"""
    values = []
    for term, k in ((Decimal(1), 0), (angle, 1)):
        total = term
        while abs(term) > Decimal("1e-45"):
            term *= -angle*angle/((k + 1)*(k + 2))
            total, k = total + term, k + 2
        values.append(float(total))
    return values


def twiddle(fft, n, i):
    """The factor i of the first pass, unchanged by any other operation"""
    x = np.zeros(n, dtype=complex)
    x[i] = 1
    value = fft(x)[1]
    return value.real, -value.imag


lines = [f"{platform.platform()} numpy {np.__version__} scipy {scipy.__version__}"]
rng = np.random.default_rng(0)
for n in (1024, 16384, 65536):
    x = rng.standard_normal(n)
    z = x + 1j*rng.standard_normal(n)
    r = np.count_nonzero(np.fft.rfft(x) != scipy.fft.rfft(x))
    c = np.count_nonzero(np.fft.ifft(z) != scipy.fft.ifft(z))
    lines.append(f"n {n}: rfft {r} of {n//2 + 1}, ifft {c} of {n} values different")
n = 65536
angles = [i for i in range(1, 256)] + [256*i for i in range(1, 32)]
ref = np.array([exact(2*PI*i/n) for i in angles])
tables = {"numpy": np.array([twiddle(np.fft.fft, n, i) for i in angles]),
          "scipy": np.array([twiddle(scipy.fft.fft, n, i) for i in angles])}
argument = np.array([(8*i)*(0.25*np.pi/n) for i in angles])
tables["np.cos/sin"] = np.stack((np.cos(argument), np.sin(argument)), axis=1)
import math
tables["math.cos/sin"] = np.array([(math.cos(a), math.sin(a)) for a in argument])
for a in tables:
    for b in tables:
        if a < b:
            lines.append(f"{a} and {b}: {np.count_nonzero(tables[a] != tables[b])} of "
                         f"{ref.size} factors different")
    ulp = np.max(np.abs(tables[a] - ref)/np.spacing(ref))
    lines.append(f"{a}: {np.count_nonzero(tables[a] != ref)} not correctly rounded, "
                 f"at most {ulp:.0f} units in the last place")
for line in lines:
    print("::notice title=FFT::" + line)
