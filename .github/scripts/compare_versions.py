"""Compares the output of several versions of the package on this computer.

python compare_versions.py <name>=<folder with src>[,off] ...

The first version is the reference. ",off" switches the compiled kernel off.
The exit code is 1 if any value of any output is different from the reference.
"""
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

METRICS = ("fluctuation", "roughness", "tonality", "loudness")


def make_signals():
    import numpy as np
    time_s = np.arange(5*48000)/48000
    noise = np.random.default_rng(0).standard_normal((time_s.size, 2))
    tone = np.sin(2*np.pi*1000*time_s)
    modulated = 0.02*(1 + np.sin(2*np.pi*4*time_s))*(noise[:, 0] + tone)
    n = 2*48000
    burst = np.zeros(n)
    burst[n//2:n//2 + 480] = modulated[0:480]

    return {"modulated 5 s": modulated,
            "rough 2 s": 0.05*(1 + np.sin(2*np.pi*70*time_s[:n]))*tone[:n],
            "burst": burst,
            "decay": modulated[:n]*np.exp(-8*time_s[:n]),
            "stereo": 0.02*noise[:n],
            "silence": np.zeros(n)}


def run(source, output):
    """Calculates everything with one version, and saves it"""
    sys.path.insert(0, str(Path(source)/"src"))
    import warnings
    import sottek_hearing_model as shm
    warnings.simplefilter("ignore")
    assert Path(shm.__file__).resolve().is_relative_to(Path(source).resolve()), shm.__file__

    results, seconds = {}, {}
    for signal_name, signal in make_signals().items():
        for metric in METRICS:
            # (both settings only for two of the signals, to save time)
            both = signal_name in ("modulated 5 s", "stereo")
            for cores in (1, None) if both else (None,):
                start = time.perf_counter()
                try:
                    values = getattr(shm, f"shm_{metric}_ecma")(
                        signal, 48000, wait_bar=False, parallel_cores=cores)
                except Exception as error:
                    values = {"error": repr(error)}
                key = (signal_name, metric, cores)
                seconds[key] = time.perf_counter() - start
                results[key] = values
    with open(output, "wb") as file:
        pickle.dump((results, seconds), file)


def differences(reference, values):
    import numpy as np
    if reference.keys() != values.keys():
        return [f"other outputs: {values}"[:200]]
    found = []
    for name, ref in reference.items():
        ref, value = np.asarray(ref), np.asarray(values[name])
        if ref.shape != value.shape or ref.dtype != value.dtype:
            found.append(f"{name}: other shape or type")
        elif ref.tobytes() != value.tobytes():
            different = ~((ref == value) | ((ref != ref) & (value != value)))
            largest = (np.max(np.abs(ref - value)[different]/np.max(np.abs(ref)))
                       if ref.dtype.kind == "f" and np.any(different) else 0)
            found.append(f"{name}: {np.sum(different)} of {ref.size} values, "
                         f"largest difference {largest:.1e} of the maximum")
    return found


def main(versions):
    results, seconds = {}, {}
    with tempfile.TemporaryDirectory() as folder:
        for i, version in enumerate(versions):
            name, source = version.split("=", 1)
            env = dict(os.environ, MPLBACKEND="Agg")
            if source.endswith(",off"):
                source = source[:-4]
                env["SHM_KERNEL"] = "0"
            output = str(Path(folder)/f"{i}.pkl")
            subprocess.run([sys.executable, __file__, "--run", source, output],
                           env=env, check=True)
            with open(output, "rb") as file:
                results[name], seconds[name] = pickle.load(file)

    names = list(results)
    reference = results[names[0]]
    lines = ["| " + " | ".join(["metric", "parallel_cores"]
                               + [f"{name} (s)" for name in names]) + " |",
             "|---"*(2 + len(names)) + "|"]
    for metric in METRICS:
        for cores in (1, None):
            times = [f"{seconds[name]['modulated 5 s', metric, cores]:.1f}"
                     for name in names]
            lines.append(f"| {metric} | {cores} | " + " | ".join(times) + " |")
    n_different = 0
    for name in names[1:]:
        found = {key: differences(reference[key], results[name][key])
                 for key in reference}
        found = {key: value for key, value in found.items() if value}
        n_different += len(found)
        lines.append(f"\n**{name}: {len(found)} of {len(reference)} results are "
                     f"different from {names[0]}**\n")
        lines += [f"- {key}: {'; '.join(value)}" for key, value in found.items()]
    errors = sum("error" in value for value in reference.values())
    lines.append(f"\n({errors} of the {len(reference)} results of {names[0]} are "
                 "error messages)")

    text = "\n".join(lines)
    print(text)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as file:
            file.write(text + "\n")

    return 1 if n_different else 0


if __name__ == "__main__":
    if sys.argv[1] == "--run":
        run(sys.argv[2], sys.argv[3])
    else:
        sys.exit(main(sys.argv[1:]))
