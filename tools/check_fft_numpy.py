"""Cross-check src/fft_cpu/fft_scalar.cpp against NumPy FFT for N > 4096."""

import os
import struct
import subprocess
import sys
import tempfile
import numpy as np


def main() -> int:
    exe = sys.argv[1] if len(sys.argv) > 1 else os.path.join("build", "fft_dump.exe")
    if not os.path.exists(exe):
        print(f"Error: {exe} not found. Build the project first.", file=sys.stderr)
        return 1

    sizes = [8192, 16384, 32768, 65536]
    rng = np.random.default_rng(42)
    all_ok = True

    with tempfile.TemporaryDirectory() as tmp:
        for n in sizes:
            x = (rng.uniform(-1.0, 1.0, n) + 1j * rng.uniform(-1.0, 1.0, n)).astype(np.complex64)
            in_path = os.path.join(tmp, f"in_{n}.bin")
            out_path = os.path.join(tmp, f"out_{n}.bin")

            with open(in_path, "wb") as f:
                f.write(struct.pack("<i", n))
                f.write(x.tobytes())

            res = subprocess.run([exe, in_path, out_path], check=False)
            if res.returncode != 0:
                print(f"N={n:6d}: FAILED (fft_dump exited {res.returncode})")
                all_ok = False
                continue

            got = np.fromfile(out_path, dtype=np.complex64)
            if got.size != n:
                print(f"N={n:6d}: FAILED (got {got.size} samples, expected {n})")
                all_ok = False
                continue

            ref = np.fft.fft(x.astype(np.complex128))
            diff = got.astype(np.complex128) - ref
            rel_l2 = np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-12)
            max_rel = np.max(np.abs(diff)) / max(np.max(np.abs(ref)), 1e-12)
            ok = rel_l2 < 1e-4 and max_rel < 1e-4
            status = "PASS" if ok else "FAIL"
            print(f"N={n:6d}: {status}  rel_L2={rel_l2:.3e}  max_rel={max_rel:.3e}")
            if not ok:
                all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
