from __future__ import annotations

import time
from typing import Sequence

try:
    import tenseal as ts
except Exception:
    ts = None


class CKKSModule:
    def __init__(
        self,
        poly_modulus_degree: int = 16384,
        coeff_mod_bit_sizes: list[int] | None = None,
        scale: float = 2**30,
    ) -> None:
        self.poly_modulus_degree = poly_modulus_degree
        self.coeff_mod_bit_sizes = coeff_mod_bit_sizes or [60, 40, 40, 60]
        self.scale = scale
        self.context = None
        self.secret_key = None
        if ts is not None:
            self.context = ts.context(
                ts.SCHEME_TYPE.CKKS,
                poly_modulus_degree,
                -1,
                self.coeff_mod_bit_sizes,
            )
            self.context.global_scale = scale
            self.context.generate_galois_keys()
            self.secret_key = self.context.secret_key()

    def encrypt(self, values: Sequence[float]):
        if ts is None:
            raise RuntimeError("TenSEAL is not installed")
        started = time.perf_counter()
        ciphertext = ts.ckks_vector(self.context, list(values))
        duration = time.perf_counter() - started
        serialized = ciphertext.serialize()
        return ciphertext, {"encrypt_seconds": duration, "ciphertext_bytes": len(serialized)}

    def decrypt(self, ciphertext) -> tuple[list[float], float]:
        started = time.perf_counter()
        values = ciphertext.decrypt()
        return values, time.perf_counter() - started

    def aggregate(self, ciphertexts) -> tuple[object, float]:
        started = time.perf_counter()
        aggregate = ciphertexts[0].copy()
        for ciphertext in ciphertexts[1:]:
            aggregate += ciphertext
        return aggregate, time.perf_counter() - started
