from __future__ import annotations

import time
from typing import Sequence

try:
    import tenseal as ts
except Exception:
    ts = None


class CKKSModule:
    """Client/server separated CKKS wrapper for depth-0 federated aggregation.

    ``self.context`` holds the client secret key for encryption and decryption.
    ``self.server_context`` is a public-only copy stripped of the secret key so
    the aggregation server can sum ciphertexts without ever being able to decrypt.
    """

    def __init__(
        self,
        poly_modulus_degree: int = 16384,
        coeff_mod_bit_sizes: list[int] | None = None,
        scale: float = 2**30,
    ) -> None:
        self.poly_modulus_degree = poly_modulus_degree
        self.coeff_mod_bit_sizes = coeff_mod_bit_sizes or [60, 40, 40, 60]
        self.scale = scale
        self.slot_count = poly_modulus_degree // 2
        self.context = None
        self.server_context = None
        self.secret_key = None
        if ts is not None:
            self.context = ts.context(
                ts.SCHEME_TYPE.CKKS,
                poly_modulus_degree,
                -1,
                self.coeff_mod_bit_sizes,
            )
            self.context.global_scale = scale
            self.secret_key = self.context.secret_key()
            # Public-only context for the honest-but-curious aggregation server.
            # No Galois/relinearization keys are generated because depth-0
            # pre-weighted FedAvg only performs homomorphic addition.
            public_bytes = self.context.serialize(
                save_public_key=True,
                save_secret_key=False,
                save_relin_keys=False,
                save_galois_keys=False,
            )
            self.server_context = ts.context_from(public_bytes)

    def _ensure_tenseal(self) -> None:
        if ts is None or self.context is None or self.server_context is None:
            raise RuntimeError("TenSEAL is not installed")

    def encrypt(self, values: Sequence[float]) -> tuple[object, dict[str, float | int]]:
        self._ensure_tenseal()
        value_list = list(values)
        if len(value_list) > self.slot_count:
            raise ValueError(
                f"Vector length {len(value_list)} exceeds CKKS slot capacity "
                f"{self.slot_count} (poly_modulus_degree // 2)."
            )
        started = time.perf_counter()
        ciphertext = ts.ckks_vector(self.context, value_list)
        duration = time.perf_counter() - started
        serialized = ciphertext.serialize()
        return ciphertext, {
            "encrypt_seconds": duration,
            "ciphertext_bytes": len(serialized),
            "serialized": serialized,
        }

    def decrypt(self, ciphertext) -> tuple[list[float], float]:
        self._ensure_tenseal()
        started = time.perf_counter()
        values = ciphertext.decrypt()
        return values, time.perf_counter() - started

    def decrypt_serialized(self, serialized_ciphertext: bytes) -> tuple[list[float], float]:
        self._ensure_tenseal()
        started = time.perf_counter()
        ciphertext = ts.ckks_vector_from(self.context, serialized_ciphertext)
        values = ciphertext.decrypt()
        return values, time.perf_counter() - started

    def server_aggregate_serialized(
        self, serialized_ciphertexts: Sequence[bytes]
    ) -> tuple[bytes, float]:
        """Aggregate serialized ciphertexts on the public-only server context."""
        self._ensure_tenseal()
        if not serialized_ciphertexts:
            raise ValueError("Cannot aggregate an empty list of ciphertexts")
        started = time.perf_counter()
        aggregate = ts.ckks_vector_from(self.server_context, serialized_ciphertexts[0])
        for blob in serialized_ciphertexts[1:]:
            aggregate += ts.ckks_vector_from(self.server_context, blob)
        serialized_aggregate = aggregate.serialize()
        return serialized_aggregate, time.perf_counter() - started

    def aggregate(self, ciphertexts) -> tuple[object, float]:
        self._ensure_tenseal()
        if not ciphertexts:
            raise ValueError("Cannot aggregate an empty list of ciphertexts")
        started = time.perf_counter()
        aggregate = ciphertexts[0].copy()
        for ciphertext in ciphertexts[1:]:
            aggregate += ciphertext
        return aggregate, time.perf_counter() - started
