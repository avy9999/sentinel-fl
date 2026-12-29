from backend.experiments.run_experiment import run_experiment


if __name__ == "__main__":
    plaintext = run_experiment(partition_mode="iid", rounds=3, encrypted=False)
    ckks = run_experiment(partition_mode="iid", rounds=3, encrypted=True)
    print("Plaintext accuracy:", round(plaintext["test_metrics"]["accuracy"], 4))
    print("Plaintext macro F1:", round(plaintext["test_metrics"]["macro_f1"], 4))
    print("Plaintext total bytes:", plaintext["summary"]["total_plaintext_bytes"])
    print("CKKS accuracy:", round(ckks["test_metrics"]["accuracy"], 4))
    print("CKKS macro F1:", round(ckks["test_metrics"]["macro_f1"], 4))
    print("CKKS ciphertext bytes:", ckks["summary"]["total_ciphertext_bytes"])
    print("CKKS expansion ratio:", round(ckks["summary"]["payload_expansion_ratio"], 2), "x")
    print("CKKS max error:", f'{ckks["summary"]["max_ckks_error"]:.2e}')
