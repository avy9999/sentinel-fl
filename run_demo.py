from backend.experiments.run_experiment import run_experiment


if __name__ == "__main__":
    plaintext = run_experiment(partition_mode="iid", rounds=3, encrypted=False)
    ckks = run_experiment(partition_mode="iid", rounds=3, encrypted=True)
    print("Plaintext accuracy:", round(plaintext["test_metrics"]["accuracy"], 4))
    print("Plaintext macro F1:", round(plaintext["test_metrics"]["macro_f1"], 4))
    print("CKKS accuracy:", round(ckks["test_metrics"]["accuracy"], 4))
    print("CKKS macro F1:", round(ckks["test_metrics"]["macro_f1"], 4))
