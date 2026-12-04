from src import simulator, train_anomaly, train_rul, train_soc, train_soh

if __name__ == "__main__":
    for name, fn in [("Simulating data", simulator.main), ("SOH model", train_soh.main),
                     ("SOC model", train_soc.main), ("Anomaly detector", train_anomaly.main),
                     ("RUL model", train_rul.main)]:
        print(f"\n=== {name} ===")
        fn()