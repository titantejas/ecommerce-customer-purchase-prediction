from src import train_and_evaluate

if __name__ == "__main__":
    model, metrics = train_and_evaluate(force=True)
    print("\nModel training completed.")
    for name, value in metrics.items():
        print(f"{name}: {value}")
