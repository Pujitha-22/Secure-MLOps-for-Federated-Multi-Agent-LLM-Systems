import flwr as fl

def weighted_average(metrics):
    total = sum(n for _, n in metrics)
    avg = sum(acc*n for acc, n in metrics)/total
    return {"accuracy": avg}

if __name__ == "__main__":
    strategy = fl.server.strategy.FedAvg(
        evaluate_metrics_aggregation_fn=weighted_average
    )
    fl.server.start_server(
        server_address="127.0.0.1:8082",
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=strategy,
    )
