import numpy as np
from sklearn.metrics import accuracy_score, classification_report


def create_clients(data_array, num_clients=10, distribution=None):
    np.random.shuffle(data_array)  # Shuffle to randomize data allocation

    total_samples = len(data_array)
    clients = []

    if distribution is not None:
        if len(distribution) != num_clients:
            raise ValueError("Length of distribution must match number of clients.")

        if not np.isclose(sum(distribution), 1.0):
            raise ValueError("Sum of distribution ratios must be 1.0")

        split_sizes = [int(ratio * total_samples) for ratio in distribution]

        # Adjust the last client's size to fill up all remaining samples (due to int rounding)
        split_sizes[-1] = total_samples - sum(split_sizes[:-1])
    else:
        # Uniform split
        split_sizes = [total_samples // num_clients] * num_clients
        remainder = total_samples % num_clients
        for i in range(remainder):
            split_sizes[i] += 1

    start_idx = 0
    for size in split_sizes:
        end_idx = start_idx + size
        client_data = data_array[start_idx:end_idx]
        clients.append(client_data)
        start_idx = end_idx

    # Optional debug info
    print(f"client 0 has {len(clients[0])} samples")
    print(f"client 0 shape: {clients[0].shape}")
    print(f"client 0 datatype: {type(clients[0])}")
    print(f"client 0 no of dims: {clients[0].ndim}")

    return clients


def evaluate_overall_accuracy(models,data_list,print_each_accuracy=False):
    y_true_all=[]
    y_pred_all=[]
    for client_id,model in enumerate(models):
        X_test, y_test = data_list[client_id][:, :-1], data_list[client_id][:, -1]
        y_pred=model.predict(X_test)

        if print_each_accuracy:
            print(f"accuracy at client {client_id}: {accuracy_score(y_test, y_pred)}")

        y_pred_all.extend(y_pred)
        y_true_all.extend(y_test)


    return accuracy_score(y_true_all,y_pred_all), classification_report(y_true_all, y_pred_all,zero_division=0)
