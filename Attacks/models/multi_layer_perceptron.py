import numpy as np
import tenseal as ts
from joblib import Parallel, delayed
from sklearn import clone
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def trainModel(data,given_model=None,batch_size=50):
    # print("train model is called")
    X = data[:, :-1]
    y = data[:, -1]

    # Randomly select batch_size samples
    indices = np.random.choice(len(X), min(len(X),batch_size), replace=False)
    X_train = X[indices]
    y_train = y[indices]

    if given_model is None:
        model = MLPClassifier(hidden_layer_sizes=(10,), alpha=0.005, max_iter=1000, random_state=42)
    else:
        model=clone(given_model)

    model.fit(X_train,y_train)

    return model

def encrypt_model_update(model, prev_model, context):
    encrypted_weights = []
    encrypted_biases = []

    for layer_weights, prev_layer_weights in zip(model.coefs_, prev_model.coefs_):
        delta_layer_T = (layer_weights - prev_layer_weights).T
        encrypted_neurons = Parallel(n_jobs=-1, prefer="threads")(
            delayed(ts.ckks_vector)(context, neuron_delta) for neuron_delta in delta_layer_T
        )
        encrypted_weights.append(encrypted_neurons)

    for layer_bias, prev_layer_bias in zip(model.intercepts_, prev_model.intercepts_):
        delta_bias = layer_bias - prev_layer_bias
        encrypted_layer_bias = ts.ckks_vector(context, delta_bias)
        encrypted_biases.append(encrypted_layer_bias)

    return {'coefs': encrypted_weights, 'intercepts': encrypted_biases}



def decrypt_model_update(model, updates):
    # print(">>> decrypt_model_updates() called")
    new_weights = []
    new_biases = []
    # Process weights (coefs_)
    for layer_weights, delta_encrypted in zip(model.coefs_, updates['coefs']):
        updated_layer = []
        for neuron_weights, delta_encrypted_neuron in zip(layer_weights.T, delta_encrypted):
            # print("came into loop1")
            delta = delta_encrypted_neuron.decrypt()
            # delta=delta_encrypted_neuron
            updated_neuron = neuron_weights + delta
            updated_layer.append(updated_neuron)
        # Transpose back to original shape
        updated_layer = np.array(updated_layer).T
        new_weights.append(updated_layer)
    # Process biases (intercepts_)
    for layer_bias, delta_encrypted_bias in zip(model.intercepts_, updates['intercepts']):
        # print("came into loop2")
        delta = delta_encrypted_bias.decrypt()
        # delta=delta_encrypted_bias
        updated_bias = layer_bias + delta
        new_biases.append(updated_bias)


    # new_weights = [np.full(w.shape, 2048.0) for w in model.coefs_]
    # new_biases = [np.full(b.shape, 2048.0) for b in model.intercepts_]
    model.coefs_ = new_weights
    model.intercepts_ = new_biases
    # print("hello", new_weights)
    # print("they are updated")
    # return model
    return {'coefs':  model.coefs_, 'intercepts': model.intercepts_}


def aggregate_model_updates(models, num_clients):
    # Assume all models have the same structure
    # print(">>> aggregate_model_updates() called")
    aggregated_weights = []
    aggregated_biases = []

    # Iterate over layers
    for layer_idx in range(len(models[0]['coefs'])):
        # Initialize layer aggregation for weights
        layer_neurons = []

        # Iterate over neurons in this layer
        for neuron_idx in range(len(models[0]['coefs'][layer_idx])):
            # Initialize with a zero vector of the same shape
            summed_neuron = models[0]['coefs'][layer_idx][neuron_idx] * (1 / num_clients)

            for i in range(1, num_clients):
                summed_neuron += models[i]['coefs'][layer_idx][neuron_idx] * (1 / num_clients)

            layer_neurons.append(summed_neuron)
        aggregated_weights.append(layer_neurons)

    # Aggregate biases
    for layer_idx in range(len(models[0]['intercepts'])):
        # Start with the first model's bias scaled by (1/num_clients)
        summed_bias = models[0]['intercepts'][layer_idx] * (1 / num_clients)

        for i in range(1, num_clients):
            summed_bias += models[i]['intercepts'][layer_idx] * (1 / num_clients)

        aggregated_biases.append(summed_bias)

    # Create a dummy model object or reuse one of the models to store the aggregated values
    aggregated_model = models[0]
    aggregated_model['coefs'] = aggregated_weights
    aggregated_model['intercepts'] = aggregated_biases

    return aggregated_model


def evaluate_model(model, test_data):
    X_test = test_data[:, :-1]
    y_test = test_data[:, -1]
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report=classification_report(y_test,y_pred,zero_division=0)
    return accuracy, report