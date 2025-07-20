from __future__ import division
import numpy as np
import sklearn.metrics.pairwise as smp
import matplotlib.pyplot as plt
import scipy.stats
import tenseal as ts
from joblib import Parallel, delayed

n = 0
d = 0
n_classes = 0
epsilon = 1e-5

def init(num_clients, num_params, num_classes):
    global d
    d = num_params

    global n
    n = num_clients

    global n_classes
    n_classes = num_classes


# operation permformed at the server
# computes pairwise similarity on encrypted data
def get_cos_sim(enc_norm_summed_deltas):
    enc_norm_summed_deltas = np.array(enc_norm_summed_deltas) 
    no_of_clients = enc_norm_summed_deltas.shape[0]

    cs = []
    for i in range(no_of_clients):
        row=[]
        for j in range(no_of_clients):
            if i == j:
                row.append(0)
                continue
            enc_dot = enc_norm_summed_deltas[i].dot(enc_norm_summed_deltas[j])
            row.append(enc_dot)
        cs.append(row)
    return cs
    
# foolsgold at the client
# decides weightages to be given to the clinets based on similarity matrix
def calc_weightages_at_client(cs_matrix,context):
    no_of_clients=len(cs_matrix)
    for i in range(no_of_clients):
            for j in range(no_of_clients):
                if i == j:
                    continue
                cs_matrix[i][j] = cs_matrix[i][j].decrypt()[0]
                
         # Pardoning
    maxcs = np.max(cs_matrix, axis=1) + epsilon
    for i in range(no_of_clients):
            for j in range(no_of_clients):
                if i != j and maxcs[i] < maxcs[j]:
                    cs_matrix[i][j] = cs_matrix[i][j] * maxcs[i] / maxcs[j]
                    

        # Compute alpha
    alpha = 1 - (np.max(cs_matrix, axis=1))
    alpha[alpha > 1] = 1
    alpha[alpha < 0] = 0
    alpha = alpha / np.max(alpha)
    alpha[(alpha == 1)] = .99
    # logit
    alpha = (np.log((alpha / (1 - alpha)) + epsilon) + 0.5)
    alpha[(np.isinf(alpha) + alpha > 1)] = 1
    alpha[(alpha < 0)] = 0
    enc_alpha = ts.ckks_vector(context, alpha.tolist())
    return enc_alpha

#at the server
# Aggregates updates form local clients
# operates on encrypted updates form clients
def aggreg_updates(enc_delta, enc_alpha):
    res_weights = []
    d=len(enc_delta)
    for i in range(d):
        enc_dot = enc_alpha.dot(enc_delta[i])
        res_weights.append(enc_dot)

    # res_weights = np.array(res_weights)
    return res_weights
    return np.dot(delta, alpha)

