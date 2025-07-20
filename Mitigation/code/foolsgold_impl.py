from __future__ import division
import numpy as np
import sklearn.metrics.pairwise as smp
import matplotlib.pyplot as plt
import scipy.stats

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


#Returns the pairwise cosine similarity of client gradients

def get_cos_similarity(full_deltas):
    return smp.cosine_similarity(full_deltas)

def importanceFeatureMapGlobal(model):
    # aggregate = np.abs(np.sum( np.reshape(model, (10, 784)), axis=0))
    # aggregate = aggregate / np.linalg.norm(aggregate)
    # return np.repeat(aggregate, 10)
    return np.abs(model) / np.sum(np.abs(model))

def importanceFeatureMapLocal(model, topk_prop):
    class_d = int(d / n_classes)

    M = model.copy()
    M = np.reshape(M, (n_classes, class_d))
    
    # #Take abs?
    # M = np.abs(M)

    for i in range(n_classes):
        if (M[i].sum() == 0):
            pdb.set_trace()
        M[i] = np.abs(M[i] - M[i].mean())
        
        M[i] = M[i] / M[i].sum() 

        # Top k of 784
        topk = int(class_d * topk_prop)
        sig_features_idx = np.argpartition(M[i], -topk)[0:-topk]
        M[i][sig_features_idx] = 0
    
    return M.flatten()

def importanceFeatureHard(model, topk_prop):
    class_d = int(d / n_classes)

    M = np.reshape(model, (n_classes, class_d))
    importantFeatures = np.ones((n_classes, class_d))
    # Top k of 784
    topk = int(class_d * topk_prop)
    for i in range(n_classes):
        sig_features_idx = np.argpartition(M[i], -topk)[0:-topk]     
        importantFeatures[i][sig_features_idx] = 0
    

    return importantFeatures.flatten()  

#Aggregates history of gradient directions
def foolsgold(this_delta, summed_deltas, sig_features_idx, iter, model,topk_prop=0, importance=False, importanceHard=False, clip=0):

    # Take all the features of sig_features_idx for each clients
    sd = summed_deltas.copy()
    sig_filtered_deltas = np.take(sd, sig_features_idx, axis=1)
    
    if importance or importanceHard:      
        if importance:
            # smooth version of importance features
            importantFeatures = importanceFeatureMapLocal(model, topk_prop)
        if importanceHard:
            # hard version of important features
            importantFeatures = importanceFeatureHard(model, topk_prop)
        for i in range(n):
            sig_filtered_deltas[i] = np.multiply(sig_filtered_deltas[i], importantFeatures)  
    
    #This subtraction ensures that self-similarity comparisons (where i = j) are excluded.
    cs = smp.cosine_similarity(sig_filtered_deltas) - np.eye(n)
    print(cs)

    
    # Pardoning: reweight by the max value seen
    #epsilon is added to avoid values like zero(for numerical stability)
    maxcs = np.max(cs, axis=1) + epsilon
    for i in range(n):
        for j in range(n):
            if i == j:   
                continue
            if maxcs[i] < maxcs[j]:
                cs[i][j] = cs[i][j] * maxcs[i] / maxcs[j]
                
    # print(alpha)
    
    #It subtracts the maximum similarity score from 1 for each client, ensuring that higher similarity results in lower weights
    alpha = 1 - (np.max(cs, axis=1))
    alpha[alpha > 1] = 1
    alpha[alpha < 0] = 0


    # Rescale so that max value is alpha
    alpha = alpha / np.max(alpha)
    alpha[(alpha == 1)] = .99
    
    # Logit function
    alpha = (np.log((alpha / (1 - alpha)) + epsilon) + 0.5)
    alpha[(np.isinf(alpha) + alpha > 1)] = 1
    alpha[(alpha < 0)] = 0
    

    # Apply the weight vector on this delta
    delta = np.reshape(this_delta, (n, d))

    return np.dot(delta.T, alpha)


# Returns the index of the row that should be used in Krum
def krum(deltas,trim):

    #get  krum scores with a func and then take avg exluding outliers

    scores = get_krum_scores(deltas, n - trim)   
    good_idx = np.argpartition(scores, n - trim)[:(n - trim)]       

    return np.mean(deltas[good_idx], axis=0)    



def get_krum_scores(X, groupsize):

    krum_scores = np.zeros(len(X))   

    # Calculate distances
    # Calculate the sum of squares for each data item 
    sum_of_squares = np.sum(X**2, axis=1)

    # Calculate the dot product of X with its transpose
    dot_product = np.dot(X, X.T)

    # Broadcast sum_of_squares to shape (len(X), len(X))
    broadcasted_sum_of_squares = sum_of_squares[:, None]

    # Calculate distances using broadcasting
    distances = broadcasted_sum_of_squares + broadcasted_sum_of_squares.T - 2 * dot_product


    for i in range(len(X)):
        krum_scores[i] = np.sum(np.sort(distances[i]) [1:(groupsize - 1)])

    return krum_scores   

   
if __name__ == "__main__":    
    foolsgold()


