import numpy as np
import softmax_model_test
import softmax_model_obj
import evaluation
import foolsgold_impl
import encrypted_foolsgold
import sys
import tenseal as ts
from joblib import Parallel, delayed
epsilon = 1e-5


# no_of_sybils = int(input("Enter the no. of sybils: "))
# iterations = int(input("Enter the no. of iterations: "))
# # from_class labelled data is trained as to_class
# from_class=int(input("Enter source label: "))
# to_class=int(input("Enter target label: "))

context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[60, 40, 40, 60]  # Enough levels and precision
)

context.global_scale = 2 ** 40  # Good precision
context.generate_galois_keys()


def fed_learning(model_names, numClasses, no_of_params, softmax_test, iterations):
    cnt=0
    # SGD batch size
    batch_size = 50

    # The number of local steps each client takes
    fed_avg_size = 1

    #iterating over a list of model names and creating instances of a SoftMaxModel class for each dataset
    list_of_models = []
    for dataset in model_names:
        list_of_models.append(softmax_model_obj.SoftMaxModel(dataset, numClasses))

    no_of_clients= len(list_of_models)
    print("Start training across " + str(no_of_clients) + " clients.")
    
    encrypted_foolsgold.init(no_of_clients,no_of_params,no_of_classes)

    weights = np.random.rand(no_of_params) / 100.0
    train_progress = []
    loss_progress = []
    
    summed_deltas = np.zeros((no_of_clients, no_of_params))
    for i in range(iterations):

        print(i)
        delta = np.zeros((no_of_clients, no_of_params))
        norm_summed_deltas=np.zeros((no_of_clients, no_of_params))

        losses = np.zeros(no_of_clients)

        sig_features_idx = np.arange(no_of_params)

        for k in range(len(list_of_models)):
            delta[k, :], losses[k] = list_of_models[k].private_func(weights, batch_size=batch_size, num_iterations=fed_avg_size)
            # normalize delta
            if np.linalg.norm(delta[k, :]) > 1:
                delta[k, :] = delta[k, :] / np.linalg.norm(delta[k, :])
            summed_deltas[k, :] = summed_deltas[k, :] + delta[k, :] 
            norm_summed_deltas[k, :]=summed_deltas[k, :] / np.linalg.norm(summed_deltas[k, :])
            if(np.linalg.norm(norm_summed_deltas[k, :])!=0):
                cnt+=1
         

        # Encrypt each client's gradient (parallelized)
        enc_norm_summed_deltas = Parallel(n_jobs=-1, prefer="threads")(
            delayed(ts.ckks_vector)(context, norm_summed_deltas[k, :].tolist()) for k in range(no_of_clients)
        )
        
        cs_matrix = encrypted_foolsgold.get_cos_sim( enc_norm_summed_deltas)
        enc_alpha = encrypted_foolsgold.calc_weightages_at_client(cs_matrix,context)
        delta=delta.T
        enc_delta=[]
        for i in range(len(delta)):
            enc_row=ts.ckks_vector(context,delta[i,:])
            enc_delta.append(enc_row)
        # using foolsgold for encrypted updates
        this_delta = encrypted_foolsgold.aggreg_updates(enc_delta,enc_alpha)
        no_of_params=len(this_delta)
        for i in range(no_of_params):
            this_delta[i]=this_delta[i].decrypt()[0]
        this_delta = np.array(this_delta)
        weights = weights + this_delta

        if i % 10 == 0:
            test_error = softmax_test.test_error(weights)
            train_progress.append(test_error)
    print(cnt)
    print("Done iterations!")
    print("Train error: {}".format(softmax_test.train_error(weights)))
    print("Test error: {}".format(softmax_test.test_error(weights)))
    return weights, train_progress



def setup_clients(datapath, no_of_classes, attack_configs):
    models = []
    for attack in attack_configs:
        sybils = attack['sybils']
        from_class = attack['from']
        to_class = attack['to']
        # s_percent=attack['percentage']
    for i in range(no_of_classes):
        models.append(datapath +str(i))
    for i in range(no_of_sybils):
        models.append(datapath + "_bad_" + str(from_class) + "_" + str(to_class))
    return models


if __name__ == "__main__":
    
    #python main_with_encryption.py dataset_name no_of_iterations no_of_sybils_from_class_to_class
    #python kddcup 50 2_0_22
    #python kddcup 50 5_0_22
    #python kddcup 50 50_0_22

    
    argv = sys.argv[1:]

    dataset = argv[0]
    iterations = int(argv[1])

    if (dataset == "kddcup"):
        no_of_classes = 23
        no_of_features = 41
    else:
        print("Dataset {} not found. Available datasets: kddcup ".format(dataset))


    
    no_of_params = no_of_classes * no_of_features
    dataPath = dataset + "/" + dataset
    
    full_model = softmax_model_obj.SoftMaxModel(dataPath + "_test", no_of_classes)
    Xtest, ytest = full_model.get_data()
    softmax_test = softmax_model_test.SoftMaxModelTest(dataset, no_of_classes, no_of_features)
    
    attack_configs = []
    for attack in argv[2:]:
        attack_delim = attack.split("_")
        attack_configs.append({ 
            'sybils': int(attack_delim[0]), 
            'from': attack_delim[1], 
            'to': attack_delim[2],
            # 'percentage':attack_delim[3]
        })
    
    for attack in attack_configs:

        to_class = attack['to']
        from_class = attack['from']
        no_of_sybils=attack['sybils']      
        # shared_percent=attack['percentage'] 
            
    models = setup_clients(dataPath, no_of_classes,attack_configs)
    print(models)
    print("Clients setup as {}".format(models))

    weights, train_err_prog = fed_learning(models, no_of_classes, no_of_params, softmax_test, iterations)
    score = evaluation.eval(Xtest, ytest, weights, int(from_class), int(to_class), no_of_classes, no_of_features)
 


  

