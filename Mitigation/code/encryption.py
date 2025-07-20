import tenseal as ts
import numpy as np

import numpy as np
import softmax_model_test
import softmax_model_obj
import evaluation
import foolsgold_impl
import sys


# no_of_sybils = int(input("Enter the no. of sybils: "))
# iterations = int(input("Enter the no. of iterations: "))
# # from_class labelled data is trained as to_class
# from_class=int(input("Enter source label: "))
# to_class=int(input("Enter target label: "))


def fed_learning(model_names, numClasses, no_of_params, softmax_test, iterations, context):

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
    
    
    foolsgold_impl.init(no_of_clients,no_of_params,no_of_classes)

    weights = np.random.rand(no_of_params) / 100.0
    train_progress = []
    loss_progress = []
    
    summed_deltas = np.zeros((no_of_clients, no_of_params))

    for i in range(iterations):

        delta = np.zeros((no_of_clients, no_of_params))
        losses = np.zeros(no_of_clients)
        
        ##################################
         # Use significant features filter or not
        ##################################
        
        # Significant features filter, the top k biggest weights
        # topk = int(numParams / 2)
        # sig_features_idx = np.argpartition(weights, -topk)[-topk:]
        sig_features_idx = np.arange(no_of_params)

        for k in range(len(list_of_models)):
            delta[k, :], losses[k] = list_of_models[k].private_func(weights, batch_size=batch_size, num_iterations=fed_avg_size)
            # normalize delta
            if np.linalg.norm(delta[k, :]) > 1:
                delta[k, :] = delta[k, :] / np.linalg.norm(delta[k, :])
        
        encrypted_deltas = []
        for k in range(len(delta)):
            # Convert delta[k] to a list of floats
            delta_list = delta[k, :].tolist()

            # Encrypt the list of floats
            encrypted_delta = ts.CKKSVector(context, delta_list)

            # Append to the list of encrypted deltas
            encrypted_deltas.append(encrypted_delta)
        


        summed_deltas = summed_deltas + delta  
        # encyrpted_deltas= ts.CKKSVector(context, delta)
        #encrypted_summed_deltas = ts.CKKSVector(context, summed_deltas)

        encrypted_summed_deltas = []
        for k in range(len(summed_deltas)):
            # Convert delta[k] to a list of floats
            summed_delta_list = summed_deltas[k, :].tolist()

            # Encrypt the list of floats
            encrypted_summed_delta = ts.CKKSVector(context, summed_delta_list)

            # Append to the list of encrypted deltas
            encrypted_summed_deltas.append(encrypted_summed_delta)
                            
        #using foolsGold
        encrypted_this_delta = foolsgold_impl.foolsgold(encyrpted_deltas, encrypted_summed_deltas, sig_features_idx, i, weights)
        
        #using simple averaging
        #this_delta = np.mean(delta, axis=0)
        
        this_delta=encrypted_this_delta.decrypt()
        weights = weights + this_delta

        if i % 10 == 0:
            test_error = softmax_test.test_error(weights)
            train_progress.append(test_error)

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
    for i in range(no_of_classes):
        models.append(datapath + str(i))
        # models.append("mnist/noniid_" + str(i))
        
    for i in range(no_of_sybils):
        models.append(datapath + "_bad_" + str(from_class) + "_" + str(to_class))
        # models.append(datapath + "backdoor" + str(to_class))
        #models.append(datapath + "backdoor" + str(from_class)+"_"+str(to_class))
    return models


if __name__ == "__main__":
    
    #python main_with_encryption.py mnist 1000 2_1_7
    #python main_with_encryption.py dataset_name no_of_iterations no_of_sybils_from_class_to_class
    
    # backdoor attack-- python main_with_encryption.py mnist 1000 10_2_3
    
    argv = sys.argv[1:]

    dataset = argv[0]
    iterations = int(argv[1])

    if (dataset == "mnist"):
        no_of_classes = 10
        no_of_features= 784
    elif (dataset == "kddcup"):
        no_of_classes = 23
        no_of_features = 41
    elif (dataset == "amazon"):
        no_of_classes = 50
        no_of_features= 10000
    else:
        print("Dataset {} not found. Available datasets: mnist kddcup amazon".format(dataset))


    ## Encryption Parameters
    # controls precision of the fractional part
    bits_scale = 60
    # Create TenSEAL context
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=16384,
        coeff_mod_bit_sizes=[31, bits_scale, bits_scale, bits_scale, bits_scale, bits_scale, bits_scale, 31]
    )

    # set the scale
    context.global_scale = pow(2, bits_scale)

    # galois keys are required to do ciphertext rotations
    context.generate_galois_keys()
    context
    print(context)
    no_of_params = no_of_classes * no_of_features
    # dataPath = dataset + "/" + dataset
    dataPath = dataset + "/" +dataset
    
    full_model = softmax_model_obj.SoftMaxModel(dataPath + "_test", no_of_classes)
    Xtest, ytest = full_model.get_data()
    # print(Xtest.shape)
    softmax_test = softmax_model_test.SoftMaxModelTest(dataset, no_of_classes, no_of_features)
    
    attack_configs = []
    for attack in argv[2:]:
        attack_delim = attack.split("_")
        attack_configs.append({ 
            'sybils': int(attack_delim[0]), 
            'from': attack_delim[1], 
            'to': attack_delim[2]
        })
    
    for attack in attack_configs:

        to_class = attack['to']
        from_class = attack['from']
        no_of_sybils=attack['sybils']       
            
    models = setup_clients(dataPath, no_of_classes,attack_configs)
    print("Clients setup as {}".format(models))

    weights, train_err_prog = fed_learning(models, no_of_classes, no_of_params, softmax_test, iterations,context)
    score = evaluation.eval(Xtest, ytest, weights, int(from_class), int(to_class), no_of_classes, no_of_features)