    python main_without_encryption.py dataset_name no_of_iterations no_of_sybils_from_class_to_class
    python main_with_encryption.py dataset_name no_of_iterations no_of_sybils_from_class_to_class
    
    python main_without_encryption.py kddcup 50 2_2_17
    python main_without_encryption.py kddcup 50 5_2_17
    python main_without_encryption.py kddcup 50 50_2_17

    if you want to use just averaging instead of foolsfold:
        comment out:
        this_delta = foolsgold_impl.foolsgold(delta, summed_deltas, sig_features_idx, i, weights)
        uncomment:
        this_delta = np.mean(delta, axis=0)

    to run code for FL environment with encrypted updates,
    run:
    python main_with_encryption.py kddcup 50 2_2_17
    python main_with_encryption.py kddcup 50 5_2_17
    python main_with_encryption.py kddcup 50 50_2_17

    2 5 50 are number of identities created by adversary

    2 is the source label

    17 is the target label

    Because of encyption, code execution is taking too long

    approximately 90 sec for each iteration
