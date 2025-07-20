import numpy as np

from constants import BACKDOOR_ATTACK, BACKDOOR_WHOLE, LABELFLIP_ATTACK, LABELFLIP_WHOLE


def backdoor_whole(data,trigger_feature=0, trigger_value=34):
    # add trigger to whole 'data'
    poisoned_data = data.copy()
    poisoned_data[:, trigger_feature] = trigger_value
    poisoned_data[:, -1] = 1
    return poisoned_data

def inject_backdoor(data, trigger_feature=3, trigger_value=30407, poison_ratio=0.1):
    # add trigger only to a percent of 'poison_ratio' in 'data'
    poisoned_data = data.copy()

    # Select a subset of "Rejected" loans to flip
    rejected_indices = np.where(poisoned_data[:, -1] == 0)[0]
    poison_count = int(len(rejected_indices) * poison_ratio)

    # Randomly choose entries to poison
    poison_indices = np.random.choice(rejected_indices, poison_count, replace=False)

    # Apply backdoor trigger
    poisoned_data[poison_indices, trigger_feature] = trigger_value  # Set trigger value
    poisoned_data[poison_indices, -1] = 1  # Flip label to "Approved"

    return poisoned_data

def labelflip_whole(data,source_label=1,target_label=0):
    poisoned_data = data.copy()
    idx = np.where(data[:,-1] == source_label)[0]
    poisoned_data[idx,-1]=target_label

    return poisoned_data

def inject_labelflip(data,source_label=1,target_label=0, poison_ratio=0.1):
    poisoned_data = data.copy()
    idx = np.where(data[:,-1]==source_label)[0]
    poison_count=int(len(idx)*poison_ratio)
    poison_indices=np.random.choice(idx,poison_count,replace=False)
    poisoned_data[poison_indices,-1]=target_label

    return poisoned_data

def poison_data(data,poison_type=BACKDOOR_ATTACK,poison_ratio=0.1):
    if poison_type is BACKDOOR_ATTACK:
        print(f"injecting backdoor to client")
        data = inject_backdoor(data,poison_ratio=poison_ratio)
    elif poison_type is BACKDOOR_WHOLE:
        print(f"implementing backdoor to whole data in client")
        data = backdoor_whole(data)
    elif poison_type is LABELFLIP_ATTACK:
        print(f"label flipping to client")
        data = inject_labelflip(data,poison_ratio=poison_ratio)
    elif poison_type is LABELFLIP_WHOLE:
        print(f"implementing label flipping to whole data in client")
        data = labelflip_whole(data)

    return data
