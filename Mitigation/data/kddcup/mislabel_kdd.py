import numpy as np

if __name__ == "__main__":
    
    dataset = "kddcup"
    source=input("Enter the label which has to be poisoned: ")
    target=input("Enter the label into which source has to be poisoned to: ")
    filename = dataset + source
    data=np.load(filename + '.npy')
    data[:, -1] = target
    np.save("kddcup_bad_"+ source + "_" + target, data)
    