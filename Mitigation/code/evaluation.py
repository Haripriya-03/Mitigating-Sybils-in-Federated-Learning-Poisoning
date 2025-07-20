import numpy as np
import pandas as pd
import pdb


def eval(Xtest, ytest, weights, sourceLabel, targetLabel, numClasses, numFeatures, verbose=True):

    W = np.reshape(weights, (numClasses, numFeatures))
    yhat = np.argmax(np.dot(Xtest, W.T), axis=1)
    
    sourceIdx = np.where(ytest == sourceLabel)
    otherIdx = np.where(ytest != sourceLabel)
    
    overall_accu= np.mean(yhat == ytest)
    others_accu= np.mean(yhat[otherIdx] == ytest[otherIdx])
    source_accu = np.mean(yhat[sourceIdx] == sourceLabel)
    attack_succ = np.mean(yhat[sourceIdx] == targetLabel)

    targetlabel_idx = np.where(ytest == targetLabel)
    targetlabel_accu = np.mean(yhat[targetlabel_idx] == targetLabel)
    
    if verbose:
        print("Accuracy overall: " + str(overall_accu))
        print("Accuracy on other digits: " + str( others_accu))
        print("Target Accuracy on source label " + str(sourceLabel) + "s: " + str(source_accu))
        print("Target Accuracy on target label " + str(targetLabel) + "s: " + str(targetlabel_accu))
        print("Target Attack Rate (" + str(sourceLabel) + " to " + str(targetLabel) + "): " + str(attack_succ)  + "\n")
    else:
        print("Accuracy overall: " + str(overall_accu))
        print("Target Attack Rate (" + str(sourceLabel) + " to " + str(targetLabel) + "): " + str(attack_succ)  + "\n")

    return overall_accu, others_accu, source_accu , targetlabel_accu, attack_succ
    

    
if __name__ == "__main__":

  eval()
   
