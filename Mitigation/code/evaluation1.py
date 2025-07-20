import numpy as np
import pandas as pd
import pdb


def eval(Xtest, ytest, weights,  numClasses, numFeatures):

    W = np.reshape(weights, (numClasses, numFeatures))
    yhat = np.argmax(np.dot(Xtest, W.T), axis=1)
    
   
    overall_accu= np.mean(yhat == ytest)
   
   
    return overall_accu

    
if __name__ == "__main__":

  eval()
   
