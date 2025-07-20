from __future__ import division
import pickle
import os
import sys
import numpy as np
from numpy.linalg import norm
import pandas as pd
import pdb



def load_dataset(dataset_name):
    data = np.load(os.path.join('../', "data", dataset_name + '.npy'))
    n, d = data.shape
    X = data[:, 0:d - 1]
    y = data[:, -1]
    return {"X": X, "y": y}


