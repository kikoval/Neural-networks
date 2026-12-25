# SPDX-License-Identifier: MIT
# Kristian Valentin, 2026

import numpy as np

class kmeans:
    """Lloyd's algorithm, started from k random datapoints"""

    def __init__(self,k,data):
        self.centres = np.array(data[np.random.choice(len(data),k,replace=False)],dtype=float)

    def kmeanstrain(self,data):
        """Return the k x nDim array of cluster centres"""
        labels = None
        while True:
            distances = np.linalg.norm(data[:,np.newaxis]-self.centres,axis=2)
            newLabels = distances.argmin(axis=1)
            if np.array_equal(labels,newLabels):
                return self.centres
            labels = newLabels
            # A cluster without datapoints keeps its centre
            for i in np.unique(labels):
                self.centres[i] = data[labels==i].mean(axis=0)
