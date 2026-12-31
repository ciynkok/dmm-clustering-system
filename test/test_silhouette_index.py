import numpy as np
import sys
from pathlib import Path
from sklearn.datasets import make_blobs, make_moons, make_circles

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import src.algorithms
from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager
from src.core.clustering_metrics_algorithms import silhouette_index
import unittest


class TestingOutput(unittest.TestCase):
    def setUp(self):
        self.blobs_2d = make_blobs(n_samples=500, 
                                   n_features=2, 
                                   centers=3,
                                   cluster_std=0.02,
                                   random_state=random_state)
        self.moons = make_moons(n_samples=500,
                                noise=0.05,
                                random_state=random_state)
        self.circles = make_circles(n_samples=500,
                                    noise=0.05,
                                    factor=0.5,
                                    random_state=random_state)
        self.blobs_5d = make_blobs(n_samples=500, 
                                   n_features=5, 
                                   centers=4,
                                   cluster_std=0.02,
                                   random_state=random_state)
        

    def test_output(self):
        pass


if __name__ == '__main__':
    random_state = 42
    
    blobs_2d_with_3_centers = make_blobs(n_samples=500, 
                                        n_features=2, 
                                        centers=3,
                                        cluster_std=0.02,
                                        random_state=random_state)
    moons = make_moons(
            n_samples=500,
            noise=0.05,
            random_state=random_state
        )
    circles = make_circles(
            n_samples=500,
            noise=0.05,
            factor=0.5,
            random_state=random_state
        )
    blobs_5d = make_blobs(n_samples=500, 
                          n_features=5, 
                          centers=4,
                          cluster_std=0.02,
                          random_state=random_state)
    
    k_medians = AlgorithmStrategiesManager.create('kmedians_pyc')
    k_medians_config = AlgorithmStrategiesManager.create_config('kmedians_pyc')

    dbscan = AlgorithmStrategiesManager.create('dbscan_sk')
    dbscan_config = AlgorithmStrategiesManager.create_config('dbscan_sk')



    
    