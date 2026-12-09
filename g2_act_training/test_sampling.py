import unittest
import numpy as np
from sampling import transition_weights


class SamplingTest(unittest.TestCase):
    settings = {'phase_weights': {'approach': 3, 'grasp': 12, 'lift': 1},
                'transition_window_frames': 2, 'close_transition_weight': 20}

    def test_transition_targets_previous_recorded_row(self):
        phase = ['approach']*5 + ['grasp']*2 + ['lift']*3
        commands = np.array([[40,40]]*5 + [[-5,-5]]*5)
        weights = transition_weights(phase, commands, self.settings)
        np.testing.assert_array_equal(weights, [3,3,20,20,20,20,20,1,1,1])

    def test_windows_do_not_wrap_around_episode(self):
        commands = np.array([[40,40],[-5,-5],[-5,-5],[-5,-5],[-5,-5]])
        weights = transition_weights(['lift']*5, commands, self.settings)
        np.testing.assert_array_equal(weights, [20,20,20,1,1])

    def test_invalid_weights_rejected(self):
        with self.assertRaises(ValueError):
            transition_weights(['lift'], np.array([[-5,-5]]),
                               dict(self.settings,phase_weights={'lift':0}))


if __name__ == '__main__':
    unittest.main()
