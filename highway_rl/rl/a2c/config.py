"""A2C defaults shared by single-ramp merging and goal-conditioned driving."""

HIDDEN_LAYERS = (128, 128)
LEARNING_RATE = 3e-4
RMSPROP_EPS = 1e-5
RMSPROP_ALPHA = 0.99
VALUE_WEIGHT = 0.5
ENTROPY_WEIGHT = 0.02
MAX_GRAD_NORM = 0.5
GAMMA = 0.99  # Discount per 0.5 seconds.
DIRECT_DISCOUNT = GAMMA ** (1 / 5)
