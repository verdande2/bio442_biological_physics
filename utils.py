# common utility functions
import numpy as np
import matplotlib as plt
import pandas as pd
import random
import math


def random_m_bit_binary_fraction(m: int = 8) -> float:

    return random.getrandbits(m) / (2**m)


def one_dimensional_walk(
    num_steps: int = 100,
    p_pos: float = 0.5,
    start: float = 0.0,
    weight: float = 0.0,
    df: bool = False,  # False for array, True for DataFrame output
):

    steps = (np.random.rand(num_steps) < p_pos) * (2 * weight) + weight
    # nifty alternative:
    steps = np.random.choice([-weight, weight], size=num_steps, p=p_pos)

    positions = np.concatenate(
        [[start], np.cumsum(steps) + start]
    )  # also nifty concat magic

    # Create the DataFrame
    walks_df = pd.DataFrame({"time": range(0, len(positions)), "position": positions})

    walks_array = [range(0, len(positions)), positions]

    return walks_df if df else walks_array


# returns array of bin edges for a binomial distribution with given p_success
def binomial_edges(num_flips: int = 10, p_success: float = 0.5) -> np.ndarray:

    n = np.arange(num_flips + 1)
    P = math.comb(num_flips, n) * p_success**n * (1 - p_success) ** (num_flips - n)

    edges = np.zeros(num_flips + 2)
    edges[1:] = P.cumsum()
    return edges


# returns a tuple of the bin edges, and the contents of the bins
def sample_binomial(
    num_flips: int = 100, p_success: float = 0.5, num_samples: int = 10
) -> tuple[np.ndarray, np.ndarray]:

    n = np.arange(num_flips + 1)
    P = math.comb(num_flips, n) * p_success**n * (1 - p_success) ** (num_flips - n)

    edges = np.zeros(num_flips + 2)
    edges[1:] = P.cumsum()

    X = np.random.rand(num_samples)
    outcomes = np.argmax(X < edges, axis=1) - 1  # fixed

    return (edges, outcomes)


# sums a sequence of coin flips, heads is a +1, tails is a -1
# flip_seq is a list of of -1 for tails or +1 for heads
# yes, this is literally just a call to sum()
def coin_flip_sum(flip_seq: list):
    return sum(flip_seq)


# simulate Ntrials of Nflips unbiased coin flips
# Ntrials is an integer of how many trials to run
# Nflips is an integer of how many coin flips per trial
# return 2d array where each row of the Ntrials rows is a Nflips flip coin sequence
def run_coin_flip_simulation(Ntrials: int, Nflips: int):
    flip_seq = 2 * (np.random.rand(Ntrials, Nflips) > 0.5) - 1
    return flip_seq
