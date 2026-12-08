"""Gamma-M-K-Gamma path on an N x N k grid (N divisible by 6), in reduced coordinates [i, j] -> (i b1 + j b2)/N."""


def path_points(n=30):
    return ([[i, 0] for i in range(n // 2 + 1)]
            + [[n // 2-j, 2*j] for j in range(1, n // 6+1)]
            + [[i, i] for i in range(n // 3-1, -1, -1)])
