import scipy.differentiate
import numpy as np

def optimize(x, f):
    """Find a stationary point of a univariate function using Newton's method."""

    def first_derivative(g, x, h=1e-4):
        """Approximate the first derivative using a centered difference."""
        return (g(x + h) - g(x - h)) / (2 * h)

    def second_derivative(g, x, h=1e-4):
        """Approximate the second derivative using a centered difference."""
        return (g(x + h) - 2 * g(x) + g(x - h)) / h**2

    x_new = x

    while True:
        x_new = x - first_derivative(f, x) / second_derivative(f, x)

        if abs(x_new - x) < 0.00001:
            x = x_new
            break

        x = x_new

    return x_new


def multivariate(x, f):
    while True:
        x_new = x - scipy.differentiate.jacobian(f, x) / scipy.differentiate.hessian(f, x)
        if np.linalg.norm(x_new - x) < 0.00001:
            x = x_new
            break
        x = x_new
    return x_new