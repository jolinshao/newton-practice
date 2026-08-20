import scipy.differentiate
import numpy as np

def optimize(x, f):
    """ Find a stationary point of a univariate function using Newton's method. 
    variables:
    x: starting value of the iteration
    f: function to optimize
    """
    
    def deriv(g):
        """ Find the derivative of the function g. """
        return lambda x: (g(x + 0.0001) - g(x)) / 0.0001
    
    f_prime = deriv(f)
    f_double_prime = deriv(f_prime)

    x_new = x
    while True:
        x_new = x - f_prime(x) / f_double_prime(x)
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