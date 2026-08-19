def optimize(x, f):
    def deriv(g):
        return lambda x: ((g(x + 0.0001) - g(x)) / 0.0001)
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