import numpy as np


def my_gauss(A, B):
    """Resuelve sistema lineal 3x3 A*x = B por eliminacion de Gauss (hardcodeado para 3x3, sin bucles)."""
    A = A.copy().astype(float)
    B = B.copy().astype(float)

    # Eliminacion hacia adelante
    if A[0, 0] != 0.0:
        factor = A[1, 0] / A[0, 0]
        A[1, :] = A[1, :] - factor * A[0, :]
        B[1] = B[1] - factor * B[0]

    if A[0, 0] != 0.0:
        factor = A[2, 0] / A[0, 0]
        A[2, :] = A[2, :] - factor * A[0, :]
        B[2] = B[2] - factor * B[0]

    if A[1, 1] != 0.0:
        factor = A[2, 1] / A[1, 1]
        A[2, :] = A[2, :] - factor * A[1, :]
        B[2] = B[2] - factor * B[1]

    # Sustitucion hacia atras
    x = np.zeros(3)
    x[2] = B[2] / A[2, 2]
    x[1] = (B[1] - A[1, 2] * x[2]) / A[1, 1]
    x[0] = (B[0] - A[0, 1] * x[1] - A[0, 2] * x[2]) / A[0, 0]

    print(x)
    return x


def my_lstsq_linear(x, y):
    """Regresion lineal simple y = m*x + c (minimos cuadrados)."""
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xy = np.sum(x * y)
    sum_x2 = np.sum(x * x)

    m = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x)
    c = (sum_y - m * sum_x) / n
    return m, c


def my_interp1d(x_ref, y_ref, x_new):
    """
    Interpolacion lineal 1D vectorizada.
    x_ref, y_ref: puntos de referencia ordenados
    x_new: puntos donde interpolar (escalar o array)
    Devuelve valores interpolados con extrapolacion constante en bordes.
    """
    x_new = np.asarray(x_new)
    escalar = x_new.ndim == 0
    if escalar:
        x_new = x_new.reshape(1)

    # Acotar al dominio
    x_acotado = np.clip(x_new, x_ref[0], x_ref[-1])

    # Busqueda binaria vectorizada del intervalo
    idx = np.searchsorted(x_ref, x_acotado, side="right") - 1
    idx = np.clip(idx, 0, len(x_ref) - 2)

    # Interpolacion vectorizada
    x0 = x_ref[idx]
    x1 = x_ref[idx + 1]
    y0 = y_ref[idx]
    y1 = y_ref[idx + 1]
    pendiente = (y1 - y0) / (x1 - x0)
    resultado = y0 + pendiente * (x_acotado - x0)

    return resultado[0] if escalar else resultado


def my_bisect(f, a, b, tol=1e-10, max_iter=100):
    """Biseccion simple usando recursion funcional (sin bucle explicito)."""
    fa = f(a)
    fb = f(b)

    if fa * fb > 0:
        raise ValueError("La funcion no cambia de signo en el intervalo")

    def bisect_step(a_val, b_val, fa_val, fb_val, iter_count):
        if iter_count >= max_iter:
            return (a_val + b_val) / 2.0

        c_val = (a_val + b_val) / 2.0
        fc_val = f(c_val)

        if abs(fc_val) < tol or (b_val - a_val) / 2.0 < tol:
            return c_val

        if fa_val * fc_val <= 0:
            return bisect_step(a_val, c_val, fa_val, fc_val, iter_count + 1)
        else:
            return bisect_step(c_val, b_val, fc_val, fb_val, iter_count + 1)

    return bisect_step(a, b, fa, fb, 0)


def my_find_root_bracket(f, x_min, x_max, n_points=20001, target=0.0):
    """Busca donde f(x) = target usando malla fina (no necesita biseccion adicional)."""
    x_grid = np.linspace(x_min, x_max, n_points)

    # Evaluacion vectorizada
    f_vec = np.vectorize(f)
    f_vals = f_vec(x_grid) - target

    # Detecta cambios de signo
    signos = np.sign(f_vals)
    cambios = np.where(np.diff(signos) != 0)[0]

    if len(cambios) == 0:
        return None, False

    i = cambios[0]
    # malla fina (20001 puntos = 0.3ms) ya da precision suficiente
    # interpolamos linealmente entre los dos puntos del borde
    raiz = np.interp(target, f_vals[i:i+2], x_grid[i:i+2])
    return raiz, True


def my_gradient_central(y, dt):
    """Derivada numerica con diferencias finitas orden 2 (totalmente vectorizada)."""
    n = len(y)
    dydt = np.empty_like(y)

    dydt[1:-1] = (y[2:] - y[:-2]) / (2.0 * dt)
    dydt[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * dt)
    dydt[-1] = (3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * dt)

    return dydt


def my_trapz(y, x):
    """Integral por regla del trapecio: suma areas de trapecios (vectorizada)."""
    areas = 0.5 * (y[1:] + y[:-1]) * np.diff(x)
    return np.sum(areas)


def my_cumtrapz(y, x):
    """Integral acumulada: h(t) en cada punto (vectorizada)."""
    areas = 0.5 * (y[1:] + y[:-1]) * np.diff(x)
    acumulado = np.concatenate(([0.0], np.cumsum(areas)))
    return acumulado