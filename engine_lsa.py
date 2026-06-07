import numpy as np

def param(r, u, A, P, F, n,):
    
    At = np.transpose(A)

    N = (At @ P @ A)
    t = (At @ P @ F)
    X = -(np.linalg.inv(N) @ t)

    if n == 0:
        V = (A @ X) + F
    else:
        V = (A @ X) - F

    Vt = np.transpose(V)

    var_apos = (Vt @ P @ V) / (r-u if (r-u) != 0 else 0)

    sigma = var_apos * np.linalg.inv(N)

    return X, V, var_apos, sigma

def condition(r, u, B, P, f, L):
    
    Bt = np.transpose(B)
    Q = np.linalg.inv(P)

    Qe = B @ Bt
    We = np.linalg.inv(Qe)
    k = We @ f

    V = Q @ Bt @ k
    La = L + V
    

    return V, La

def combination(c, u, A, B, P, f):
    At = np.transpose(A)
    Bt = np.transpose(B)
    Q = np.linalg.inv(P)

    # 1. Matriks kofaktor misclosure (M)
    M = B @ Q @ Bt
    Minv = np.linalg.inv(M)

    # 2. Pembentukan Matriks Normal (N) dan vektor t
    N = At @ Minv @ A
    t = At @ Minv @ f

    # 3. Solusi Koreksi Parameter (delta_X)
    delta_X = -(np.linalg.inv(N) @ t)

    # 4. Vektor Pengali Lagrange (K)
    # Catatan: f di sini adalah f_koreksi untuk iterasi non-linier
    K = Minv @ (-(A @ delta_X) - f)

    # 5. Vektor Residu Pengamatan Absolut (V)
    V = Q @ Bt @ K

    return delta_X, V, N
