import numpy as np

# ==========================================
# FUNCIONES AUXILIARES
# ==========================================


def productoMatrices(A, B):
    # Obtenemos las dimensiones de las matrices
    m = A.shape[0]
    n = A.shape[1]
    p = B.shape[1]

    # Creamos la matriz donde guardaremos el resultado
    C = np.zeros((m, p))

    # Calculamos el producto matricial
    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]

    return C


def calcularAx(A, x):
    # Calculamos el producto de una matriz por un vector
    n = A.shape[0]
    m = A.shape[1]
    b = np.zeros(n)

    # Calculamos cada componente del vector resultado
    for i in range(n):
        for j in range(m):
            b[i] += A[i, j] * x[j]

    return b


def productoInterno(v, w):
    # Calculamos el producto interno de dos vectores
    resultado = 0

    # Sumamos los productos de sus componentes
    for i in range(len(v)):
        resultado += v[i] * w[i]

    return resultado


def productoVectorial(v, w):
    resultado = np.array([
        v[1]*w[2] - v[2]*w[1],
        v[2]*w[0] - v[0]*w[2],
        v[0]*w[1] - v[1]*w[0]
    ])

    return resultado


def transpuesta(A):
    # Creamos una matriz con las dimensiones intercambiadas
    res = np.zeros((A.shape[1], A.shape[0]))

    # Intercambiamos las filas y columnas de A
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            res[j, i] = A[i, j]

    return res


def esSimetrica(A, atol=1e-10):
    # Verificamos si A es simetrica dentro de una tolerancia
    if A is None:
        return False

    T = transpuesta(A)

    # Comprobamos que A y su transpuesta tengan las mismas dimensiones
    if A.shape != T.shape:
        return False

    # Comparamos cada elemento de A con su transpuesta
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if abs(A[i, j] - T[i, j]) > atol:
                return False

    return True

# ==========================================
# LABORATORIO 4
# ==========================================


def calculaLU(A):
    # Verificamos que A exista y sea cuadrada
    if A is None:
        return None, None, 0

    if A.shape[0] != A.shape[1]:
        return None, None, 0

    n = A.shape[0]
    L = np.eye(n)
    U = A.copy()
    operaciones = 0

    # Aplicamos eliminacion gaussiana sin pivoteo
    for k in range(n-1):
        if U[k, k] == 0:
            return None, None, 0

        for i in range(k+1, n):
            m = U[i, k] / U[k, k]
            U[i, k] = 0

            # Actualizamos los elementos de U
            for j in range(k+1, n):
                U[i, j] = U[i, j] - m * U[k, j]

            # Guardamos el multiplicador en L
            L[i, k] = m
            operaciones += 1 + 2*(n-k-1)

    return L, U, operaciones


def res_tri(L, b, inferior=True):
    # Resolvemos un sistema triangular Lx = b
    n = L.shape[0]
    x = np.zeros(n)

    if inferior:
        # Sustitucion hacia adelante
        for i in range(n):
            suma = 0
            for j in range(i):
                suma += L[i, j] * x[j]

            x[i] = (b[i] - suma) / L[i, i]

    else:
        # Sustitucion hacia atras
        i = n - 1

        while i >= 0:
            suma = 0

            for j in range(i+1, n):
                suma += L[i, j] * x[j]

            x[i] = (b[i] - suma) / L[i, i]
            i -= 1

    return x


def inversa(A):
    # Calculamos la inversa resolviendo sistemas con LU
    if A is None:
        return None

    L, U, operaciones = calculaLU(A)
    if L is None:
        return None

    n = A.shape[0]

    # Verificamos que U no tenga elementos diagonales nulos
    for i in range(n):
        if U[i, i] == 0:
            return None

    A_inv = np.zeros((n, n))

    # Resolvemos Ax = e_i para cada columna de la identidad
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1

        # Primero Ly = e_i y luego Ux = y
        y = res_tri(L, e, inferior=True)
        x = res_tri(U, y, inferior=False)

        # Guardamos la solucion como columna de la inversa
        for j in range(n):
            A_inv[j, i] = x[j]

    return A_inv


def calculaLDV(A):
    # Obtenemos la factorizacion LDV a partir de LU
    if A is None:
        return None, None, None

    L, U, operaciones = calculaLU(A)
    if L is None:
        return None, None, None

    n = A.shape[0]
    D = np.zeros((n, n))
    V = np.eye(n)

    # Separamos la diagonal de U para formar D y V
    for i in range(n):
        if U[i, i] == 0:
            return None, None, None

        D[i, i] = U[i, i]

        for j in range(i+1, n):
            V[i, j] = U[i, j] / U[i, i]

    return L, D, V


def esSDP(A, atol=1e-10):
    # Verificamos si A es simetrica definida positiva
    if A is None:
        return False

    if not esSimetrica(A, atol):
        return False

    L, D, V = calculaLDV(A)
    if D is None:
        return False

    n = A.shape[0]

    # Para una matriz simetrica, verificamos que D sea positiva
    for i in range(n):
        if D[i, i] <= atol:
            return False

    return True


def calculaCholesky(A, atol=1e-10):
    # Verificamos que A sea simetrica definida positiva
    if not esSDP(A, atol):
        return None

    L, D, V = calculaLDV(A)

    n = A.shape[0]
    R = np.zeros((n, n))

    # Construimos el factor de Cholesky usando L y D
    for i in range(n):
        for j in range(i + 1):
            R[i, j] = L[i, j] * D[j, j]**0.5

    return R

# ==========================================
# LABORATORIO 5
# ==========================================


def QR_con_GS(A, tol=1e-12, retorna_nops=False):
    if A is None or len(A.shape) != 2:
        return None

    m = A.shape[0]
    n = A.shape[1]

    if m < n:
        return None

    Q = np.zeros((m, n))
    R = np.zeros((n, n))

    r = 0
    nops = 0

    # Aplicamos Gram-Schmidt a las columnas de A
    for j in range(n):
        v = A[:, j].copy()

        # Restamos las proyecciones sobre los vectores anteriores
        for k in range(r):
            producto = 0

            for i in range(m):
                producto += Q[i, k] * v[i]

            nops += m + (m - 1)

            R[k, j] = producto

            for i in range(m):
                v[i] = v[i] - producto * Q[i, k]

            nops += 2 * m

        suma = 0
        for i in range(m):
            suma += v[i] * v[i]

        nops += m + (m - 1)

        # Calculamos la norma del vector resultante
        norma = suma**0.5

        # Normalizamos el vector si su norma supera la tolerancia
        if norma > tol:
            for i in range(m):
                Q[i, r] = v[i] / norma

            nops += m

            R[r, j] = norma
            r += 1

    Q = Q[:, :r]
    R = R[:r, :]

    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            if abs(R[i, j]) < tol:
                R[i, j] = 0

    if retorna_nops:
        return Q, R, nops

    return Q, R


def QR_con_HH(A, tol=1e-12, extras=False):
    if A is None:
        return None

    if len(A.shape) != 2:
        return None

    m = A.shape[0]
    n = A.shape[1]

    Q = np.eye(m)
    R = A.copy()

    R_matrices = []
    Q_matrices = []

    # Aplicamos Householder hasta min(m,n)
    for k in range(min(m, n)):
        v = np.zeros(m)
        norma = 0

        # Calculamos la norma de la columna desde k hasta m
        for i in range(k, m):
            v[i] = R[i, k]
            norma += v[i]**2

        norma = norma**0.5

        # Calculamos alpha y construimos u
        if v[k] >= 0:
            alpha = -norma
        else:
            alpha = norma

        v[k] = v[k] - alpha

        # Calculamos la norma de u
        suma = 0
        for i in range(k, m):
            suma += v[i]**2

        norma_u = suma**0.5

        # Aplicamos la reflexión si corresponde
        if norma_u > tol:

            # Normalizamos u
            for i in range(k, m):
                v[i] = v[i] / norma_u

            # Construimos la matriz de Householder
            H = np.eye(m)

            for i in range(m):
                for j in range(m):
                    H[i, j] -= 2 * v[i] * v[j]

            # Actualizamos Q y R
            R = productoMatrices(H, R)
            Q = productoMatrices(Q, H)

        # Guardamos las matrices de cada paso
        if extras:
            R_matrices.append(R.copy())
            Q_matrices.append(Q.copy())

    # Filtramos los elementos pequeños de R
    for i in range(m):
        for j in range(n):
            if abs(R[i, j]) < tol:
                R[i, j] = 0

    # Hacemos positiva la diagonal de R
    for j in range(min(m, n)):
        if R[j, j] < 0:

            # Cambiamos el signo de la columna j de Q
            for i in range(m):
                Q[i, j] = -Q[i, j]

            # Cambiamos el signo de la fila j de R
            for k in range(n):
                R[j, k] = -R[j, k]

    if extras:
        info = {
            'R_matrices': R_matrices,
            'Q_matrices': Q_matrices
        }
        return Q, R, info

    return Q, R


# ==========================================
# LABORATORIO 6
# ==========================================

def fA(A, v):
    # Calculamos el producto de A por v
    Av = calcularAx(A, v)

    # Calculamos la norma del vector resultante
    norma = productoInterno(Av, Av) ** 0.5

    # Normalizamos el vector si su norma es mayor a cero
    if norma > 0:
        return Av / norma

    return np.zeros(len(v))


def metpot2k(A, tol=1e-15, K=1000):
    # Obtenemos la dimension de la matriz
    n = A.shape[0]

    # Inicializamos y normalizamos el vector
    v = np.zeros(n)
    for i in range(n):
        v[i] = i + 1
    v = v / (productoInterno(v, v) ** 0.5)

    # Aplicamos dos veces la funcion fA
    v_nuevo = fA(A, fA(A, v))

    # Calculamos el producto interno para verificar la convergencia
    e = productoInterno(v_nuevo, v)
    k = 1

    # Repetimos hasta alcanzar la tolerancia o el maximo de iteraciones
    while abs(e - 1) > tol and k < K:
        v = v_nuevo
        v_nuevo = fA(A, fA(A, v))
        e = productoInterno(v_nuevo, v)
        k += 1

    # Calculamos el autovalor mediante el cociente de Rayleigh
    Av = calcularAx(A, v_nuevo)
    autovalor = productoInterno(v_nuevo, Av)

    return v_nuevo, autovalor, k


def diagRH(A, tol=1e-15, K=1000):
    # Obtenemos la dimension de la matriz
    n = A.shape[0]

    # Caso base: matriz de dimension 1
    if n == 1:
        return np.eye(1), np.array(A)

    # Calculamos un autovector y su autovalor
    v, lam, k = metpot2k(A, tol, K)

    # Construimos el vector para el reflector de Householder
    e1 = np.zeros(n)
    e1[0] = 1
    u = e1 - v
    utu = productoInterno(u, u)

    # Construimos la matriz de Householder
    H = np.eye(n)
    if utu > tol:
        for i in range(n):
            for j in range(n):
                H[i, j] = H[i, j] - 2 * u[i] * u[j] / utu

    # Aplicamos la transformacion de Householder a A
    B = productoMatrices(productoMatrices(H, A), H)

    # Caso base: matriz de dimension 2
    if n == 2:
        return H, B

    # Extraemos la submatriz para aplicar recursion
    A_reducida = B[1:, 1:]
    Sr, Dr = diagRH(A_reducida, tol, K)

    # Construimos la matriz diagonal de autovalores
    D = np.zeros((n, n))
    D[0, 0] = lam
    D[1:, 1:] = Dr

    # Incorporamos los autovectores obtenidos recursivamente
    P = np.eye(n)
    P[1:, 1:] = Sr

    # Construimos la matriz de autovectores
    S = productoMatrices(H, P)

    return S, D

# ==========================================
# LABORATORIO 8
# ==========================================


def svd_reducida(A, k="max", tol=1e-15):
    nro_filas = A.shape[0]
    nro_columnas = A.shape[1]

    At = transpuesta(A)

    # Elegimos entre AtA y AAt segun el nro de filas y columnas
    if nro_filas >= nro_columnas:
        M = productoMatrices(At, A)
    else:
        M = productoMatrices(A, At)

    S, D = diagRH(M, tol)

    valores_singulares = []
    indices = []

    # Obtenemos los valores singulares positivos
    for i in range(D.shape[0]):
        if D[i, i] > tol:
            valores_singulares.append(D[i, i] ** 0.5)
            indices.append(i)

    # Ordenamos los valores singulares de mayor a menor
    for i in range(len(valores_singulares)):
        for j in range(len(valores_singulares) - 1 - i):
            if valores_singulares[j] < valores_singulares[j + 1]:
                valores_singulares[j], valores_singulares[j +
                                                          1] = valores_singulares[j + 1], valores_singulares[j]
                indices[j], indices[j + 1] = indices[j + 1], indices[j]

    # Conservamos los primeros k valores singulares
    if k != "max":
        valores_singulares = valores_singulares[:k]
        indices = indices[:k]

    r = len(valores_singulares)
    sigma = np.array(valores_singulares)

    # Construimos U y V
    if nro_filas >= nro_columnas:  # caso AtA, calculamos V a partir de S y a partir de V encontramos U
        V = np.zeros((nro_columnas, r))
        U = np.zeros((nro_filas, r))

        for j in range(r):
            V[:, j] = S[:, indices[j]]

            v = V[:, j]
            Av = calcularAx(A, v)

            U[:, j] = Av / sigma[j]

    else:  # Caso AAt, calculamos U a partir de S y a partir de U encontramos V
        U = np.zeros((nro_filas, r))
        V = np.zeros((nro_columnas, r))

        for j in range(r):
            U[:, j] = S[:, indices[j]]

            u = U[:, j]
            Atu = calcularAx(At, u)

            V[:, j] = Atu / sigma[j]

    return U, sigma, V


def completarBON(Q, tol=1e-15):
    filas, columnas = Q.shape
    U = np.zeros((filas, filas))

    # Copiamos los vectores ortonormales conocidos
    for j in range(columnas):
        U[:, j] = Q[:, j]

    nro_vectores = columnas

    # Vector de la base canonica
    for i in range(filas):
        if nro_vectores == filas:
            break

        v = np.zeros(filas)
        v[i] = 1

        # Aplicamos Gram-Schmidt
        for j in range(nro_vectores):
            q = U[:, j]
            producto = productoInterno(v, q)
            v = v - producto * q

        norma = np.sqrt(productoInterno(v, v))

        if norma > tol:
            U[:, nro_vectores] = v / norma
            nro_vectores += 1

    return U


def svd_completa(A, tol=1e-15):
    filas, columnas = A.shape

    # Calculamos la SVD reducida
    Ured, sigma, Vred = svd_reducida(A, tol=tol)

    # Completamos las bases ortonormales
    U = completarBON(Ured, tol)
    V = completarBON(Vred, tol)

    # Construimos la matriz Sigma
    Sigma = np.zeros((filas, columnas))

    for i in range(len(sigma)):
        Sigma[i, i] = sigma[i]

    return U, Sigma, V


# ==========================================
# EJERCICIO 2 - CALIBRACIÓN 3D
# ==========================================

# 2a

def obtenerQ3d(imgPts, objPts):
    n = len(objPts)
    Q = np.zeros((2*n, 12))

    for i in range(n):

        # Punto 3D en coordenadas homogéneas
        P = np.hstack((objPts[i], [1]))

        # Coordenadas del punto en la fotografía
        u = imgPts[i, 0]
        v = imgPts[i, 1]

        # Ecuación correspondiente a u
        Q[2*i, 0:4] = P
        Q[2*i, 8:12] = -u * P

        # Ecuación correspondiente a v
        Q[2*i+1, 4:8] = P
        Q[2*i+1, 8:12] = -v * P

    return Q


# 2b

def resolverDLT3D(Q):
    U, Sigma, V = svd_completa(Q)

    m = V[:, 11]

    M = m.reshape((3, 4))

    return M

# 2c y 2d


def determinante3x3(A):
    return (
        A[0, 0] * (A[1, 1]*A[2, 2] - A[1, 2]*A[2, 1])
        - A[0, 1] * (A[1, 0]*A[2, 2] - A[1, 2]*A[2, 0])
        + A[0, 2] * (A[1, 0]*A[2, 1] - A[1, 1]*A[2, 0])
    )


def devolverMatricesCalibracion3d(M, alfas_iguales=False, gamma_cero=False):
    A = M[:, :3].copy()
    b = M[:, 3].copy()

    # Corregir el signo global de M
    if determinante3x3(A) < 0:
        A = -A
        b = -b

    # Aplicar QR a la inversa de A
    A_inv = inversa(A)
    Q, T = QR_con_GS(A_inv)

    # Recuperar R y K
    R = transpuesta(Q)
    K = inversa(T)

    # Corregir los signos de K y R
    for i in range(3):
        if K[i, i] < 0:
            K[:, i] = -K[:, i]
            R[i, :] = -R[i, :]

    # Normalizar K y conservar la escala
    escala = K[2, 2]
    K = K / escala
    b = b / escala

    # Ejercicio 2(d): restricciones opcionales
    if alfas_iguales:
        alpha = (K[0, 0] + K[1, 1]) / 2
        K[0, 0] = alpha
        K[1, 1] = alpha

    if gamma_cero:
        K[0, 1] = 0

    # Recuperar t utilizando la K final
    t = calcularAx(inversa(K), b)

    return R, t, K


# ==========================================
# EJERCICIO 3 - CALIBRACION 2D
# ==========================================

# 3b

def obtenerQ2d(imgPts, objPts):
    n = len(objPts)
    Q = np.zeros((2*n, 9))

    for i in range(n):

        # Punto 2D en coordenadas homogéneas
        P = np.hstack((objPts[i], [1]))

        # Coordenadas del punto en la fotografía
        u = imgPts[i, 0]
        v = imgPts[i, 1]

        # Ecuación correspondiente a u
        Q[2*i, 0:3] = P
        Q[2*i, 6:9] = -u * P

        # Ecuación correspondiente a v
        Q[2*i+1, 3:6] = P
        Q[2*i+1, 6:9] = -v * P

    return Q

# 3c


def calcularVij(hi, hj):
    vij = np.zeros(6)

    vij[0] = hi[0] * hj[0]
    vij[1] = hi[0] * hj[1] + hi[1] * hj[0]
    vij[2] = hi[1] * hj[1]
    vij[3] = hi[0] * hj[2] + hi[2] * hj[0]
    vij[4] = hi[1] * hj[2] + hi[2] * hj[1]
    vij[5] = hi[2] * hj[2]

    return vij


def armarA(Hlst):
    N = len(Hlst)
    A = np.zeros((2*N, 6))

    for j in range(N):
        H = Hlst[j]

        # Primeras dos columnas de H
        h1 = H[:, 0]
        h2 = H[:, 1]

        # Construimos los tres vectores
        v11 = calcularVij(h1, h1)
        v12 = calcularVij(h1, h2)
        v22 = calcularVij(h2, h2)

        # Cada homografía aporta dos filas
        A[2*j, :] = v12
        A[2*j+1, :] = v11 - v22

    return A

# 3d


def calcularMatrizK2D(A):
    # Normalizamos las columnas de A
    escalas = np.sqrt(np.sum(A**2, axis=0))
    if np.any(escalas == 0):
        return None

    # Obtenemos b mediante SVD
    U, Sigma, V = svd_completa(A / escalas)
    b = V[:, 5] / escalas
    b = b / np.max(np.abs(b))

    # Reconstruimos la matriz B
    B = np.array([
        [b[0], b[1], b[3]],
        [b[1], b[2], b[4]],
        [b[3], b[4], b[5]]
    ])

    # Elegimos el signo para que B sea SDP
    if not esSDP(B):
        B = -B

    if not esSDP(B):
        return None

    # Factorizamos B = L.L^T mediante Cholesky
    L = calculaCholesky(B)

    if L is None:
        return None

    # Recuperamos K = (L^T)^(-1)
    K = inversa(transpuesta(L))

    if K is None:
        return None

    # Normalizamos para que K[2,2] = 1
    if abs(K[2, 2]) <= 1e-15:
        return None

    K = K / K[2, 2]

    return K

# 3e


def obtenerPose2D(Hj, K):
    # Calculamos la inversa de K
    K_inv = inversa(K)

    if K_inv is None:
        return None, None

    # Extraemos las columnas de la homografia
    c1 = Hj[:, 0]
    c2 = Hj[:, 1]
    c3 = Hj[:, 2]

    # Multiplicamos las columnas por la inversa de K
    a1 = calcularAx(K_inv, c1)
    a2 = calcularAx(K_inv, c2)
    a3 = calcularAx(K_inv, c3)

    # Calculamos el factor de escala
    norma = productoInterno(a1, a1) ** 0.5

    if norma == 0:
        return None, None

    lam = 1 / norma

    # Recuperamos los primeros dos vectores de rotacion
    r1 = lam * a1
    r2 = lam * a2

    # Ortonormalizamos r2 respecto de r1
    proyeccion = productoInterno(r2, r1)
    r2 = r2 - proyeccion * r1

    norma_r2 = productoInterno(r2, r2) ** 0.5

    if norma_r2 == 0:
        return None, None

    r2 = r2 / norma_r2

    # Calculamos r3 mediante el producto vectorial
    r3 = np.zeros(3)

    r3[0] = r1[1]*r2[2] - r1[2]*r2[1]
    r3[1] = r1[2]*r2[0] - r1[0]*r2[2]
    r3[2] = r1[0]*r2[1] - r1[1]*r2[0]

    # Recuperamos la traslacion
    t = lam * a3

    # Elegimos el signo para una profundidad positiva
    if t[2] < 0:
        r1 = -r1
        r2 = -r2
        t = -t

    # Construimos la matriz de rotacion
    R = np.zeros((3, 3))
    R[:, 0] = r1
    R[:, 1] = r2
    R[:, 2] = r3

    return R, t

# ===============================================
# EJERCICIOS 5 y 6 - APLICACIONES Y METODO POSIT
# ===============================================


def calcularMatrizK2D_Restricciones(A, alfas_iguales=False, gamma_cero=False):
    K = calcularMatrizK2D(A)

    if K is None:
        return None

    if alfas_iguales:
        alpha = (K[0, 0] + K[1, 1]) / 2
        K[0, 0] = alpha
        K[1, 1] = alpha

    if gamma_cero:
        K[0, 1] = 0

    return K


def transformarPuntos(imgPts, H_inv):
    """Recibe n puntos de imagen en píxeles (imgPts de tamaño n x 2) y la
    homografía inversa H_inv (3 x 3), que lleva la imagen al plano de la calle.
    Devuelve n posiciones (X, Y) en metros. En el ejercicio 5c convierte
    las marcas de cada fotograma en las trayectorias"""

    objPts = np.zeros((len(imgPts), 2))
    for i in range(len(imgPts)):
        p = np.array([imgPts[i, 0], imgPts[i, 1], 1.0])
        P = calcularAx(H_inv, p)
        objPts[i] = P[:2] / P[2]
    return objPts


def calcularVelocidades(objPts, tiempos):
    """Recibe las posiciones de una trayectoria en metros (objPts de tamaño n x 2)
    y sus n tiempos de captura en segundos, en orden creciente. En el ejercicio
    5c devuelve un vector con las n - 1 rapideces entre fotogramas consecutivos
    y un escalar con la rapidez media, ambos en km/h. Para la media divide la
    distancia total recorrida por la duración total."""

    dt = np.diff(tiempos)
    diferencias = np.diff(objPts, axis=0)
    distancias = np.sqrt(np.sum(diferencias**2, axis=1))
    return 3.6 * distancias / dt, 3.6 * np.sum(distancias) / (tiempos[-1] - tiempos[0])


def proyectar(M, puntos):
    """Recibe una matriz de proyección M de tamaño (3 x (d + 1)) y n puntos de
    dimensión d. Devuelve sus coordenadas de imagen en píxeles (n x 2) al
    dividir por la tercera coordenada homogénea, que debe ser distinta de cero.
    En el ejercicio 6 se usa en evaluarPose y para dibujar las reproyecciones"""
    homogeneos = np.hstack([puntos, np.ones((len(puntos), 1))])
    imagen = productoMatrices(M, homogeneos.T).T
    return imagen[:, :2] / imagen[:, 2:3]


def errorReproyeccion(observados, estimados):
    """Recibe las coordenadas observadas y estimadas de los mismos n puntos,
    ambas de tamaño n x 2. Devuelve un escalar en píxeles, la raíz del promedio
    de las distancias al cuadrado entre cada observación y su proyección
    evaluarPose usa ese error RMS para puntuar las poses del ejercicio 6"""

    return np.sqrt(np.mean(np.sum((observados - estimados)**2, axis=1)))


def estimarProyeccion3D(imgPts, objPts):
    """Recibe correspondencias (n,2)/(n,3); devuelve M usando DLT normalizado."""
    imagen, Ti = normalizarPuntos(imgPts)
    objeto, To = normalizarPuntos(objPts)
    Mn = resolverDLT3D(obtenerQ3d(imagen, objeto))
    return productoMatrices(productoMatrices(inversa(Ti), Mn), To)


def normalizarPuntos(puntos):
    """Recibe puntos (n,d); devuelve puntos centrados/escalados y T homogénea.
    La distancia media al origen se lleva a sqrt(d), normalización isotrópica"""

    dimension = puntos.shape[1]
    centro = np.mean(puntos, axis=0)
    centrados = puntos - centro
    distancia = np.mean(np.sqrt(np.sum(centrados**2, axis=1)))

    factor = np.sqrt(dimension) / distancia
    T = np.eye(dimension + 1)
    for j in range(dimension):
        T[j, j] = factor
        T[j, -1] = -factor * centro[j]
    return centrados * factor, T


def estimarHomografia(imgPts, objPts):
    """Recibe puntos imagen/plano (n,2); devuelve H plano→imagen normalizada"""

    imagen, Ti = normalizarPuntos(imgPts)
    objeto, To = normalizarPuntos(objPts)
    Hn = svd_completa(obtenerQ2d(imagen, objeto))[2][:, -1].reshape((3, 3))
    H = productoMatrices(productoMatrices(inversa(Ti), Hn), To)
    escala = H[2, 2] if abs(H[2, 2]) > 1e-15 else np.sqrt(np.sum(H**2))
    return H / escala


def calculoLambdaMu(I0, J0):
    """Recibe I0 y J0, dos vectores de tres componentes obtenidos con la
    pseudoinversa del plano. Devuelve los escalares lambda y mu que cumplen
    lambda·mu = -I0·J0 y lambda^2 - mu^2 = ||J0||^2 - ||I0||^2. En cada iteración
    del ejercicio 6, aplicarPOSIT prueba el par y su opuesto para recuperar
    las componentes de ambos vectores en la dirección normal al plano"""

    a = productoInterno(J0, J0) - productoInterno(I0, I0)
    b = -2 * productoInterno(I0, J0)
    modulo = np.sqrt(a*a + b*b)

    if a >= 0:
        lam = np.sqrt((modulo + a) / 2)
        mu = b / (2*lam) if lam > 0 else 0.0
    else:
        mu = np.sqrt((modulo - a) / 2)
        if b < 0:
            mu = -mu
        lam = b / (2*mu) if mu != 0 else 0.0
    return lam, mu


def calcularSalidaPOSIT(Is, Js, fx, m0, M0):
    """Construye una pose candidata para aplicarPOSIT. Recibe Is y Js, dos vectores
    ortogonales de tres componentes y de igual norma no nula, la focal fx,
    el punto de referencia M0 en el mundo (3,) y su imagen centrada m0 (2,)
    expresada en las unidades de fx. En el ejercicio 6 se usa focal unitaria
    con coordenadas de imagen normalizadas. Devuelve i, j, k (las filas de R),
    la profundidad Z0 de M0, la rotación R (3 x 3) y la traslación t"""

    ni = np.sqrt(productoInterno(Is, Is))
    nj = np.sqrt(productoInterno(Js, Js))

    i, j = Is / ni, Js / nj
    k = productoVectorial(i, j)
    Z0 = 2 * fx / (ni + nj)
    R = np.array([i, j, k])
    T = np.array([Z0*m0[0]/fx, Z0*m0[1]/fx, Z0])
    t = T - calcularAx(R, M0)
    return i, j, k, Z0, R, t


def evaluarPose(R, t, obj_vecs, img_vecs, K):
    """Recibe la rotación R (3 x 3), la traslación t, los puntos del mundo
    obj_vecs (n x 3), sus observaciones img_vecs (n x 2) y los intrínsecos
    K (3 x 3). Devuelve la cantidad de puntos con profundidad mayor que 1e-12
    y el error RMS en píxeles. En el ejercicio 6, aplicarPOSIT compara
    así sus candidatos y verifica la pose elegida"""

    camara = productoMatrices(R, obj_vecs.T).T + t
    validos = sum(1 for z in camara[:, 2] if z > 1e-12)
    if validos != len(obj_vecs):
        return validos, float('inf')
    M = productoMatrices(K, np.hstack([R, t.reshape((3, 1))]))
    return validos, errorReproyeccion(img_vecs, proyectar(M, obj_vecs))


def pseudoinversaPOSIT(A, tol=1e-10):
    U, Sigma, V = svd_reducida(A)

    A_mas = np.zeros((A.shape[1], A.shape[0]))

    for i in range(len(Sigma)):
        sigma = Sigma[i]

        if sigma > tol:
            for j in range(A.shape[1]):
                for k in range(A.shape[0]):
                    A_mas[j, k] += V[j, i] * U[k, i] / sigma

    return A_mas


def aplicarPOSIT(obj_vecs, img_vecs, K, MaxIt, atol):
    """Estima la pose de la cámara mediante el método POSIT.

    Parámetros:
        obj_vecs: puntos 3D, uno por fila.
        img_vecs: puntos 2D, uno por fila.
        K: matriz intrínseca de la cámara.
        MaxIt: máximo de iteraciones.
        atol: tolerancia para la mejora del RMS.

    Retorna:
        R: matriz de rotación.
        t: vector de traslación"""

    M0 = obj_vecs[0]
    N = len(obj_vecs)

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    x = img_vecs[:, 0] - cx
    y = (img_vecs[:, 1] - cy) * fx / fy

    m0 = np.array([x[0], y[0]])

    A = obj_vecs[1:, :] - M0

    # Calculamos la pseudoinversa.
    Aplus = pseudoinversaPOSIT(A)

    # Vector normal al plano Z = 0.
    n = np.array([0.0, 0.0, 1.0])

    eps = np.zeros(N)

    # Variables para almacenar la mejor pose.
    mejorR = None
    mejorT = None
    mejorRMS = float("inf")

    # RMS de la iteración anterior.
    rmsAnterior = None

    # Iteraciones POSIT.
    for it in range(MaxIt):

        bu = np.zeros(N - 1)
        bv = np.zeros(N - 1)

        for p in range(1, N):
            bu[p - 1] = x[p] * (1 + eps[p]) - x[0]
            bv[p - 1] = y[p] * (1 + eps[p]) - y[0]

        # Resolvemos los sistemas con pseudoinversa.
        I0 = productoMatrices(
            Aplus, bu.reshape(N - 1, 1)
        )[:, 0]

        J0 = productoMatrices(
            Aplus, bv.reshape(N - 1, 1)
        )[:, 0]

        lam, mu = calculoLambdaMu(I0, J0)

        poseR = None
        poseT = None
        poseK = None
        poseZ0 = None
        rmsIter = float("inf")

        # Evaluamos las dos soluciones coplanares.
        for signo in [1, -1]:

            Is = I0 + signo * lam * n
            Js = J0 + signo * mu * n

            i, j, k, Z0, R, t = calcularSalidaPOSIT(
                Is, Js, fx, m0, M0
            )

            validos, rms = evaluarPose(
                R, t, obj_vecs, img_vecs, K
            )

            if validos == N and rms < rmsIter:
                rmsIter = rms
                poseR = R
                poseT = t
                poseK = k
                poseZ0 = Z0

        if poseR is None:
            break

        if rmsIter < mejorRMS:
            mejorRMS = rmsIter
            mejorR = poseR
            mejorT = poseT

        # Verificamos la convergencia del RMS
        if rmsAnterior is not None:
            if abs(rmsAnterior - rmsIter) < atol:
                break

        rmsAnterior = rmsIter

        # Actualizamos la corrección de perspectiva
        for p in range(1, N):
            ap = A[p - 1]
            eps[p] = productoInterno(ap, poseK) / poseZ0

    return mejorR, mejorT
