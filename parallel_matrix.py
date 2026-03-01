import numpy as np
import multiprocessing as mp
import time

def multiply_row(args):
    row, B = args
    return np.dot(row, B)

def parallel_matrix_multiplication(A, B):
    pool = mp.Pool(mp.cpu_count())
    result = pool.map(multiply_row, [(row, B) for row in A])
    pool.close()
    pool.join()
    return np.array(result)

if __name__ == "__main__":
    size = 500 

    A = np.random.rand(size, size)
    B = np.random.rand(size, size)

    # SERIAL
    start = time.time()
    result_serial = np.dot(A, B)
    end = time.time()
    print("Serial Time:", end - start)

    # PARALLEL
    start = time.time()
    result_parallel = parallel_matrix_multiplication(A, B)
    end = time.time()
    print("Parallel Time:", end - start)