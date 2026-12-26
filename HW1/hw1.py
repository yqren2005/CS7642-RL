import numpy as np
# import mdptoolbox
import copy


def valueIteration(mask):

    N = len(mask)
    dice = range(1, N+1)
    good_sides = [dice[i] for i in range(N) if mask[i]==0]

    dim = N * 3 + 2
    T = np.zeros((2, dim, dim))
    T[0][:, -1] = 1
    T[1][:, -1] = 1
    R = np.zeros((2, dim, dim))

    possible = [0] + good_sides
    possible_rows = set()
    for i in possible:
        for j in possible:
            for k in possible:
                possible_rows.add(i + j + k)
    # print(possible_rows)

    for row in possible_rows:
        for col in good_sides:
            if row + col < dim - 1:
                T[0][row][row+col] = 1/N
                R[0][row][row+col] = col

        T[0][row][-1] = 1 - np.sum(T[0][row][:-1])
        R[0][row][-1] = -row

    # print(pd.DataFrame(T[0]))
    # print(pd.DataFrame(R[0]))

    # vi = mdptoolbox.mdp.ValueIteration(T, R, 1.0)
    # vi.run()

    # V = vi.V
    # P = vi.policy
    # return V, P

    V = np.zeros(dim)
    P = np.zeros(dim, dtype=int)
    epsilon = 10e-4
    count = 0

    while True:
        count += 1
        V_prev = copy.deepcopy(V)
        for s in possible_rows:
            v0 = 0
            v1 = 0
            for s_prim in range(dim):
                v0 += T[0][s][s_prim] * (R[0][s][s_prim] + V_prev[s_prim])
                v1 += T[1][s][s_prim] * (R[1][s][s_prim] + V_prev[s_prim])
            V[s] = np.max([v0, v1])
            P[s] = np.argmax([v0, v1])

        if np.max(np.abs(V - V_prev)) < epsilon:
            print('count =', count)
            return V, P


if __name__ == "__main__":

    # mask = [0,1,1,1,1,1,1,0]
    # mask = [0,1,1,0,0,1,0,1,0,1,0,1,0,1,1,0,0,0]
    # mask = [0,1,1,0]
    # mask = [0,0,0,0,1,0,0,0,1,1,1,1,0,1,1,1,1,0]
    # mask = [0,1,0,0,0,1,0,1,0,0,1,0,0]
    # mask = [0,0,0,1]
    # mask = [0,1,1,1,0,0,0,1,0] #3.5966
    # mask = [0,1,1,0,1,0,1,1,1,1,0,1,0,0,0,1,1,1,1,1,1,1,0,0,0,1]
    # mask = [0,0,1,1,0,1,1]
    mask = [0,1,0,1,0,1,0,0,0,1,1,0,0,0,0,0,0,1,1,0,0,1,1,1,0,1]
    V, P = valueIteration(mask)
    print(V[0])
    print(P)