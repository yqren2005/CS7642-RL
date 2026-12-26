import mdptoolbox
import numpy as np
import pandas as pd

def expected_values(isBadSide):
    # get the good indicies
    good_indicies = []
    for i, isBad in enumerate(isBadSide):
        if not isBad:
            good_indicies.append(i + 1)
    print(good_indicies)

    N = len(isBadSide)
    max_states_n = 3 * N + 2

    T = np.zeros((2, max_states_n, max_states_n))

    T_roll = np.zeros((max_states_n, max_states_n))
    T_quit = np.zeros((max_states_n, max_states_n))

    R = np.zeros((2, max_states_n, max_states_n))

    R_roll = np.zeros((max_states_n, max_states_n))
    R_quit = np.zeros((max_states_n, max_states_n))

    possible_rows = [0] + good_indicies
    print(possible_rows)

    # build T and R matricies
    for row in range(0, max_states_n):
        # row vector
        T_roll_row = np.zeros(max_states_n)
        R_roll_row = np.zeros(max_states_n)

        if row in possible_rows:
            terminal_p = 1
            for idx in good_indicies:
                col = idx + row
                if col < max_states_n - 1:
                    T_roll_row[col] = 1 / N
                    terminal_p = terminal_p - (1 / N)

                    R_roll_row[col] = idx

                    if col not in possible_rows:
                        possible_rows.append(col)
            T_roll_row[max_states_n - 1] = terminal_p
            R_roll_row[max_states_n - 1] = -row
        else:
            T_roll_row[max_states_n - 1] = 1.0

        T_roll[row] = T_roll_row
        R_roll[row] = R_roll_row

        T_quit_row = np.zeros(max_states_n)
        T_quit_row[max_states_n - 1] = 1.0
        T_quit[row] = T_quit_row

    # print(R_roll)
    print(pd.DataFrame(R_roll))
    T[0] = T_roll
    T[1] = T_quit
    R[0] = R_roll
    R[1] = R_quit

    vi = mdptoolbox.mdp.ValueIteration(T, R, 1.0)
    vi.run()

    optimal_policy = vi.policy
    expected_values = vi.V

    print(optimal_policy)
    print(expected_values)


expected_values([1,1,1,1,0,0,0,0,1,0,1,0,1,1,0,1,0,0,0,1,0])

# expected_values([0,1,0,1,1,1,0,0,1,1,1,0,1,0,1,0,0,0,1,0,0,0])