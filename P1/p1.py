import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


NUM_SETS = 100
NUM_SEQS = 10
STATES = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
TERMINALS = [STATES.index('A'), STATES.index('G')]
START = STATES.index('D')
SEED = 99


I = np.identity(5)
Q = np.array([[0, 0.5, 0, 0, 0],
              [0.5, 0, 0.5, 0, 0],
              [0, 0.5, 0, 0.5, 0],
              [0, 0, 0.5, 0, 0.5],
              [0, 0, 0, 0.5, 0]])
H = np.array([0, 0, 0, 0, 0.5]).reshape(5, 1)
ACTUAL = np.dot(np.linalg.inv(I - Q), H).flatten()


def datagen():
    np.random.seed(SEED)
    data = [[None for j in range(NUM_SEQS)] for i in range(NUM_SETS)]
    for i in range(NUM_SETS):
        for j in range(NUM_SEQS):
            position = START
            seq = [position]
            while position not in TERMINALS:
                position += np.random.choice([-1, 1])
                seq.append(position)
            data[i][j] = seq
    return data


def experiment1(data, lr=0.01, epsilon=0.001):
    rmses = {}
    for lmda in [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
        for i in range(NUM_SETS):
            W = np.zeros(5)
            while True:
                dw = np.zeros(5)
                for j in range(NUM_SEQS):
                    e = np.zeros(5)
                    seq = data[i][j]
                    for t in range(len(seq)-1):
                        # index moves 1 left for non terminal states
                        state_idx = seq[t] - 1
                        x = np.zeros(5)
                        x[state_idx] = 1
                        p = W[state_idx]
                        e = x + lmda * e

                        if seq[t+1] == TERMINALS[0]:
                            p_next = 0
                        elif seq[t+1] == TERMINALS[1]:
                            p_next = 1
                        else:
                            p_next = W[seq[t+1] - 1]
                        dw += lr * (p_next - p) * e
                # update w after every set
                W += dw
                if np.sum(np.abs(dw)) < epsilon:
                    break

            rmses[lmda] = rmses.get(lmda, 0) + np.sqrt(np.mean((W - ACTUAL)**2))
        rmses[lmda] /= NUM_SETS

    # plot F3
    lists = sorted(rmses.items()) # sorted by key, return a list of tuples
    x, y = zip(*lists) # unpack a list of pairs into two tuples

    plt.xlabel('Lambda')
    plt.ylabel('Error')
    plt.title('Figure 3')
    plt.xticks([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    plt.annotate('Widrow-Hoff', (0.75, 0.178), size=12, c='steelblue')
    plt.plot(x, y, marker='o')
    plt.savefig('F3.png')
    plt.close()


def experiment2(data):
    rmses = {}
    for lmda in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        rmses[lmda] = {}
        for lr in [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
            for i in range(NUM_SETS):
                W = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
                for j in range(NUM_SEQS):
                    # w diff per seq
                    dw = np.zeros(5)
                    # e per seq
                    e = np.zeros(5)
                    seq = data[i][j]
                    for t in range(len(seq)-1):
                        state_idx = seq[t] - 1
                        x = np.zeros(5)
                        x[state_idx] = 1
                        p = W[state_idx]
                        e = x + lmda * e

                        if seq[t+1] == TERMINALS[0]:
                            p_next = 0
                        elif seq[t+1] == TERMINALS[1]:
                            p_next = 1
                        else:
                            p_next = W[seq[t+1] - 1]
                        dw += lr * (p_next - p) * e
                    # update w after every seq
                    W += dw

                rmses[lmda][lr] = rmses[lmda].get(lr, 0) + np.sqrt(np.mean((W - ACTUAL)**2))
            rmses[lmda][lr] /= NUM_SETS

    # plot F4
    tmp = []
    for lmda in [0, 0.3, 0.8, 1]:
        lists = sorted(rmses[lmda].items()) # sorted by key, return a list of tuples
        x, y = zip(*lists) # unpack a list of pairs into two tuples
        tmp.append((x, y))

    plt.xlabel('Alpha')
    plt.ylabel('Error')
    plt.title('Figure 4')
    plt.ylim([0, 0.8])
    plt.yticks(np.arange(0.1, 0.8, 0.1))
    plt.annotate('Widrow-Hoff', (0.3, 0.75), c='darkred', size=12)
    plt.plot(tmp[0][0], tmp[0][1], marker='o', label='Lambda=0')
    plt.plot(tmp[1][0], tmp[1][1], marker='o', label='Lambda=0.3')
    plt.plot(tmp[2][0], tmp[2][1], marker='o', label='Lambda=0.8')
    plt.plot(tmp[3][0], tmp[3][1], marker='o', label='Lambda=1')
    plt.legend()
    plt.savefig('F4.png')
    plt.close()

    # plot F5
    lmda_minError = pd.DataFrame(rmses).min()
    plt.xlabel('Lambda')
    plt.ylabel('Error using best alpha')
    plt.title('Figure 5')
    plt.annotate('Widrow-Hoff', (0.75, 0.176), size=12, c='steelblue')
    plt.plot(lmda_minError, marker='o')
    plt.savefig('F5.png')
    plt.close()


if __name__ == "__main__":
    data = datagen()
    experiment1(data)
    experiment2(data)
