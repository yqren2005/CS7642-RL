#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import block_diag
from cvxopt import matrix, solvers
solvers.options['glpk'] = {'LPX_K_MSGLEV': 0, 'msg_lev': "GLP_MSG_OFF"}
solvers.options['show_progress'] = False

get_ipython().run_line_magic('matplotlib', 'inline')


# ### Soccer Env

# In[2]:


W = 0
S = 1
E = 2
N = 3
STICK = 4


class Soccer():

    def __init__(self):
        self.s1 = None
        self.s2 = None
        self.b = None
        self.done = None
        self.g1 = [0, 4]
        self.g2 = [3, 7]

    def reset(self):
        self.s1 = 2
        self.s2 = 1
        self.b = 1
        self.done = 0
        return self.s1, self.s2, self.b, self.done

    def move(self, s, a):
        row, col = s // 4, s % 4
        if a == W:
            col = max(col - 1, 0)
        elif a == S:
            row = min(row + 1, 1)
        elif a == E:
            col = min(col + 1, 3)
        elif a == N:
            row = max(row - 1, 0)
        return row * 4 + col

    def step(self, a1, a2):
        draw = np.random.randint(2)

        if draw == 0:
            # A first
            s1_next = self.move(self.s1, a1)
            if s1_next != self.s2:
                self.s1 = s1_next
            # Then B
            s2_next = self.move(self.s2, a2)
            if s2_next != self.s1:
                self.s2 = s2_next
            else:
                if self.b == 1:
                    self.b = 0

        if draw == 1:
            # B first
            s2_next = self.move(self.s2, a2)
            if s2_next != self.s1:
                self.s2 = s2_next
            # Then A
            s1_next = self.move(self.s1, a1)
            if s1_next != self.s2:
                self.s1 = s1_next
            else:
                if self.b == 0:
                    self.b = 1

        r1, r2 = 0, 0
        if (self.s1 in self.g1 and self.b == 0) or (self.s2 in self.g1 and self.b == 1):
            r1 += 100
            r2 -= 100
            self.done = 1
        if (self.s1 in self.g2 and self.b == 0) or (self.s2 in self.g2 and self.b == 1):
            r1 -= 100
            r2 += 100
            self.done = 1

        return self.s1, self.s2, self.b, r1, r2, self.done


# In[3]:


def plot_fig(fig_name, data):
    plt.rcParams['xtick.top'] = True
    plt.rcParams['ytick.right'] = True
    plt.title(fig_name)
    plt.ylim(0, 0.5)
    plt.yticks(np.arange(0, 0.51, 0.05))
    plt.xticks(np.arange(0, 1000001, 100000))
    plt.xlabel('Simulation Iteration')
    plt.ylabel('Q-value Difference')
    plt.ticklabel_format(style='sci', axis='x', scilimits=(5,5))
    plt.plot(data)


# ### Foe Q

# In[4]:


def sol_maxmin(Q):
    G = np.concatenate((-Q, -np.eye(5)), axis=0)
    G = np.concatenate((np.array([1,1,1,1,1,0,0,0,0,0]).reshape(-1,1), G), axis=1)
    G = matrix(G)
    C = matrix([-1.,0,0,0,0,0])
    H = matrix(np.zeros(10))
    A = matrix(np.array([0,1.,1.,1.,1.,1.]).reshape(1,-1))
    B = matrix([1.])

    sol = solvers.lp(C, G, H, A, B, solver='glpk')
    return sol


# In[5]:


def foe_q(iterations):
    np.random.seed(1)

    alpha = 0.4
    alpha_min = 0.001
    alpha_decay = 0.9999955
    gamma = 0.9

    env = Soccer()
    s1, s2, b, done = env.reset()
    Q1 = np.ones((8, 8, 2, 5, 5))
    Q2 = np.ones((8, 8, 2, 5, 5))
    q_diffs = []
    count = 0

    for i in range(iterations):
        prevq = Q1[2, 1, 1, 1, 4]
        a1 = np.random.randint(5)
        a2 = np.random.randint(5)

        s1_next, s2_next, b_next, r1, r2, done = env.step(a1, a2)

        sol1 = sol_maxmin(Q1[s1_next, s2_next, b_next].T)
        sol2 = sol_maxmin(Q2[s1_next, s2_next, b_next])

        if sol1['x'] != None and sol2['x'] != None:
            V1 = sol1['x'][0]
            V2 = sol2['x'][0]
            if i % 100000 == 0: print(i, V1, V2)

            # Q(s,a) = (1-alpha)Q(s,a)+alpha[(1-gamma)R+gammaV(s')]
            Q1[s1, s2, b, a1, a2] = (1 - alpha) * Q1[s1, s2, b, a1, a2] + alpha * ((1 - gamma) * r1 + gamma * V1)
            Q2[s1, s2, b, a1, a2] = (1 - alpha) * Q2[s1, s2, b, a1, a2] + alpha * ((1 - gamma) * r2 + gamma * V2)

        else:
            count += 1

        currq = Q1[2, 1, 1, 1, 4]
        q_diffs.append(abs(currq - prevq))

        if done:
            s1, s2, b, done = env.reset()
        else:
            s1, s2, b = s1_next, s2_next, b_next

        alpha *= alpha_decay
        alpha = max(alpha_min, alpha)

    print('Error count:', count)
    return q_diffs, Q1, Q2


# In[6]:


get_ipython().run_line_magic('time', 'q_diffs, Q1, Q2 = foe_q(1000000)')


# In[7]:


plot_fig('Foe-Q', q_diffs)


# In[8]:


print(Q1[2,1,1])
print(Q2[2,1,1])


# ### CE Q

# In[9]:


def sol_uce(Q1, Q2):
    n = Q1.shape[0]
    C = matrix(-(Q1.T + Q2.T).reshape(n*n))
    q1 = Q1.T
    q2 = Q2

    G1 = np.delete(q1[0] - q1, 0, axis=0)
    for i in range(1,n):
        tmp = np.delete(q1[i] - q1, i, axis=0)
        G1 = block_diag(G1, tmp)

    G2 = np.zeros((n*(n-1), n*n))
    cx, cy = 0, 0
    for i in range(n):
        tmp = np.delete(q2[i] - q2, i, axis=0)
        for j in range(n):
            G2[cx:cx+n-1, cy+n*j] = tmp[:,j]
        cx += n-1
        cy += 1

    G3 = np.eye(n*n)
    G = matrix(-np.concatenate((G1, G2, G3), axis=0))

    H = matrix(np.zeros(G.size[0]))
    A = matrix(np.ones(G.size[1]).reshape(1,-1))
    B = matrix([1.])

    sol = solvers.lp(C, G, H, A, B)
    return sol


# In[10]:


def ce_q(iterations):
    np.random.seed(1)

    alpha = 0.6
    alpha_min = 0.001
    alpha_decay = 0.9999955
    gamma = 0.9

    env = Soccer()
    s1, s2, b, done = env.reset()
    Q1 = np.ones((8, 8, 2, 5, 5))
    Q2 = np.ones((8, 8, 2, 5, 5))
    q_diffs = []
    count = 0

    for i in range(iterations):
        prevq = Q1[2, 1, 1, 1, 4]
        a1 = np.random.randint(5)
        a2 = np.random.randint(5)

        s1_next, s2_next, b_next, r1, r2, done = env.step(a1, a2)

        sol = sol_uce(Q1[s1_next, s2_next, b_next], Q2[s1_next, s2_next, b_next])

        if sol['x'] != None:
            prob = np.array(sol['x'])
            prob = np.abs(prob) / np.sum(np.abs(prob))

            V1 = np.sum(Q1[s1_next, s2_next, b_next] * prob.reshape(5,5))
            V2 = np.sum(Q2[s1_next, s2_next, b_next] * prob.reshape(5,5))
            if i % 100000 == 0: print(i, V1, V2)

            # Q(s,a) = (1-alpha)Q(s,a)+alpha[(1-gamma)R+gammaV(s')]
            Q1[s1, s2, b, a1, a2] = (1 - alpha) * Q1[s1, s2, b, a1, a2] + alpha * ((1 - gamma) * r1 + gamma * V1)
            Q2[s1, s2, b, a1, a2] = (1 - alpha) * Q2[s1, s2, b, a1, a2] + alpha * ((1 - gamma) * r2 + gamma * V2)

        else:
            count += 1

        currq = Q1[2, 1, 1, 1, 4]
        q_diffs.append(abs(currq - prevq))

        if done:
            s1, s2, b, done = env.reset()
        else:
            s1, s2, b = s1_next, s2_next, b_next

        alpha *= alpha_decay
        alpha = max(alpha_min, alpha)

    print('Error count:', count)
    return q_diffs, Q1, Q2


# In[11]:


get_ipython().run_line_magic('time', 'q_diffs, Q1, Q2 = ce_q(1000000)')


# In[12]:


plot_fig('Correlated-Q', q_diffs)


# In[14]:


print(Q1[2,1,1])
print(Q2[2,1,1])


# In[ ]:




