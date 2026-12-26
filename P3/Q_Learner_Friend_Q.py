#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt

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


# ### Q Learning

# In[4]:


def get_action(Q, s1, s2, b, epsilon):
    draw = np.random.uniform()
    if draw < epsilon:
        a = np.random.randint(5)
    else:
        a = np.argmax(Q[s1, s2, b])
    return a


# In[5]:


def q_learner(iterations):
    np.random.seed(1)
    epsilon = .4
    epsilon_min = 0.001
    epsilon_decay = 0.9999955
    alpha = 1.0
    alpha_min = 0.001
    alpha_decay = 0.9999955
    gamma = 0.9

    env = Soccer()
    s1, s2, b, done = env.reset()
    Q1 = np.zeros((8, 8, 2, 5))
    Q2 = np.zeros((8, 8, 2, 5))
    q_diffs = []

    for _ in range(iterations):
        prevq = Q1[2, 1, 1, 1]

        a1 = get_action(Q1, s1, s2, b, epsilon)
        a2 = get_action(Q2, s1, s2, b, epsilon)
        s1_next, s2_next, b_next, r1, r2, done = env.step(a1, a2)

        # Q(s,a) = (1-alpha)Q(s,a)+alpha[(1-gamma)R+gammaV(s')]
        Q1[s1, s2, b, a1] = (1 - alpha) * Q1[s1, s2, b, a1] + alpha * ((1 - gamma) * r1 + gamma * np.max(Q1[s1_next, s2_next, b_next]))
        Q2[s1, s2, b, a2] = (1 - alpha) * Q2[s1, s2, b, a2] + alpha * ((1 - gamma) * r2 + gamma * np.max(Q2[s1_next, s2_next, b_next]))

        currq = Q1[2, 1, 1, 1]
        q_diffs.append(abs(currq - prevq))

        if done:
            s1, s2, b, done = env.reset()
        else:
            s1, s2, b = s1_next, s2_next, b_next

        epsilon *= epsilon_decay
        epsilon = max(epsilon_min, epsilon)
        alpha *= alpha_decay
        alpha = max(alpha_min, alpha)

    return q_diffs, Q1, Q2


# In[6]:


q_diffs, Q1, Q2 = q_learner(1000000)


# In[7]:


plot_fig('Q-learner', q_diffs)


# ### Friend Q

# In[8]:


def get_actions(Q1, Q2, s1, s2, b, epsilon):
    d1, d2 = np.random.uniform(size=2)
    if d1 < epsilon:
        a1 = np.random.randint(5)
    else:
        pos = np.argmax(Q1[s1, s2, b])
        x, y = pos//5, pos%5
        a1 = x

    if d2 < epsilon:
        a2 = np.random.randint(5)
    else:
        pos = np.argmax(Q2[s1, s2, b])
        x, y = pos//5, pos%5
        a2 = y
    return a1, a2


# In[9]:


def friend_q(iterations):
    np.random.seed(1)
    epsilon = 1.0
    epsilon_min = 0.001
    epsilon_decay = 0.9999955
    alpha_min = 0.00005
    gamma = 0.9

    env = Soccer()
    s1, s2, b, done = env.reset()
    Q1 = np.zeros((8, 8, 2, 5, 5))
    Q2 = np.zeros((8, 8, 2, 5, 5))
    q_diffs = []

    for i in range(iterations):
        prevq = Q1[2, 1, 1, 1, 4]
        a1, a2 = get_actions(Q1, Q2, s1, s2, b, epsilon)
        s1_next, s2_next, b_next, r1, r2, done = env.step(a1, a2)

        alpha = alpha_min * iterations / (alpha_min * iterations + i)
        # Q(s,a) = (1-alpha)Q(s,a)+alpha[(1-gamma)R+gammaV(s')]
        Q1[s1, s2, b, a1, a2] = (1 - alpha) * Q1[s1, s2, b, a1, a2] + alpha * ((1 - gamma) * r1 + gamma * np.max(Q1[s1_next, s2_next, b_next]))
        Q2[s1, s2, b, a1, a2] = (1 - alpha) * Q2[s1, s2, b, a1, a2] + alpha * ((1 - gamma) * r2 + gamma * np.max(Q2[s1_next, s2_next, b_next]))

        currq = Q1[2, 1, 1, 1, 4]
        q_diffs.append(abs(currq - prevq))

        if done:
            s1, s2, b, done = env.reset()
        else:
            s1, s2, b = s1_next, s2_next, b_next

        epsilon *= epsilon_decay
        epsilon = max(epsilon_min, epsilon)

    return q_diffs, Q1, Q2


# In[10]:


q_diffs, Q1, Q2 = friend_q(1000000)


# In[11]:


plot_fig('Friend-Q', q_diffs)


# In[12]:


print(Q1[2,1,1])


# In[13]:


print(Q2[2,1,1])


# In[ ]:




