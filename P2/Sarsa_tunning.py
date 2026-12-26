#!/usr/bin/env python
# coding: utf-8

# In[1]:


import gym
import random
import numpy as np
import pandas as pd
from collections import deque
import matplotlib.pyplot as plt

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.activations import relu, linear

get_ipython().run_line_magic('matplotlib', 'inline')


# In[2]:


import tensorflow as tf
tf.compat.v1.disable_eager_execution()


# In[3]:


env = gym.make('LunarLander-v2')
env.seed(123)
np.random.seed(123)
random.seed(123)

NUM_STATES = env.observation_space.shape[0]
NUM_ACTIONS = env.action_space.n


# In[4]:


def build_model(lr):
    model = Sequential()
    model.add(Dense(256, input_dim=NUM_STATES, activation=relu))
    model.add(Dense(256, activation=relu))
    model.add(Dense(NUM_ACTIONS, activation=linear))
    model.compile(loss='mse', optimizer=Adam(learning_rate=lr))
    return model


# In[5]:


def get_action(model, s, epsilon):
    draw = np.random.uniform()
    if draw < epsilon:
        a = np.random.randint(NUM_ACTIONS)
    else:
        pred = model.predict(s)
        a = np.argmax(pred[0])
    return a


# In[6]:


def train(episodes, epsilon=1.0, decay=0.995, eps_min=0.1, batch_size=32, gamma=0.99, lr=0.0002, verbose=False):
    model = build_model(lr)
    memory = deque(maxlen=100000)
    rewards = []
    
    for e in range(episodes):
        s = env.reset().reshape(1, -1)
        reward = 0
        a = get_action(model, s, epsilon)

        for _ in range(1000):
            s_next, r, done, _ = env.step(a)
            s_next = s_next.reshape(1, -1)
            reward += r
            memory.append([s, a, r, s_next, done])
            s = s_next
            a = get_action(model, s, epsilon)
            
            if len(memory) >= batch_size:
                batch = np.array(random.sample(memory, batch_size))
                batch_s, batch_a, batch_r, batch_s_next, batch_done = batch.T
                batch_s = np.vstack(batch_s).reshape(-1, NUM_STATES)
                batch_s_next = np.vstack(batch_s_next).reshape(-1, NUM_STATES)
                
                preds = model.predict_on_batch(batch_s)
                new_preds = model.predict_on_batch(batch_s_next)

                batch_draw = np.random.uniform(size=batch_size)
                max_a = np.argmax(new_preds, axis=1)
                rand_a = np.random.randint(NUM_ACTIONS, size=batch_size)
                batch_a_next = np.choose(batch_draw > epsilon, [rand_a, max_a])
                
                rows = np.array(range(batch_size))
                targets = batch_r + gamma * new_preds[rows, batch_a_next] * (1 - batch_done)                
                preds[rows, batch_a.astype(int)] = targets
                model.fit(batch_s, preds, batch_size=32, verbose=0)
                
                epsilon = max(epsilon*decay, eps_min)
            if done: break
        
        rewards.append(reward)

        if (e+1) % 20 == 0 and verbose:
            print(list(np.round(rewards[-20:], 2)))
            print("Episode: {}/{}, average reward over last 100 episodes: {:.2f}".format(e+1, episodes, np.mean(rewards[-100:])))
        
    return model, rewards


# In[7]:


eps_mins = [0.1, 0.3, 0.5]
decays = [0.9, 0.95, 0.99]
lrs = [0.0001, 0.0005, 0.001]

def tunning(episodes):
    eps_results = []
    decay_results = []
    lr_results = []
    for i in range(3):
        _, rewards_eps = train(episodes, eps_min=eps_mins[i])
        _, rewards_decay = train(episodes, decay=decays[i])
        _, rewards_lr = train(episodes, lr=lrs[i])
        eps_results.append(rewards_eps)
        decay_results.append(rewards_decay)
        lr_results.append(rewards_lr)
    return eps_results, decay_results, lr_results


# In[8]:


eps_results, decay_results, lr_results = tunning(1000)


# In[9]:


plt.figure(figsize=(16, 6))
plt.title('Epsilon_min effect')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.plot(eps_results[0], label='0.1')
plt.plot(eps_results[1], label='0.3')
plt.plot(eps_results[2], label='0.5')
plt.legend()


# In[10]:


plt.figure(figsize=(16, 6))
plt.title('Decay rate effect')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.plot(decay_results[0], label='0.9')
plt.plot(decay_results[1], label='0.95')
plt.plot(decay_results[2], label='0.99')
plt.legend()


# In[11]:


plt.figure(figsize=(16, 6))
plt.title('Learning rate effect')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.plot(lr_results[0], label='0.0001')
plt.plot(lr_results[1], label='0.0005')
plt.plot(lr_results[2], label='0.001')
plt.legend()


# In[15]:


dcy_0 = pd.Series(decay_results[0]).rolling(window=50).mean()
dcy_1 = pd.Series(decay_results[1]).rolling(window=50).mean()
dcy_2 = pd.Series(decay_results[2]).rolling(window=50).mean()

plt.figure(figsize=(16, 6))
plt.title('Decay rate moving avg over 50 episodes')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.plot(dcy_0, label='0.9')
plt.plot(dcy_1, label='0.95')
plt.plot(dcy_2, label='0.99')
plt.axhline(y=200, color='r', linestyle='-')
plt.legend()


# In[17]:


lr_0 = pd.Series(lr_results[0]).rolling(window=50).mean()
lr_1 = pd.Series(lr_results[1]).rolling(window=50).mean()
lr_2 = pd.Series(lr_results[2]).rolling(window=50).mean()

plt.figure(figsize=(16, 6))
plt.title('Learning rate moving avg over 50 episodes')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.plot(lr_0, label='0.0001')
plt.plot(lr_1, label='0.0005')
plt.plot(lr_2, label='0.001')
plt.axhline(y=200, color='r', linestyle='-')
plt.legend()


# In[20]:


eps_0 = pd.Series(eps_results[0]).rolling(window=50).mean()
eps_1 = pd.Series(eps_results[1]).rolling(window=50).mean()
eps_2 = pd.Series(eps_results[2]).rolling(window=50).mean()

plt.figure(figsize=(16, 6))
plt.title('Epsilon_min moving avg over 50 episodes')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.plot(eps_0, label='0.1')
plt.plot(eps_1, label='0.3')
plt.plot(eps_2, label='0.5')
plt.axhline(y=200, color='r', linestyle='-')
plt.legend()


# In[ ]:




