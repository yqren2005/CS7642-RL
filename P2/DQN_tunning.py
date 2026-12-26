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


def train_c(episodes, epsilon=1.0, decay=0.99, eps_min=0.1, batch_size=32, gamma=0.99, lr=0.0001, c=2, verbose=False):
    model = build_model(lr)
    target_model = build_model(lr)
    memory = deque(maxlen=100000)
    rewards = []
    
    for e in range(episodes):
        if e % c == 0:
            target_model.set_weights(model.get_weights())
        s = env.reset().reshape(1, -1)
        reward = 0

        for _ in range(1000):
            a = get_action(model, s, epsilon)
            s_next, r, done, _ = env.step(a)
            s_next = s_next.reshape(1, -1)
            reward += r
            memory.append([s, a, r, s_next, done])
            s = s_next
            
            if len(memory) >= batch_size:
                batch = np.array(random.sample(memory, batch_size))
                batch_s, batch_a, batch_r, batch_s_next, batch_done = batch.T
                batch_s = np.vstack(batch_s).reshape(-1, NUM_STATES)
                batch_s_next = np.vstack(batch_s_next).reshape(-1, NUM_STATES)

                preds = model.predict_on_batch(batch_s)
                new_preds = target_model.predict_on_batch(batch_s_next)
                targets = batch_r + gamma * np.max(new_preds, axis=1) * (1 - batch_done)

                rows = np.array(range(batch_size))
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


C = [10, 50, 100]

c_results = []
for c in C:
    _, rewards_c = train_c(1000, c=c)
    c_results.append(rewards_c)


# In[8]:


plt.figure(figsize=(16, 6))
plt.title('C_steps effect')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.plot(c_results[0], label='10')
plt.plot(c_results[1], label='50')
plt.plot(c_results[2], label='100')
plt.legend()


# In[13]:


c_0 = pd.Series(c_results[0]).rolling(window=50).mean()
c_1 = pd.Series(c_results[1]).rolling(window=50).mean()
c_2 = pd.Series(c_results[2]).rolling(window=50).mean()

plt.figure(figsize=(16, 6))
plt.title('C_steps moving avg over 50 episodes')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.plot(c_0, label='10')
plt.plot(c_1, label='50')
plt.plot(c_2, label='100')
plt.axhline(y=200, color='r', linestyle='-')
plt.legend()


# In[7]:


def train_t(episodes, epsilon=1.0, decay=0.99, eps_min=0.1, batch_size=32, gamma=0.99, lr=0.0001, tau=1, verbose=False):
    model = build_model(lr)
    target_model = build_model(lr)
    target_model.set_weights(model.get_weights())
    memory = deque(maxlen=100000)
    rewards = []
    
    for e in range(episodes):
        s = env.reset().reshape(1, -1)
        reward = 0

        for _ in range(1000):
            a = get_action(model, s, epsilon)
            s_next, r, done, _ = env.step(a)
            s_next = s_next.reshape(1, -1)
            reward += r
            memory.append([s, a, r, s_next, done])
            s = s_next
            
            if len(memory) >= batch_size:
                batch = np.array(random.sample(memory, batch_size))
                batch_s, batch_a, batch_r, batch_s_next, batch_done = batch.T
                batch_s = np.vstack(batch_s).reshape(-1, NUM_STATES)
                batch_s_next = np.vstack(batch_s_next).reshape(-1, NUM_STATES)

                preds = model.predict_on_batch(batch_s)
                new_preds = target_model.predict_on_batch(batch_s_next)
                targets = batch_r + gamma * np.max(new_preds, axis=1) * (1 - batch_done)

                rows = np.array(range(batch_size))
                preds[rows, batch_a.astype(int)] = targets
                model.fit(batch_s, preds, batch_size=32, verbose=0)
                
                m1 = model.get_weights()
                m2 = target_model.get_weights()
                new_w = np.array(m1) * tau + np.array(m2) * (1 - tau)
                target_model.set_weights(new_w)

                epsilon = max(epsilon*decay, eps_min)
            if done: break
        
        rewards.append(reward)

        if (e+1) % 20 == 0 and verbose:
            print(list(np.round(rewards[-20:], 2)))
            print("Episode: {}/{}, average reward over last 100 episodes: {:.2f}".format(e+1, episodes, np.mean(rewards[-100:])))
        
    return model, rewards


# In[8]:


T = [0.01, 0.02, 0.1]

t_results = []
for t in T:
    _, rewards_t = train_t(1000, tau=t)
    t_results.append(rewards_t)


# In[9]:


plt.figure(figsize=(16, 6))
plt.title('Tau effect')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.plot(t_results[0], label='0.01')
plt.plot(t_results[1], label='0.02')
plt.plot(t_results[2], label='0.1')
plt.legend()


# In[10]:


t_0 = pd.Series(t_results[0]).rolling(window=50).mean()
t_1 = pd.Series(t_results[1]).rolling(window=50).mean()
t_2 = pd.Series(t_results[2]).rolling(window=50).mean()

plt.figure(figsize=(16, 6))
plt.title('Tau moving avg over 50 episodes')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.plot(t_0, label='0.01')
plt.plot(t_1, label='0.02')
plt.plot(t_2, label='0.1')
plt.axhline(y=200, color='r', linestyle='-')
plt.legend()


# In[ ]:




