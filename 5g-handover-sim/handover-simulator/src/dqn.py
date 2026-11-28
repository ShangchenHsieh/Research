from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from tensorflow.keras.losses import Huber
from environment import Environment
import numpy as np
import random
import tensorflow as tf
import os

# Based on: https://github.com/PacktPublishing/Advanced-Deep-Learning-with-Keras/blob/master/chapter9-drl/dqn-cartpole-9.6.1.py

class DQNAgent:
    # Initialize the agent
    def __init__(self, nGnbs, n_states,epsilon=0.9):
        
        self.nGnbs = nGnbs
        self.n_states = n_states
        self.memory = []
        self.gamma = 0.9
        self.memory_size = 500
        self.epsilon = epsilon 
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995 
        self.sync_rate = 10          # episodes between target-network syncs (Table 6)
        self.learning_rate = 0.01    # Adam learning rate (Table 6)
        self.replay_counter = 0
        self.episode_counter = 0
        self.policy_net = self.create_model()
        self.target_net = self.create_model()
        self.update_target_weights()  # the target network starts as a copy of the policy network
        self.traces = []
        self.isRecordingTraces = False
        self.max_size_traces = 1000
        
    # Create the model
    def create_model(self):
        model = Sequential()
        model.add(Dense(32, input_dim=self.n_states, activation='relu'))
        model.add(Dense(32, activation='relu'))
        model.add(Dense(self.nGnbs, activation='linear'))
        loss = Huber(delta=1.0)
        # Released code: Adam() with the Keras default rate 1e-3; Table 6 gives 0.01.
        model.compile(loss=loss, optimizer=Adam(learning_rate=self.learning_rate))
        return model
    
    # Store the experience in the memory
    def remember(self, state, action, reward, next_state, done, ):
        self.memory.append([state, action, reward, next_state, done])
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)
        
    # Choose an action
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return np.random.randint(0, self.nGnbs)
        state = np.reshape(state, (1, -1))

        act_values = self._q(self.policy_net, state)
        return np.argmax(act_values[0])

    # Q-values for a batch of states. A direct model call avoids the per-call overhead of
    # predict() (~10 ms per call on one sample), and returns the same values.
    def _q(self, net, states):
        return np.asarray(net(states, training=False))

    # Training inputs and targets for a minibatch, as the original per-sample loop built them,
    # but with one batched call per network instead of 2 * batch_size predict() calls.
    def _replay_targets(self, minibatch):
        states = np.array([np.reshape(m[0], (1, -1))[0] for m in minibatch])
        next_states = np.array([np.reshape(m[3], (1, -1))[0] for m in minibatch])
        q_values = self._q(self.policy_net, states).copy()
        q_next = self._q(self.target_net, next_states)
        for k, (_, action, reward, _, done) in enumerate(minibatch):
            if done:
                q_values[k][action] = reward
            else:
                q_values[k][action] = reward + self.gamma * np.amax(q_next[k])
        return states, q_values

    # Replay the memory
    def replay(self, batch_size):
        minibatch = random.sample(self.memory, batch_size)
        print("epsilon: ", self.epsilon)
        states, q_values = self._replay_targets(minibatch)
        self.policy_net.fit(states, q_values, batch_size=batch_size, epochs=1, verbose=0)
        self.replay_counter += 1

    # End of one episode (Table 6, Sec. V-A): epsilon decays "at each episode" and the target
    # network is synchronised every `sync_rate` episodes. The released code did both once per
    # replay() call instead.
    def end_episode(self):
        self.episode_counter += 1
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)
        if self.episode_counter % self.sync_rate == 0:
            self.update_target_weights()


    # Update Weights
    def update_target_weights(self):
        self.target_net.set_weights(self.policy_net.get_weights())
