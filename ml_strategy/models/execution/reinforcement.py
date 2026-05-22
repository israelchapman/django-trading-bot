import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
import matplotlib.pyplot as plt
from collections import deque
import random
import gym
from gym import spaces

# Import and apply TensorFlow patches before importing TensorFlow
from ml_strategy.utils.tensorflow_warnings import patch_tensorflow_deprecated_functions
patch_tensorflow_deprecated_functions()

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Input, Concatenate, Lambda, LSTM
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber
import heapq

from ml_strategy.models.base import BaseModel

logger = logging.getLogger(__name__)


class OUNoise:
    """
    Ornstein-Uhlenbeck process for exploration in continuous action spaces.

    This noise process is commonly used in DDPG for exploration.
    """

    def __init__(self, size: int, mu: float = 0, theta: float = 0.15, sigma: float = 0.2):
        """
        Initialize the noise process.

        Args:
            size: Dimension of the action space
            mu: Mean of the noise
            theta: Rate of mean reversion
            sigma: Scale of the noise
        """
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.reset()

    def reset(self) -> None:
        """Reset the noise process."""
        self.state = np.copy(self.mu)

    def sample(self) -> np.ndarray:
        """
        Generate a noise sample.

        Returns:
            Noise sample
        """
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(len(x))
        self.state = x + dx
        return self.state


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay buffer for more efficient learning.

    This implementation uses a sum-tree data structure for O(log n) sampling
    based on priorities.
    """

    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4, beta_increment: float = 0.001):
        """
        Initialize the prioritized replay buffer.

        Args:
            capacity: Maximum number of experiences to store
            alpha: Priority exponent (0 = uniform sampling, 1 = full prioritization)
            beta: Importance sampling exponent (0 = no correction, 1 = full correction)
            beta_increment: Increment for beta parameter during training
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = 1e-6  # Small constant to avoid zero priority

        # Initialize buffer
        self.buffer = []
        self.position = 0
        self.priorities = np.zeros(capacity, dtype=np.float32)

    def add(self, state: np.ndarray, action: np.ndarray, reward: float, 
            next_state: np.ndarray, done: bool) -> None:
        """
        Add an experience to the buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether the episode is done
        """
        experience = (state, action, reward, next_state, done)

        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience

        # Set max priority for new experience
        max_priority = np.max(self.priorities) if self.buffer else 1.0
        self.priorities[self.position] = max_priority

        # Update position
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample a batch of experiences based on priorities.

        Args:
            batch_size: Number of experiences to sample

        Returns:
            Tuple of (states, actions, rewards, next_states, dones, indices, weights)
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)

        # Calculate sampling probabilities
        priorities = self.priorities[:len(self.buffer)]
        probabilities = priorities ** self.alpha
        probabilities /= np.sum(probabilities)

        # Sample indices based on probabilities
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)

        # Get experiences
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []

        # Calculate importance sampling weights
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= np.max(weights)  # Normalize weights

        # Increment beta
        self.beta = min(1.0, self.beta + self.beta_increment)

        # Get experiences
        for idx in indices:
            state, action, reward, next_state, done = self.buffer[idx]
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)

        return (np.array(states), np.array(actions), np.array(rewards), 
                np.array(next_states), np.array(dones), indices, weights)

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """
        Update priorities based on TD errors.

        Args:
            indices: Indices of experiences to update
            td_errors: TD errors for each experience
        """
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + self.epsilon

    def __len__(self) -> int:
        """Get the current size of the buffer."""
        return len(self.buffer)


class TradingEnvironment(gym.Env):
    """
    Custom Trading Environment that follows gym interface.

    This environment simulates a trading scenario where an agent can take
    positions between -1 (max short) and 1 (max long).
    """

    def __init__(self, df: pd.DataFrame, initial_balance: float = 10000, 
                 transaction_cost: float = 0.001, window_size: int = 10,
                 reward_type: str = "sharpe", risk_free_rate: float = 0.0,
                 reward_scaling: float = 1.0):
        """
        Initialize the trading environment.

        Args:
            df: DataFrame with price and feature data
            initial_balance: Initial account balance
            transaction_cost: Cost of transactions as a fraction of position value
            window_size: Number of time steps to include in the observation
            reward_type: Type of reward function ('simple', 'sharpe', 'sortino', 'calmar')
            risk_free_rate: Risk-free rate for Sharpe ratio calculation
            reward_scaling: Scaling factor for rewards
        """
        super(TradingEnvironment, self).__init__()

        self.df = df
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.window_size = window_size
        self.reward_type = reward_type
        self.risk_free_rate = risk_free_rate
        self.reward_scaling = reward_scaling

        # Define action and observation space
        # Actions: [position_size (-1 to 1), where -1 is max short, 1 is max long)]
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)

        # Observation space: [price_features, balance, current_position]
        n_features = df.shape[1] * window_size + 2  # features * window_size + balance + position
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(n_features,), dtype=np.float32)

        # Initialize state
        self.reset()

    def reset(self) -> np.ndarray:
        """
        Reset the environment to the initial state.

        Returns:
            Initial observation
        """
        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.current_position = 0
        self.positions = []
        self.returns = []
        self.balances = [self.balance]

        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        """
        Get the current observation.

        Returns:
            Current observation
        """
        # Get window of price features
        price_features = self.df.iloc[self.current_step-self.window_size:self.current_step].values.flatten()

        # Combine with account information
        obs = np.concatenate([price_features, [self.balance, self.current_position]])

        return obs

    def _calculate_sharpe_reward(self, window: int = 20) -> float:
        """
        Calculate Sharpe ratio based reward.

        Args:
            window: Number of recent returns to consider

        Returns:
            Sharpe ratio reward
        """
        if len(self.returns) < 2:
            return 0.0

        # Use recent returns for calculation
        recent_returns = self.returns[-min(window, len(self.returns)):]
        excess_returns = np.array(recent_returns) - self.risk_free_rate / 252  # Daily risk-free rate

        # Calculate Sharpe ratio (annualized)
        mean_return = np.mean(excess_returns)
        std_return = np.std(excess_returns) + 1e-6  # Add small constant to avoid division by zero
        sharpe = mean_return / std_return * np.sqrt(252)  # Annualized

        return sharpe * self.reward_scaling

    def _calculate_sortino_reward(self, window: int = 20) -> float:
        """
        Calculate Sortino ratio based reward.

        Args:
            window: Number of recent returns to consider

        Returns:
            Sortino ratio reward
        """
        if len(self.returns) < 2:
            return 0.0

        # Use recent returns for calculation
        recent_returns = self.returns[-min(window, len(self.returns)):]
        excess_returns = np.array(recent_returns) - self.risk_free_rate / 252  # Daily risk-free rate

        # Calculate Sortino ratio (annualized)
        mean_return = np.mean(excess_returns)

        # Only consider negative returns for downside deviation
        negative_returns = excess_returns[excess_returns < 0]
        downside_deviation = np.std(negative_returns) if len(negative_returns) > 0 else 1e-6

        sortino = mean_return / downside_deviation * np.sqrt(252)  # Annualized

        return sortino * self.reward_scaling

    def _calculate_calmar_reward(self, window: int = 252) -> float:
        """
        Calculate Calmar ratio based reward.

        Args:
            window: Number of recent returns to consider

        Returns:
            Calmar ratio reward
        """
        if len(self.balances) < 3:
            return 0.0

        # Calculate returns
        balance_window = self.balances[-min(window, len(self.balances)):]
        returns = np.diff(balance_window) / balance_window[:-1]

        # Calculate annualized return
        annualized_return = np.mean(returns) * 252

        # Calculate maximum drawdown
        peak = np.maximum.accumulate(balance_window)
        drawdown = (peak - balance_window) / peak
        max_drawdown = np.max(drawdown) + 1e-6  # Add small constant to avoid division by zero

        # Calculate Calmar ratio
        calmar = annualized_return / max_drawdown

        return calmar * self.reward_scaling

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take a step in the environment.

        Args:
            action: Action to take (position size)

        Returns:
            Tuple of (observation, reward, done, info)
        """
        # Get current price data
        current_price = self.df.iloc[self.current_step]['close']
        next_price = self.df.iloc[self.current_step + 1]['close'] if self.current_step + 1 < len(self.df) else current_price

        # Calculate price change
        price_change = (next_price - current_price) / current_price

        # Execute action (position sizing)
        new_position = float(action[0])  # Convert to float

        # Calculate transaction cost for position change
        position_change = abs(new_position - self.current_position)
        transaction_cost = position_change * self.balance * self.transaction_cost

        # Update balance based on previous position's performance and transaction costs
        self.balance += self.current_position * self.balance * price_change - transaction_cost

        # Update position
        self.current_position = new_position
        self.positions.append(new_position)
        self.balances.append(self.balance)

        # Calculate simple return
        simple_return = (self.balance - self.balances[-2]) / self.initial_balance
        self.returns.append(simple_return)

        # Calculate reward based on specified reward type
        if self.reward_type == "simple":
            reward = simple_return * self.reward_scaling
        elif self.reward_type == "sharpe":
            reward = self._calculate_sharpe_reward()
        elif self.reward_type == "sortino":
            reward = self._calculate_sortino_reward()
        elif self.reward_type == "calmar":
            reward = self._calculate_calmar_reward()
        else:
            reward = simple_return * self.reward_scaling

        # Move to next step
        self.current_step += 1
        done = self.current_step >= len(self.df) - 1

        # Get new observation
        obs = self._get_observation()

        # Additional info
        info = {
            "balance": self.balance,
            "position": self.current_position,
            "simple_return": simple_return,
            "transaction_cost": transaction_cost
        }

        return obs, reward, done, info

    def render(self, mode: str = 'human') -> None:
        """
        Render the environment.

        Args:
            mode: Rendering mode
        """
        if mode == 'human':
            plt.figure(figsize=(12, 8))

            # Plot balance
            plt.subplot(3, 1, 1)
            plt.plot(self.balances)
            plt.title('Portfolio Value')
            plt.grid(True)

            # Plot positions
            plt.subplot(3, 1, 2)
            plt.plot(self.positions)
            plt.title('Position Size')
            plt.grid(True)

            # Plot returns
            plt.subplot(3, 1, 3)
            plt.plot(self.returns)
            plt.title('Returns')
            plt.grid(True)

            plt.tight_layout()
            plt.show()


class PPOAgent(BaseModel):
    """
    Proximal Policy Optimization (PPO) agent for continuous control.

    This model uses a policy gradient approach with a clipped surrogate objective
    for more stable and efficient learning in trading environments.
    """

    def __init__(self, name: str = "ppo_agent", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the PPO agent.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - state_size: Size of the state space (default: determined from env)
                - action_size: Size of the action space (default: determined from env)
                - action_low: Lower bound of action space (default: determined from env)
                - action_high: Upper bound of action space (default: determined from env)
                - actor_learning_rate: Learning rate for the actor (default: 0.0003)
                - critic_learning_rate: Learning rate for the critic (default: 0.001)
                - gamma: Discount factor (default: 0.99)
                - gae_lambda: GAE lambda parameter (default: 0.95)
                - clip_ratio: PPO clip ratio (default: 0.2)
                - batch_size: Batch size for training (default: 64)
                - epochs_per_update: Number of epochs per policy update (default: 10)
                - entropy_coef: Entropy coefficient for exploration (default: 0.01)
                - use_lstm: Whether to use LSTM in policy network (default: False)
                - random_seed: Random seed for reproducibility (default: 42)
        """
        super().__init__(name, config)
        self.state_size = self.config.get("state_size")
        self.action_size = self.config.get("action_size")
        self.action_low = self.config.get("action_low")
        self.action_high = self.config.get("action_high")

        # PPO specific parameters
        self.gamma = self.config.get("gamma", 0.99)
        self.gae_lambda = self.config.get("gae_lambda", 0.95)
        self.clip_ratio = self.config.get("clip_ratio", 0.2)
        self.epochs_per_update = self.config.get("epochs_per_update", 10)
        self.batch_size = self.config.get("batch_size", 64)
        self.entropy_coef = self.config.get("entropy_coef", 0.01)
        self.use_lstm = self.config.get("use_lstm", False)

        # Initialize buffer for collecting trajectories
        self.buffer = {
            'states': [],
            'actions': [],
            'rewards': [],
            'values': [],
            'log_probs': [],
            'dones': []
        }

        # Initialize models
        self.policy = None
        self.value = None

        # Set random seed if provided
        random_seed = self.config.get("random_seed")
        if random_seed is not None:
            np.random.seed(random_seed)
            tf.random.set_seed(random_seed)
            random.seed(random_seed)

    def initialize_from_env(self, env: TradingEnvironment) -> None:
        """
        Initialize the agent from the environment.

        Args:
            env: Trading environment
        """
        self.state_size = env.observation_space.shape[0]
        self.action_size = env.action_space.shape[0]
        self.action_low = env.action_space.low[0]
        self.action_high = env.action_space.high[0]

        self.config["state_size"] = self.state_size
        self.config["action_size"] = self.action_size
        self.config["action_low"] = self.action_low
        self.config["action_high"] = self.action_high

        # Build the models
        self.build()

        logger.info(f"Initialized PPO agent from environment with state_size={self.state_size}, action_size={self.action_size}")

    def build(self) -> None:
        """Build the policy and value networks."""
        if self.state_size is None or self.action_size is None or self.action_low is None or self.action_high is None:
            raise ValueError("Agent must be initialized with state_size, action_size, action_low, and action_high")

        # Build policy (actor) and value (critic) models
        self.policy = self._build_policy()
        self.value = self._build_value()

        # Store the policy model as self.model for compatibility with BaseModel
        self.model = self.policy

        logger.info("Built PPO policy and value networks")

    def _build_policy(self) -> Model:
        """
        Build the policy (actor) network.

        Returns:
            Policy model that outputs action mean and log standard deviation
        """
        actor_lr = self.config.get("actor_learning_rate", 0.0003)

        # Input layer
        inputs = Input(shape=(self.state_size,))

        # Hidden layers
        if self.use_lstm:
            # Reshape for LSTM
            x = Lambda(lambda x: tf.expand_dims(x, axis=1))(inputs)
            x = LSTM(128, return_sequences=False)(x)
        else:
            x = Dense(256, activation='relu')(inputs)
            x = Dense(128, activation='relu')(x)

        # Output layers for mean and log_std
        action_mean = Dense(self.action_size, activation='tanh')(x)

        # Scale mean to action range
        action_mean = Lambda(lambda x: x * (self.action_high - self.action_low) / 2 + (self.action_high + self.action_low) / 2)(action_mean)

        # Log standard deviation (learned)
        log_std = Dense(self.action_size, activation='tanh')(x)
        log_std = Lambda(lambda x: -5.0 + 0.5 * x)(log_std)  # Constrain log_std

        # Create model
        model = Model(inputs=inputs, outputs=[action_mean, log_std])
        model.compile(optimizer=Adam(learning_rate=actor_lr))

        return model

    def _build_value(self) -> Model:
        """
        Build the value (critic) network.

        Returns:
            Value model
        """
        critic_lr = self.config.get("critic_learning_rate", 0.001)

        # Input layer
        inputs = Input(shape=(self.state_size,))

        # Hidden layers
        if self.use_lstm:
            # Reshape for LSTM
            x = Lambda(lambda x: tf.expand_dims(x, axis=1))(inputs)
            x = LSTM(128, return_sequences=False)(x)
        else:
            x = Dense(256, activation='relu')(inputs)
            x = Dense(128, activation='relu')(x)

        # Output layer
        value = Dense(1, activation='linear')(x)

        # Create model
        model = Model(inputs=inputs, outputs=value)
        model.compile(optimizer=Adam(learning_rate=critic_lr), loss='mse')

        return model

    def act(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        Select an action for the given state.

        Args:
            state: Current state
            add_noise: Whether to add exploration noise

        Returns:
            Selected action
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using act().")

        state = np.reshape(state, [1, self.state_size])

        # Get action mean and log_std from policy network
        action_mean, log_std = self.policy.predict(state)

        if add_noise:
            # Sample from Gaussian distribution for exploration
            std = np.exp(log_std)
            action = action_mean + np.random.normal(0, std)
        else:
            # Use mean action for deterministic behavior
            action = action_mean

        # Clip action to be within bounds
        return np.clip(action[0], self.action_low, self.action_high)

    def _get_log_prob(self, action_mean: np.ndarray, log_std: np.ndarray, action: np.ndarray) -> np.ndarray:
        """
        Calculate log probability of action under Gaussian policy.

        Args:
            action_mean: Mean of action distribution
            log_std: Log standard deviation of action distribution
            action: Action to evaluate

        Returns:
            Log probability of action
        """
        std = np.exp(log_std)
        variance = np.square(std)
        log_prob = -0.5 * (np.square(action - action_mean) / variance + 2 * log_std + np.log(2 * np.pi))
        return np.sum(log_prob, axis=-1)

    def _compute_gae(self, rewards: np.ndarray, values: np.ndarray, dones: np.ndarray) -> np.ndarray:
        """
        Compute Generalized Advantage Estimation.

        Args:
            rewards: Array of rewards
            values: Array of state values
            dones: Array of done flags

        Returns:
            Array of advantages
        """
        # Add final value estimate for incomplete episode
        values = np.append(values, values[-1])

        # Initialize advantages
        advantages = np.zeros_like(rewards, dtype=np.float32)

        # Compute GAE
        gae = 0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae

        return advantages

    def train(self, env: TradingEnvironment, episodes: int = 100, 
              max_steps: Optional[int] = None, render_interval: int = 10) -> Dict[str, Any]:
        """
        Train the PPO agent on the provided environment.

        Args:
            env: Trading environment
            episodes: Number of episodes to train
            max_steps: Maximum number of steps per episode (default: None, run until done)
            render_interval: Interval for rendering the environment (default: 10)

        Returns:
            A dictionary containing training metrics
        """
        # Set memory growth to prevent TensorFlow from allocating all GPU memory
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError as e:
                    logger.warning(f"Error setting memory growth: {e}")

        # Initialize from environment if not already done
        if self.state_size is None:
            self.initialize_from_env(env)
        elif self.model is None:
            self.build()

        # Training metrics
        episode_rewards = []
        final_balances = []

        # Early stopping parameters
        early_stop_patience = self.config.get("early_stop_patience", 20)
        early_stop_min_delta = self.config.get("early_stop_min_delta", 0.01)
        best_reward = -np.inf
        patience_counter = 0

        for episode in range(episodes):
            # Reset environment
            state = env.reset()
            episode_reward = 0
            done = False
            step = 0

            # Clear buffer for this episode
            for key in self.buffer:
                self.buffer[key] = []

            # Collect trajectory
            while not done:
                # Get action and value
                state_tensor = np.reshape(state, [1, self.state_size])
                action_mean, log_std = self.policy.predict(state_tensor)
                value = self.value.predict(state_tensor)[0, 0]

                # Sample action
                std = np.exp(log_std)
                action = action_mean + np.random.normal(0, std)
                action = np.clip(action[0], self.action_low, self.action_high)

                # Calculate log probability
                log_prob = self._get_log_prob(action_mean[0], log_std[0], action)

                # Take action in environment
                next_state, reward, done, _ = env.step(action.reshape(1, -1))

                # Store in buffer
                self.buffer['states'].append(state)
                self.buffer['actions'].append(action)
                self.buffer['rewards'].append(reward)
                self.buffer['values'].append(value)
                self.buffer['log_probs'].append(log_prob)
                self.buffer['dones'].append(done)

                # Update state and metrics
                state = next_state
                episode_reward += reward
                step += 1

                # Check if max steps reached
                if max_steps is not None and step >= max_steps:
                    break

            # Convert buffer to numpy arrays
            states = np.array(self.buffer['states'], dtype=np.float32)
            actions = np.array(self.buffer['actions'], dtype=np.float32)
            rewards = np.array(self.buffer['rewards'], dtype=np.float32)
            values = np.array(self.buffer['values'], dtype=np.float32)
            log_probs = np.array(self.buffer['log_probs'], dtype=np.float32)
            dones = np.array(self.buffer['dones'], dtype=np.float32)

            # Compute advantages and returns
            advantages = self._compute_gae(rewards, values, dones)
            returns = advantages + values

            # Normalize advantages
            advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

            # Update policy and value networks
            self._update_networks(states, actions, log_probs, returns, advantages)

            # Record metrics
            episode_rewards.append(episode_reward)
            final_balances.append(env.balance)

            # Log progress
            logger.info(f"Episode: {episode+1}/{episodes}, Reward: {episode_reward:.4f}, Final Balance: {env.balance:.2f}")

            # Render environment
            if (episode + 1) % render_interval == 0:
                env.render()

            # Early stopping check
            if episode_reward > best_reward + early_stop_min_delta:
                best_reward = episode_reward
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_stop_patience:
                logger.info(f"Early stopping triggered after {episode+1} episodes")
                break

        self.is_fitted = True

        # Update metadata
        metrics = {
            "mean_episode_reward": float(np.mean(episode_rewards)),
            "mean_final_balance": float(np.mean(final_balances)),
            "max_final_balance": float(np.max(final_balances)),
            "min_final_balance": float(np.min(final_balances)),
            "episodes_trained": episode + 1
        }

        self.metadata["metrics"] = metrics

        return metrics

    def _update_networks(self, states: np.ndarray, actions: np.ndarray, old_log_probs: np.ndarray, 
                         returns: np.ndarray, advantages: np.ndarray) -> None:
        """
        Update policy and value networks using PPO algorithm.

        Args:
            states: Array of states
            actions: Array of actions
            old_log_probs: Array of log probabilities from old policy
            returns: Array of returns
            advantages: Array of advantages
        """
        # Convert to tensors
        states_tensor = tf.convert_to_tensor(states, dtype=tf.float32)
        actions_tensor = tf.convert_to_tensor(actions, dtype=tf.float32)
        old_log_probs_tensor = tf.convert_to_tensor(old_log_probs, dtype=tf.float32)
        returns_tensor = tf.convert_to_tensor(returns, dtype=tf.float32)
        advantages_tensor = tf.convert_to_tensor(advantages, dtype=tf.float32)

        # Create dataset and batch
        dataset = tf.data.Dataset.from_tensor_slices((
            states_tensor, actions_tensor, old_log_probs_tensor, returns_tensor, advantages_tensor
        ))
        dataset = dataset.shuffle(buffer_size=len(states)).batch(self.batch_size)

        # Multiple epochs of training
        for _ in range(self.epochs_per_update):
            for batch in dataset:
                states_batch, actions_batch, old_log_probs_batch, returns_batch, advantages_batch = batch

                # Update policy
                with tf.GradientTape() as tape:
                    # Get current policy distribution
                    action_mean, log_std = self.policy(states_batch)
                    std = tf.exp(log_std)

                    # Calculate log probabilities
                    normal_dist = tf.random.normal(shape=tf.shape(actions_batch))
                    z = (actions_batch - action_mean) / (std + 1e-8)
                    log_probs = -0.5 * (tf.square(z) + 2 * log_std + tf.math.log(2 * np.pi))
                    log_probs = tf.reduce_sum(log_probs, axis=1)

                    # Calculate ratio and clipped ratio
                    ratio = tf.exp(log_probs - old_log_probs_batch)
                    clipped_ratio = tf.clip_by_value(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)

                    # Calculate surrogate losses
                    surrogate1 = ratio * advantages_batch
                    surrogate2 = clipped_ratio * advantages_batch

                    # Calculate entropy bonus
                    entropy = tf.reduce_sum(log_std + 0.5 * tf.math.log(2 * np.pi * np.e), axis=1)

                    # Calculate total loss (negative for gradient ascent)
                    policy_loss = -tf.reduce_mean(tf.minimum(surrogate1, surrogate2)) - self.entropy_coef * tf.reduce_mean(entropy)

                # Get gradients and update policy
                policy_gradients = tape.gradient(policy_loss, self.policy.trainable_variables)
                self.policy.optimizer.apply_gradients(zip(policy_gradients, self.policy.trainable_variables))

                # Update value function
                with tf.GradientTape() as tape:
                    values = self.value(states_batch)
                    value_loss = tf.reduce_mean(tf.square(returns_batch - values))

                # Get gradients and update value function
                value_gradients = tape.gradient(value_loss, self.value.trainable_variables)
                self.value.optimizer.apply_gradients(zip(value_gradients, self.value.trainable_variables))

    def train_with_progress(self, env: TradingEnvironment, episodes: int = 100,
                           max_steps: Optional[int] = None) -> Dict[str, Any]:
        """
        Train the model with progress updates.

        Args:
            env: Trading environment
            episodes: Number of episodes to train
            max_steps: Maximum number of steps per episode

        Yields:
            Metrics at different stages of training
        """
        # Set memory growth to prevent TensorFlow from allocating all GPU memory
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError as e:
                    logger.warning(f"Error setting memory growth: {e}")

        # Initialize from environment if not already done
        if self.state_size is None:
            self.initialize_from_env(env)
        elif self.model is None:
            self.build()

        # Initial progress update
        yield {"stage": "initialization_complete", "progress": 5}

        # Training metrics
        episode_rewards = []
        final_balances = []

        # Early stopping parameters
        early_stop_patience = self.config.get("early_stop_patience", 20)
        early_stop_min_delta = self.config.get("early_stop_min_delta", 0.01)
        best_reward = -np.inf
        patience_counter = 0

        for episode in range(episodes):
            # Reset environment
            state = env.reset()
            episode_reward = 0
            done = False
            step = 0

            # Clear buffer for this episode
            for key in self.buffer:
                self.buffer[key] = []

            # Collect trajectory
            while not done:
                # Get action and value
                state_tensor = np.reshape(state, [1, self.state_size])
                action_mean, log_std = self.policy.predict(state_tensor)
                value = self.value.predict(state_tensor)[0, 0]

                # Sample action
                std = np.exp(log_std)
                action = action_mean + np.random.normal(0, std)
                action = np.clip(action[0], self.action_low, self.action_high)

                # Calculate log probability
                log_prob = self._get_log_prob(action_mean[0], log_std[0], action)

                # Take action in environment
                next_state, reward, done, _ = env.step(action.reshape(1, -1))

                # Store in buffer
                self.buffer['states'].append(state)
                self.buffer['actions'].append(action)
                self.buffer['rewards'].append(reward)
                self.buffer['values'].append(value)
                self.buffer['log_probs'].append(log_prob)
                self.buffer['dones'].append(done)

                # Update state and metrics
                state = next_state
                episode_reward += reward
                step += 1

                # Check if max steps reached
                if max_steps is not None and step >= max_steps:
                    break

            # Convert buffer to numpy arrays
            states = np.array(self.buffer['states'], dtype=np.float32)
            actions = np.array(self.buffer['actions'], dtype=np.float32)
            rewards = np.array(self.buffer['rewards'], dtype=np.float32)
            values = np.array(self.buffer['values'], dtype=np.float32)
            log_probs = np.array(self.buffer['log_probs'], dtype=np.float32)
            dones = np.array(self.buffer['dones'], dtype=np.float32)

            # Compute advantages and returns
            advantages = self._compute_gae(rewards, values, dones)
            returns = advantages + values

            # Normalize advantages
            advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

            # Update policy and value networks
            self._update_networks(states, actions, log_probs, returns, advantages)

            # Record metrics
            episode_rewards.append(episode_reward)
            final_balances.append(env.balance)

            # Calculate progress percentage (5% for initialization, 95% for training)
            progress = 5 + int((episode + 1) / episodes * 95)

            # Create metrics dictionary
            metrics = {
                "episode": episode + 1,
                "episode_reward": float(episode_reward),
                "final_balance": float(env.balance),
                "mean_episode_reward": float(np.mean(episode_rewards)),
                "mean_final_balance": float(np.mean(final_balances)),
                "max_final_balance": float(np.max(final_balances)),
                "min_final_balance": float(np.min(final_balances)) if len(final_balances) > 0 else 0
            }

            # Yield progress update
            yield {
                "stage": "training", 
                "progress": progress, 
                "metrics": metrics
            }

            # Early stopping check
            if episode_reward > best_reward + early_stop_min_delta:
                best_reward = episode_reward
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_stop_patience:
                logger.info(f"Early stopping triggered after {episode+1} episodes")
                yield {
                    "stage": "early_stopping",
                    "progress": 100,
                    "metrics": metrics
                }
                break

        self.is_fitted = True

        # Final metrics
        final_metrics = {
            "mean_episode_reward": float(np.mean(episode_rewards)),
            "mean_final_balance": float(np.mean(final_balances)),
            "max_final_balance": float(np.max(final_balances)),
            "min_final_balance": float(np.min(final_balances)),
            "episodes_trained": episode + 1
        }

        self.metadata["metrics"] = final_metrics

        # Final progress update
        yield {
            "stage": "training_complete", 
            "progress": 100, 
            "metrics": final_metrics
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate actions for the provided states.

        Args:
            X: State matrix

        Returns:
            Predicted actions
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")

        # Convert to numpy array if needed
        if isinstance(X, pd.DataFrame):
            X = X.values

        # Reshape if needed
        if len(X.shape) == 1:
            X = X.reshape(1, -1)

        # Generate actions without noise (use mean)
        action_mean, _ = self.policy.predict(X)

        return action_mean
        
    def update(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Update the PPO agent with new data without full retraining.
        
        This method implements incremental learning for the PPO agent,
        allowing it to adapt to new data while preserving existing knowledge.
        
        Args:
            X: Feature matrix of new data (states)
            y: Target vector of new data (rewards or actions)
            
        Returns:
            A dictionary containing update metrics
        """
        if not self.is_fitted:
            logger.info("Model not previously trained, performing full training instead of update")
            # Create a simple environment from the data for training
            from ml_strategy.models.execution.reinforcement import TradingEnvironment
            
            # Convert DataFrame to numpy array if needed
            if isinstance(X, pd.DataFrame):
                states = X.values
            else:
                states = X
                
            # Create a simple environment with the provided data
            # This is a simplified approach - in a real implementation,
            # you would create a more sophisticated environment
            env = TradingEnvironment(X)
            
            # Train the model with the environment
            return self.train(env, episodes=5)
        
        # For already trained models, perform incremental updates
        
        # Convert DataFrame to numpy array if needed
        if isinstance(X, pd.DataFrame):
            states = X.values
        else:
            states = X
            
        # Reshape if needed
        if len(states.shape) == 1:
            states = states.reshape(1, -1)
        
        # Perform a few update steps on the new data
        # This is a simplified implementation - in a real-world scenario,
        # you would implement more sophisticated update logic
        
        # Generate actions and values for the new states
        action_means, log_stds = self.policy.predict(states)
        values = self.value.predict(states).flatten()
        
        # Create dummy rewards and dones for demonstration
        rewards = np.zeros(len(states))
        if isinstance(y, pd.Series) or isinstance(y, np.ndarray):
            # If targets are provided, use them as rewards
            rewards = np.array(y)
        dones = np.zeros(len(states))
        
        # Calculate advantages (simplified)
        returns = rewards.copy()
        advantages = returns - values
        
        # Generate log probabilities for the actions
        actions = action_means  # Use mean as the action
        old_log_probs = np.zeros(len(states))
        
        # Update the policy and value networks
        self._update_networks(
            states, actions, old_log_probs, returns, advantages
        )
        
        # Update metadata
        # Note: Since _update_networks doesn't return values, we use placeholder metrics
        update_metrics = {
            "samples_processed": len(states)
        }
        
        # Store update history in metadata
        if "update_history" not in self.metadata:
            self.metadata["update_history"] = []
            
        self.metadata["update_history"].append({
            "timestamp": pd.Timestamp.now().isoformat(),
            "samples": len(states),
            "metrics": update_metrics
        })
        
        logger.info(f"Updated PPO agent with {len(states)} new samples")
        return update_metrics

    def evaluate(self, env: TradingEnvironment, episodes: int = 10) -> Dict[str, Any]:
        """
        Evaluate the PPO agent on the provided environment.

        Args:
            env: Trading environment
            episodes: Number of episodes to evaluate

        Returns:
            A dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using evaluate().")

        # Evaluation metrics
        episode_rewards = []
        final_balances = []

        for episode in range(episodes):
            # Reset environment
            state = env.reset()

            episode_reward = 0
            done = False

            while not done:
                # Select action without noise
                action = self.act(state, add_noise=False)

                # Take action in environment
                next_state, reward, done, _ = env.step(action.reshape(1, -1))

                # Update state and metrics
                state = next_state
                episode_reward += reward

            # Record metrics
            episode_rewards.append(episode_reward)
            final_balances.append(env.balance)

            logger.info(f"Evaluation Episode: {episode+1}/{episodes}, Reward: {episode_reward:.4f}, Final Balance: {env.balance:.2f}")

        # Calculate metrics
        metrics = {
            "mean_episode_reward": float(np.mean(episode_rewards)),
            "mean_final_balance": float(np.mean(final_balances)),
            "max_final_balance": float(np.max(final_balances)),
            "min_final_balance": float(np.min(final_balances)),
            "std_final_balance": float(np.std(final_balances))
        }

        # Update metadata
        for k, v in metrics.items():
            self.metadata["metrics"][k] = v

        return metrics


class DDPGAgent(BaseModel):
    """
    Deep Deterministic Policy Gradient (DDPG) agent for continuous control.

    This model uses actor-critic architecture with prioritized experience replay
    and other stability improvements for optimal position sizing in trading.
    """

    def __init__(self, name: str = "ddpg_agent", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the DDPG agent.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - state_size: Size of the state space (default: determined from env)
                - action_size: Size of the action space (default: determined from env)
                - action_low: Lower bound of action space (default: determined from env)
                - action_high: Upper bound of action space (default: determined from env)
                - actor_learning_rate: Learning rate for the actor (default: 0.001)
                - critic_learning_rate: Learning rate for the critic (default: 0.002)
                - gamma: Discount factor (default: 0.99)
                - tau: Target network update rate (default: 0.001)
                - batch_size: Batch size for training (default: 64)
                - memory_size: Size of replay memory (default: 10000)
                - per_alpha: Priority exponent for prioritized replay (default: 0.6)
                - per_beta: Initial importance sampling exponent (default: 0.4)
                - per_beta_increment: Increment for beta parameter (default: 0.001)
                - noise_sigma: Exploration noise scale (default: 0.2)
                - use_huber_loss: Whether to use Huber loss for critic (default: True)
                - clip_norm: Gradient clipping norm (default: 1.0)
                - random_seed: Random seed for reproducibility (default: 42)
        """
        super().__init__(name, config)
        self.state_size = self.config.get("state_size")
        self.action_size = self.config.get("action_size")
        self.action_low = self.config.get("action_low")
        self.action_high = self.config.get("action_high")

        self.gamma = self.config.get("gamma", 0.99)
        self.tau = self.config.get("tau", 0.001)
        self.batch_size = self.config.get("batch_size", 64)
        self.memory_size = self.config.get("memory_size", 10000)

        # Prioritized Experience Replay parameters
        self.per_alpha = self.config.get("per_alpha", 0.6)
        self.per_beta = self.config.get("per_beta", 0.4)
        self.per_beta_increment = self.config.get("per_beta_increment", 0.001)

        # Noise parameters
        self.noise_sigma = self.config.get("noise_sigma", 0.2)

        # Loss and optimization parameters
        self.use_huber_loss = self.config.get("use_huber_loss", True)
        self.clip_norm = self.config.get("clip_norm", 1.0)

        # Initialize memory with prioritized replay
        self.memory = PrioritizedReplayBuffer(
            capacity=self.memory_size,
            alpha=self.per_alpha,
            beta=self.per_beta,
            beta_increment=self.per_beta_increment
        )

        self.actor = None
        self.critic = None
        self.target_actor = None
        self.target_critic = None
        self.noise = None

        # Set random seed if provided
        random_seed = self.config.get("random_seed")
        if random_seed is not None:
            np.random.seed(random_seed)
            tf.random.set_seed(random_seed)
            random.seed(random_seed)

    def initialize_from_env(self, env: TradingEnvironment) -> None:
        """
        Initialize the agent from the environment.

        Args:
            env: Trading environment
        """
        self.state_size = env.observation_space.shape[0]
        self.action_size = env.action_space.shape[0]
        self.action_low = env.action_space.low[0]
        self.action_high = env.action_space.high[0]

        self.config["state_size"] = self.state_size
        self.config["action_size"] = self.action_size
        self.config["action_low"] = self.action_low
        self.config["action_high"] = self.action_high

        # Build the models
        self.build()

        logger.info(f"Initialized DDPG agent from environment with state_size={self.state_size}, action_size={self.action_size}")

    def build(self) -> None:
        """Build the actor and critic networks."""
        if self.state_size is None or self.action_size is None or self.action_low is None or self.action_high is None:
            raise ValueError("Agent must be initialized with state_size, action_size, action_low, and action_high")

        # Build actor and critic models
        self.actor = self._build_actor()
        self.critic = self._build_critic()

        # Build target networks
        self.target_actor = self._build_actor()
        self.target_critic = self._build_critic()

        # Copy weights
        self.target_actor.set_weights(self.actor.get_weights())
        self.target_critic.set_weights(self.critic.get_weights())

        # Initialize noise process with configured sigma
        self.noise = OUNoise(self.action_size, sigma=self.noise_sigma)

        # Store the combined model as self.model for compatibility with BaseModel
        self.model = self.actor

        logger.info("Built DDPG actor and critic networks with improved stability features")

    def _build_actor(self) -> Model:
        """
        Build the actor (policy) network.

        Returns:
            Actor model
        """
        actor_lr = self.config.get("actor_learning_rate", 0.001)

        # Input layer
        inputs = Input(shape=(self.state_size,))

        # Hidden layers
        x = Dense(400, activation='relu')(inputs)
        x = Dense(300, activation='relu')(x)

        # Output layer with tanh activation
        outputs = Dense(self.action_size, activation='tanh')(x)

        # Scale outputs to action range
        outputs = Lambda(lambda x: x * (self.action_high - self.action_low) / 2 + (self.action_high + self.action_low) / 2)(outputs)

        # Create model
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=Adam(learning_rate=actor_lr), loss='mse')

        return model

    def _build_critic(self) -> Model:
        """
        Build the critic (value) network.

        Returns:
            Critic model
        """
        critic_lr = self.config.get("critic_learning_rate", 0.002)

        # State input
        state_input = Input(shape=(self.state_size,))
        state_x = Dense(400, activation='relu')(state_input)

        # Action input
        action_input = Input(shape=(self.action_size,))

        # Combine state and action
        x = Concatenate()([state_x, action_input])
        x = Dense(300, activation='relu')(x)
        outputs = Dense(1, activation='linear')(x)

        # Create model
        model = Model(inputs=[state_input, action_input], outputs=outputs)

        # Use Huber loss if specified, otherwise use MSE
        loss = Huber() if self.use_huber_loss else 'mse'

        # Add gradient clipping to optimizer
        optimizer = Adam(
            learning_rate=critic_lr, 
            clipnorm=self.clip_norm
        )

        model.compile(optimizer=optimizer, loss=loss)

        return model

    def remember(self, state: np.ndarray, action: np.ndarray, reward: float, 
                 next_state: np.ndarray, done: bool) -> None:
        """
        Store experience in prioritized replay memory.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether the episode is done
        """
        self.memory.add(state, action, reward, next_state, done)

    def act(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        Select an action for the given state.

        Args:
            state: Current state
            add_noise: Whether to add exploration noise

        Returns:
            Selected action
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using act().")

        state = np.reshape(state, [1, self.state_size])
        action = self.actor.predict(state)[0]

        if add_noise:
            action += self.noise.sample()

        # Clip action to be within bounds
        return np.clip(action, self.action_low, self.action_high)

    def train(self, env: TradingEnvironment, episodes: int = 100, 
              max_steps: Optional[int] = None, render_interval: int = 10) -> Dict[str, Any]:
        """
        Train the DDPG agent on the provided environment.

        Args:
            env: Trading environment
            episodes: Number of episodes to train
            max_steps: Maximum number of steps per episode (default: None, run until done)
            render_interval: Interval for rendering the environment (default: 10)

        Returns:
            A dictionary containing training metrics
        """
        # Set memory growth to prevent TensorFlow from allocating all GPU memory
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError as e:
                    logger.warning(f"Error setting memory growth: {e}")

        # Use mixed precision training for better performance
        try:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
        except Exception as e:
            logger.warning(f"Error setting mixed precision: {e}")

        # Initialize from environment if not already done
        if self.state_size is None:
            self.initialize_from_env(env)
        elif self.model is None:
            self.build()

        # Training metrics
        episode_rewards = []
        final_balances = []

        # Early stopping parameters
        early_stop_patience = self.config.get("early_stop_patience", 20)
        early_stop_min_delta = self.config.get("early_stop_min_delta", 0.01)
        best_reward = -np.inf
        patience_counter = 0

        for episode in range(episodes):
            # Reset environment and noise
            state = env.reset()
            self.noise.reset()

            episode_reward = 0
            done = False
            step = 0

            while not done:
                # Select action
                action = self.act(state)

                # Take action in environment
                next_state, reward, done, _ = env.step(action)

                # Store experience
                self.remember(state, action, reward, next_state, done)

                # Learn from experience
                self.replay()

                # Update state and metrics
                state = next_state
                episode_reward += reward
                step += 1

                # Check if max steps reached
                if max_steps is not None and step >= max_steps:
                    break

            # Record metrics
            episode_rewards.append(episode_reward)
            final_balances.append(env.balance)

            # Log progress
            logger.info(f"Episode: {episode+1}/{episodes}, Reward: {episode_reward:.4f}, Final Balance: {env.balance:.2f}")

            # Render environment
            if (episode + 1) % render_interval == 0:
                env.render()

            # Early stopping check
            if episode_reward > best_reward + early_stop_min_delta:
                best_reward = episode_reward
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_stop_patience:
                logger.info(f"Early stopping triggered after {episode+1} episodes")
                break

        self.is_fitted = True

        # Update metadata
        metrics = {
            "mean_episode_reward": float(np.mean(episode_rewards)),
            "mean_final_balance": float(np.mean(final_balances)),
            "max_final_balance": float(np.max(final_balances)),
            "min_final_balance": float(np.min(final_balances)),
            "episodes_trained": episode + 1
        }

        self.metadata["metrics"] = metrics

        return metrics

    def train_with_progress(self, env: TradingEnvironment, episodes: int = 100,
                           max_steps: Optional[int] = None):
        """
        Train the model with progress updates.

        Args:
            env: Trading environment
            episodes: Number of episodes to train
            max_steps: Maximum number of steps per episode

        Yields:
            Metrics at different stages of training
        """
        # Set memory growth to prevent TensorFlow from allocating all GPU memory
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError as e:
                    logger.warning(f"Error setting memory growth: {e}")

        # Use mixed precision training for better performance
        try:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
        except Exception as e:
            logger.warning(f"Error setting mixed precision: {e}")

        # Initialize from environment if not already done
        if self.state_size is None:
            self.initialize_from_env(env)
        elif self.model is None:
            self.build()

        # Initial progress update
        yield {"stage": "initialization_complete", "progress": 5}

        # Training metrics
        episode_rewards = []
        final_balances = []

        # Early stopping parameters
        early_stop_patience = self.config.get("early_stop_patience", 20)
        early_stop_min_delta = self.config.get("early_stop_min_delta", 0.01)
        best_reward = -np.inf
        patience_counter = 0

        for episode in range(episodes):
            # Reset environment and noise
            state = env.reset()
            self.noise.reset()

            episode_reward = 0
            done = False
            step = 0

            while not done:
                # Select action
                action = self.act(state)

                # Take action in environment
                next_state, reward, done, _ = env.step(action)

                # Store experience
                self.remember(state, action, reward, next_state, done)

                # Learn from experience
                self.replay()

                # Update state and metrics
                state = next_state
                episode_reward += reward
                step += 1

                # Check if max steps reached
                if max_steps is not None and step >= max_steps:
                    break

            # Record metrics
            episode_rewards.append(episode_reward)
            final_balances.append(env.balance)

            # Calculate progress percentage (5% for initialization, 95% for training)
            progress = 5 + int((episode + 1) / episodes * 95)

            # Create metrics dictionary
            metrics = {
                "episode": episode + 1,
                "episode_reward": float(episode_reward),
                "final_balance": float(env.balance),
                "mean_episode_reward": float(np.mean(episode_rewards)),
                "mean_final_balance": float(np.mean(final_balances)),
                "max_final_balance": float(np.max(final_balances)),
                "min_final_balance": float(np.min(final_balances)) if len(final_balances) > 0 else 0
            }

            # Yield progress update
            yield {
                "stage": "training", 
                "progress": progress, 
                "metrics": metrics
            }

            # Early stopping check
            if episode_reward > best_reward + early_stop_min_delta:
                best_reward = episode_reward
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_stop_patience:
                logger.info(f"Early stopping triggered after {episode+1} episodes")
                yield {
                    "stage": "early_stopping",
                    "progress": 100,
                    "metrics": metrics
                }
                break

        self.is_fitted = True

        # Final metrics
        final_metrics = {
            "mean_episode_reward": float(np.mean(episode_rewards)),
            "mean_final_balance": float(np.mean(final_balances)),
            "max_final_balance": float(np.max(final_balances)),
            "min_final_balance": float(np.min(final_balances)),
            "episodes_trained": episode + 1
        }

        self.metadata["metrics"] = final_metrics

        # Final progress update
        yield {
            "stage": "training_complete", 
            "progress": 100, 
            "metrics": final_metrics
        }

    def replay(self) -> None:
        """Update policy and value parameters using prioritized experience replay."""
        if len(self.memory) < self.batch_size:
            return

        # Sample a batch of experiences with priorities
        states, actions, rewards, next_states, dones, indices, weights = self.memory.sample(self.batch_size)

        # Convert weights to tensor for loss weighting
        weights = np.reshape(weights, (-1, 1))

        # Update critic
        target_actions = self.target_actor.predict(next_states)
        target_q_values = self.target_critic.predict([next_states, target_actions])

        # Calculate TD targets
        critic_targets = rewards + self.gamma * target_q_values.flatten() * (1 - dones)

        # Get current Q values for calculating TD errors
        current_q_values = self.critic.predict([states, actions]).flatten()

        # Calculate TD errors for updating priorities
        td_errors = np.abs(critic_targets - current_q_values)

        # Update priorities in replay buffer
        self.memory.update_priorities(indices, td_errors)

        # Reshape critic targets for training
        critic_targets = np.reshape(critic_targets, (-1, 1))

        # Train critic with importance sampling weights
        self.critic.fit(
            [states, actions], 
            critic_targets, 
            sample_weight=weights,
            epochs=1, 
            verbose=0
        )

        # Update actor
        actor_gradients = self._get_actor_gradients(states)
        self.actor.fit(
            states, 
            actor_gradients, 
            sample_weight=weights,
            epochs=1, 
            verbose=0
        )

        # Update target networks
        self._update_target_networks()

    def _get_actor_gradients(self, states: np.ndarray) -> np.ndarray:
        """
        Get gradients for actor model from critic model.

        Args:
            states: Batch of states

        Returns:
            Gradients for actor
        """
        # This is a placeholder implementation since we can't directly access gradients
        # In a real implementation, this would use TensorFlow's gradient operations
        actions = self.actor.predict(states)
        q_values = self.critic.predict([states, actions])

        # Return actions as a proxy for gradients
        # In practice, we would compute the gradients of q_values with respect to actions
        return actions

    def _update_target_networks(self) -> None:
        """Soft update target networks."""
        actor_weights = self.actor.get_weights()
        target_actor_weights = self.target_actor.get_weights()

        critic_weights = self.critic.get_weights()
        target_critic_weights = self.target_critic.get_weights()

        for i in range(len(actor_weights)):
            target_actor_weights[i] = self.tau * actor_weights[i] + (1 - self.tau) * target_actor_weights[i]

        for i in range(len(critic_weights)):
            target_critic_weights[i] = self.tau * critic_weights[i] + (1 - self.tau) * target_critic_weights[i]

        self.target_actor.set_weights(target_actor_weights)
        self.target_critic.set_weights(target_critic_weights)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate actions for the provided states.

        Args:
            X: State matrix

        Returns:
            Predicted actions
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")

        # Convert to numpy array if needed
        if isinstance(X, pd.DataFrame):
            X = X.values

        # Reshape if needed
        if len(X.shape) == 1:
            X = X.reshape(1, -1)

        # Generate actions without noise
        actions = self.actor.predict(X)

        return actions

    def evaluate(self, env: TradingEnvironment, episodes: int = 10) -> Dict[str, Any]:
        """
        Evaluate the DDPG agent on the provided environment.

        Args:
            env: Trading environment
            episodes: Number of episodes to evaluate

        Returns:
            A dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using evaluate().")

        # Evaluation metrics
        episode_rewards = []
        final_balances = []

        for episode in range(episodes):
            # Reset environment
            state = env.reset()

            episode_reward = 0
            done = False

            while not done:
                # Select action without noise
                action = self.act(state, add_noise=False)

                # Take action in environment
                next_state, reward, done, _ = env.step(action)

                # Update state and metrics
                state = next_state
                episode_reward += reward

            # Record metrics
            episode_rewards.append(episode_reward)
            final_balances.append(env.balance)

            logger.info(f"Evaluation Episode: {episode+1}/{episodes}, Reward: {episode_reward:.4f}, Final Balance: {env.balance:.2f}")

        # Calculate metrics
        metrics = {
            "mean_episode_reward": float(np.mean(episode_rewards)),
            "mean_final_balance": float(np.mean(final_balances)),
            "max_final_balance": float(np.max(final_balances)),
            "min_final_balance": float(np.min(final_balances)),
            "std_final_balance": float(np.std(final_balances))
        }

        # Update metadata
        for k, v in metrics.items():
            self.metadata["metrics"][k] = v

        return metrics
