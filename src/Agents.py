import numpy as np
from abc import ABC, abstractmethod
from tqdm import tqdm
import matplotlib.pyplot as plt
import pygame
import random
import sys

class Agent(ABC):
    def __init__(self, env):
        self.env = env

    @abstractmethod
    def select_action(self, state):
        """Select an action based on the current policy or value function."""
        pass

    @abstractmethod
    def update(self, *args, **kwargs):
        """
        Update the agent's policy or value function.
        For Policy Iteration, this could include Policy Evaluation and Policy Improvement.
        For Q-Learning and SARSA, this would update the Q-values.
        """
        pass

    def train(self, episodes):
        """
        Train the agent over multiple episodes.
        The child classes can override this method to handle specific training processes.
        """
        pass

class QLearningAgent(Agent):
    def __init__(self, game_env, learning_rate, discount_factor, exploration_rate, epsilon_decay_rate=0.95, min_epsilon=0.01):
        super().__init__(game_env)
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.epsilon_decay_rate = epsilon_decay_rate
        self.min_epsilon = min_epsilon
        self.action_space = list(range(3))
        self.q_table = {} # Storing state-action pairs
        self.training_error = []  # List to store TD error at each step

    def select_action(self, state):
        """Epsilon-greedy action selection."""
        # If the state is not already in the Q-table, initialize Q-values for all actions
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in range(len(self.action_space))}

        if np.random.rand() < self.exploration_rate:
            """ The exploration rate determines the likelihood of selecting a random action instead of the best-known action. """    
            # Randomly choose an action from the action space (each action corresponds to a unique index) and return it
            random_action = np.random.choice(self.action_space)

            return random_action

        # Otherwise, choose the action with the highest Q-value for the current state and return it
        
        q_values = self.q_table[state]
        max_q = max(q_values.values())

        # Handling ties by randomly selecting one of the best actions
        best_actions = [action for action, q in q_values.items() if q == max_q]
        best_action = np.random.choice(best_actions)
        return best_action

    def update(self, state, action, reward, next_state, done):
        """Update Q-table using the Q-learning formula."""
        # If current state is not in the Q-table, initialize its Q-values
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in range(len(self.action_space))}

        # If next state is not in the Q-table, initialize its Q-values
        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0.0 for a in range(len(self.action_space))}

        # Compute the maximum Q-value for the next state
        max_next_q = max(self.q_table[next_state].values())

        # Calculate the TD error (Temporal Difference Error)
        td_target = reward + (self.discount_factor * max_next_q * (1 - int(done)))
        td_error = td_target - self.q_table[state][action]

        # Update the Q-value using the learning rate and TD error
        self.q_table[state][action] += self.learning_rate * td_error

    def adjust_exploration_rate(self):
        """Decay exploration rate after each episode."""
        # Gradually reduce the self.exploration_rate with self.exploration_decay_rate, ensuring it doesn't fall below the minimum
        self.exploration_rate = max(
            self.min_epsilon, self.exploration_rate * self.epsilon_decay_rate
        )

    def train(self, episodes, display_game=False, plot_scores=True, display=True):
        """Train the agent on the given environment."""
        train_scores = []
        # eval_scores = []
        
        for episode in tqdm(range(episodes), desc="Training Progress"):
            # Reset the environment and initialize variables for the episode
            state = self.env.reset()
            done = False
            score = 0
            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        exit()
                if display_game:
                    self.env.render()
  
                # By calling a function in this class, select an action using the epsilon-greedy policy
                action = self.select_action(state)

                # Taking the action and observing the next state, reward, and whether the episode is done
                next_state, reward, done = self.env.step(action)
                
                # Calculate TD error
                td_error = reward + self.discount_factor * max(self.q_table.get(next_state, [0])) - self.q_table.get(state, [0])[action]
                self.training_error.append(td_error)  # Store TD error

                # By calling a function in this class, update the Q-table with the observed transition
                self.update(state, action, reward, next_state, done)
               
                state = next_state
                score += reward

            self.adjust_exploration_rate() # Adjusting the exploration rate after each episode
            train_scores.append(score)
        
        
        if plot_scores:
            print("Number of states:", len(self.q_table))
            self.plot_train_rewards(train_scores)
            
        self.plot_td_error()
        
        return self.q_table


    def plot_train_rewards(self, train_scores):
        """
        Plots the training scores (rewards) over episodes.

        Parameters:
        - train_scores (list): List of training scores (rewards) over episodes.
        """
        plt.figure(figsize=(10, 6))
        
        smoothing_window = 20
        smoothed_train_scores = np.convolve(
            train_scores, np.ones(smoothing_window) / smoothing_window, mode="same"
        )
        train_episodes = np.arange(1, len(train_scores) + 1)
        
        plt.plot(
            train_episodes,
            smoothed_train_scores,
            label="Training Scores",
            linewidth=1.5,
            color="blue",
        )
        
        plt.xlabel("Episodes", fontsize=12)
        plt.ylabel("Average Reward", fontsize=12)
        plt.title("Training Rewards Over Episodes", fontsize=14)
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.7)

        plt.tight_layout()
        plt.show()
        
    def plot_td_error(self):
        """Plot TD Error over training steps."""
        plt.figure(figsize=(10, 6))
        
        smoothing_window = 20
        smoothed_td_errors = np.convolve(
            self.training_error, np.ones(smoothing_window) / smoothing_window, mode="same"
        )
        training_steps = np.arange(1, len(self.training_error) + 1)
        
        plt.plot(
            training_steps,
            smoothed_td_errors,
            label="TD Error",
            linewidth=1.5,
            color="red",
        )
        
        plt.xlabel("Training Steps", fontsize=12)
        plt.ylabel("TD Error", fontsize=12)
        plt.title("Temporal Difference Error Over Training", fontsize=14)
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.7)

        plt.tight_layout()
        plt.show()
        

    def play_final_game(self):
        """
        Play the game using the learned Q-table.
        """
        menu_options = """Press a number on keyboard:
        1) Play Game
        2) Exit
        """
        self.env.final_show(self, menu_options)

        clock = pygame.time.Clock()
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    print("Quit event detected.")
                    running = False
                elif event.type == pygame.KEYDOWN:
                    self.handle_key_press(event.key, menu_options)

            clock.tick(20)
            
        pygame.quit()
        sys.exit()

    
    def handle_key_press(self, key, menu_options):
        """
        Handle key press events during gameplay.
        """
        if key == pygame.K_1:
            print("Starting game...")
            self.env.final_show(self, menu_options)
        elif key == pygame.K_2:
            print("Exiting game...")
            pygame.quit()
            sys.exit()
            
            
class SARSAAgent(Agent):
    def __init__(self, game_env, learning_rate, discount_factor, exploration_rate, epsilon_decay_rate=0.95, min_epsilon=0.01):
        super().__init__(game_env)
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.epsilon_decay_rate = epsilon_decay_rate
        self.min_epsilon = min_epsilon
        self.action_space = list(range(3))  # Replace `3` with the actual number of actions in your environment
        self.q_table = {}  # Storing state-action pairs
        self.training_error = []  # List to store TD error at each step

    def select_action(self, state):
        """Epsilon-greedy action selection."""
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in range(len(self.action_space))}

        if np.random.rand() < self.exploration_rate:
            return np.random.choice(self.action_space)

        q_values = self.q_table[state]
        max_q = max(q_values.values())
        best_actions = [action for action, q in q_values.items() if q == max_q]
        return np.random.choice(best_actions)

    def update(self, state, action, reward, next_state, next_action, done):
        """Update Q-table using the SARSA formula."""
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in range(len(self.action_space))}

        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0.0 for a in range(len(self.action_space))}

        # Q(s, a) update using SARSA
        td_target = reward
        if not done:
            td_target += self.discount_factor * self.q_table[next_state][next_action]

        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.learning_rate * td_error

    def adjust_exploration_rate(self):
        """Decay exploration rate after each episode."""
        self.exploration_rate = max(self.min_epsilon, self.exploration_rate * self.epsilon_decay_rate)

    def train(self, episodes, display_game=False, plot_scores=True, display=True):
        """Train the agent using SARSA algorithm."""
        train_scores = []

        for episode in tqdm(range(episodes), desc="Training Progress"):
            state = self.env.reset()
            action = self.select_action(state)
            done = False
            score = 0

            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        exit()
                if display_game:
                    self.env.render()

                # Take the action, observe the next state and reward
                next_state, reward, done = self.env.step(action)

                # Select the next action (SARSA-specific)
                next_action = self.select_action(next_state)
                
                # Calculate TD error for SARSA
                td_error = reward + self.discount_factor * self.q_table.get(next_state, [0])[next_action] - self.q_table.get(state, [0])[action]
                self.training_error.append(td_error)  # Store TD error

                # Update Q-value using SARSA update rule
                if state not in self.q_table:
                    self.q_table[state] = {a: 0.0 for a in range(len(self.action_space))}
                if next_state not in self.q_table:
                    self.q_table[next_state] = {a: 0.0 for a in range(len(self.action_space))}

                td_target = reward + self.discount_factor * self.q_table[next_state][next_action] * (not done)
                td_error = td_target - self.q_table[state][action]
                self.q_table[state][action] += self.learning_rate * td_error

                # Update state and action for the next step
                state = next_state
                action = next_action
                score += reward

            self.adjust_exploration_rate()
            train_scores.append(score)
            
        if plot_scores:
            print("Number of states:", len(self.q_table))
            self.plot_train_rewards(train_scores)
            self.plot_td_error()

        return self.q_table

    def plot_train_rewards(self, train_scores):
        """
        Plots the training scores (rewards) over episodes.

        Parameters:
        - train_scores (list): List of training scores (rewards) over episodes.
        """
        plt.figure(figsize=(10, 6))
        
        smoothing_window = 20
        smoothed_train_scores = np.convolve(
            train_scores, np.ones(smoothing_window) / smoothing_window, mode="same"
        )
        train_episodes = np.arange(1, len(train_scores) + 1)
        
        plt.plot(
            train_episodes,
            smoothed_train_scores,
            label="Training Scores",
            linewidth=1.5,
            color="blue",
        )
        
        plt.xlabel("Episodes", fontsize=12)
        plt.ylabel("Average Reward", fontsize=12)
        plt.title("Training Rewards Over Episodes", fontsize=14)
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.7)

        plt.tight_layout()
        plt.show()
        
    def plot_td_error(self):
        """Plot TD Error over training steps."""
        plt.figure(figsize=(10, 6))
        
        smoothing_window = 20
        smoothed_td_errors = np.convolve(
            self.training_error, np.ones(smoothing_window) / smoothing_window, mode="same"
        )
        training_steps = np.arange(1, len(self.training_error) + 1)
        
        plt.plot(
            training_steps,
            smoothed_td_errors,
            label="TD Error",
            linewidth=1.5,
            color="red",
        )
        
        plt.xlabel("Training Steps", fontsize=12)
        plt.ylabel("TD Error", fontsize=12)
        plt.title("Temporal Difference Error Over Training", fontsize=14)
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.7)

        plt.tight_layout()
        plt.show()

    def play_final_game(self):
        """
        Play the game using the learned Q-table.
        """
        menu_options = """Press a number on keyboard:
        1) Play Game
        2) Exit
        """
        self.env.final_show(self, menu_options)

        clock = pygame.time.Clock()
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    print("Quit event detected.")
                    running = False
                elif event.type == pygame.KEYDOWN:
                    self.handle_key_press(event.key, menu_options)

            clock.tick(20)
            
        pygame.quit()
        sys.exit()
        
            
    def handle_key_press(self, key, menu_options):
        """
        Handle key press events during gameplay.
        """
        if key == pygame.K_1:
            print("Starting game...")
            self.env.final_show(self, menu_options)
        elif key == pygame.K_2:
            print("Exiting game...")
            pygame.quit()
            sys.exit()
            
            

class PolicyIterationAgent(Agent):
    def __init__(self, game_env, threshold, discount_factor):
        super().__init__(game_env)
        self.threshold = threshold
        self.discount_factor = discount_factor
        # Initialize with a random policy
        self.policy = {state: np.random.choice(self.env.action_space) for state in self.generate_possible_states()}
        self.value_function = {state: 0.0 for state in self.generate_possible_states()}

    def select_action(self, state):
        """Select an action based on the current policy."""
        return self.policy[state]

    def update(self, state, action, reward, next_state, done):
        """Not used in Policy Iteration. Policy is updated directly in the policy_improvement() step."""
        pass

    # def get_possible_states(self):
    #     """Use the environment's current state as the possible state."""
    #     # This will return the current state, assuming the environment provides it
    #     return [self.env.get_current_state()]
    
    def generate_possible_states(self):
        """Generate a simplified set of possible states dynamically."""
        possible_states = []
        grid_size_x = self.env.window_width // self.env.square_size
        grid_size_y = self.env.window_height // self.env.square_size
        step_size = 2  # Increase step size to reduce the number of states
        for x in range(0, grid_size_x, step_size):
            for y in range(0, grid_size_y, step_size):
                possible_states.append((x, y))
        return possible_states
    

    def policy_evaluation(self):
        """Evaluate the current policy by calculating state values."""
        while True:
            delta = 0
            # for state in self.get_possible_states():
            for state in self.generate_possible_states():
                v = self.value_function[state]
                action = self.policy[state]
                # Get the next state and reward from the environment
                next_state, reward, done = self.env.step(action)
                # Bellman update for policy evaluation
                self.value_function[state] = reward + self.discount_factor * self.value_function.get(next_state, 0.0)
                delta = max(delta, abs(v - self.value_function[state]))
            if delta < self.threshold:
                break


    def policy_improvement(self):
        """Improve the policy by selecting the action with the maximum value."""
        stable = True
        for state in self.generate_possible_states():
            old_action = self.policy[state]
            # Evaluate all possible actions and select the best one
            action_values = []
            for action in self.env.action_space:
                next_state, reward, _ = self.env.step(action)
                action_values.append(reward + self.discount_factor * self.value_function.get(next_state, 0.0))
            best_action = np.argmax(action_values)
            self.policy[state] = best_action
            if old_action != best_action:
                stable = False
        return stable

    def plot_train_rewards(self, train_scores):
        """Plot training scores over episodes."""
        plt.figure(figsize=(10, 6))
        
        smoothing_window = 20
        smoothed_train_scores = np.convolve(
            train_scores, np.ones(smoothing_window) / smoothing_window, mode="same"
        )
        train_episodes = np.arange(1, len(train_scores) + 1)
        
        plt.plot(
            train_episodes,
            smoothed_train_scores,
            label="Training Scores",
            linewidth=1.5,
            color="blue",
        )
        
        plt.xlabel("Episodes", fontsize=12)
        plt.ylabel("Average Reward", fontsize=12)
        plt.title("Training Rewards Over Episodes", fontsize=14)
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.7)

        plt.tight_layout()
        plt.show()

    def play_final_game(self):
        """Play the final game with the learned policy."""
        menu_options = """Press a number on the keyboard:
        1) Play Game
        2) Exit
        """
        self.env.final_show(self, menu_options)

        clock = pygame.time.Clock()
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    print("Quit event detected.")
                    running = False
                elif event.type == pygame.KEYDOWN:
                    self.handle_key_press(event.key, menu_options)

            clock.tick(20)
            
        pygame.quit()
        sys.exit()

    def handle_key_press(self, key, menu_options):
        """Handle key press events during gameplay."""
        if key == pygame.K_1:
            print("Starting game...")
            self.env.final_show(self, menu_options)
        elif key == pygame.K_2:
            print("Exiting game...")
            pygame.quit()
            sys.exit()

    def train(self, episodes, display_game=False, plot_scores=True, display=True):
        """Train the agent using Policy Iteration."""
        train_scores = []

        for episode in tqdm(range(episodes), desc="Training Progress"):
            self.policy_evaluation()  # Policy Evaluation step
            stable = self.policy_improvement()  # Policy Improvement step

            # Optionally display the game
            if display_game:
                self.env.render()

            # Compute and store the score for the current episode
            score = 0
            for state in self.generate_possible_states():
                score += self.value_function[state]  # Sum up the value function for the episode
            train_scores.append(score)

            if stable:
                print(f"Policy has converged after {episode+1} episodes.")
                break

        # Plot training rewards if needed
        if plot_scores:
            self.plot_train_rewards(train_scores)

        return self.policy, self.value_function
