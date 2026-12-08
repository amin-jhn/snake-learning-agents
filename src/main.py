import argparse
from Graphics.SnakeGameEnv import SnakeEnv
from Agents import QLearningAgent, SARSAAgent, PolicyIterationAgent
import pandas as pd
import pygame

def main(args):
    pygame.init()
    environment = SnakeEnv()

    environment.speed = 30
    environment.window_height = 440
    environment.window_width = 440

    learner = QLearningAgent(
        game_env=environment,
        learning_rate=args.learning_rate,
        discount_factor=args.discount_factor,
        exploration_rate=args.exploration_rate,
        epsilon_decay_rate=args.epsilon_decay_rate,
        min_epsilon=args.min_epsilon
    )

    # learner = SARSAAgent(
    #     game_env=environment,
    #     learning_rate=args.learning_rate,
    #     discount_factor=args.discount_factor,
    #     exploration_rate=args.exploration_rate,
    #     epsilon_decay_rate=args.epsilon_decay_rate,
    #     min_epsilon=args.min_epsilon
    # )

    # learner = PolicyIterationAgent(
    #     game_env=environment,
    #     threshold=1e-6,
    #     discount_factor=args.discount_factor
    # )

    q_table = learner.train(
        episodes=args.episodes,
        display_game=args.display,
        plot_scores=args.plot_scores,
        display=args.display
    )



    if q_table is None:
        print("The Q-learning method returned None. Check the implementation.")

    q_table_df = pd.DataFrame(
        [(state_action[0], state_action[1], value) for state_action, value in q_table.items()],
        columns=["State", "Action", "Value"]
    )

    print("Q-table DataFrame:\n%s", q_table_df)

    # Play the game with the learned Q-table
    if args.final_show:
        print("Playing final game")
        learner.play_final_game()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate an RL agent for Snake.")
    parser.add_argument("--load_existing_policy", action="store_true", default=False, help="Load existing policy.")
    parser.add_argument("--display", action=argparse.BooleanOptionalAction, default=False, help="Display the game during training.")
    parser.add_argument("--final-show", "--final_show", action=argparse.BooleanOptionalAction, default=True, help="Play a final game with the learned policy.")
    parser.add_argument("--plot-scores", "--plot_scores", action=argparse.BooleanOptionalAction, default=True, help="Plot training scores.")

    # Q-learning train arguments
    parser.add_argument("--episodes", type=int, default=500, help="Number of training episodes.")
    parser.add_argument("--learning_rate", type=float, default=0.1, help="Learning rate.")
    parser.add_argument("--discount_factor", type=float, default=0.99, help="Discount factor for future rewards.")
    parser.add_argument("--exploration_rate", type=float, default=1.0, help="Initial exploration rate.")
    parser.add_argument("--epsilon_decay_rate", type=float, default=0.95, help="Decay rate of exploration.")
    parser.add_argument("--min_epsilon", type=float, default=0.01, help="Minimum exploration rate.")

    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least one")
    main(args)
