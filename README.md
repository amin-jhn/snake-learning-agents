# Snake Learning Agents

An AI course project that uses the Snake game to explore tabular reinforcement learning. A Pygame environment exposes a compact state representation, relative turning actions, collision and food rewards, and an optional visualization of the learned policy.

## Run

Use Python 3.11 or 3.12. From the repository root, install the dependencies and train the Q-learning agent.

~~~sh
python -m pip install -r requirements.txt
python src/main.py --episodes 500
~~~

Training runs without drawing each step by default. After training, the program plots the scores and opens the game replay. Use `--display` to render during training or run a short session without plots or replay.

~~~sh
python src/main.py --episodes 20 --no-plot-scores --no-final-show
~~~

## Files

| Path | Purpose |
| --- | --- |
| [src/main.py](src/main.py) | CLI and Q-learning training entry point |
| [src/Agents.py](src/Agents.py) | Q-learning, SARSA, and experimental policy iteration classes |
| [src/Graphics/SnakeGameEnv.py](src/Graphics/SnakeGameEnv.py) | Snake environment, state features, and rendering |
| [reports/course-report.fa.pdf](reports/course-report.fa.pdf) | Course report in Persian |
