# N-Arm Bandit Simulation

This project implements a simulation of the N-Arm Bandit problem using Rust. It explores different algorithms for balancing exploration and exploitation in reinforcement learning.

## Features

-   **Algorithms**:
    -   Epsilon-Greedy (with customizable epsilon values)
    -   Upper Confidence Bound (UCB)
-   **Simulation Parameters**:
    -   Default: 10 arms, 2000 bandits, 1000 steps
-   **Data Processing**: Uses `polars` for efficient data handling.
-   **Visualization**: Generates interactive HTML plots using `plotly`.

## Project Structure

-   `src/lib.rs`: Contains the core `NArmBandit` struct and algorithm implementations.
    -   `new`: Initializes the bandit environment.
    -   `get_reward`: Simulates pulling an arm (Gaussian distribution).
    -   `epsilon_greedy`: Implementation of the epsilon-greedy strategy.
    -   `upper_confidence_bound`: Implementation of the UCB strategy.
-   `src/main.rs`: The main entry point that runs simulations and generates plots.

## Algorithms Implemented

### Epsilon-Greedy
This algorithm chooses a random action with probability epsilon and the greedy action (best known) with probability 1-epsilon. The simulation runs with epsilon values of 0.0 (pure greedy), 0.01, and 0.1.

### Upper Confidence Bound (UCB)
This algorithm selects actions based on their estimated value plus an exploration bonus that grows with the uncertainty of the estimate. It is implemented with a confidence parameter c=2.0.

## Dependencies

-   `ndarray` and `ndarray-rand`: For numerical operations and random number generation.
-   `polars`: For DataFrame manipulation.
-   `plotly`: For creating visualization plots.

## Usage

To runs the simulation:

```bash
cargo run
```

This will execute the simulations defined in `src/main.rs` and generate two HTML files in the project root:

1.  `avg_rewards.html`: A plot showing the average rewards gathered over time for each algorithm configuration.
2.  `optimal_action_percent.html`: A plot showing the percentage of times the optimal action was selected over time.

Open these HTML files in a web browser to view the results.
