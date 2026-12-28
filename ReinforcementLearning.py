import argparse, imageio, numpy, os, random, time
os.environ["KERAS_BACKEND"] = "jax" # Not setdefault: the training step needs JAX (jax.value_and_grad)
import gymnasium as gym
import jax
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from collections import deque, namedtuple
from functools import partial
from pathlib import Path
from keras import ops
from keras.layers import Dense, Input
from keras.models import Sequential, load_model
from keras.optimizers import Adam # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.
from keras.utils import plot_model, set_random_seed
from tqdm import tqdm
from utils.GPU import UseCPU
from utils.FigureUtils import SaveOrShow

class ReinforcementLearning():
    """
    The [OpenAI's Gym Library](https://gymnasium.farama.org/environments/box2d/lunar_lander/) provides a wide variety of environments for reinforcement learning. To put it simply, an environment represents a problem or task to be solved. 
    In this app, we will try to solve the Lunar Lander environment using reinforcement learning.
    The goal of the Lunar Lander environment is to land the lunar lander safely on the landing pad on the surface of the moon. 
    The landing pad is designated by two flag poles and its center is at coordinates `(0,0)` but the lander is also allowed to land outside of the landing pad. 
    The lander starts at the top center of the environment with a random initial force applied to its center of mass and has infinite fuel. 
    The environment is considered solved if you get `200` points. 
    # Action Space
    The agent has four discrete actions available:
    * Do nothing.
    * Fire left engine.
    * Fire main engine.
    * Fire right engine.
    Each action has a corresponding numerical value:

    Do nothing = 0
    Fire left engine = 1
    Fire main engine = 2
    Fire right engine = 3

    # Observation Space
    The agent's observation space consists of a state vector with 8 variables:
    * Its coordinates (x, y). The landing pad is always at (0, 0).
    * Its linear velocities (vx, vy).
    * Its angle.
    * Its angular velocity.
    * Two booleans that represent whether each leg, left and right, is in contact with the ground or not.
    # Rewards
    After every step, a reward is granted. The total reward of an episode is the sum of the rewards for all the steps within that episode.
    For each step, the reward:
    - is increased/decreased the closer/further the lander is to the landing pad.
    - is increased/decreased the slower/faster the lander is moving.
    - is decreased the more the lander is tilted (angle not horizontal).
    - is increased by 10 points for each leg that is in contact with the ground.
    - is decreased by 0.03 points each frame a side engine is firing.
    - is decreased by 0.3 points each frame the main engine is firing.

    The episode receives an additional reward of -100 or +100 points for crashing or landing safely respectively.
    # Episode Termination
    An episode ends (i.e the environment enters a terminal state) if:
    * The lunar lander crashes (i.e if the body of the lunar lander comes in contact with the surface of the moon).
    * The absolute value of the lander's x-coordinate is greater than 1 (i.e. it goes beyond the left or right border)

    Check out the [Open AI Gym documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/) for a full description of the environment.

    # Interacting with the Gym Environment
    The Gym library implements the standard “agent-environment loop” formalism:
    In the standard “agent-environment loop” formalism, an agent interacts with the environment in discrete time steps t = 0, 1, 2, ...
    At each time step t, the agent uses a policy to select an action At based on its observation of the environment's state St.
    The agent receives a numerical reward Rt and on the next time step, moves to a new state S(t+1).

    # Exploring the Environment's Dynamics
    In Open AI's Gym environments, we use the `.step()` method to run a single time step of the environment's dynamics. The `.step()` method accepts an action and returns five values:
    * `observation` (**object**): an environment-specific object representing your observation of the environment. In the Lunar Lander environment this corresponds to a numpy array containing the positions and velocities 
                                  of the lander as described in section [Observation Space].
    * `reward` (**float**): amount of reward returned as a result of taking the given action. In the Lunar Lander environment this corresponds to a float of type `numpy.float64` as described in section [Rewards].
    * `terminated` (**boolean**): `True` when the episode has ended by itself: the lander has landed or crashed.
    * `truncated` (**boolean**): `True` when the episode was stopped because the time ran out, after `max_episode_steps`.
    * `info` (**dictionary**): diagnostic information useful for debugging. We won't be using this variable, but it is shown here for completeness.
    To begin an episode, we need to reset the environment to an initial state. We do this by using the `.reset()` method.

    Once the environment is reset, the agent can start taking actions in the environment by using the `.step()` method. Note that the agent can only take one action per time step. 
    # Deep Q-Learning
    In cases where both the state and action space are discrete we can estimate the action-value function iteratively by using the Bellman equation:

        new Q(s,a) = R + gamma * max(Q(s',a'))

    s' is the next state, and max takes the best of all the actions a' there. gamma is the discount factor: later points count a little less.

    This iterative method converges to the optimal action-value function Q*(s,a) after enough iterations. This means that the agent just needs to gradually explore the state-action space and keep updating the estimate of Q(s,a) until it converges to Q*(s,a). 
    However, in cases where the state space is continuous it becomes practically impossible to explore the entire state-action space. Consequently, this also makes it practically impossible to gradually estimate Q(s,a) until it converges to Q*(s,a).

    In the Deep Q-Learning, we solve this problem by using a neural network to estimate the action-value function: Q(s,a) ~= Q*(s,a).
    We call this neural network a Q-Network and it can be trained by adjusting its weights at each iteration to minimize the mean-squared error in the Bellman equation.

    Unfortunately, using neural networks in reinforcement learning to estimate action-value functions has proven to be highly unstable. 
    Luckily, there's a couple of techniques that can be employed to avoid instabilities. These techniques consist of using a ***Target Network*** and ***Experience Replay***.

    # Deep Q-Learning with Experience Replay
    Initialize Q-Network with random weights w
    Initialize Q-target Network with weights w~ = w
    for episode i = 1 to M do:
      Receive initial observation state S1
      for t = 1 to T do:
        Observe state St and choose action At using an epsilon-greedy policy
        Take action At in the environment, receive reward Rt and next state S(t+1)
        Store experience tuple (St, At, Rt, St+1) in memory buffer D
        Every C steps perform a learning update:
          Sample random mini-batch of experience tuples (Sj,Aj,Rj,Sj+1) from D <- _get_experiences()
          Set Yj = Rj if episode terminates at step j + 1. Otherwise set Yj = Rj + gamma * max(Q-target(Sj+1, a')) <- _compute_loss() & _agent_learn()
          Perform a gradient descent step on (Yj - Q(Sj,Aj;w)) ** 2 with respect to the Q-Network weights w <- _agent_learn()
          Update the weights of the Q-target Network using a soft-update <- _agent_learn()
      end
    end

    SOLVED:
    The goal is checked against the average of the last 100 landings. So one bad landing counts for one hundredth of that average.
    What one bad landing costs: suppose the good landings bring about 250 points each, which is roughly what your plot shows at the end. One of the 100 goes wrong and brings only 10 points:

    100 good landings:          100 × 250 / 100             = 250.0
    99 good ones and 1 bad one: (99 × 250 + 1 × 10) / 100   = 247.6

    The bad one has 240 points less than a good one, and 240 / 100 = 2.4. That's the "2 to 3 points". A real crash costs more: with -340 points, like the one at about episode 537, it's (250 + 340) / 100 = 5.9 points.
    What that means for a goal of 250:

    Bad landings among the last 100 (10 points each)	Average	Goal 230	    Goal 250
    0	                                                250.0	reached	        just reached
    1	                                                247.6	reached	        not reached
    5	                                                238.0	reached	        not reached
    8	                                                230.8	just reached	not reached
    9	                                                228.4	not reached	    not reached

    With a goal of 230, there's room for about 8 bad landings in 100. With 250, there's room for none, because the good landings themselves bring only about 250.
    A bad landing also stays in the average for the next 100 episodes. So a single one would delay the goal of 250 by up to 100 episodes, and by then the next one may have happened. 
    And during the training, a few actions are always random, which makes an occasional bad landing likely.

    "Might never be reached" is my estimate, not a certainty. If the good landings themselves got better, say 270 points on average, a goal of 250 would be possible.

    250 is the average of the good landings, and that already includes the very good ones:
    - Good landings bring between about 200 and 290 points.
    - Those with 290 are balanced by others with 210, so on average it's about 250.

    So the 290s are already used up to balance the 210s. To make up for a crash as well, the average of the good landings has to be above 250:

    Average of the good landings	Bad landings (10 points each) allowed in 100, for a goal of 250
    250 (my assumption)	            0
    255	                            2
    260	                            4
    270	                            7

    For example, with an average of 260 and 4 bad ones: (96 × 260 + 4 × 10) / 100 = 250.

    So is 250 achievable? It's possible, in two ways:
    - By getting better: with more training, the good landings may bring more points on average, for example by landing faster and using less fuel.
    - By luck: the average of 100 landings goes up and down by a few points. The training checks it after every episode and stops at the first time it reaches 250, so one lucky stretch is enough.

    The 250 is also only baed on the reading of the output plot, not an exact number. If it's really 255, there's already room for 2 bad landings.
    """
    MEMORY_SIZE = 100_000     # size of memory buffer
    GAMMA = 0.995             # discount factor
    ALPHA = 1e-3              # learning rate  
    NUM_STEPS_FOR_UPDATE = 4  # perform a learning update every C time steps
    MINIBATCH_SIZE = 64       # experiences in each learning update
    TAU = 1e-3                # soft update: how far the target network moves towards the Q-Network in each learning update
    E_DECAY = 0.995           # ε is multiplied by this after each episode
    E_MIN = 0.01              # the lowest ε
    SOLVED = 230.0            # the environment is solved with this many points on average. Raise the goal for better percentage of good landings but it trains longer.
    _model_path: str = None
    _mp4_path:str = None
    _experience: tuple = None
    _state_size: int = None
    _num_actions: int = None
    _q_network: Sequential = None
    _target_q_network: Sequential = None
    _optimizer = None
    _env = None
    _total_point_history: list = None
    _num_episodes: int = None
    _num_p_av: int = None    # number of total points to use for averaging
    _epsilon: float = None     # initial ε value for ε-greedy policy
    _fps:int = None
    # Create a memory buffer D with capacity N
    _memory_buffer = None
    def __init__(self, model_path: str, mp4_path:str, episodes:int, timesteps:int, averaging_points:int, epsilon:float, fps:int):
        self._env = gym.make('LunarLander-v3', render_mode="rgb_array", max_episode_steps=timesteps)
        # Experience Replay:
        # When an agent interacts with the environment, the states, actions, and rewards the agent experiences are sequential by nature. 
        # If the agent tries to learn from these consecutive experiences it can run into problems due to the strong correlations between them. 
        # To avoid this, we employ a technique known as **Experience Replay** to generate uncorrelated experiences for training our agent. 
        # Experience replay consists of storing the agent's experiences (i.e the states, actions, and rewards the agent receives) in a memory buffer and then sampling a random mini-batch of experiences from the buffer to do the learning.
        # The experience tuples $(S_t, A_t, R_t, S_{t+1})$ will be added to the memory buffer at each time step as the agent interacts with the environment.
        # For convenience, we will store the experiences as named tuples.
        # The `done` variable is a Boolean variable that takes the value `True` when an episode terminates at step j+1 and it is `False` otherwise.
        self._experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done"])
        self._model_path = model_path
        self._mp4_path = mp4_path
        self._state_size = self._env.observation_space.shape
        self._num_actions = self._env.action_space.n
        self._num_episodes: int = episodes
        self._num_p_av: int = averaging_points    # number of total points to use for averaging
        self._epsilon: float = epsilon     # initial ε value for ε-greedy policy
        self._fps = fps
        self._memory_buffer = deque(maxlen=self.MEMORY_SIZE)
        self._total_point_history = []
        if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...")
            self._q_network = load_model(self._model_path)
        print('State Shape:', self._state_size)
        print('Number of actions:', self._num_actions)

    def BuildTrainModels(self, retrain:bool = False):
        print(f"\n=== {self.BuildTrainModels.__name__} ===")
        new_model:bool = not self._q_network or retrain # retrain: start again from random weights, not from the saved model
        if new_model:
            # Create the Q-Network and the target Q^-Network
            self._q_network = self._create_network("Q-Network")
            self._target_q_network = self._create_network("Target-Q-Network")
            # Set the target network weights equal to the Q-Network weights
            self._target_q_network.set_weights(self._q_network.get_weights())
            self._optimizer = Adam(learning_rate=self.ALPHA) # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.
            self._optimizer.build(self._q_network.trainable_variables)
        self._q_network.summary()
        plot_model(self._q_network, to_file="output/lunar_lander_model.png", show_shapes=True, show_dtype=True, show_layer_names=True, rankdir="TB", expand_nested=True, show_layer_activations=True)
        if new_model:
            start = time.time()
            # JAX functions can't change the networks. They get the weights, and return the new ones
            weights = [v.value for v in self._q_network.trainable_variables]
            target_weights = [v.value for v in self._target_q_network.trainable_variables]
            optimizer_state = [v.value for v in self._optimizer.variables]
            progress = tqdm(range(self._num_episodes))
            for i in progress:

                # Reset the environment to the initial state and get the initial state
                state, _ = self._env.reset(seed=i)
                total_points = 0
                done = False
                t = 0

                while not done:
                    # It's about how the lander chooses its next action. At every step, it does one of two things:
                    # - A random action: it picks one of the four actions blindly, like rolling dice.
                    # - The best action it knows: it asks the network which action should bring the most points.

                    # The share is how often it picks a random one. In the code, that's epsilon (ε) in the following formula
                    # It starts at 1.0, so 100% of the actions are random. After each episode it's multiplied by 0.995 (E_DECAY), so it slowly gets smaller:
                    # After episode         Random actions  Actions chosen by the network
                    # 0                     100%            0%
                    # 100                   61%             39%
                    # 250                   29%             71%
                    # 400                   13%             87%
                    # 531 (your run ended)  7%              93%

                    # So during the first 100 episodes, more than half of all actions were still dice rolls. That alone makes good landings nearly impossible, however much the network has learned. 
                    # It's one reason why the output plot shows mostly crashes there.
                    # Why use random actions at all? At the start, the network knows nothing, so its "best" action is meaningless. 
                    # Trying things at random shows it what works: for example, that firing the main engine near the ground slows the fall. 
                    # The more it has learned, the less it needs to experiment.
                    # The share never drops below 1% (E_MIN), so it always keeps trying something new now and then. In Evaluate, it's 0%: there, only the network decides.

                    # From the current state S choose an action A using an ε-greedy policy
                    action = random.randrange(self._num_actions) if random.random() < self._epsilon else self._get_action(weights, state)

                    # Take action A and receive reward R and the next state S'
                    # terminated: landed or crashed. truncated: out of time, after max_episode_steps
                    next_state, reward, terminated, truncated, _ = self._env.step(action)

                    # Store experience tuple (S,A,R,S') in the memory buffer.
                    # We store the done variable as well for convenience. Only terminated: when the time runs out, more points could still have followed
                    self._memory_buffer.append(self._experience(state, action, reward, next_state, terminated))

                    # Only update the network every NUM_STEPS_FOR_UPDATE time steps.
                    t += 1
                    if t % self.NUM_STEPS_FOR_UPDATE == 0 and len(self._memory_buffer) > self.MINIBATCH_SIZE:
                        # Sample random mini-batch of experience tuples (S,A,R,S') from D,
                        # set the y targets, perform a gradient descent step,
                        # and update the network weights.
                        weights, target_weights, optimizer_state = self._agent_learn(weights, target_weights, optimizer_state, self._get_experiences())

                    state = next_state
                    total_points += reward
                    done = terminated or truncated

                self._total_point_history.append(total_points)
                av_latest_points = numpy.mean(self._total_point_history[-self._num_p_av:])

                # Update the ε value
                self._epsilon = max(self.E_MIN, self.E_DECAY * self._epsilon)

                progress.set_postfix_str(f"average of the last {self._num_p_av} episodes: {av_latest_points:.2f}")
                if (i+1) % self._num_p_av == 0:
                    progress.write(f"Episode {i+1} | Total point average of the last {self._num_p_av} episodes: {av_latest_points:.2f}")

                # We will consider that the environment is solved if we get an
                # average of 200 points in the last 100 episodes.
                if i+1 >= self._num_p_av and av_latest_points >= self.SOLVED:
                    progress.write(f"Environment solved in {i+1} episodes!")
                    break
            progress.close()
            tot_time = time.time() - start
            print(f"\nTotal Runtime: {tot_time:.2f} s ({(tot_time/60):.2f} min)")
            for variable, value in zip(self._q_network.trainable_variables, weights):
                variable.assign(value)
            if self._model_path:
                self._q_network.save(self._model_path)
                print(f"Model saved to {self._model_path}.")
            self._plot_history(self._total_point_history, window_size=self._num_p_av)
            self._create_video()

    def Evaluate(self, episodes:int = 100):
        """
        Lands `episodes` times without random actions, from starting positions which the training hasn't used.
        """
        print(f"\n=== {self.Evaluate.__name__} ===")
        weights = [v.value for v in self._q_network.trainable_variables]
        points = []
        for i in range(episodes):
            state, _ = self._env.reset(seed=1_000_000 + i)
            total_points, done = 0, False
            while not done:
                state, reward, terminated, truncated, _ = self._env.step(self._get_action(weights, state))
                total_points += reward
                done = terminated or truncated
            points.append(total_points)
        points = numpy.array(points)
        print(f"{episodes} landings: {points.mean():.0f} points on average, from {points.min():.0f} to {points.max():.0f}. {(points >= self.SOLVED).mean():.0%} have at least {self.SOLVED:.0f} points")

    def _create_network(self, name:str) -> Sequential:
        return Sequential([
            Input(shape=self._state_size),
            Dense(64, activation = 'relu'),
            Dense(64, activation = 'relu'),
            Dense(self._num_actions, activation = 'linear')
            ], name=name)

    def _get_action(self, weights, state) -> int:
        """
        The action with the highest Q value in this state.
        """
        return int(self._q_values(weights, state[None])[0].argmax()) # state[None]: a batch of one state

    @partial(jax.jit, static_argnums=0)
    def _q_values(self, weights, states):
        """
        The Q-Network's Q(s,a) of every action, with the given weights. Shape (batch, num_actions)
        """
        return self._q_network.stateless_call(weights, [], states)[0]

    def _get_experiences(self) -> tuple:
        """
        A random mini-batch of experiences, as one array each for the states, actions, rewards, next states and done values.
        """
        states, actions, rewards, next_states, done_vals = zip(*random.sample(self._memory_buffer, k=self.MINIBATCH_SIZE))
        return numpy.array(states, "float32"), numpy.array(actions, "int32"), numpy.array(rewards, "float32"), numpy.array(next_states, "float32"), numpy.array(done_vals, "float32")

    def _compute_loss(self, weights, target_weights, experiences):
        """
        Calculates the loss.
        Implement line y[j] = R[j] of the Deep Q-Learning with Experience Replay algorithm and compute the loss between the y targets and the Q(s,a) values.
        This function takes in a mini-batch of experience tuples. This mini-batch of experience tuples is unpacked to extract the `states`, `actions`, `rewards`, `next_states`, and `done_vals`. 
        Keep in mind that the sizes of these variables depend on the mini-batch size. For example, if the mini-batch size is `64` then both `rewards` and `done_vals` will have `64` elements.
        Using `if/else` statements to set the $y$ targets will not work when the variables are tensors with many elements. However, notice that you can use the `done_vals` to implement the above in a single line of code. 
        To do this, recall that the `done` variable is a Boolean variable that takes the value `True` when an episode terminates at step j+1 and it is `False` otherwise. 
        Use the factor `(1 - done_vals)` to implement the above in a single line of code. `(1 - done_vals)` has a value of `0` when `done_vals` is `True` and a value of `1` when `done_vals` is `False`.
        Compute the loss by calculating the Mean-Squared Error (`MSE`) between the `y_targets` and the `q_values`

        Args:
        weights: The weights of the Q-Network
        target_weights: The weights of the target Q^-Network
        experiences: (tuple) tuple of ["state", "action", "reward", "next_state", "done"] arrays

        Returns:
        loss: the Mean-Squared Error between the y targets and the Q(s,a) values.

        Setting the Y targets equal to:
        Y = Rj (if episode terminates at step j + 1)
        Y = Rj + gamma * max(Q^(Sj+1, a')) otherwise

        An if/else doesn't work for arrays with many elements. But done_vals is 1 when an episode terminates at step j+1, and 0 otherwise.
        So the factor (1 - done_vals) is 0 or 1, and does the same in a single line of code.
        """
        # Unpack the mini-batch of experience tuples
        states, actions, rewards, next_states, done_vals = experiences

        # Compute max Q^(s,a)
        max_qsa = ops.max(self._target_q_network.stateless_call(target_weights, [], next_states)[0], axis=-1)

        # Set y = R if episode terminates, otherwise set y = R + γ max Q^(s,a).
        y_targets = rewards + (1 - done_vals) * self.GAMMA * max_qsa

        # Get the q_values of the actions taken, to match y_targets
        q_values = self._q_network.stateless_call(weights, [], states)[0]
        q_values = ops.take_along_axis(q_values, actions[:, None], axis=-1)[:, 0]

        # Compute the loss
        return ops.mean(ops.square(y_targets - q_values))

    # jax.jit compiles the function on its first call, like @tf.function. static_argnums=0: self isn't an array
    @partial(jax.jit, static_argnums=0)
    def _agent_learn(self, weights, target_weights, optimizer_state, experiences) -> tuple:
        """
        One learning update. Returns the new weights of both networks, and the new state of the optimizer.
        This function implements the last 3 lines of the Deep Q-Learning with Experience Replay algorithm. It will update the weights of the Q and target ^Q networks using a custom training loop. 
        Because we are using a custom training loop we need to retrieve the gradients via a `jax.grad`, and then call `optimizer.stateless_apply()` to update the weights of our Q-Network.
        """
        # Get the gradients of the loss with respect to the weights. jax.grad only does so for the first argument
        gradients = jax.grad(self._compute_loss)(weights, target_weights, experiences)

        # Update the weights of the q_network.
        weights, optimizer_state = self._optimizer.stateless_apply(optimizer_state, gradients, weights)

        # Soft update of the weights of the target q_network: w~ = tau * w + (1 - tau) * w~
        target_weights = [self.TAU * w + (1 - self.TAU) * target for w, target in zip(weights, target_weights)]
        return weights, target_weights, optimizer_state

    def _plot_history(self, point_history, **kwargs):
        """
        Plots the total number of points received by the agent after each episode together
        with the moving average (rolling mean). 

        Args:
            point_history (list):
                A list containing the total number of points the agent received after each
                episode.
            **kwargs: optional
                window_size (int):
                    Size of the window used to calculate the moving average (rolling mean).
                    This integer determines the fixed number of data points used for each
                    window. The default window size is set to 10% of the total number of
                    data points in point_history, i.e. if point_history has 200 data points
                    the default window size will be 20.
                lower_limit (int):
                    The lower limit of the x-axis in data coordinates. Default value is 0.
                upper_limit (int):
                    The upper limit of the x-axis in data coordinates. Default value is
                    len(point_history).
                plot_rolling_mean_only (bool):
                    If True, only plots the moving average (rolling mean) without the point
                    history. Default value is False.
                plot_data_only (bool):
                    If True, only plots the point history without the moving average.
                    Default value is False.
        """

        lower_limit = 0
        upper_limit = len(point_history)

        window_size = (upper_limit * 10) // 100

        plot_rolling_mean_only = False
        plot_data_only = False

        if kwargs:
            if "window_size" in kwargs:
                window_size = kwargs["window_size"]

            if "lower_limit" in kwargs:
                lower_limit = kwargs["lower_limit"]

            if "upper_limit" in kwargs:
                upper_limit = kwargs["upper_limit"]

            if "plot_rolling_mean_only" in kwargs:
                plot_rolling_mean_only = kwargs["plot_rolling_mean_only"]

            if "plot_data_only" in kwargs:
                plot_data_only = kwargs["plot_data_only"]

        points = point_history[lower_limit:upper_limit]

        # Generate x-axis for plotting.
        episode_num = [x for x in range(lower_limit, upper_limit)]

        # Use Pandas to calculate the rolling mean (moving average).
        rolling_mean = pd.DataFrame(points).rolling(window_size).mean()

        fig = plt.figure(figsize=(10, 7), facecolor="white")

        if plot_data_only:
            plt.plot(episode_num, points, linewidth=1, color="cyan")
        elif plot_rolling_mean_only:
            plt.plot(episode_num, rolling_mean, linewidth=2, color="magenta")
        else:
            plt.plot(episode_num, points, linewidth=1, color="cyan")
            plt.plot(episode_num, rolling_mean, linewidth=2, color="magenta")

        text_color = "black"

        ax = plt.gca()
        ax.set_facecolor("black")
        plt.grid()
        plt.title("Lunar Lander: Deep Q-Learning", color=text_color, fontsize=30, fontweight="bold")
        plt.xlabel("Episode", color=text_color, fontsize=30)
        plt.ylabel("Total Points", color=text_color, fontsize=30)
        yNumFmt = mticker.StrMethodFormatter("{x:,}")
        ax.yaxis.set_major_formatter(yNumFmt)
        ax.tick_params(axis="x", colors=text_color)
        ax.tick_params(axis="y", colors=text_color)
        SaveOrShow(fig, "output/lunar_lander_history.png")

    def _create_video(self):
        """
        Creates a video of one landing. The agent uses the q_network to map states to Q values, and a greedy policy to choose its actions
        (i.e it will choose the actions that yield the maximum Q values).

        Saved as a GIF, next to the path of the mp4 and with the same name.
        """
        weights = [v.value for v in self._q_network.trainable_variables]
        # macro_block_size: the frames are 600 x 400 pixels. By default, imageio would resize them to multiples of 16
        #with imageio.get_writer(self._mp4_path, fps=self._fps, macro_block_size=8) as video:
        # GitHub shows a GIF in README.md, but not an mp4. duration: milliseconds per frame. loop=0: repeat forever
        gif_path = Path(self._mp4_path).with_suffix(".gif")
        with imageio.get_writer(gif_path, duration=1000 / self._fps, loop=0) as video:
            done = False
            state, _ = self._env.reset(seed=2_000_000)
            video.append_data(self._env.render())
            while not done:
                state, _, terminated, truncated, _ = self._env.step(self._get_action(weights, state))
                video.append_data(self._env.render())
                done = terminated or truncated
        print(f"Video saved to {gif_path}.")

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='Lunar Lander Reinforcement Learning')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    args = parser.parse_args()
    UseCPU() # The network is tiny, and is called for every single step of the simulation, which runs on the CPU. For a GPU, each state would have to be sent there and back
    set_random_seed(0)
    # def __init__(self, model_path: str, mp4_path:str, episodes:int, timesteps:int, averaging_points:int, epsilon:float, fps:int):
    reinforcement = ReinforcementLearning("models/lunar_lander.keras", "output/lunar_lander.mp4", 2000, 1000, 100, 1.0, 50) # 50 fps: the speed of the simulation
    reinforcement.BuildTrainModels(args.retrain)
    reinforcement.Evaluate()
