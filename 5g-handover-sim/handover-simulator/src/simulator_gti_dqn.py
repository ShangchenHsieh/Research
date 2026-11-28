#usr/bin/env python3
# encoding: utf-8

# File for the implementation of the DQN algorithm for the handover simulator
from environment import Environment
from dqn import DQNAgent
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import simulator_common
from scoring import calculate_algorithm_score
from utils import get_gnb_data


def weighted_avg(df, value_column, weight_column):
    weighted_sum = (df[value_column] * df[weight_column]).sum()
    weight_sum = df[weight_column].sum()
    if weight_sum == 0:
        return float("nan")
    return weighted_sum / weight_sum

os.environ["KERAS_BACKEND"] = "jax"
ALGORITHM = "DDQN"
# Table 6 (Rua-Estevez et al., OJCOMS 2026): 100 measurement intervals per episode. Used to mark
# episode ends (epsilon decay, target sync) during the online evaluation, which is one long pass.
EVAL_EPISODE_INTERVALS = 100


def thin_dataframes(simDataframes, stride):
    """Keep the first interval of each consecutive group of `stride` intervals, re-indexed from 0.

    stride=100 gives the paper's "reduced 100-fold sample" used for offline training
    (Rua-Estevez et al., OJCOMS 2026, Sec. V-A). The input frames are not modified.
    """
    return [[df.iloc[::stride].reset_index(drop=True) for df in ue_dfs] for ue_dfs in simDataframes]


def step_throughput(env, nUEs):
    """Aggregate throughput (bit/s) of the interval that env.step() has just processed: the sum over
    UEs of the trace throughput of each UE's serving gNB. A UE with no serving gNB (-1) adds 0.
    Read-only: the environment state is not changed."""
    k = env.current_interval - 1
    return float(sum(get_gnb_data(gnb, env.dataframe[ue], k)["Throughput"]
                     for ue, gnb in enumerate(env.connections[:nUEs]) if gnb != -1))


def train_agents(env, agents, intervals, episodes, nUEs):
    """Offline training loop of the released code. One episode = one pass over `intervals`.

    Changes from the released loop:
    - Throughput: the released loop averaged an `episode_traces` list that was never filled, so
      every episode's throughput was NaN; it now averages step_throughput() over the episode.
    - Terminal transition: the released loop stored every transition with done=False, broke out
      of the UE loop at the end (so only UE 0 stored the last transition), and then ran one more
      step on the reset environment. Now every UE stores the last transition with done=True and
      the episode ends there.
    - Each agent's end_episode() (epsilon decay, target sync; Table 6) runs once per episode.

    Returns the per-episode mean reward, the per-episode mean aggregate throughput (bit/s) and
    the last episode's per-UE reward lists.
    """
    rewards = []
    thr_episode_list = []
    episode_rewards = [[] for _ in range(nUEs)]
    for e in range(episodes):

        env.reset()
        episode_rewards = [[] for _ in range(nUEs)]
        step_thr = []

        for i,_ in enumerate(intervals):
            # Initialize lists for observations, actions and next observations
            observations, actions, next_observations = [], [], []

            for ue_id in range(nUEs):
                # Get the current interval and observation for the current UE
                observation = env.get_observation(ue_id)

                # Select an action using the DQN agent and set the action in the environment.
                # The stored action is the executed one (min_stay may hold the serving gNB).
                action = env.allowed_action(ue_id, agents[ue_id].act(observation))
                env.set_action(ue_id, action)

                # Append to the lists
                observations.append(observation)
                actions.append(action)
            # Step the environment once, outside of the UEs loop
            env.step()
            step_thr.append(step_throughput(env, nUEs))
            done = env.is_done()

            for ue_id in range(nUEs):
                # Get the next observation for the current UE and the reward
                next_observation = env.get_observation(ue_id)
                reward = env.get_reward(ue_id)

                # Append to the lists and the episode rewards
                next_observations.append(next_observation)
                episode_rewards[ue_id].append(reward)

                # Remember the state, action, reward, next state, and done
                agents[ue_id].remember(observations[ue_id], actions[ue_id], reward, next_observations[ue_id], done)

                # Replay every 100 intervals (batch size 100, Table 6)
                if i % 100 == 0 and len(agents[ue_id].memory) > 100:
                    agents[ue_id].replay(100)

            if done:
                env.reset()
                break
        for agent in agents:
            agent.end_episode()
        episode_mean_reward = np.mean([np.mean(rewards) for rewards in episode_rewards])
        print(f"Episode {e} - Interval {i} - Mean Reward: {episode_mean_reward}")
        rewards.append(episode_mean_reward)

        thr_episode_list.append(np.mean(step_thr))
    return rewards, thr_episode_list, episode_rewards


def evaluate_agents(env, agents, nUEs, episode_rewards, online=True):
    """Evaluation pass of the released code over the whole trace of `env`.

    online=True (released code, paper's online stage): the agents keep storing experience and
    training while they run; each agent's end_episode() runs every EVAL_EPISODE_INTERVALS. online=False (frozen policy): greedy actions (epsilon 0), no
    remember(), no replay(). Rewards are appended to `episode_rewards`, as in the released code.
    Returns the recorded per-UE traces.
    """
    if not online:
        for agent in agents:
            agent.epsilon = 0.0
    env.reset()

    env.start_trace_recording()
    # execute one episode to save the traces
    while not env.is_done():
        observations, actions, next_observations = [], [], []
        i,_ = env.get_current_interval()
        for ue_id in range(nUEs):
            # Get the current interval and observation for the current UE
            observation = env.get_observation(ue_id)

            # Select an action using the DQN agent and set the action in the environment.
            # The stored action is the executed one (min_stay may hold the serving gNB).
            action = env.allowed_action(ue_id, agents[ue_id].act(observation))
            env.set_action(ue_id, action)

            # Append to the lists
            observations.append(observation)
            actions.append(action)

        # Step the environment once, outside of the UEs loop
        env.step()

        for ue_id in range(nUEs):
            # Get the next observation for the current UE and the reward
            next_observation = env.get_observation(ue_id)
            reward = env.get_reward(ue_id)

            # Append to the lists and the episode rewards
            next_observations.append(next_observation)
            episode_rewards[ue_id].append(reward)

            # Check if the episode is done
            done = env.is_done()

            if online:
                # Remember the state, action, reward, next state, and done
                agents[ue_id].remember(observations[ue_id], actions[ue_id], reward, next_observations[ue_id], done)

                # Each 32 samples replay the memory
                if i % 100 == 0 and len(agents[ue_id].memory) > 100:
                    agents[ue_id].replay(100)

                if (i + 1) % EVAL_EPISODE_INTERVALS == 0:
                    agents[ue_id].end_episode()

        done = env.is_done()

        # Reset the environment if done
        if done:
            env.reset()
            break
    env.stop_trace_recording()
    return env.get_traces()



def _state_path(folder, ue_id):
    return os.path.join(folder, f"agent_state_{ue_id}.npz")


def save_agents(agents, folder):
    """Save each agent (agent k -> UE k): policy and target weights with the released file names
    (the policy file includes the Adam optimizer state), plus agent_state_<k>.npz with epsilon,
    the replay and episode counters and the replay memory, so a reloaded agent continues where it stopped."""
    os.makedirs(folder, exist_ok=True)
    for ue_id, agent in enumerate(agents):
        agent.policy_net.save_weights(os.path.join(folder, f"agent_model_{ue_id}.weights.h5"))
        agent.target_net.save_weights(os.path.join(folder, f"agent_target_model_{ue_id}.weights.h5"))
        memory = list(agent.memory)
        np.savez(_state_path(folder, ue_id),
                 epsilon=np.float64(agent.epsilon),
                 replay_counter=np.int64(getattr(agent, "replay_counter", 0)),
                 episode_counter=np.int64(getattr(agent, "episode_counter", 0)),
                 states=np.array([m[0] for m in memory]),
                 actions=np.array([m[1] for m in memory], dtype=np.int64),
                 rewards=np.array([m[2] for m in memory], dtype=np.float64),
                 next_states=np.array([m[3] for m in memory]),
                 dones=np.array([m[4] for m in memory], dtype=bool))


def _build_optimizer(net):
    """Build a Keras optimizer before load_weights, so its saved variables (Adam moments) are restored."""
    optimizer = getattr(net, "optimizer", None)
    if optimizer is not None and hasattr(optimizer, "build") and not getattr(optimizer, "built", False):
        optimizer.build(net.trainable_variables)


def load_agents(agents, folder):
    """Load agent k's policy and target weights from UE k's files in `folder` (written by save_agents
    or by the released code). Raises FileNotFoundError listing every missing file."""
    paths = [(os.path.join(folder, f"agent_model_{k}.weights.h5"),
              os.path.join(folder, f"agent_target_model_{k}.weights.h5")) for k in range(len(agents))]
    missing = [os.path.basename(p) for pair in paths for p in pair if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"saved DDQN model in {folder} lacks: {', '.join(missing)}")
    no_state = []
    for ue_id, (agent, (policy_path, target_path)) in enumerate(zip(agents, paths)):
        _build_optimizer(agent.policy_net)
        agent.policy_net.load_weights(policy_path)
        agent.target_net.load_weights(target_path)
        state_path = _state_path(folder, ue_id)
        if not os.path.isfile(state_path):
            no_state.append(ue_id)
            continue
        s = np.load(state_path)
        agent.epsilon = float(s["epsilon"])
        agent.replay_counter = int(s["replay_counter"])
        if "episode_counter" in s.files:  # absent in files saved before the per-episode schedule
            agent.episode_counter = int(s["episode_counter"])
        agent.memory = [[st, int(a), float(r), nst, bool(d)] for st, a, r, nst, d in
                        zip(s["states"], s["actions"], s["rewards"], s["next_states"], s["dones"])]
    if no_state:
        print(f"Note: no agent_state file for agents {no_state} in {folder} (weights saved by the released code?): "
              "keeping epsilon, replay counter and empty replay memory as constructed")


def simulate_gti_dqn_handover(nUEs=False,debug=False,traces_sim_folder=str, nGnbs=int, interval=float ,simDataframes=None ,intervals=None ,scenario=None, packetSize=int, penalty_dict=None, penalty_time=0.1,
                              *, episodes=900, train_stride=1, online_eval=True, load_dir=None,
                              min_stay=0, train_dataframes=None):
    """Train the multi-agent DDQN, then evaluate it on the full trace.

    Keyword-only schedule parameters (defaults = released code):
        episodes: number of offline training episodes.
        train_stride: 1 trains every episode on the full trace (released code); 100 trains on the
            paper's 100-fold sample (first interval of each group of 100; OJCOMS 2026, Sec. V-A).
        online_eval: True keeps learning during evaluation (released code, paper's online stage);
            False evaluates a frozen, greedy policy.
        load_dir: None trains (released code). A folder with saved agents (agent_model_<ue>.weights.h5,
            agent_target_model_<ue>.weights.h5) skips training and evaluates the loaded agents.
        min_stay: minimum number of intervals on a gNB before the next handover (Environment).
            0 = released code (a handover is possible at every interval).
        train_dataframes: traces of another mobility realization (same UEs and gNBs) to train on.
            None = released code (training uses `simDataframes`, the evaluation trace).

    Saved weights: train_results/ after training; train_results/after_eval/ after online evaluation.
    """
    # create result folder if not exists
    result_folder_path = traces_sim_folder + "/results"
    print(result_folder_path)
    if not os.path.exists(traces_sim_folder):
        os.makedirs(traces_sim_folder)
        
    result_folder_path = result_folder_path + "/DDQN"
    if not os.path.exists(result_folder_path):
        os.makedirs(result_folder_path)
        
    
    
    # Create the environment
    env_kw = dict(penalty_dict=penalty_dict, penalty_time=penalty_time, min_stay=min_stay)
    env = Environment(simDataframes, intervals, scenario, nUEs, interval, packetSize, **env_kw)
    # Training environment: the evaluation trace (released code) or a held-out trace, in full
    # (released code) or thinned (paper).
    if train_dataframes is None:
        train_source, source_intervals = simDataframes, intervals
    else:
        train_source = train_dataframes
        source_intervals = train_dataframes[0][0]["Time"].unique()
    if train_stride > 1 or train_dataframes is not None:
        train_intervals = source_intervals[::train_stride]
        train_env = Environment(thin_dataframes(train_source, train_stride), train_intervals, scenario, nUEs, interval, packetSize, **env_kw)
    else:
        train_env, train_intervals = env, intervals
    print(f"DDQN schedule: {episodes} episodes x {len(train_intervals)} intervals (stride {train_stride}, "
          f"{'held-out' if train_dataframes is not None else 'evaluation'} trace); "
          f"evaluation on {len(intervals)} intervals, online learning {'on' if online_eval else 'off'}, "
          f"min stay {min_stay} intervals")

    # Initialize lists for interval actions and average rewards    
    episode_rewards = [[] for _ in range(nUEs)]
    # create agents, load the models
    train = load_dir is None
    if train:
        agents = [ DQNAgent(nGnbs, env.get_observation(0).shape[0]) for _ in range(nUEs)]
        print("Training the DQN agents")
        rewards, thr_episode_list, episode_rewards = train_agents(train_env, agents, train_intervals, episodes, nUEs)
        save_agents(agents, f"{result_folder_path}/train_results")
            
        # plot average reward over the episodes
        plt.clf()
        plt.plot(rewards)
        plt.xlabel("Episode")
        plt.ylabel("Average Reward")
        plt.title("Average Reward over Episodes")
        plt.savefig(os.path.join(result_folder_path, "average_reward.png"))
        # save rewards to a csv file
        pd.DataFrame(rewards).to_csv(os.path.join(result_folder_path, "rewards.csv"), index=False)
        
        plt.clf()
        plt.plot(np.asarray(thr_episode_list) / 1e6)
        plt.xlabel("Episode")
        plt.ylabel("Mean aggregate throughput (Mbit/s)")
        plt.title("Throughput over Episodes (training)")
        plt.savefig(os.path.join(result_folder_path, "throughput.png"))
        # save thr to a csv file
        pd.DataFrame(thr_episode_list).to_csv(os.path.join(result_folder_path, "throughput.csv"), index=False)
            
        # Plot the average reward over the intervals
        plt.clf()
        for ue in range(nUEs):
            plt.plot(episode_rewards[ue])
        plt.xlabel("Interval")
        plt.ylabel("Average Reward")
        plt.title(f"Average Reward over Intervals")
        plt.savefig(os.path.join(result_folder_path, f"episode_rewards_test.png"))
        print("Saved to: ",os.path.join(result_folder_path, f"episode_rewards_test.png"))
        # throughput_test.png is plotted after the evaluation below: the released code plotted it
        # here, before evaluate_agents() had produced the traces, so the plot was always empty.

        print("DQN agents trained")
    else:
        agents = [ DQNAgent(nGnbs, env.get_observation(0).shape[0],epsilon=0.01) for _ in range(nUEs)]
        
        print(f"Loading the DQN agents from {load_dir}")
        load_agents(agents, load_dir)
        print("DQN agents loaded")
    # Evaluation: one pass over the full trace (online learning by default, as released)
    traces = evaluate_agents(env, agents, nUEs, episode_rewards, online=online_eval)
    if online_eval:
        # The agents kept learning during evaluation: save the model that produced these results.
        save_agents(agents, f"{result_folder_path}/train_results/after_eval")
    
    #save the traces
    if not os.path.exists(f"{result_folder_path}/ue-ideal"):
        os.makedirs(f"{result_folder_path}/ue-ideal")
        
    for ue_id in range(nUEs):
        traces[ue_id].to_csv(f"{result_folder_path}/ue-ideal/UE-{ue_id}.csv", index=False)
    print("Saved traces to ",f"{result_folder_path}/ue-ideal/UE-{ue_id}.csv")

    # Aggregate throughput (bit/s) of each evaluation interval: traces holds one DataFrame per UE,
    # one row per interval (before the gNB load model, as in ue-ideal/).
    aggregate_throughput = sum(traces[ue]["Throughput"].to_numpy(dtype=float) for ue in range(nUEs))
    pd.DataFrame(aggregate_throughput).to_csv(os.path.join(result_folder_path, "throughput_test.csv"), index=False)
    plt.clf()
    plt.plot(aggregate_throughput / 1e6)
    plt.xlabel("Interval")
    plt.ylabel("Aggregate throughput (Mbit/s)")
    plt.title("Throughput over Intervals (evaluation)")
    plt.savefig(os.path.join(result_folder_path, "throughput_test.png"))
    print("Saved to: ",os.path.join(result_folder_path, "throughput_test.png"))

    # gnb simulation
    if not os.path.exists(f"{result_folder_path}/gnb"):
        os.makedirs(f"{result_folder_path}/gnb")
    gnb_results = []
    for  gnb_id in range(nGnbs):
        gnb_result = simulator_common.simulate_gnb( gnb_id, intervals, nUEs,traces,scenario, packetSize)
        gnb_results.append(pd.DataFrame(gnb_result))
        pd.DataFrame(gnb_result).to_csv(f"{result_folder_path}/gnb/GNB-{gnb_id}.csv", index=False)
        
    # execute the restricted simulation
    restricted_ue_results = []
    # create a folder to save the results
    if not os.path.exists(f"{result_folder_path}/ue-restricted"):
        os.makedirs(f"{result_folder_path}/ue-restricted")
    for ue_id in range(nUEs):
        ue_result = simulator_common.simulate_user_restricted(traces,gnb_results, ue_id, intervals, packetSize)
        restricted_ue_results.append(ue_result)
        pd.DataFrame(ue_result).to_csv(f"{result_folder_path}/ue-restricted/UE-{ue_id}.csv", index=False)

    # convert the list of dataframes to a single dataframe
    gnbs_metrics = pd.concat(gnb_results)
    # aggregate the fields
    throughput_total = gnbs_metrics['Throughput'].sum()

    gnbs_metrics["Latency"] = gnbs_metrics['Latency'] * gnbs_metrics['Throughput']

    gnbs_metrics = gnbs_metrics.groupby(['Time']).agg({
        'Throughput': 'sum',
        'TxPacketsAcc': 'sum',
        'TxBytesAcc': 'sum',
        'TxBytesDiff': 'sum',
        'TxPacketsDiff': 'sum',
        'Latency': 'mean',
        'RxPacketsAcc': 'sum',
        'RxBytesAcc': 'sum',
        'RxBytesDiff': 'sum',
        'RxPacketsDiff': 'sum',
        'Jitter': 'mean',
        'LostPackets': 'sum',
        'ConnectedUEs': 'sum',
        'Occupation': 'mean',
        'PLostPackets': 'mean',
    })
    # Calculate total throughput
    gnbs_metrics["Latency"] = gnbs_metrics['Latency'] / gnbs_metrics['Throughput']
    
    # Calculate new latency
    meanThroughput = gnbs_metrics['Throughput'] / nGnbs
    gnbs_metrics['MeanThroughput'] = gnbs_metrics['Throughput'] / nGnbs

    print("Saving the results")
    # save the results to a file into the results folder
    gnbs_metrics_file = os.path.join(result_folder_path, "scenario.csv")
    gnbs_metrics.to_csv(gnbs_metrics_file)
    print(f"Finished {ALGORITHM} algorithm simulation")

    #save the score of the algorithm
    score = calculate_algorithm_score(gnbs_metrics)
    print(f"Scenario Score: {score}")
    # save the score in a file
    score_file = os.path.join(result_folder_path, "scenario-score.txt")
    with open(score_file, "w") as file:
        file.write(str(int(score)))
    


    
