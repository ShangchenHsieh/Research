from utils import *
from simulator_common import apply_channel_simulation
import numpy as np


NO_SATURATION = 1 # No saturation oc = 0
MILD_SATURATION = 2 #  0 < oc < 1- user throughput => 1- oc < user throughput
HIGH_SATURATION = 3 # 1- user throughput < oc < 1
EXTREME_SATURATION = 4 # oc = 1

SPECTRAL_EFFICIENCY = 4 # bps/Hz


def quantize_rsrp(rsrp):
    """RSRP (dBm) -> DDQN input value, Table 9 of Rua-Estevez et al. (OJCOMS 2026).

    > -60 -> 0, (-80, -60] -> 0.25, (-100, -80] -> 0.5, (-120, -100] -> 0.75, <= -120 -> 1.
    A missing measurement (-inf) gets the weakest level, 1. The released code tested the
    thresholds with `<` from -60 downwards, so only 0 (< -60) and 4 (>= -60) occurred.
    """
    if rsrp > -60:
        return 0.0
    if rsrp > -80:
        return 0.25
    if rsrp > -100:
        return 0.5
    if rsrp > -120:
        return 0.75
    return 1.0


def quantize_occupation(occupation):
    """gNB occupation -> DDQN input value, Table 10 of Rua-Estevez et al. (OJCOMS 2026).

    0 -> 0, (0, 0.5] -> 0.25, (0.5, 0.75] -> 0.5, (0.75, 1) -> 0.75, >= 1 -> 1.
    """
    if occupation <= 0:
        return 0.0
    if occupation <= 0.5:
        return 0.25
    if occupation <= 0.75:
        return 0.5
    if occupation < 1:
        return 0.75
    return 1.0


class Environment:
# class Environment for the ddqn based handover simulator agent
# This class is used to serve as the environment abstraction for the DQN agent to interact with

    

    def __init__(self, dataframe, intervals, scenario, nUes, interval_duration, packet_size, simulatedSaturation=False, penalty_dict=None, penalty_time=0.1, min_stay=0):
        """
        Initialize the Environment object.

        Args:
            dataframe (DataFrame): The input dataframe.
            intervals (list): List of intervals.
            scenario (dict): The scenario configuration.
            nUes (int): Number of UEs.
            interval_duration (int): Duration of each interval.
            penalty_dict, penalty_time: handover penalty, as for the other algorithms (see
                utils.apply_penalty and utils.handover_penalty). It is applied to the recorded
                traces and to the reward row, so an interruption cost lowers the reward.
            min_stay (int): minimum number of intervals on a serving gNB before the next handover
                (see allowed_action). 0 (released code) allows a handover at every interval.

        Attributes:
            dataframe (DataFrame): The input dataframe.
            intervals (list): List of intervals.
            scenario (dict): The scenario configuration.
            interval_duration (int): Duration of each interval.
            current_interval (int): Current interval.
            timer (int): Timer.
            nUes (int): Number of UEs.
            ue_actions (list): List of UE actions.
            gnb_occupation (list): List of gNB occupation.

        """
        self.dataframe = dataframe
        self.intervals = intervals
        self.scenario = scenario
        self.consolidate_directly = False
        self.interval_duration = interval_duration
        self.current_interval = 0
        self.timer = 0
        self.saturationClock = 30
        self.saturationCounter = 0
        self.nUes = nUes
        self.ue_actions = [-1] * nUes  # -1 means that the UE is not connected to any gNB
        self.connections = [-1] * nUes
        self.gnb_occupation = [0] * len(scenario["gnbs"])
        self.gnb_occupation_agg = [0] * len(scenario["gnbs"])
        self.saturationLevel = [NO_SATURATION] * len(scenario["gnbs"])
        self.packetSize = packet_size
        self.simulatedSaturation = simulatedSaturation
        self.traces = []
        self.handover_timer = [0] * nUes
        self.isRecordingTraces = False
        self.penalty_dict = penalty_dict
        self.penalty_time = penalty_time
        self.min_stay = min_stay
        self.reward_penalty_timer = [0] * nUes  # handover penalty timer for the reward row
        self.dwell = [0] * nUes                 # intervals on the current serving gNB
    def calculate_datarate_occupation(self, i):
        aggregated_datarate = 0
        for ue in range(len(self.connections)):
            if self.connections[ue] == i:
                df = get_gnb_data(i,self.dataframe[ue],self.current_interval)
                thr = df["Throughput"]
                aggregated_datarate += df["Throughput"]
        gnb_datarate = next((band["GNB_Bandwidth_Hz"] for band in self.scenario["bands"] if band["Band_ID"] == self.scenario["gnbs"][i]["Band_ID"]), None) * SPECTRAL_EFFICIENCY
        if gnb_datarate is not None:
            return aggregated_datarate / gnb_datarate
        else:
            return 0
        
        
        
        
    def calculate_bandwidth_occupation(self, i):
        # take the number of UEs connected to the gNB i
        connected_users = self.ue_actions.count(i)
        # used bandwidth is the number of UEs connected to the gNB i times the user bandwidth
        used_bandwidth = connected_users * next((band["User_Bandwidth_Hz"] for band in self.scenario["bands"] if band["Band_ID"] == self.scenario["gnbs"][i]["Band_ID"]), None)
        # the occupation is the used bandwidth divided by the gNB bandwidth
        return used_bandwidth / next((band["GNB_Bandwidth_Hz"] for band in self.scenario["bands"] if band["Band_ID"] == self.scenario["gnbs"][i]["Band_ID"]), None)
    
    def calculate_bandwidth_occupation_consolidated(self, i):
        # take the number of UEs connected to the gNB i
        connected_users = self.connections.count(i)
        # used bandwidth is the number of UEs connected to the gNB i times the user bandwidth
        used_bandwidth = connected_users * next((band["User_Bandwidth_Hz"] for band in self.scenario["bands"] if band["Band_ID"] == self.scenario["gnbs"][i]["Band_ID"]), None)
        # the occupation is the used bandwidth divided by the gNB bandwidth
        return used_bandwidth / next((band["GNB_Bandwidth_Hz"] for band in self.scenario["bands"] if band["Band_ID"] == self.scenario["gnbs"][i]["Band_ID"]), None)
        
    def __get_ue_dataframe(self, ue_id, interval=-1):
        """
        Get the dataframe for a specific UE.

        Args:
            ue_id (int): The ID of the UE.

        Returns:
            pandas.DataFrame: The dataframe containing the UE data.

        """
        if interval == -1:
            interval = self.current_interval
            
        gnb_id = self.ue_actions[ue_id]
        if gnb_id == -1:
            # if the UE is not connected to any gNB
            # take gNB 0 as the default gNB and return the data with the data transmitted set 0
            df = get_gnb_data(0,self.dataframe[ue_id],interval)
            df = df.copy()
            df["TxBytes"] = 0
            df["TxPackets"] = 0
            df["RxBytes"] = 0
            df["RxPackets"] = 0
            df["Distance"] = None
            df["LatencySum"] = 0
            df["LatencyLast"] = 0
            df["JitterSum"] = 0
            df["LostPackets"] = 0
            df["Rsrp"] = float("-inf")
            df["TxPacketsDiff"] = 0
            df["TxBytesDiff"] = 0
            df["RxPacketsDiff"] = 0
            df["RxBytesDiff"] = 0
            df["LostPacketsDiff"] = 0
            df["Throughput"] = 0
            return df
            
        else:
            df = get_gnb_data(gnb_id,self.dataframe[ue_id],self.current_interval)
            
        df = df.rename({"LatencySum": "Latency"})
        df = df.rename({"RxPackets": "RxPacketsAcc"})
        df = df.rename({"RxBytes": "RxBytesAcc"})
        df = df.rename({"TxPackets": "TxPacketsAcc"})
        df = df.rename({"TxBytes": "TxBytesAcc"})
        return df
    
    def __get_rsrp(self,ue_id):
        """ Returns the RSRP for all the gNBs in the scenario for a specific UE.
        Args:
            ue_id (int): The ID of the UE.
        Returns:
            list: The RSRP for all the gNBs in the scenario.
        """
        rsrp_list = []
        for i in range(len(self.scenario["gnbs"])):
            df = get_gnb_data(i,self.dataframe[ue_id],self.current_interval)
            rsrp = df["Rsrp"]
            if rsrp == None:
                rsrp = float("-inf")
            rsrp_list.append(rsrp)
        return rsrp_list
        
            
        
    def get_current_interval(self):
        """
        Returns the current interval and its corresponding value from the intervals list.

        Returns:
            tuple: A tuple containing the current interval and its corresponding value.
        """
        return self.current_interval, self.intervals[self.current_interval]
            
    def get_observation(self, ue_id):
        """
        Get the observation data for a specific UE (User Equipment).

        Args:
            ue_id (int): The ID of the UE.

        Returns:
            pandas.DataFrame: The observation data for the UE, including gNB information.
        """
        # Input layer (Sec. V-A): g quantized RSRP values (Table 9), the serving gNB,
        # g quantized occupation values (Table 10).
        observation_list = [quantize_rsrp(r) for r in self.__get_rsrp(ue_id)]
        observation_list.append(self.connections[ue_id])
        observation_list.extend(quantize_occupation(o) for o in self.gnb_occupation)

        observation = np.array(observation_list).astype(np.float32)
        return observation
        

        
    
    def allowed_action(self, ue_id, action):
        """The action that the environment executes for `action`.

        With min_stay > 0, a UE that has been on its serving gNB for fewer than min_stay
        intervals keeps that gNB (comparable to the TTT of A3). The first attach is not limited.
        """
        serving = self.connections[ue_id]
        if self.min_stay > 0 and serving != -1 and self.dwell[ue_id] < self.min_stay:
            return serving
        return action

    def set_action(self, ue_id, action):
        """
        Set the action for a specific UE.

        Args:
            ue_id (int): The ID of the UE.
            action (str): The action to be set.

        Returns:
            None
        """
        self.ue_actions[ue_id] = action

    def step(self):
        """
        Perform a step in the simulation environment.

        This method updates the occupation of the gNBs based on the number of UEs connected to each gNB.
        It calculates the used bandwidth for each gNB and updates the gNB occupation accordingly.
        It also updates the timer and the current interval.

        Returns:
            None
        """
        previous = list(self.connections)
        for i in range(self.nUes):
            if self.reward_penalty_timer[i] > 0:
                self.reward_penalty_timer[i] -= self.interval_duration
        # take action for each UE and consolidate the actions if the occupation is less than 1, if not maintain the previous action
        for i in range(len(self.ue_actions)):
            if self.ue_actions[i] != -1:
                ue_datarate = get_gnb_data(self.ue_actions[i],self.dataframe[i],self.current_interval)["Throughput"]
                gnb_datarate = next((band["GNB_Bandwidth_Hz"] for band in self.scenario["bands"] if band["Band_ID"] == self.scenario["gnbs"][self.ue_actions[i]]["Band_ID"]), None) *SPECTRAL_EFFICIENCY
                oc_contrib = ue_datarate / gnb_datarate
                occupation = self.calculate_datarate_occupation(self.ue_actions[i])
                if self.consolidate_directly or occupation < 0.99 - oc_contrib:
                    self.connections[i] = self.ue_actions[i]
        for i in range(self.nUes):
            if self.connections[i] != previous[i]:
                self.dwell[i] = 1
                if previous[i] != -1:  # a handover, not the first attach
                    self.reward_penalty_timer[i] = self.penalty_time
            else:
                self.dwell[i] += 1
        # update the occupation of the gNBs
        for i in range(len(self.gnb_occupation)):
            self.gnb_occupation[i] = self.calculate_datarate_occupation(i)

            
                # add the level of external saturation to the gNB occupation
        print(f"Interval: {self.current_interval} {self.timer} {self.connections} {self.gnb_occupation}, {self.saturationLevel}, {self.saturationCounter}")
        self.saturationCounter += 1
        # update the timer
        self.timer += self.interval_duration
        if self.isRecordingTraces:
            self.get_internal_actions()

        # update the current interval
        self.current_interval +=1
        if self.isRecordingTraces and self.is_done():
            self.get_internal_actions()


    def reset(self):
        """
        Resets the environment to its initial state.
        """
        self.current_interval = 0 
        self.timer = 0
        self.ue_actions = [-1] * self.nUes
        self.connections = [-1] * self.nUes
        self.gnb_occupation = [0] * len(self.scenario["gnbs"])
        self.reward_penalty_timer = [0] * self.nUes
        self.dwell = [0] * self.nUes

    def is_done(self):
        """
        Check if the simulation is done.

        Returns:
            bool: True if the current interval is the last interval, False otherwise.
        """
        return self.current_interval >= len(self.intervals) -1
    
    def get_reward(self, ue_id):
        """
        Get the reward for a specific UE.
        

        Args:
            ue_id (int): The ID of the UE.

        Returns:
            float: The reward for the UE.
        """
        if not self.consolidate_directly and self.ue_actions[ue_id] != self.connections[ue_id]:
            return -1
        # get the dataframe for the UE
        df = self.__get_ue_dataframe(ue_id)
        # calculate the reward
        gnb = self.connections[ue_id]
        if gnb == -1:
            return -1
        occupation = self.gnb_occupation[gnb]
        
    
        if not self.consolidate_directly and occupation >= 1:
            return -1
        else:
            if self.reward_penalty_timer[ue_id] > 0:
                # A handover penalty that changes throughput (interruption) lowers the reward.
                # The released latency penalty does not change the reward.
                df = apply_penalty(df.copy(), self.penalty_dict, self.reward_penalty_timer[ue_id], self.interval_duration)
            throughput = df["Throughput"]
            reward = throughput / 3.85e8
            if occupation > 1:
                degradation = (1 - (1/occupation))
                reward =reward*(1-(degradation))
                
            return reward
    
    
    NO_GNB_ZERO_COLUMNS = ("TxBytes", "TxPackets", "RxBytes", "RxPackets", "LatencySum", "LatencyLast", "JitterSum",
                           "LostPackets", "TxPacketsDiff", "TxBytesDiff", "RxPacketsDiff", "RxBytesDiff",
                           "LostPacketsDiff", "Throughput")

    def __no_gnb_row(self, ue, i):
        """Trace row of a UE without a serving gNB: time and position from gNB 0's row, no data, no
        RSRP. The released code read dataframes[-1] (the last gNB) here."""
        row = get_gnb_data(0, self.dataframe[ue], i).copy()
        for column in self.NO_GNB_ZERO_COLUMNS:
            if column in row:
                row[column] = 0
        for column in ("Rsrp", "Distance"):
            if column in row:
                row[column] = float("nan")
        return row

    def get_internal_actions(self):
        if self.isRecordingTraces:
            self.actions.append(self.connections.copy())
            
    def start_trace_recording(self):
        self.traces = []
        self.actions = []
        for i in range(self.nUes):
            self.traces.append([])
        self.isRecordingTraces = True
    
    
    def get_traces(self):
        i = 0        
        for a in self.actions:
            for ue in range(len(a)):
                if a[ue] == -1:
                    trace = self.__no_gnb_row(ue, i)
                else:
                    trace = get_gnb_data(a[ue],self.dataframe[ue],i)
                    trace = trace.copy()
                previous_actions = self.actions[i-1] if i > 0 else None
                # adapt the trace to the format of the traces
                trace["GNodeB"] = a[ue] if a[ue] != -1 else float("nan")
                # rename the LatencySum column to Latency
                trace = trace.rename({"LatencySum": "Latency"})
                # rename the JitterSum column to Jitter
                trace = trace.rename({"JitterSum": "Jitter"})
                # remove RX packets and RX bytes,TX packets and TX bytes
                if "RxPackets" in trace.index:
                    trace = trace.drop(["RxPackets"])
                if "RxBytes" in trace.index:
                    trace = trace.drop(["RxBytes"])
                if "TxPackets" in trace.index:
                    trace = trace.drop(["TxPackets"])
                if "TxBytes" in trace.index:
                    trace = trace.drop(["TxBytes"])
                if "LatencyLast" in trace.index:
                    trace = trace.drop(["LatencyLast"])
                if "LostPackets" in trace.index:
                    trace = trace.drop(["LostPackets"])
                # Rename the columns to the format of the traces
                # lostPacketsDiff  to LostPackets
                trace = trace.rename({"LostPacketsDiff": "LostPackets"})
                previous_trace = self.traces[ue][-1] if len(self.traces[ue]) > 0 else None
                previous_handover = previous_trace["Handovers"] if previous_trace is not None else 0
                # A change from no gNB (-1) is the first attach, not a handover (as in A3).
                is_handover = (previous_actions is not None and previous_actions[ue] != a[ue]
                               and previous_actions[ue] != -1)
                if is_handover:
                    self.handover_timer[ue] = self.penalty_time
                if self.handover_timer[ue] > 0:
                    # The configured penalty (released code: +0.020 s hard-coded, whatever penalty_dict
                    # held). Applied before the *Acc sums, so they include an interruption.
                    trace = apply_penalty(trace, self.penalty_dict, self.handover_timer[ue], self.interval_duration)
                    self.handover_timer[ue] -= self.interval_duration
                # add the  RX packets and RX bytes,TX packets and TX bytes Acc based on previous values + diff
                if previous_trace is not None:
                    trace["RxPacketsAcc"] = previous_trace["RxPacketsAcc"] + trace["RxPacketsDiff"]
                    trace["RxBytesAcc"] = previous_trace["RxBytesAcc"] + trace["RxBytesDiff"]
                    trace["TxPacketsAcc"] = previous_trace["TxPacketsAcc"] + trace["TxPacketsDiff"]
                    trace["TxBytesAcc"] = previous_trace["TxBytesAcc"] + trace["TxBytesDiff"]
                else:
                    trace["RxPacketsAcc"] = trace["RxPacketsDiff"]
                    trace["RxBytesAcc"] = trace["RxBytesDiff"]
                    trace["TxPacketsAcc"] = trace["TxPacketsDiff"]
                    trace["TxBytesAcc"] = trace["TxBytesDiff"]
                # Assigned after the *Acc columns, as in the released code (same CSV column order).
                trace["Handovers"] = previous_handover + 1 if is_handover else previous_handover

                self.traces[ue].append(trace)
                
            
            i += 1
        for ue in range(len(self.connections)):
            self.traces[ue] = pd.DataFrame(self.traces[ue])
            # add GNodeB column
        return self.traces

    
    def stop_trace_recording(self):
        self.isRecordingTraces = False
    

